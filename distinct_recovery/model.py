"""Data model and deterministic integrity helpers for the DISTINCT recovery planner.

This module only describes in-memory input artifacts (batches, vectors,
spill runs, manifest records, worker attempts and restart events).  It never
touches a real database or a real spill directory.

The code targets Python 3.8.2: only :mod:`typing` constructs available in 3.8
and stdlib modules are used.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Deterministic hashing / checksums
# ---------------------------------------------------------------------------

_FNV_OFFSET_64 = 0xCBF29CE484222325
_FNV_PRIME_64 = 0x100000001B3
_MASK_64 = 0xFFFFFFFFFFFFFFFF


def canonical_bytes(value: Any) -> bytes:
    """Return a stable byte encoding for a vector / scalar value.

    The encoding is deterministic across processes (unlike ``hash()`` for
    strings) and supports the value shapes used by the simulator: scalars,
    ``None`` and nested tuples/lists of numbers/strings/bools.
    """
    if value is None:
        return b"n"
    if isinstance(value, bool):
        return b"b" + (b"1" if value else b"0")
    if isinstance(value, int):
        return b"i" + str(value).encode("ascii")
    if isinstance(value, float):
        return b"f" + repr(value).encode("ascii")
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return b"s" + str(len(raw)).encode("ascii") + b":" + raw
    if isinstance(value, (tuple, list)):
        parts = [canonical_bytes(item) for item in value]
        return b"[" + b",".join(parts) + b"]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: repr(kv[0]))
        parts = [canonical_bytes(key) + b"=" + canonical_bytes(val)
                 for key, val in items]
        return b"{" + b",".join(parts) + b"}"
    raise TypeError("unsupported vector value type: %r" % type(value))


def stable_hash(value: Any) -> int:
    """Deterministic 64-bit FNV-1a hash of :func:`canonical_bytes`."""
    digest = _FNV_OFFSET_64
    for byte in canonical_bytes(value):
        digest ^= byte
        digest = (digest * _FNV_PRIME_64) & _MASK_64
    return digest


def payload_checksum(rows: Sequence["Row"]) -> int:
    """CRC32 checksum of a fragment's rows (hash bucket + value payload)."""
    crc = 0
    for row in rows:
        crc = zlib.crc32(canonical_bytes((row.hash_key(), row.value)), crc)
    return crc & 0xFFFFFFFF


def payload_byte_length(rows: Sequence["Row"]) -> int:
    """Logical byte length of a fragment payload under the canonical encoding."""
    return sum(len(canonical_bytes((row.hash_key(), row.value))) for row in rows)


def run_checksum(fragments: Sequence["RunFragment"]) -> int:
    """Whole-run checksum chaining per-fragment identity and checksum."""
    crc = 0
    for fragment in fragments:
        crc = zlib.crc32(canonical_bytes((fragment.batch_id,
                                          fragment.checksum,
                                          fragment.byte_length)), crc)
    return crc & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RunState(str, Enum):
    """Lifecycle state of a spill run artifact."""

    WRITING = "writing"
    SEALED = "sealed"
    COMMITTED = "committed"
    INTERRUPTED = "interrupted"


class RunClassification(str, Enum):
    """Planner verdict for a single spill run."""

    COMMITTED_INTACT = "committed_intact"
    COMMITTED_SALVAGED_TAIL = "committed_salvaged_tail"
    COMMITTED_EMPTY = "committed_empty"
    UNCOMMITTED_FAILED_ATTEMPT = "uncommitted_failed_attempt"
    INTERRUPTED_TAIL_DAMAGED = "interrupted_tail_damaged"
    EMPTY_UNCOMMITTED = "empty_uncommitted"
    DUPLICATE_ATTEMPT_SUPERSEDED = "duplicate_attempt_superseded"
    DUPLICATE_RUN_ID = "duplicate_run_id"
    MANIFEST_MISMATCH = "manifest_mismatch"


# ---------------------------------------------------------------------------
# Input artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One vectorized row: a vector value plus the operator's hash.

    ``row_hash`` is the hash supplied by the vectorized execution engine.
    When omitted it is derived deterministically from ``value`` so the model
    stays self-contained.
    """

    value: Any
    row_hash: Optional[int] = None

    def hash_key(self) -> int:
        if self.row_hash is not None:
            return int(self.row_hash)
        return stable_hash(self.value)


def make_row(value: Any, row_hash: Optional[int] = None) -> Row:
    """Convenience factory that defaults the hash to :func:`stable_hash`."""
    return Row(value=value, row_hash=row_hash)


@dataclass
class Batch:
    """An ordered input batch of vectorized rows.

    ``batch_id`` is the monotonic logical sequence used for recompute ranges.
    ``source_rows`` optionally records ``(start_row, end_row_exclusive)`` in
    the source table for richer range reporting.
    """

    batch_id: int
    rows: List[Row] = field(default_factory=list)
    source_rows: Optional[Tuple[int, int]] = None
    label: Optional[str] = None

    def is_empty(self) -> bool:
        return len(self.rows) == 0


def make_batch(batch_id: int, values: Sequence[Any],
               hashes: Optional[Sequence[int]] = None,
               source_rows: Optional[Tuple[int, int]] = None) -> Batch:
    """Build a :class:`Batch` from raw vector values and optional hashes."""
    if hashes is not None and len(hashes) != len(values):
        raise ValueError("hashes length (%d) does not match values (%d)"
                         % (len(hashes), len(values)))
    rows = [make_row(value, hashes[i] if hashes is not None else None)
            for i, value in enumerate(values)]
    return Batch(batch_id=batch_id, rows=rows, source_rows=source_rows)


@dataclass
class RunFragment:
    """One per-batch fragment inside a spill run.

    The checksum is computed over the canonical payload and is verified by
    the recovery planner to detect a torn tail.
    """

    batch_id: int
    rows: List[Row]
    checksum: int
    byte_length: int

    @classmethod
    def create(cls, batch_id: int, rows: Sequence[Row]) -> "RunFragment":
        row_list = list(rows)
        return cls(batch_id=batch_id,
                   rows=row_list,
                   checksum=payload_checksum(row_list),
                   byte_length=payload_byte_length(row_list))

    def recompute_checksum(self) -> int:
        return payload_checksum(self.rows)


@dataclass
class SpillRun:
    """A spill file artifact (modeled in memory, never written to disk)."""

    run_id: str
    query_id: str
    partition_id: int
    run_seq: int
    worker_id: str
    attempt_id: str
    fragments: List[RunFragment] = field(default_factory=list)
    state: RunState = RunState.WRITING
    tail_marker: bool = False
    declared_checksum: Optional[int] = None
    declared_fragment_count: Optional[int] = None
    declared_byte_length: Optional[int] = None
    created_seq: int = 0
    note: Optional[str] = None

    @property
    def run_key(self) -> Tuple[str, int, int]:
        """Logical spill position shared by retries of the same sequence."""
        return (self.query_id, self.partition_id, self.run_seq)

    def all_rows(self) -> List[Row]:
        rows: List[Row] = []
        for fragment in self.fragments:
            rows.extend(fragment.rows)
        return rows

    def total_row_count(self) -> int:
        return sum(len(fragment.rows) for fragment in self.fragments)

    def is_empty_run(self) -> bool:
        return self.total_row_count() == 0


@dataclass(frozen=True)
class ManifestEntry:
    """A durable commit record for a spill run in the query manifest."""

    run_id: str
    query_id: str
    partition_id: int
    run_seq: int
    worker_id: str
    attempt_id: str
    checksum: int
    fragment_count: int
    byte_length: int
    commit_seq: int
    committed: bool = True


@dataclass
class WorkerAttempt:
    """One execution attempt of a worker."""

    worker_id: str
    attempt_id: str
    started_seq: int = 0
    ended_seq: Optional[int] = None
    end_reason: Optional[str] = None

    def is_failed(self) -> bool:
        return self.end_reason in ("crash", "restart", "failed", "killed")


@dataclass(frozen=True)
class RestartEvent:
    """A worker restart: old attempt dies and a new attempt takes over.

    ``replay_batch_ids`` records the batch range the restarted worker naively
    reprocesses (used to reproduce the duplicate-output bug).
    """

    event_id: str
    worker_id: str
    old_attempt_id: str
    new_attempt_id: str
    at_seq: int
    reason: str = "worker_restart"
    replay_batch_ids: Tuple[int, ...] = ()


@dataclass
class RecoveryInput:
    """All inputs consumed by :class:`distinct_recovery.planner.RecoveryPlanner`."""

    query_id: str
    batches: List[Batch] = field(default_factory=list)
    runs: List[SpillRun] = field(default_factory=list)
    manifest: List[ManifestEntry] = field(default_factory=list)
    workers: List[WorkerAttempt] = field(default_factory=list)
    restarts: List[RestartEvent] = field(default_factory=list)
    #: Explicit replay segment for the buggy path.  When ``None`` the planner
    #: derives replay segments from restart events / failed-run coverage.
    buggy_replay_batch_ids: Optional[List[int]] = None

    def batch_ids(self) -> List[int]:
        return [batch.batch_id for batch in self.batches]

    def batch_map(self) -> Dict[int, Batch]:
        return {batch.batch_id: batch for batch in self.batches}
