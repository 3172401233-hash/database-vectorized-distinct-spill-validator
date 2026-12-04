"""Deterministic DISTINCT operator state machine with spill lifecycle.

The machine models one worker *attempt* of a vectorized DISTINCT operator:

* batches feed a collision-safe in-memory hash set;
* crossing the memory budget spills the current generation as a
  :class:`~distinct_recovery.model.SpillRun` made of per-batch fragments;
* a clean spill is sealed (footer + run checksum) and then committed through a
  :class:`~distinct_recovery.model.ManifestEntry`;
* fault injection reproduces spill interruption, torn tail and crash between
  seal and commit, which are exactly the artifacts the recovery planner has
  to reconcile after a worker restart.

Nothing here performs real I/O or executes a query; artifacts are plain objects
held in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from .hashset import DistinctHashSet
from .model import (Batch, ManifestEntry, Row, RunFragment, RunState,
                    SpillRun, WorkerAttempt, canonical_bytes, run_checksum)


class OperatorPhase(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    SPILLING = "spilling"
    FAILED = "failed"
    FINISHED = "finished"


class StateMachineError(RuntimeError):
    """Raised when an operation is invalid for the current operator phase."""


@dataclass
class StateEvent:
    seq: int
    kind: str
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchResult:
    batch_id: int
    input_rows: int
    new_distinct_rows: int
    memory_size_after: int
    memory_bytes_after: int
    spilled_run_id: Optional[str] = None
    spill_committed: bool = False


def memory_usage_bytes(values: Sequence[Any], overhead_per_entry: int = 64) -> int:
    """Approximate hash-table memory footprint used for the byte budget."""
    return sum(len(canonical_bytes(value)) + overhead_per_entry for value in values)


class DistinctStateMachine:
    """One attempt of the spilling DISTINCT operator."""

    def __init__(self,
                 query_id: str,
                 partition_id: int,
                 worker_id: str,
                 attempt_id: str,
                 budget_rows: int = 64,
                 budget_bytes: Optional[int] = None,
                 start_seq: int = 0) -> None:
        if budget_rows < 1:
            raise ValueError("budget_rows must be >= 1")
        self.query_id = query_id
        self.partition_id = partition_id
        self.worker_id = worker_id
        self.attempt_id = attempt_id
        self.budget_rows = budget_rows
        self.budget_bytes = budget_bytes

        self.phase = OperatorPhase.CREATED
        self.seen = DistinctHashSet()

        #: Rows first introduced by each batch in the current spill generation.
        self.pending_fragments: Dict[int, List[Row]] = {}
        self.generation_batch_ids: List[int] = []
        self.processed_batch_ids: List[int] = []

        self.runs: List[SpillRun] = []
        self.manifest: List[ManifestEntry] = []
        self.events: List[StateEvent] = []

        self._seq = start_seq
        self._run_seq = 0
        self._commit_seq = start_seq

    # ------------------------------------------------------------------
    # Event / lifecycle helpers
    # ------------------------------------------------------------------

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    @property
    def current_seq(self) -> int:
        """Latest event sequence number (used when wiring restart events)."""
        return self._seq

    def _emit(self, kind: str, **detail: Any) -> StateEvent:
        event = StateEvent(seq=self._next_seq(), kind=kind, detail=detail)
        self.events.append(event)
        return event

    def start(self) -> None:
        if self.phase is not OperatorPhase.CREATED:
            raise StateMachineError("operator already started: %s" % self.phase)
        self.phase = OperatorPhase.RUNNING
        self._emit("operator_started", worker_id=self.worker_id,
                   attempt_id=self.attempt_id,
                   budget_rows=self.budget_rows,
                   budget_bytes=self.budget_bytes)

    def worker_attempt(self, end_reason: Optional[str] = None,
                       ended_seq: Optional[int] = None) -> WorkerAttempt:
        return WorkerAttempt(worker_id=self.worker_id,
                             attempt_id=self.attempt_id,
                             started_seq=self._seq,
                             ended_seq=ended_seq if ended_seq is not None else self._seq,
                             end_reason=end_reason)

    def memory_bytes(self) -> int:
        return memory_usage_bytes(self.seen.values())

    def _budget_exceeded(self) -> bool:
        if len(self.seen) > self.budget_rows:
            return True
        if self.budget_bytes is not None and self.memory_bytes() > self.budget_bytes:
            return True
        return False

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_batch(self, batch: Batch) -> BatchResult:
        """Process one ordered batch through the in-memory DISTINCT set."""
        if self.phase is OperatorPhase.CREATED:
            self.start()
        if self.phase is not OperatorPhase.RUNNING:
            raise StateMachineError(
                "cannot process batch %s in phase %s" % (batch.batch_id, self.phase))
        if batch.batch_id in self.processed_batch_ids:
            raise StateMachineError("batch %s processed twice by attempt %s"
                                   % (batch.batch_id, self.attempt_id))

        self.processed_batch_ids.append(batch.batch_id)
        self.generation_batch_ids.append(batch.batch_id)

        new_rows: List[Row] = []
        for row in batch.rows:
            if self.seen.add(row):
                new_rows.append(row)
        self.pending_fragments[batch.batch_id] = new_rows

        result = BatchResult(
            batch_id=batch.batch_id,
            input_rows=len(batch.rows),
            new_distinct_rows=len(new_rows),
            memory_size_after=len(self.seen),
            memory_bytes_after=self.memory_bytes(),
        )
        self._emit("batch_processed", batch_id=batch.batch_id,
                    input_rows=len(batch.rows),
                    new_distinct=len(new_rows),
                    memory_size=len(self.seen))

        if self._budget_exceeded():
            run = self.spill()
            result.spilled_run_id = run.run_id
            result.spill_committed = run.state is RunState.COMMITTED
        return result

    def process_batches(self, batches: Sequence[Batch]) -> List[BatchResult]:
        return [self.process_batch(batch) for batch in batches]

    # ------------------------------------------------------------------
    # Spill lifecycle
    # ------------------------------------------------------------------

    def _build_fragments(self) -> List[RunFragment]:
        fragments: List[RunFragment] = []
        for batch_id in self.generation_batch_ids:
            rows = self.pending_fragments.get(batch_id, [])
            fragments.append(RunFragment.create(batch_id=batch_id, rows=rows))
        return fragments

    def spill(self,
              fail_after_fragments: Optional[int] = None,
              tail_torn: bool = False,
              fail_before_commit: bool = False) -> SpillRun:
        """Spill the current generation to a new run.

        Fault injection (all optional, mutually composable in the order
        described below):
        * ``fail_after_fragments=n``: the first ``n`` fragments are durably
          written and the attempt crashes while writing fragment ``n`` or the
          footer.  The run is left ``INTERRUPTED`` without a tail marker;
        * ``tail_torn=True``: every fragment slot is written but the final
          fragment payload is truncated / its checksum no longer matches,
          simulating a torn tail;
        * ``fail_before_commit=True``: the run is fully sealed but the worker
          crashes before appending the manifest commit record.
        """
        if self.phase is OperatorPhase.FAILED:
            raise StateMachineError("attempt %s already failed" % self.attempt_id)

        self._run_seq += 1
        run_seq = self._run_seq
        run_id = "%s-p%d-s%03d-%s" % (self.query_id, self.partition_id,
                                       run_seq, self.attempt_id)
        planned_fragments = self._build_fragments()
        run = SpillRun(run_id=run_id,
                       query_id=self.query_id,
                       partition_id=self.partition_id,
                       run_seq=run_seq,
                       worker_id=self.worker_id,
                       attempt_id=self.attempt_id,
                       fragments=[],
                       state=RunState.WRITING,
                       created_seq=self._seq)
        self.runs.append(run)
        self.phase = OperatorPhase.SPILLING
        self._emit("spill_started", run_id=run_id, run_seq=run_seq,
                   planned_fragments=len(planned_fragments),
                   memory_size=len(self.seen))

        # --- write fragments one by one -----------------------------------
        for index, fragment in enumerate(planned_fragments):
            if fail_after_fragments is not None and index >= fail_after_fragments:
                self._mark_interrupted(run, reason="crash_during_fragment_write",
                                       written_fragments=index)
                return run

            if tail_torn and index == len(planned_fragments) - 1:
                torn_rows = list(fragment.rows)
                if torn_rows:
                    # Keep only the first half of the payload: the persisted
                    # checksum/length still describe the original fragment.
                    del torn_rows[max(0, len(torn_rows) // 2):]
                torn = RunFragment(batch_id=fragment.batch_id,
                                    rows=torn_rows,
                                    checksum=fragment.checksum,
                                    byte_length=fragment.byte_length)
                run.fragments.append(torn)
                self._mark_interrupted(run, reason="torn_tail_fragment",
                                       torn_fragment_index=index)
                return run

            run.fragments.append(fragment)

        # --- seal: footer + run checksum ----------------------------------
        checksum = run_checksum(run.fragments)
        run.declared_checksum = checksum
        run.declared_fragment_count = len(run.fragments)
        run.declared_byte_length = sum(f.byte_length for f in run.fragments)
        run.tail_marker = True
        run.state = RunState.SEALED
        self._emit("spill_sealed", run_id=run_id, checksum=checksum,
                   fragment_count=len(run.fragments),
                   byte_length=run.declared_byte_length)

        if fail_before_commit:
            # The artifact itself is complete and verifiable; only the commit
            # step is missing, so seal metadata must be preserved.
            self.phase = OperatorPhase.FAILED
            self._emit("spill_interrupted", run_id=run.run_id,
                       reason="crash_before_manifest_commit", sealed=True)
            return run

        # --- durable manifest commit --------------------------------------
        self._commit_seq += 1
        entry = ManifestEntry(
            run_id=run.run_id,
            query_id=run.query_id,
            partition_id=run.partition_id,
            run_seq=run.run_seq,
            worker_id=run.worker_id,
            attempt_id=run.attempt_id,
            checksum=checksum,
            fragment_count=len(run.fragments),
            byte_length=run.declared_byte_length or 0,
            commit_seq=self._commit_seq,
            committed=True,
        )
        self.manifest.append(entry)
        run.state = RunState.COMMITTED
        self._emit("spill_committed", run_id=run_id,
                    commit_seq=entry.commit_seq)

        # Reset the in-memory generation; cross-run de-duplication happens at
        # final merge / recovery via the planner's global hash set.
        self.seen = DistinctHashSet()
        self.pending_fragments.clear()
        self.generation_batch_ids.clear()
        self.phase = OperatorPhase.RUNNING
        return run

    def _mark_interrupted(self, run: SpillRun, reason: str, **detail: Any) -> None:
        run.state = RunState.INTERRUPTED
        run.tail_marker = False
        run.declared_checksum = None
        run.declared_fragment_count = None
        run.declared_byte_length = None
        self.phase = OperatorPhase.FAILED
        self._emit("spill_interrupted", run_id=run.run_id, reason=reason, **detail)

    def finish(self) -> List[Row]:
        """Close the attempt and return the rows still held in memory."""
        if self.phase is OperatorPhase.FAILED:
            raise StateMachineError("cannot finish a failed attempt")
        self.phase = OperatorPhase.FINISHED
        remaining = self.seen.rows()
        self._emit("operator_finished", remaining_distinct=len(remaining))
        return remaining
