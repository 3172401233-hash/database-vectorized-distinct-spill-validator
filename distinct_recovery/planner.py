"""Recovery planner for restarted vectorized DISTINCT workers.

The planner reconciles four kinds of inputs after a worker restart:

* logical input :class:`~distinct_recovery.model.Batch` objects;
* spill :class:`~distinct_recovery.model.SpillRun` artifacts (possibly
  interrupted, tail-corrupt or empty);
* :class:`~distinct_recovery.model.ManifestEntry` commit records;
* :class:`~distinct_recovery.model.WorkerAttempt` records and
  :class:`~distinct_recovery.model.RestartEvent`s.

It produces a :class:`RecoveryReport` containing:

* ``duplicate_values`` -- values the *buggy* recovery (committed spills mixed
  with failed-attempt runs and overlapping replay segments) would emit more
  than once, with their sources;
* ``valid_runs`` / ``excluded_runs`` -- per-run verdicts and the single
  authoritative run elected per logical ``(query, partition, run_seq)`` key;
* ``recompute_ranges`` -- contiguous batch ranges not durably covered by an
  authoritative run;
* ``mergeable_values`` / ``corrected_values`` -- the global collision-safe
  merge set and the final de-duplicated result of the correct plan;
* ``recovery_order`` -- the ordered recovery procedure.

The planner is a deterministic model: it never executes a query or reads real
files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .hashset import DistinctHashSet
from .model import (Batch, RecoveryInput, RunClassification, RunState,
                    SpillRun, canonical_bytes, run_checksum, stable_hash)


# ---------------------------------------------------------------------------
# Report structures
# ---------------------------------------------------------------------------

@dataclass
class ValueSource:
    """One output segment that contains a duplicated value."""

    segment_kind: str          # "spill_run" or "replay"
    segment_ref: str           # run_id or "replay:<event_id>/explicit"
    worker_id: str
    attempt_id: str
    committed: Optional[bool]
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"segment_kind": self.segment_kind,
                "segment_ref": self.segment_ref,
                "worker_id": self.worker_id,
                "attempt_id": self.attempt_id,
                "committed": self.committed,
                "detail": self.detail}


@dataclass
class DuplicateValue:
    value: Any
    row_hash: int
    segment_count: int
    sources: List[ValueSource] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"value": _jsonable(self.value),
                "row_hash": self.row_hash,
                "segment_count": self.segment_count,
                "sources": [source.to_dict() for source in self.sources]}


@dataclass
class BatchRange:
    """A contiguous inclusive range of batch ids that must be recomputed."""

    start_batch_id: int
    end_batch_id: int
    batch_ids: List[int]
    source_row_start: Optional[int] = None
    source_row_end: Optional[int] = None

    def label(self) -> str:
        if self.start_batch_id == self.end_batch_id:
            return "batch#%d" % self.start_batch_id
        return "batch#%d..%d" % (self.start_batch_id, self.end_batch_id)

    def to_dict(self) -> Dict[str, Any]:
        return {"start_batch_id": self.start_batch_id,
                "end_batch_id": self.end_batch_id,
                "batch_ids": list(self.batch_ids),
                "source_row_start": self.source_row_start,
                "source_row_end": self.source_row_end}


@dataclass
class FragmentVerification:
    index: int
    batch_id: int
    checksum_expected: int
    checksum_actual: int
    ok: bool

    def to_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "batch_id": self.batch_id,
                "checksum_expected": self.checksum_expected,
                "checksum_actual": self.checksum_actual, "ok": self.ok}


@dataclass
class VerificationResult:
    fragments: List[FragmentVerification]
    first_bad_index: Optional[int]
    all_fragments_ok: bool
    footer_ok: bool
    manifest_checksum_matches: bool


@dataclass
class RunDecision:
    run_id: str
    run_key: Tuple[str, int, int]
    worker_id: str
    attempt_id: str
    state: str
    classification: RunClassification
    committed: bool
    attempt_failed: bool
    usable: bool
    authoritative: bool
    verified_fragment_count: int
    total_fragment_count: int
    valid_batch_ids: List[int]
    damaged_batch_ids: List[int]
    row_count: int
    commit_seq: Optional[int]
    reasons: List[str] = field(default_factory=list)
    elected_run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"run_id": self.run_id,
                "run_key": list(self.run_key),
                "worker_id": self.worker_id,
                "attempt_id": self.attempt_id,
                "state": self.state,
                "classification": self.classification.value,
                "committed": self.committed,
                "attempt_failed": self.attempt_failed,
                "usable": self.usable,
                "authoritative": self.authoritative,
                "verified_fragment_count": self.verified_fragment_count,
                "total_fragment_count": self.total_fragment_count,
                "valid_batch_ids": list(self.valid_batch_ids),
                "damaged_batch_ids": list(self.damaged_batch_ids),
                "row_count": self.row_count,
                "commit_seq": self.commit_seq,
                "elected_run_id": self.elected_run_id,
                "reasons": list(self.reasons)}


@dataclass
class RecoveryStep:
    order: int
    step_id: str
    title: str
    kind: str
    targets: List[str]
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {"order": self.order, "step_id": self.step_id,
                "title": self.title, "kind": self.kind,
                "targets": list(self.targets), "description": self.description}


@dataclass
class RecoveryReport:
    query_id: str
    duplicate_values: List[DuplicateValue]
    duplicate_extra_rows: int
    naive_segment_count: int
    naive_output_rows: int
    global_naive_value_count: int
    mergeable_values: List[Any]
    corrected_values: List[Any]
    valid_runs: List[RunDecision]
    excluded_runs: List[RunDecision]
    recompute_ranges: List[BatchRange]
    recovery_order: List[RecoveryStep]
    warnings: List[str]
    stats: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "duplicate_values": [item.to_dict() for item in self.duplicate_values],
            "duplicate_extra_rows": self.duplicate_extra_rows,
            "naive_segment_count": self.naive_segment_count,
            "naive_output_rows": self.naive_output_rows,
            "global_naive_value_count": self.global_naive_value_count,
            "mergeable_values": [_jsonable(v) for v in self.mergeable_values],
            "corrected_values": [_jsonable(v) for v in self.corrected_values],
            "valid_runs": [d.to_dict() for d in self.valid_runs],
            "excluded_runs": [d.to_dict() for d in self.excluded_runs],
            "recompute_ranges": [r.to_dict() for r in self.recompute_ranges],
            "recovery_order": [s.to_dict() for s in self.recovery_order],
            "warnings": list(self.warnings),
            "stats": dict(self.stats),
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent,
                          sort_keys=False)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (tuple, list)):
        return [_jsonable(item) for item in obj]
    return obj


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class RecoveryPlanner:
    """Classify runs, detect duplicated output and build the recovery plan."""

    def __init__(self, recovery_input: RecoveryInput) -> None:
        self.inp = recovery_input
        self.query_id = recovery_input.query_id
        self.batch_map: Dict[int, Batch] = recovery_input.batch_map()
        self.manifest_by_run: Dict[str, Any] = {
            entry.run_id: entry for entry in recovery_input.manifest
        }
        self._failed_attempt_keys: Set[Tuple[str, str]] = set()
        self._failed_attempt_ids: Set[str] = set()
        for worker in recovery_input.workers:
            if worker.is_failed():
                self._failed_attempt_keys.add((worker.worker_id, worker.attempt_id))
                self._failed_attempt_ids.add(worker.attempt_id)
        for event in recovery_input.restarts:
            self._failed_attempt_keys.add((event.worker_id, event.old_attempt_id))
            self._failed_attempt_ids.add(event.old_attempt_id)
        self.warnings: List[str] = []
        self._verifications: Dict[str, VerificationResult] = {}

    # ------------------------------------------------------------------
    # Integrity verification
    # ------------------------------------------------------------------

    def verify_run(self, run: SpillRun,
                   manifest: Optional[Any] = None) -> VerificationResult:
        fragment_checks: List[FragmentVerification] = []
        first_bad: Optional[int] = None
        for index, fragment in enumerate(run.fragments):
            actual = fragment.recompute_checksum()
            ok = actual == fragment.checksum
            fragment_checks.append(FragmentVerification(
                index=index, batch_id=fragment.batch_id,
                checksum_expected=fragment.checksum,
                checksum_actual=actual, ok=ok))
            if not ok and first_bad is None:
                first_bad = index

        recomputed = run_checksum(run.fragments)
        footer_ok = bool(run.tail_marker and run.declared_checksum is not None
                          and run.declared_checksum == recomputed)
        manifest_match = False
        if manifest is not None and manifest.committed:
            manifest_match = bool(manifest.checksum == recomputed
                                  and manifest.fragment_count == len(run.fragments))
        result = VerificationResult(
            fragments=fragment_checks,
            first_bad_index=first_bad,
            all_fragments_ok=all(item.ok for item in fragment_checks),
            footer_ok=footer_ok,
            manifest_checksum_matches=manifest_match)
        self._verifications[run.run_id] = result
        return result

    def _attempt_failed(self, run: SpillRun) -> bool:
        return ((run.worker_id, run.attempt_id) in self._failed_attempt_keys
                or run.attempt_id in self._failed_attempt_ids)

    # ------------------------------------------------------------------
    # Per-run classification
    # ------------------------------------------------------------------

    def classify_run(self, run: SpillRun) -> RunDecision:
        manifest = self.manifest_by_run.get(run.run_id)
        committed = bool(manifest is not None and manifest.committed)
        verification = self.verify_run(run, manifest)
        attempt_failed = self._attempt_failed(run)
        reasons: List[str] = []

        if manifest is not None:
            if (manifest.query_id != run.query_id
                    or manifest.partition_id != run.partition_id
                    or manifest.run_seq != run.run_seq):
                reasons.append(
                    "manifest 逻辑键 %s 与 run 键 %s 不一致"
                    % ([manifest.query_id, manifest.partition_id, manifest.run_seq],
                       list(run.run_key)))
                return self._decision(run, RunClassification.MANIFEST_MISMATCH,
                                      committed, attempt_failed, False,
                                      verification, [],
                                      [f.batch_id for f in run.fragments],
                                      reasons, manifest)
            if (manifest.worker_id != run.worker_id
                    or manifest.attempt_id != run.attempt_id):
                reasons.append("manifest 归属 worker/attempt 与 run 不一致")

        valid_fragments = (run.fragments
                           if verification.first_bad_index is None
                           else run.fragments[:verification.first_bad_index])
        valid_batch_ids = [fragment.batch_id for fragment in valid_fragments]
        damaged_batch_ids = [
            fragment.batch_id
            for fragment in run.fragments[verification.first_bad_index:]
        ] if verification.first_bad_index is not None else []

        if run.is_empty_run():
            if committed:
                classification = RunClassification.COMMITTED_EMPTY
                usable = True
                reasons.append("空 run（0 行）且 manifest 已提交，不贡献值")
                if not (verification.footer_ok or verification.manifest_checksum_matches):
                    self.warnings.append(
                        "空 run %s 的尾标记/校验信息不完整，按空 run 处理" % run.run_id)
            else:
                classification = RunClassification.EMPTY_UNCOMMITTED
                usable = False
                reasons.append("空 run 且 manifest 无提交记录，跳过")
            return self._decision(run, classification, committed, attempt_failed,
                                  usable, verification, valid_batch_ids,
                                  damaged_batch_ids, reasons, manifest)

        if committed:
            if verification.first_bad_index is not None:
                bad = verification.fragments[verification.first_bad_index]
                classification = RunClassification.COMMITTED_SALVAGED_TAIL
                usable = True
                reasons.append(
                    "已提交 run 尾部损坏：fragment #%d(batch#%s) 校验和不匹配；"
                    "保留前 %d/%d 个完好 fragment"
                    % (bad.index, bad.batch_id, len(valid_fragments),
                       len(run.fragments)))
            elif not verification.footer_ok and not verification.manifest_checksum_matches:
                classification = RunClassification.COMMITTED_SALVAGED_TAIL
                usable = True
                reasons.append("尾标记或整 run 校验缺失/不一致；各 fragment 校验通过，"
                               "按已验证前缀恢复")
            else:
                classification = RunClassification.COMMITTED_INTACT
                usable = True
                reasons.append("manifest 已提交，fragment 校验与尾标记全部通过")
            if attempt_failed:
                reasons.append("run 来自已终止的旧 attempt，但提交记录持久有效，仍可合并")
            return self._decision(run, classification, committed, attempt_failed,
                                  usable, verification, valid_batch_ids,
                                  damaged_batch_ids, reasons, manifest)

        # No durable commit record.
        if run.state is RunState.COMMITTED:
            reasons.append("run 状态为 COMMITTED 但 manifest 缺少提交记录，以 manifest 为准")
        if verification.first_bad_index is not None:
            classification = RunClassification.INTERRUPTED_TAIL_DAMAGED
            reasons.append("写入中断且尾部 fragment 校验失败，整个 run 不予合并")
        elif not verification.footer_ok:
            classification = RunClassification.UNCOMMITTED_FAILED_ATTEMPT
            reasons.append("run 未完成密封/缺少尾标记且 manifest 无提交记录")
        else:
            classification = RunClassification.UNCOMMITTED_FAILED_ATTEMPT
            reasons.append("run 已密封但 manifest 无提交记录（seal 与 commit 之间崩溃）")
        if attempt_failed:
            reasons.append("归属 attempt %s 已在重启事件中终止" % run.attempt_id)
        return self._decision(run, classification, committed, attempt_failed,
                              False, verification, valid_batch_ids,
                              damaged_batch_ids, reasons, manifest)

    def _decision(self, run: SpillRun,
                  classification: RunClassification,
                  committed: bool, attempt_failed: bool, usable: bool,
                  verification: VerificationResult,
                  valid_batch_ids: List[int], damaged_batch_ids: List[int],
                  reasons: List[str], manifest: Optional[Any]) -> RunDecision:
        return RunDecision(
            run_id=run.run_id,
            run_key=run.run_key,
            worker_id=run.worker_id,
            attempt_id=run.attempt_id,
            state=run.state.value if isinstance(run.state, RunState) else str(run.state),
            classification=classification,
            committed=committed,
            attempt_failed=attempt_failed,
            usable=usable,
            authoritative=False,
            verified_fragment_count=sum(1 for item in verification.fragments if item.ok),
            total_fragment_count=len(run.fragments),
            valid_batch_ids=list(valid_batch_ids),
            damaged_batch_ids=list(damaged_batch_ids),
            row_count=run.total_row_count(),
            commit_seq=getattr(manifest, "commit_seq", None),
            reasons=list(reasons))

    # ------------------------------------------------------------------
    # Election of authoritative run per logical key
    # ------------------------------------------------------------------

    def _elect_authoritative(self,
                             decisions: List[RunDecision]) -> List[RunDecision]:
        groups: Dict[Tuple[str, int, int], List[RunDecision]] = {}
        for decision in decisions:
            groups.setdefault(decision.run_key, []).append(decision)

        rank_base = {
            RunClassification.COMMITTED_INTACT: 0,
            RunClassification.COMMITTED_EMPTY: 1,
            RunClassification.COMMITTED_SALVAGED_TAIL: 2,
        }
        for key, group in groups.items():
            candidates = [d for d in group if d.usable
                          and d.classification in rank_base]
            if not candidates:
                continue
            winner = max(
                candidates,
                key=lambda d: (-rank_base[d.classification],
                               d.verified_fragment_count,
                               d.row_count,
                               d.commit_seq if d.commit_seq is not None else -1))
            winner.authoritative = True
            for other in group:
                if other is winner or other.authoritative:
                    continue
                if other.usable:
                    other.usable = False
                    other.classification = (
                        RunClassification.DUPLICATE_ATTEMPT_SUPERSEDED)
                    other.elected_run_id = winner.run_id
                    other.reasons.append(
                        "同一逻辑 run_key %s 存在重复 attempt 产物；选举 %s 为权威 run，"
                        "本 run 从合并集剔除" % (list(key), winner.run_id))
        return decisions

    # ------------------------------------------------------------------
    # Recompute ranges
    # ------------------------------------------------------------------

    def _compute_recompute_ranges(self,
                                   valid_decisions: List[RunDecision]) -> List[BatchRange]:
        covered: Set[int] = set()
        for decision in valid_decisions:
            covered.update(decision.valid_batch_ids)

        universe = sorted(set(self.inp.batch_ids()))
        for decision in valid_decisions:
            for batch_id in decision.valid_batch_ids + decision.damaged_batch_ids:
                if batch_id not in self.batch_map:
                    self.warnings.append(
                        "run %s 引用了不存在的 batch_id=%s" % (decision.run_id, batch_id))
        run_ids = {run.run_id for run in self.inp.runs}
        for entry in self.inp.manifest:
            if entry.run_id not in run_ids:
                self.warnings.append("manifest 存在孤立提交记录 %s（无对应 run 产物）"
                                     % entry.run_id)

        uncovered = [batch_id for batch_id in universe if batch_id not in covered]
        ranges: List[BatchRange] = []
        if not uncovered:
            return ranges

        start = prev = uncovered[0]
        group = [uncovered[0]]
        for batch_id in uncovered[1:]:
            if batch_id == prev + 1:
                group.append(batch_id)
                prev = batch_id
            else:
                ranges.append(self._make_range(start, prev, group))
                start = prev = batch_id
                group = [batch_id]
        ranges.append(self._make_range(start, prev, group))
        return ranges

    def _make_range(self, start: int, end: int, batch_ids: List[int]) -> BatchRange:
        source_starts: List[int] = []
        source_ends: List[int] = []
        for batch_id in batch_ids:
            batch = self.batch_map.get(batch_id)
            if batch is not None and batch.source_rows is not None:
                source_starts.append(batch.source_rows[0])
                source_ends.append(batch.source_rows[1])
        return BatchRange(start_batch_id=start, end_batch_id=end,
                          batch_ids=list(batch_ids),
                          source_row_start=min(source_starts) if source_starts else None,
                          source_row_end=max(source_ends) if source_ends else None)

    # ------------------------------------------------------------------
    # Buggy-path duplicate analysis
    # ------------------------------------------------------------------

    def _naive_segments(self,
                        decisions_by_id: Dict[str, RunDecision]
                        ) -> List[Tuple[str, str, str, str, Optional[bool], List[Any]]]:
        segments: List[Tuple[str, str, str, str, Optional[bool], List[Any]]] = []

        # The buggy loader trusts every artifact left on disk: committed runs,
        # failed-attempt runs and duplicate attempts are all read as separate
        # output streams without a cross-segment hash set.
        for run in self.inp.runs:
            distinct = DistinctHashSet()
            for row in run.all_rows():
                distinct.add(row)
            decision = decisions_by_id.get(run.run_id)
            committed = decision.committed if decision is not None else None
            segments.append(("spill_run", run.run_id, run.worker_id,
                             run.attempt_id, committed, distinct.values()))

        if self.inp.buggy_replay_batch_ids is not None:
            values = self._batch_values(list(self.inp.buggy_replay_batch_ids))
            segments.append(("replay", "replay:explicit",
                             self._replay_worker(), self._replay_attempt(),
                             None, values))
            return segments

        event_replays = [event for event in self.inp.restarts
                         if event.replay_batch_ids]
        if event_replays:
            for event in event_replays:
                values = self._batch_values(list(event.replay_batch_ids))
                segments.append(("replay", "replay:" + event.event_id,
                                 event.worker_id, event.new_attempt_id,
                                 None, values))
            return segments

        inferred = self._inferred_replay_batch_ids(decisions_by_id)
        if inferred:
            values = self._batch_values(inferred)
            segments.append(("replay", "replay:derived",
                             self._replay_worker(), self._replay_attempt(),
                             None, values))
        return segments

    def _inferred_replay_batch_ids(self,
                                   decisions_by_id: Dict[str, RunDecision]
                                   ) -> List[int]:
        inferred: Set[int] = set()
        failed_classes = {
            RunClassification.UNCOMMITTED_FAILED_ATTEMPT,
            RunClassification.INTERRUPTED_TAIL_DAMAGED,
            RunClassification.EMPTY_UNCOMMITTED,
        }
        for decision in decisions_by_id.values():
            if decision.classification in failed_classes:
                inferred.update(decision.valid_batch_ids)
                inferred.update(decision.damaged_batch_ids)
        return sorted(inferred)

    def _replay_worker(self) -> str:
        for event in self.inp.restarts:
            return event.worker_id
        if self.inp.workers:
            return self.inp.workers[-1].worker_id
        return "unknown-worker"

    def _replay_attempt(self) -> str:
        for event in self.inp.restarts:
            return event.new_attempt_id
        if self.inp.workers:
            return self.inp.workers[-1].attempt_id
        return "unknown-attempt"

    def _batch_values(self, batch_ids: Sequence[int]) -> List[Any]:
        seen = DistinctHashSet()
        for batch_id in batch_ids:
            batch = self.batch_map.get(batch_id)
            if batch is None:
                self.warnings.append("重放引用了不存在的 batch_id=%s" % batch_id)
                continue
            for row in batch.rows:
                seen.add(row)
        return seen.values()

    def _detect_duplicates(
            self,
            segments: Sequence[Tuple[str, str, str, str, Optional[bool], List[Any]]]
    ) -> Tuple[List[DuplicateValue], int, int]:
        sources_by_key: Dict[bytes, List[ValueSource]] = {}
        value_by_key: Dict[bytes, Any] = {}
        naive_output_rows = 0
        for kind, ref, worker_id, attempt_id, committed, values in segments:
            naive_output_rows += len(values)
            for value in values:
                key = canonical_bytes(value)
                value_by_key.setdefault(key, value)
                sources_by_key.setdefault(key, []).append(ValueSource(
                    segment_kind=kind, segment_ref=ref, worker_id=worker_id,
                    attempt_id=attempt_id, committed=committed))

        duplicates: List[DuplicateValue] = []
        for key, sources in sources_by_key.items():
            if len(sources) >= 2:
                value = value_by_key[key]
                duplicates.append(DuplicateValue(
                    value=value, row_hash=stable_hash(value),
                    segment_count=len(sources), sources=sources))
        duplicates.sort(key=lambda item: canonical_bytes(item.value))
        extra_rows = sum(item.segment_count - 1 for item in duplicates)
        return duplicates, naive_output_rows, len(sources_by_key)

    # ------------------------------------------------------------------
    # Correct merge + recompute
    # ------------------------------------------------------------------

    def _build_correct_output(self,
                              valid_decisions: List[RunDecision],
                              ranges: List[BatchRange]
                              ) -> Tuple[List[Any], List[Any]]:
        merge_set = DistinctHashSet()
        run_by_id = {run.run_id: run for run in self.inp.runs}
        for decision in sorted(valid_decisions, key=lambda d: (d.run_key[1],
                                                               d.run_key[2],
                                                               d.run_id)):
            run = run_by_id.get(decision.run_id)
            if run is None:
                continue
            verification = self._verifications.get(decision.run_id)
            if verification is not None and verification.first_bad_index is not None:
                usable_fragments = run.fragments[:verification.first_bad_index]
            else:
                usable_fragments = run.fragments
            for fragment in usable_fragments:
                for row in fragment.rows:
                    merge_set.add(row)
        mergeable_values = merge_set.values()

        for batch_range in ranges:
            for batch_id in batch_range.batch_ids:
                batch = self.batch_map.get(batch_id)
                if batch is None:
                    continue
                for row in batch.rows:
                    merge_set.add(row)
        return mergeable_values, merge_set.values()

    # ------------------------------------------------------------------
    # Recovery order
    # ------------------------------------------------------------------

    def _build_recovery_order(self, decisions: List[RunDecision],
                              valid: List[RunDecision],
                              excluded: List[RunDecision],
                              ranges: List[BatchRange],
                              duplicate_count: int, extra_rows: int,
                              corrected_count: int) -> List[RecoveryStep]:
        failed_targets = sorted(
            "%s/%s" % (worker, attempt)
            for worker, attempt in self._failed_attempt_keys)
        event_targets = [event.event_id for event in self.inp.restarts]
        bad_verify_targets = [
            decision.run_id for decision in decisions
            if decision.damaged_batch_ids or not self._verifications.get(
                decision.run_id,
                VerificationResult([], None, True, True, True)).footer_ok
        ]
        election_targets = [
            "%s -> %s" % (decision.run_key, decision.elected_run_id)
            for decision in excluded
            if decision.classification is RunClassification.DUPLICATE_ATTEMPT_SUPERSEDED
        ]
        salvage_targets = [
            "%s@%s" % (decision.run_id,
                       ",".join("b%d" % bid for bid in decision.valid_batch_ids))
            for decision in valid
            if decision.classification is RunClassification.COMMITTED_SALVAGED_TAIL
        ]
        range_targets = [batch_range.label() for batch_range in ranges]
        new_attempts = sorted({event.new_attempt_id for event in self.inp.restarts})

        steps = [
            RecoveryStep(1, "reconcile_manifest", "核对 manifest 与 run 清单",
                         "reconcile",
                         [entry.run_id for entry in self.inp.manifest],
                         "建立 run_id 到提交记录的索引，发现孤立 manifest、重复 run_id "
                         "与键不一致；manifest 是提交屏障，无提交记录的 run 不得进入合并集。"),
            RecoveryStep(2, "freeze_failed_attempts", "冻结失败 attempt 边界",
                         "attempt",
                         failed_targets + event_targets,
                         "根据重启事件和 worker 记录确定旧 attempt 终止点，"
                         "新 attempt 作为恢复执行者；旧 attempt 已提交的 run 仍然有效。"),
            RecoveryStep(3, "verify_run_integrity", "校验 fragment 校验和与尾标记",
                         "verify", bad_verify_targets,
                         "逐个 fragment 重算 CRC32，定位首个损坏位置；"
                         "尾标记/整 run 校验缺失时以 fragment 级校验结果为准。"),
            RecoveryStep(4, "elect_authoritative_runs", "按逻辑 run_key 选举权威 run",
                         "elect",
                         election_targets + [d.run_id for d in valid],
                         "对 (query_id, partition_id, run_seq) 相同的重复 attempt 产物，"
                         "优先完好已提交 run，其次可 salvage 的尾部 run；落选者剔除。"),
            RecoveryStep(5, "truncate_or_quarantine_tail", "截断尾部或隔离损坏 run",
                         "truncate", salvage_targets + [
                             d.run_id for d in excluded
                             if d.classification in (
                                 RunClassification.INTERRUPTED_TAIL_DAMAGED,
                                 RunClassification.UNCOMMITTED_FAILED_ATTEMPT)],
                         "已提交但尾部损坏的 run 截断到最后一个校验通过的 fragment 边界；"
                         "未提交/中断 run 整体隔离，其覆盖批次进入重算。"),
            RecoveryStep(6, "build_global_merge_set", "全局哈希集合合并有效 run",
                         "merge", [d.run_id for d in valid],
                         "把所有权威 run 的可用 fragment 喂入同一个碰撞安全 DISTINCT "
                         "哈希集合，跨 run 去重，避免已提交 spill 与失败 attempt 混跑。"),
            RecoveryStep(7, "compute_recompute_ranges", "计算重算范围",
                         "recompute_plan", range_targets,
                         "以全部输入批次为宇宙，减去权威 run 已覆盖的 batch_id，"
                         "将剩余 id 合并为连续区间。"),
            RecoveryStep(8, "replay_ranges_on_new_attempt", "在新 attempt 上重放范围",
                         "replay",
                         new_attempts + range_targets,
                         "用 DISTINCT 状态机重放重算区间（空批次无行可跳过），"
                         "结果直接并入步骤 6 的同一哈希集合。"),
            RecoveryStep(9, "finalize_corrected_output", "生成校正后的 DISTINCT 输出",
                         "finalize", ["distinct_values=%d" % corrected_count],
                         "全局集合即正确输出；相比混跑路径消除 %d 个重复值、"
                         "%d 个多余输出行。" % (duplicate_count, extra_rows)),
            RecoveryStep(10, "publish_recovery_manifest", "发布恢复 manifest 与指标",
                         "publish", ["recovery-report:%s" % self.query_id],
                         "记录有效 run、重算区间、重复值与恢复顺序，供后续校验/审计。"),
        ]
        return steps

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def plan(self) -> RecoveryReport:
        # Duplicate run_id artifacts: keep the first as the primary record and
        # flag later copies.
        decisions: List[RunDecision] = []
        seen_run_ids: Set[str] = set()
        decisions_by_id: Dict[str, RunDecision] = {}
        for run in self.inp.runs:
            if run.run_id in seen_run_ids:
                duplicate = RunDecision(
                    run_id=run.run_id, run_key=run.run_key,
                    worker_id=run.worker_id, attempt_id=run.attempt_id,
                    state=run.state.value if isinstance(run.state, RunState) else str(run.state),
                    classification=RunClassification.DUPLICATE_RUN_ID,
                    committed=False, attempt_failed=self._attempt_failed(run),
                    usable=False, authoritative=False,
                    verified_fragment_count=0,
                    total_fragment_count=len(run.fragments),
                    valid_batch_ids=[], damaged_batch_ids=[],
                    row_count=run.total_row_count(), commit_seq=None,
                    reasons=["输入中存在相同 run_id 的重复产物，仅保留首条参与规划"])
                decisions.append(duplicate)
                decisions_by_id[run.run_id + "#dup%d" % len(decisions)] = duplicate
                self.warnings.append("重复 run_id: %s" % run.run_id)
                continue
            seen_run_ids.add(run.run_id)
            decision = self.classify_run(run)
            decisions.append(decision)
            decisions_by_id[run.run_id] = decision

        self._elect_authoritative(decisions)
        valid = [d for d in decisions if d.authoritative]
        excluded = [d for d in decisions if not d.authoritative]

        ranges = self._compute_recompute_ranges(valid)
        mergeable_values, corrected_values = self._build_correct_output(valid, ranges)

        segments = self._naive_segments(decisions_by_id)
        duplicates, naive_rows, naive_union = self._detect_duplicates(segments)
        extra_rows = sum(item.segment_count - 1 for item in duplicates)

        order = self._build_recovery_order(
            decisions, valid, excluded, ranges, len(duplicates),
            extra_rows, len(corrected_values))

        classification_counts: Dict[str, int] = {}
        for decision in decisions:
            key = decision.classification.value
            classification_counts[key] = classification_counts.get(key, 0) + 1

        empty_batch_count = sum(1 for batch in self.inp.batches if batch.is_empty())
        stats = {
            "query_id": self.query_id,
            "batch_count": len(self.inp.batches),
            "empty_batch_count": empty_batch_count,
            "run_count": len(self.inp.runs),
            "manifest_count": len(self.inp.manifest),
            "restart_count": len(self.inp.restarts),
            "worker_attempt_count": len(self.inp.workers),
            "valid_run_count": len(valid),
            "excluded_run_count": len(excluded),
            "classification_counts": classification_counts,
            "naive_segment_count": len(segments),
            "naive_output_rows": naive_rows,
            "naive_union_value_count": naive_union,
            "duplicate_value_count": len(duplicates),
            "duplicate_extra_rows": extra_rows,
            "mergeable_value_count": len(mergeable_values),
            "corrected_value_count": len(corrected_values),
            "recompute_range_count": len(ranges),
            "recompute_batch_count": sum(len(r.batch_ids) for r in ranges),
            "warning_count": len(self.warnings),
        }
        return RecoveryReport(
            query_id=self.query_id,
            duplicate_values=duplicates,
            duplicate_extra_rows=extra_rows,
            naive_segment_count=len(segments),
            naive_output_rows=naive_rows,
            global_naive_value_count=naive_union,
            mergeable_values=mergeable_values,
            corrected_values=corrected_values,
            valid_runs=valid,
            excluded_runs=excluded,
            recompute_ranges=ranges,
            recovery_order=order,
            warnings=self.warnings,
            stats=stats)


def plan_recovery(recovery_input: RecoveryInput) -> RecoveryReport:
    """Convenience entry point: build a planner and run ``plan()``."""
    return RecoveryPlanner(recovery_input).plan()
