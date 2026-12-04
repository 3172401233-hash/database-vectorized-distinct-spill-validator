import json
import unittest

from distinct_recovery import (RecoveryInput, RecoveryPlanner,
                                RunClassification, RunFragment, RunState,
                                SpillRun, WorkerAttempt, make_batch,
                                make_row, plan_recovery)
from distinct_recovery.model import ManifestEntry, run_checksum


def committed_run(run_id, run_seq, worker_id, attempt_id, fragment_specs,
                  commit_seq, query_id="q", partition_id=0):
    """Build a fully intact committed run + matching manifest entry."""
    fragments = [
        RunFragment.create(batch_id=batch_id, rows=rows)
        for batch_id, rows in fragment_specs
    ]
    checksum = run_checksum(fragments)
    byte_length = sum(fragment.byte_length for fragment in fragments)
    run = SpillRun(
        run_id=run_id, query_id=query_id, partition_id=partition_id,
        run_seq=run_seq, worker_id=worker_id, attempt_id=attempt_id,
        fragments=fragments, state=RunState.COMMITTED, tail_marker=True,
        declared_checksum=checksum, declared_fragment_count=len(fragments),
        declared_byte_length=byte_length, created_seq=commit_seq)
    manifest = ManifestEntry(
        run_id=run_id, query_id=query_id, partition_id=partition_id,
        run_seq=run_seq, worker_id=worker_id, attempt_id=attempt_id,
        checksum=checksum, fragment_count=len(fragments),
        byte_length=byte_length, commit_seq=commit_seq, committed=True)
    return run, manifest


def row(value):
    return make_row(value)


class TestHealthyMerge(unittest.TestCase):
    def test_single_committed_run_covers_all_batches(self):
        batches = [make_batch(0, [(1,), (2,)]),
                   make_batch(1, [(2,), (3,)])]
        run, manifest = committed_run(
            "r1", 1, "w", "a",
            [(0, [row((1,)), row((2,))]), (1, [row((3,))])],
            commit_seq=1)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches, runs=[run], manifest=[manifest]))
        self.assertEqual(len(report.valid_runs), 1)
        self.assertTrue(report.valid_runs[0].authoritative)
        self.assertEqual(report.excluded_runs, [])
        self.assertEqual(report.recompute_ranges, [])
        self.assertEqual(report.duplicate_values, [])
        self.assertEqual(report.corrected_values, [(1,), (2,), (3,)])
        self.assertEqual(report.mergeable_values, [(1,), (2,), (3,)])


class TestTailCorruption(unittest.TestCase):
    def test_committed_run_tail_corrupt_is_salvaged_and_tail_recomputed(self):
        batches = [make_batch(0, [(1,), (2,)]),
                   make_batch(1, [(3,)]),
                   make_batch(2, [(4,)])]
        run, manifest = committed_run(
            "r-tail", 1, "w", "a",
            [(0, [row((1,)), row((2,))]),
             (1, [row((3,))]),
             (2, [row((4,))])],
            commit_seq=1)
        original_last = run.fragments[-1]
        run.fragments[-1] = RunFragment(
            batch_id=2, rows=[],
            checksum=original_last.checksum,
            byte_length=original_last.byte_length)

        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches, runs=[run], manifest=[manifest]))
        decision = report.valid_runs[0]
        self.assertEqual(decision.classification,
                         RunClassification.COMMITTED_SALVAGED_TAIL)
        self.assertEqual(decision.verified_fragment_count, 2)
        self.assertEqual(decision.valid_batch_ids, [0, 1])
        self.assertEqual(decision.damaged_batch_ids, [2])
        self.assertEqual([r.label() for r in report.recompute_ranges],
                         ["batch#2"])
        self.assertEqual(report.mergeable_values, [(1,), (2,), (3,)])
        self.assertEqual(report.corrected_values, [(1,), (2,), (3,), (4,)])
        truncate_step = [s for s in report.recovery_order
                         if s.step_id == "truncate_or_quarantine_tail"][0]
        self.assertTrue(any("r-tail@" in target for target in truncate_step.targets))

    def test_uncommitted_interrupted_run_is_excluded_with_range(self):
        batches = [make_batch(0, [(1,)]), make_batch(1, [(2,)])]
        run = SpillRun(
            run_id="r-bad", query_id="q", partition_id=0, run_seq=1,
            worker_id="w", attempt_id="a-old",
            fragments=[RunFragment.create(0, [row((1,))]),
                       RunFragment.create(1, [row((2,))])],
            state=RunState.INTERRUPTED)
        workers = [WorkerAttempt("w", "a-old", end_reason="crash")]
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches, runs=[run], manifest=[],
            workers=workers))
        self.assertEqual(report.valid_runs, [])
        decision = report.excluded_runs[0]
        self.assertEqual(decision.classification,
                         RunClassification.UNCOMMITTED_FAILED_ATTEMPT)
        self.assertTrue(decision.attempt_failed)
        self.assertEqual([r.label() for r in report.recompute_ranges],
                         ["batch#0..1"])
        self.assertEqual(report.corrected_values, [(1,), (2,)])


class TestDuplicateAttempts(unittest.TestCase):
    def test_two_committed_runs_same_key_elect_one_authoritative(self):
        batches = [make_batch(0, [(1,), (2,)]),
                   make_batch(1, [(3,), (4,)])]
        old_run, old_manifest = committed_run(
            "r-dup-old", 1, "w", "a1",
            [(0, [row((1,)), row((2,))]), (1, [row((3,))])],
            commit_seq=1)
        new_run, new_manifest = committed_run(
            "r-dup-new", 1, "w", "a2",
            [(0, [row((1,))]),
             (1, [row((2,)), row((3,)), row((4,))])],
            commit_seq=2)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches,
            runs=[old_run, new_run],
            manifest=[old_manifest, new_manifest]))
        self.assertEqual(len(report.valid_runs), 1)
        winner = report.valid_runs[0]
        self.assertEqual(winner.run_id, "r-dup-new")
        self.assertTrue(winner.authoritative)
        loser = report.excluded_runs[0]
        self.assertEqual(loser.classification,
                         RunClassification.DUPLICATE_ATTEMPT_SUPERSEDED)
        self.assertEqual(loser.elected_run_id, "r-dup-new")
        dup_values = {tuple(d.value) for d in report.duplicate_values}
        self.assertEqual(dup_values, {(1,), (2,), (3,)})
        self.assertEqual(report.duplicate_extra_rows, 3)
        self.assertEqual(report.corrected_values, [(1,), (2,), (3,), (4,)])
        elect_step = [s for s in report.recovery_order
                       if s.step_id == "elect_authoritative_runs"][0]
        self.assertTrue(any("r-dup-new" in target for target in elect_step.targets))

    def test_duplicate_run_id_records_are_flagged(self):
        run, manifest = committed_run(
            "same-id", 1, "w", "a1",
            [(0, [row((1,))])], commit_seq=1)
        copy = SpillRun(
            run_id="same-id", query_id="q", partition_id=0, run_seq=1,
            worker_id="w", attempt_id="a2", fragments=[],
            state=RunState.WRITING)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=[make_batch(0, [(1,)])],
            runs=[run, copy], manifest=[manifest]))
        self.assertTrue(any("重复 run_id" in warning for warning in report.warnings))
        classifications = {d.classification for d in report.excluded_runs}
        self.assertIn(RunClassification.DUPLICATE_RUN_ID, classifications)

    def test_intact_run_beats_salvaged_run_for_same_key(self):
        batches = [make_batch(0, [(1,), (2,)]),
                   make_batch(1, [(3,)]),
                   make_batch(2, [(4,), (5,)])]
        salvaged, salvaged_manifest = committed_run(
            "r-salvage", 1, "w", "a1",
            [(0, [row((1,)), row((2,))]),
             (1, [row((3,))]),
             (2, [row((4,))])],
            commit_seq=1)
        original_last = salvaged.fragments[-1]
        salvaged.fragments[-1] = RunFragment(
            batch_id=2, rows=[],
            checksum=original_last.checksum,
            byte_length=original_last.byte_length)
        intact, intact_manifest = committed_run(
            "r-intact", 1, "w", "a2",
            [(0, [row((1,)), row((2,))]),
             (1, [row((3,))]),
             (2, [row((4,)), row((5,))])],
            commit_seq=2)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches,
            runs=[salvaged, intact],
            manifest=[salvaged_manifest, intact_manifest]))
        self.assertEqual([d.run_id for d in report.valid_runs], ["r-intact"])
        loser = report.excluded_runs[0]
        self.assertEqual(loser.run_id, "r-salvage")
        self.assertEqual(loser.classification,
                         RunClassification.DUPLICATE_ATTEMPT_SUPERSEDED)
        self.assertEqual(report.recompute_ranges, [])
        self.assertEqual(report.corrected_values,
                         [(1,), (2,), (3,), (4,), (5,)])


class TestRangesAndEmptyRuns(unittest.TestCase):
    def test_uncovered_batch_ids_merge_into_contiguous_ranges(self):
        batches = [make_batch(i, [(i,)]) for i in range(8)]
        run, manifest = committed_run(
            "r-sparse", 1, "w", "a",
            [(0, [row((0,))]), (2, [row((2,))]), (4, [row((4,))])],
            commit_seq=1)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches, runs=[run], manifest=[manifest]))
        labels = [r.label() for r in report.recompute_ranges]
        self.assertEqual(labels, ["batch#1", "batch#3", "batch#5..7"])
        self.assertEqual(report.stats["recompute_batch_count"], 5)

    def test_committed_empty_run_is_valid_but_adds_no_values(self):
        batches = [make_batch(0, [(1,)])]
        empty_run, empty_manifest = committed_run(
            "r-empty", 1, "w", "a", [], commit_seq=1)
        data_run, data_manifest = committed_run(
            "r-data", 2, "w", "a", [(0, [row((1,))])], commit_seq=2)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=batches, runs=[empty_run, data_run],
            manifest=[empty_manifest, data_manifest]))
        classifications = {d.run_id: d.classification for d in report.valid_runs}
        self.assertEqual(classifications["r-empty"],
                         RunClassification.COMMITTED_EMPTY)
        self.assertEqual(classifications["r-data"],
                         RunClassification.COMMITTED_INTACT)
        self.assertEqual(report.mergeable_values, [(1,)])
        self.assertEqual(report.duplicate_values, [])

    def test_empty_batches_do_not_break_planning(self):
        batches = [make_batch(0, []), make_batch(1, [(1,)]),
                   make_batch(2, []), make_batch(3, [(1,), (2,)])]
        run, manifest = committed_run(
            "r", 1, "w", "a",
            [(0, []), (1, [row((1,))]), (2, []), (3, [row((2,))])],
            commit_seq=1)
        report = RecoveryPlanner(RecoveryInput(
            query_id="q", batches=batches, runs=[run], manifest=[manifest])).plan()
        self.assertEqual(report.stats["empty_batch_count"], 2)
        self.assertEqual(report.corrected_values, [(1,), (2,)])
        self.assertEqual(report.recompute_ranges, [])


class TestReportContract(unittest.TestCase):
    def test_report_serializes_to_json(self):
        run, manifest = committed_run(
            "r1", 1, "w", "a", [(0, [row((1,)), row((2,))])], commit_seq=1)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=[make_batch(0, [(1,), (2,)])],
            runs=[run], manifest=[manifest]))
        payload = json.loads(report.to_json())
        self.assertEqual(payload["query_id"], "q")
        self.assertIn("recovery_order", payload)
        self.assertIn("valid_runs", payload)
        self.assertEqual(payload["corrected_values"], [[1], [2]])

    def test_recovery_order_steps_are_ordered_and_dependency_ordered(self):
        run, manifest = committed_run(
            "r1", 1, "w", "a", [(0, [row((1,))])], commit_seq=1)
        report = plan_recovery(RecoveryInput(
            query_id="q", batches=[make_batch(0, [(1,)])],
            runs=[run], manifest=[manifest]))
        orders = [step.order for step in report.recovery_order]
        self.assertEqual(orders, list(range(1, len(orders) + 1)))
        ids = [step.step_id for step in report.recovery_order]
        self.assertLess(ids.index("verify_run_integrity"),
                        ids.index("elect_authoritative_runs"))
        self.assertLess(ids.index("build_global_merge_set"),
                        ids.index("replay_ranges_on_new_attempt"))
        self.assertLess(ids.index("replay_ranges_on_new_attempt"),
                        ids.index("finalize_corrected_output"))


if __name__ == "__main__":
    unittest.main()
