import json
import unittest

from distinct_recovery import (RunClassification, build_all_scenarios,
                               build_duplicate_merge_scenario,
                               build_empty_batch_scenario,
                               build_interruption_scenario, plan_recovery,
                               render_text)


class TestSpillInterruptionScenario(unittest.TestCase):
    def setUp(self):
        self.report = plan_recovery(build_interruption_scenario())

    def test_torn_run_classified_and_committed_run_valid(self):
        self.assertEqual(len(self.report.valid_runs), 1)
        valid = self.report.valid_runs[0]
        self.assertEqual(valid.classification,
                         RunClassification.COMMITTED_INTACT)
        self.assertEqual(valid.run_id,
                         "q-spill-interrupt-p0-s001-attempt-a1")

        torn = [d for d in self.report.excluded_runs
                if d.classification == RunClassification.INTERRUPTED_TAIL_DAMAGED]
        self.assertEqual(len(torn), 1)
        self.assertEqual(torn[0].damaged_batch_ids, [5])
        self.assertEqual(torn[0].valid_batch_ids, [3, 4])

    def test_recompute_range_covers_lost_tail_and_gap(self):
        self.assertEqual([r.label() for r in self.report.recompute_ranges],
                         ["batch#3..5"])
        self.assertEqual(self.report.recompute_ranges[0].batch_ids, [3, 4, 5])

    def test_corrected_output_is_full_distinct_stream(self):
        self.assertEqual(
            self.report.corrected_values,
            [(1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,), (9,)])

    def test_recovery_order_contains_tail_truncation(self):
        ids = [step.step_id for step in self.report.recovery_order]
        self.assertIn("truncate_or_quarantine_tail", ids)
        self.assertIn("compute_recompute_ranges", ids)
        text = render_text(self.report)
        self.assertIn("恢复顺序", text)
        json.loads(self.report.to_json())


class TestDuplicateMergeScenario(unittest.TestCase):
    def setUp(self):
        self.input = build_duplicate_merge_scenario()
        self.report = plan_recovery(self.input)

    def test_duplicate_values_come_from_committed_failed_and_replay(self):
        duplicated = {tuple(d.value): d for d in self.report.duplicate_values}
        self.assertEqual(set(duplicated.keys()),
                         {(1,), (2,), (3,), (4,), (5,)})
        self.assertEqual(self.report.duplicate_extra_rows, 10)
        for value in ((1,), (2,), (3,), (4,), (5,)):
            sources = duplicated[value].sources
            refs = {source.segment_ref for source in sources}
            self.assertIn("q-duplicate-attempt-p0-s001-attempt-old", refs)
            self.assertIn("q-duplicate-attempt-p0-s001-attempt-new", refs)
            self.assertIn("replay:restart-dup-1", refs)
            self.assertEqual(duplicated[value].segment_count, 3)

    def test_committed_retry_is_the_only_valid_run(self):
        self.assertEqual(len(self.report.valid_runs), 1)
        self.assertEqual(self.report.valid_runs[0].run_id,
                         "q-duplicate-attempt-p0-s001-attempt-new")
        excluded = self.report.excluded_runs[0]
        self.assertEqual(excluded.run_id,
                         "q-duplicate-attempt-p0-s001-attempt-old")
        self.assertEqual(excluded.classification,
                         RunClassification.UNCOMMITTED_FAILED_ATTEMPT)
        self.assertTrue(excluded.attempt_failed)

    def test_no_recompute_when_authoritative_retry_covers_all_batches(self):
        self.assertEqual(self.report.recompute_ranges, [])
        self.assertEqual(
            self.report.corrected_values,
            [(1,), (2,), (3,), (4,), (5,), (6,)])
        self.assertEqual(len(self.report.mergeable_values), 6)

    def test_naive_row_count_vs_corrected(self):
        self.assertEqual(self.report.naive_output_rows, 16)
        self.assertEqual(self.report.global_naive_value_count, 6)
        self.assertEqual(
            self.report.naive_output_rows
            - self.report.global_naive_value_count,
            self.report.duplicate_extra_rows)


class TestEmptyBatchScenario(unittest.TestCase):
    def setUp(self):
        self.report = plan_recovery(build_empty_batch_scenario())

    def test_empty_batches_counted_and_empty_runs_classified(self):
        self.assertEqual(self.report.stats["empty_batch_count"], 4)
        classifications = {d.run_id: d.classification
                           for d in self.report.valid_runs}
        self.assertIn("q-empty-batch-p0-s001-attempt-live", classifications)
        self.assertEqual(classifications["q-empty-batch-p0-s002-attempt-live"],
                         RunClassification.COMMITTED_EMPTY)
        dead = [d for d in self.report.excluded_runs
                if d.run_id == "q-empty-batch-p0-s001-attempt-dead"]
        self.assertEqual(len(dead), 1)
        self.assertEqual(dead[0].classification,
                         RunClassification.EMPTY_UNCOMMITTED)

    def test_empty_batches_do_not_produce_duplicates_or_ranges(self):
        self.assertEqual(self.report.duplicate_values, [])
        self.assertEqual(self.report.recompute_ranges, [])
        self.assertEqual(self.report.corrected_values, [(10,), (11,)])

    def test_render_and_json_work(self):
        text = render_text(self.report)
        self.assertIn("q-empty-batch", text)
        payload = json.loads(self.report.to_json())
        self.assertEqual(payload["stats"]["empty_batch_count"], 4)


class TestScenarioRegistry(unittest.TestCase):
    def test_all_three_scenarios_available_and_plannable(self):
        scenarios = build_all_scenarios()
        self.assertEqual(set(scenarios.keys()),
                         {"spill_interruption", "duplicate_merge",
                          "empty_batch"})
        for name, recovery_input in scenarios.items():
            report = plan_recovery(recovery_input)
            self.assertTrue(report.recovery_order)
            self.assertIsInstance(report.to_json(), str)

    def test_builders_return_independent_inputs(self):
        first = build_duplicate_merge_scenario()
        second = build_duplicate_merge_scenario()
        self.assertIsNot(first, second)
        self.assertIsNot(first.runs[0], second.runs[0])


if __name__ == "__main__":
    unittest.main()
