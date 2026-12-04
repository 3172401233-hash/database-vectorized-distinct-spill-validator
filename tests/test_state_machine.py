import unittest

from distinct_recovery.model import RunState, make_batch
from distinct_recovery.state_machine import (DistinctStateMachine,
                                            StateMachineError)


def make_machine(**kwargs):
    defaults = dict(query_id="q", partition_id=0, worker_id="w",
                    attempt_id="a1", budget_rows=100)
    defaults.update(kwargs)
    return DistinctStateMachine(**defaults)


class TestDistinctStateMachine(unittest.TestCase):
    def test_budget_exceeded_triggers_committed_spill(self):
        machine = make_machine(budget_rows=2)
        batch = make_batch(0, [(1,), (2,), (3,)])
        results = machine.process_batch(batch)
        self.assertIsNotNone(results.spilled_run_id)
        self.assertTrue(results.spill_committed)
        self.assertEqual(len(machine.runs), 1)
        run = machine.runs[0]
        self.assertIs(run.state, RunState.COMMITTED)
        self.assertEqual(run.total_row_count(), 3)
        self.assertEqual(len(machine.manifest), 1)
        self.assertEqual(machine.manifest[0].run_id, run.run_id)
        self.assertEqual(len(machine.seen), 0)

    def test_multiple_spills_have_increasing_run_seq(self):
        machine = make_machine()
        machine.process_batch(make_batch(0, [(1,), (2,)]))
        first = machine.spill()
        machine.process_batch(make_batch(1, [(3,)]))
        second = machine.spill()
        self.assertEqual((first.run_seq, second.run_seq), (1, 2))
        self.assertEqual(len(machine.manifest), 2)
        self.assertEqual([entry.commit_seq for entry in machine.manifest], [1, 2])

    def test_empty_batch_produces_zero_row_fragment(self):
        machine = make_machine()
        result = machine.process_batch(make_batch(0, []))
        self.assertEqual(result.input_rows, 0)
        self.assertEqual(result.new_distinct_rows, 0)
        run = machine.spill()
        self.assertEqual(len(run.fragments), 1)
        fragment = run.fragments[0]
        self.assertEqual(fragment.batch_id, 0)
        self.assertEqual(fragment.rows, [])
        self.assertEqual(fragment.checksum, 0)
        self.assertIs(run.state, RunState.COMMITTED)

    def test_spill_interrupted_mid_fragment_write(self):
        machine = make_machine()
        machine.process_batches([
            make_batch(0, [(1,), (2,)]),
            make_batch(1, [(3,)]),
            make_batch(2, [(4,)]),
        ])
        run = machine.spill(fail_after_fragments=2)
        self.assertIs(run.state, RunState.INTERRUPTED)
        self.assertEqual(len(run.fragments), 2)
        self.assertFalse(run.tail_marker)
        self.assertIsNone(run.declared_checksum)
        self.assertEqual(machine.manifest, [])
        self.assertEqual(machine.phase.value, "failed")
        kinds = [event.kind for event in machine.events]
        self.assertIn("spill_started", kinds)
        self.assertIn("spill_interrupted", kinds)
        interrupted = [e for e in machine.events if e.kind == "spill_interrupted"][0]
        self.assertEqual(interrupted.detail["reason"], "crash_during_fragment_write")

    def test_torn_tail_fragment_checksum_mismatches(self):
        machine = make_machine()
        machine.process_batches([
            make_batch(0, [(1,)]),
            make_batch(1, [(2,)]),
            make_batch(2, [(3,), (4,)]),
        ])
        run = machine.spill(tail_torn=True)
        self.assertIs(run.state, RunState.INTERRUPTED)
        last = run.fragments[-1]
        self.assertNotEqual(last.recompute_checksum(), last.checksum)
        self.assertEqual(last.batch_id, 2)
        self.assertFalse(run.tail_marker)
        self.assertEqual(machine.manifest, [])

    def test_crash_between_seal_and_commit_preserves_sealed_run(self):
        machine = make_machine()
        machine.process_batch(make_batch(0, [(1,), (2,)]))
        run = machine.spill(fail_before_commit=True)
        self.assertIs(run.state, RunState.SEALED)
        self.assertTrue(run.tail_marker)
        self.assertIsNotNone(run.declared_checksum)
        self.assertEqual(machine.manifest, [])
        self.assertEqual(machine.phase.value, "failed")

    def test_processing_after_failure_is_rejected(self):
        machine = make_machine()
        machine.process_batch(make_batch(0, [(1,)]))
        machine.spill(fail_after_fragments=0)
        with self.assertRaises(StateMachineError):
            machine.process_batch(make_batch(1, [(2,)]))

    def test_duplicate_batch_id_is_rejected(self):
        machine = make_machine()
        batch = make_batch(0, [(1,)])
        machine.process_batch(batch)
        with self.assertRaises(StateMachineError):
            machine.process_batch(batch)

    def test_finish_returns_remaining_memory_values(self):
        machine = make_machine()
        machine.process_batch(make_batch(0, [(1,), (2,), (1,)]))
        remaining = machine.finish()
        self.assertEqual([row.value for row in remaining], [(1,), (2,)])
        self.assertEqual(machine.phase.value, "finished")


if __name__ == "__main__":
    unittest.main()
