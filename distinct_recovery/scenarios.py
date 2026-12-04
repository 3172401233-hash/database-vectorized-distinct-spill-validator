"""Ready-made deterministic scenarios used by the demo and the test suite.

Each builder returns a :class:`~distinct_recovery.model.RecoveryInput` that
exercises one required recovery situation:

* :func:`build_interruption_scenario` -- spill interrupted with a torn tail
  after an earlier committed run;
* :func:`build_duplicate_merge_scenario` -- a sealed-but-uncommitted run from
  a crashed attempt is mixed with the committed retry of the same logical run
  key and an overlapping restart replay, reproducing duplicate output;
* :func:`build_empty_batch_scenario` -- empty batches, a committed empty run
  and an empty run left by a dead attempt.

All data is in-memory; no query is executed and no spill file is read.
"""

from __future__ import annotations

from typing import Dict

from .model import (RecoveryInput, RestartEvent, RunState, SpillRun,
                    WorkerAttempt, make_batch)
from .state_machine import DistinctStateMachine


def build_interruption_scenario() -> RecoveryInput:
    """One committed run followed by a tail-torn interrupted run."""
    query_id = "q-spill-interrupt"
    batches = [
        make_batch(0, [(1,), (2,)], source_rows=(0, 2)),
        make_batch(1, [(3,), (4,)], source_rows=(2, 4)),
        make_batch(2, [(1,), (5,)], source_rows=(4, 6)),
        make_batch(3, [(6,), (7,)], source_rows=(6, 8)),
        make_batch(4, [(8,)], source_rows=(8, 9)),
        make_batch(5, [(9,)], source_rows=(9, 10)),
    ]

    old_attempt = DistinctStateMachine(query_id, 0, "w1", "attempt-a1",
                                      budget_rows=10_000)
    old_attempt.start()
    old_attempt.process_batches(batches[0:3])
    committed_run = old_attempt.spill()
    assert committed_run.state.value == "committed"

    old_attempt.process_batches(batches[3:6])
    torn_run = old_attempt.spill(tail_torn=True)
    assert torn_run.state is RunState.INTERRUPTED

    workers = [
        old_attempt.worker_attempt(end_reason="crash"),
        WorkerAttempt(worker_id="w1", attempt_id="attempt-a2",
                      started_seq=old_attempt.current_seq + 1),
    ]
    restarts = [RestartEvent(
        event_id="restart-interrupt-1", worker_id="w1",
        old_attempt_id="attempt-a1", new_attempt_id="attempt-a2",
        at_seq=old_attempt.current_seq + 1)]

    return RecoveryInput(
        query_id=query_id, batches=batches,
        runs=list(old_attempt.runs),
        manifest=list(old_attempt.manifest),
        workers=workers, restarts=restarts)


def build_duplicate_merge_scenario() -> RecoveryInput:
    """Committed retry of the same run key mixed with the failed attempt."""
    query_id = "q-duplicate-attempt"
    batches = [
        make_batch(0, [(1,), (2,)], source_rows=(0, 2)),
        make_batch(1, [(3,), (4,)], source_rows=(2, 4)),
        make_batch(2, [(1,), (5,)], source_rows=(4, 6)),
        make_batch(3, [(6,)], source_rows=(6, 7)),
    ]

    old_attempt = DistinctStateMachine(query_id, 0, "w-dup", "attempt-old",
                                      budget_rows=10_000)
    old_attempt.start()
    old_attempt.process_batches(batches[:3])
    failed_run = old_attempt.spill(fail_before_commit=True)
    assert failed_run.state is RunState.SEALED

    restart_seq = old_attempt.current_seq + 1
    restart = RestartEvent(
        event_id="restart-dup-1", worker_id="w-dup",
        old_attempt_id="attempt-old", new_attempt_id="attempt-new",
        at_seq=restart_seq, replay_batch_ids=(0, 1, 2))

    new_attempt = DistinctStateMachine(query_id, 0, "w-dup", "attempt-new",
                                       budget_rows=10_000,
                                       start_seq=restart_seq)
    new_attempt.start()
    new_attempt.process_batches(batches)
    committed_retry = new_attempt.spill()
    assert committed_retry.state.value == "committed"

    workers = [
        old_attempt.worker_attempt(end_reason="crash"),
        WorkerAttempt(worker_id="w-dup", attempt_id="attempt-new",
                      started_seq=restart_seq),
    ]

    return RecoveryInput(
        query_id=query_id, batches=batches,
        runs=[failed_run] + list(new_attempt.runs),
        manifest=list(new_attempt.manifest),
        workers=workers, restarts=[restart])


def build_empty_batch_scenario() -> RecoveryInput:
    """Empty batches plus committed and dead-attempt empty runs."""
    query_id = "q-empty-batch"
    batches = [
        make_batch(0, [], source_rows=(0, 0)),
        make_batch(1, [(10,)], source_rows=(0, 1)),
        make_batch(2, [], source_rows=(1, 1)),
        make_batch(3, [(11,), (10,)], source_rows=(1, 3)),
        make_batch(4, [], source_rows=(3, 3)),
        make_batch(5, [], source_rows=(3, 3)),
    ]

    dead_empty_run = SpillRun(
        run_id="q-empty-batch-p0-s001-attempt-dead",
        query_id=query_id, partition_id=0, run_seq=1,
        worker_id="w-empty", attempt_id="attempt-dead",
        fragments=[], state=RunState.INTERRUPTED)

    live_attempt = DistinctStateMachine(query_id, 0, "w-empty",
                                        "attempt-live", budget_rows=10_000)
    live_attempt.start()
    live_attempt.process_batches(batches[:5])
    main_run = live_attempt.spill()
    assert main_run.state.value == "committed"

    live_attempt.process_batch(batches[5])
    empty_run = live_attempt.spill()
    assert empty_run.state.value == "committed"
    assert empty_run.is_empty_run()

    workers = [
        WorkerAttempt(worker_id="w-empty", attempt_id="attempt-dead",
                      end_reason="crash"),
        WorkerAttempt(worker_id="w-empty", attempt_id="attempt-live",
                      started_seq=live_attempt.current_seq),
    ]
    restarts = [RestartEvent(
        event_id="restart-empty-1", worker_id="w-empty",
        old_attempt_id="attempt-dead", new_attempt_id="attempt-live",
        at_seq=1)]

    return RecoveryInput(
        query_id=query_id, batches=batches,
        runs=[dead_empty_run] + list(live_attempt.runs),
        manifest=list(live_attempt.manifest),
        workers=workers, restarts=restarts)


def build_all_scenarios() -> Dict[str, RecoveryInput]:
    """Return all built-in scenarios keyed by stable scenario name."""
    return {
        "spill_interruption": build_interruption_scenario(),
        "duplicate_merge": build_duplicate_merge_scenario(),
        "empty_batch": build_empty_batch_scenario(),
    }
