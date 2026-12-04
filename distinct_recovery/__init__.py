"""Vectorized DISTINCT spill state machine and restart recovery planner.

Public API::

    from distinct_recovery import (
        RecoveryInput, RecoveryPlanner, plan_recovery, render_text,
        DistinctStateMachine, make_batch, make_row,
        build_interruption_scenario, build_duplicate_merge_scenario,
        build_empty_batch_scenario,
    )

The package is a deterministic, stdlib-only model/validator: it does not run
real queries or touch real spill files.  It is written to be compatible with
Python 3.8.2 and later.
"""

from .hashset import DistinctHashSet, distinct_rows, values_equal
from .model import (Batch, ManifestEntry, RecoveryInput, RestartEvent, Row,
                    RunClassification, RunFragment, RunState, SpillRun,
                    WorkerAttempt, canonical_bytes, make_batch, make_row,
                    payload_checksum, run_checksum, stable_hash)
from .planner import (BatchRange, DuplicateValue, RecoveryPlanner,
                      RecoveryReport, RecoveryStep, RunDecision, ValueSource,
                      plan_recovery)
from .report import render_text
from .scenarios import (build_all_scenarios, build_duplicate_merge_scenario,
                        build_empty_batch_scenario,
                        build_interruption_scenario)
from .state_machine import (BatchResult, DistinctStateMachine,
                            OperatorPhase, StateEvent, StateMachineError)

__version__ = "1.0.0"

__all__ = [
    "Batch",
    "BatchRange",
    "BatchResult",
    "DistinctHashSet",
    "DistinctStateMachine",
    "DuplicateValue",
    "ManifestEntry",
    "OperatorPhase",
    "RecoveryInput",
    "RecoveryPlanner",
    "RecoveryReport",
    "RecoveryStep",
    "RestartEvent",
    "Row",
    "RunClassification",
    "RunDecision",
    "RunFragment",
    "RunState",
    "SpillRun",
    "StateEvent",
    "StateMachineError",
    "ValueSource",
    "WorkerAttempt",
    "build_all_scenarios",
    "build_duplicate_merge_scenario",
    "build_empty_batch_scenario",
    "build_interruption_scenario",
    "canonical_bytes",
    "distinct_rows",
    "make_batch",
    "make_row",
    "payload_checksum",
    "plan_recovery",
    "render_text",
    "run_checksum",
    "stable_hash",
    "values_equal",
]
