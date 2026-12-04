#!/usr/bin/env python3
"""Run the built-in DISTINCT spill/recovery scenarios and print reports.

Usage:

    python demo.py

This is a deterministic in-memory simulation.  It does not connect to a
database, execute a real query, or read/write real spill files.
"""

from __future__ import annotations

from distinct_recovery import (build_all_scenarios, plan_recovery,
                                render_text)


def main() -> int:
    for name, recovery_input in build_all_scenarios().items():
        report = plan_recovery(recovery_input)
        print("\n########## scenario: %s ##########" % name)
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
