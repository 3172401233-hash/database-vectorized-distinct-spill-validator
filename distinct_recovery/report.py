"""Human-readable rendering of :class:`~distinct_recovery.planner.RecoveryReport`."""

from __future__ import annotations

from typing import List

from .planner import RecoveryReport, RunDecision


def _fmt_value(value: object) -> str:
    if isinstance(value, tuple):
        inner = ", ".join(_fmt_value(item) for item in value)
        suffix = "," if len(value) == 1 else ""
        return "(" + inner + suffix + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_fmt_value(item) for item in value) + "]"
    return repr(value)


def _decision_line(decision: RunDecision) -> str:
    status = "权威" if decision.authoritative else "排除"
    return ("  - [%s] %s key=%s worker=%s attempt=%s class=%s "
            "fragments=%d/%d rows=%d batches=%s"
            % (status, decision.run_id, decision.run_key, decision.worker_id,
               decision.attempt_id, decision.classification.value,
               decision.verified_fragment_count,
               decision.total_fragment_count, decision.row_count,
               decision.valid_batch_ids))


def render_text(report: RecoveryReport) -> str:
    """Render the recovery report as a Chinese, CLI-friendly text block."""
    lines: List[str] = []
    lines.append("=" * 72)
    lines.append("DISTINCT 溢出恢复规划报告  query=%s" % report.query_id)
    lines.append("=" * 72)

    lines.append("")
    lines.append("[1] 混跑路径检测到的重复值 (duplicate_values): %d 个，"
                 "多余输出行 %d"
                 % (len(report.duplicate_values), report.duplicate_extra_rows))
    if not report.duplicate_values:
        lines.append("  （无跨段重复值）")
    for dup in report.duplicate_values:
        sources = "; ".join("%s@%s(%s,committed=%s)"
                           % (src.segment_kind, src.segment_ref,
                              src.attempt_id, src.committed)
                           for src in dup.sources)
        lines.append("  * value=%s hash=%s 出现 %d 段 -> %s"
                     % (_fmt_value(dup.value), dup.row_hash,
                        dup.segment_count, sources))

    lines.append("")
    lines.append("[2] 有效 run (valid_runs): %d 个" % len(report.valid_runs))
    for decision in report.valid_runs:
        lines.append(_decision_line(decision))
        for reason in decision.reasons:
            lines.append("      依据: %s" % reason)

    lines.append("")
    lines.append("[3] 排除 / 被取代 run (excluded_runs): %d 个"
                 % len(report.excluded_runs))
    if not report.excluded_runs:
        lines.append("  （无）")
    for decision in report.excluded_runs:
        lines.append(_decision_line(decision))
        for reason in decision.reasons:
            lines.append("      依据: %s" % reason)

    lines.append("")
    lines.append("[4] 重算范围 (recompute_ranges): %d 段"
                 % len(report.recompute_ranges))
    if not report.recompute_ranges:
        lines.append("  （所有批次均被权威 run 覆盖，无需重算）")
    for batch_range in report.recompute_ranges:
        lines.append("  - %s batch_ids=%s source_rows=%s..%s"
                     % (batch_range.label(), batch_range.batch_ids,
                        batch_range.source_row_start, batch_range.source_row_end))

    lines.append("")
    lines.append("[5] 可合并集 / 校正输出")
    lines.append("  mergeable_values (%d): %s"
                 % (len(report.mergeable_values),
                    [_fmt_value(v) for v in report.mergeable_values]))
    lines.append("  corrected_values  (%d): %s"
                 % (len(report.corrected_values),
                    [_fmt_value(v) for v in report.corrected_values]))

    lines.append("")
    lines.append("[6] 恢复顺序 (recovery_order)")
    for step in report.recovery_order:
        targets = ", ".join(step.targets) if step.targets else "-"
        lines.append("  %2d. %s [%s]" % (step.order, step.title, step.step_id))
        lines.append("      targets: %s" % targets)
        lines.append("      %s" % step.description)

    lines.append("")
    lines.append("[7] 告警 (warnings): %d 条" % len(report.warnings))
    for warning in report.warnings:
        lines.append("  ! %s" % warning)
    if not report.warnings:
        lines.append("  （无）")

    lines.append("")
    lines.append("[8] 统计 (stats)")
    for key in sorted(report.stats.keys()):
        lines.append("  %s = %s" % (key, report.stats[key]))

    lines.append("=" * 72)
    lines.append("本报告由内存中的确定性状态机/规划器生成，不执行真实查询、"
                 "不读写真实 spill 文件。")
    lines.append("=" * 72)
    return "\n".join(lines)
