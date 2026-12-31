"""Critical-path real-time feedback & latency-budget verifier.

Tracks causal chains across:
  ``acquire`` -> ``readout_demod_latency`` -> ``call`` (decoder + link)
  -> ``broadcast_latency`` -> conditional pulse execution
and reports exact per-edge slack, the bottleneck critical path, and actionable
fix suggestions whenever a real-time deadline is violated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pulseforge.ir import Diagnostic, PulseIR, PulseOp
from pulseforge.system import QuantumSystem
from pulseforge.units import format_duration


@dataclass(frozen=True)
class LatencyCheck:
    """Single real-time causal latency check between producer and consumer op."""

    producer_op_id: int
    consumer_op_id: int
    producer_label: str
    consumer_label: str
    earliest_ready_s: float
    actual_start_s: float
    budget_s: float | None
    slack_s: float
    passed: bool
    breakdown: dict[str, float]
    fix_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "producer_op_id": self.producer_op_id,
            "consumer_op_id": self.consumer_op_id,
            "producer_label": self.producer_label,
            "consumer_label": self.consumer_label,
            "earliest_ready_s": self.earliest_ready_s,
            "actual_start_s": self.actual_start_s,
            "budget_s": self.budget_s,
            "slack_s": self.slack_s,
            "passed": self.passed,
            "breakdown": self.breakdown,
            "fix_hint": self.fix_hint,
        }


@dataclass
class LatencyReport:
    """Aggregate report from real-time feedback latency verification."""

    passed: bool
    total_duration_s: float
    checks: list[LatencyCheck] = field(default_factory=list)
    critical_path_op_ids: list[int] = field(default_factory=list)
    min_slack_s: float | None = None
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_duration_s": self.total_duration_s,
            "total_duration_str": format_duration(self.total_duration_s),
            "min_slack_s": self.min_slack_s,
            "min_slack_str": None if self.min_slack_s is None else format_duration(self.min_slack_s),
            "num_checks": len(self.checks),
            "num_violations": sum(1 for c in self.checks if not c.passed),
            "critical_path_op_ids": self.critical_path_op_ids,
            "checks": [c.to_dict() for c in self.checks],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        slack = "n/a" if self.min_slack_s is None else format_duration(self.min_slack_s)
        lines = [
            f"Latency Verification: {status} | total={format_duration(self.total_duration_s)} | checks={len(self.checks)} | min_slack={slack}"
        ]
        for c in self.checks:
            mark = "OK" if c.passed else "VIOLATION"
            lines.append(
                f"  [{mark}] %{c.producer_op_id}({c.producer_label}) -> %{c.consumer_op_id}({c.consumer_label}): "
                f"ready={format_duration(c.earliest_ready_s)}, start={format_duration(c.actual_start_s)}, "
                f"slack={format_duration(c.slack_s)}"
            )
            if c.fix_hint and not c.passed:
                lines.append(f"         hint: {c.fix_hint}")
        return "\n".join(lines)


def verify_latency_budgets(ir: PulseIR, system: QuantumSystem) -> LatencyReport:
    """Analyze every real-time dependency edge and decoder budget in ``ir``."""
    op_by_id: dict[int, PulseOp] = {op.op_id: op for op in ir.ops}
    checks: list[LatencyCheck] = []
    diagnostics: list[Diagnostic] = []

    def _op_overhead_after(op: PulseOp) -> tuple[float, dict[str, float]]:
        if op.kind == "acquire":
            ctrl = system.controller_map.get(op.controller_id or "")
            demod = ctrl.readout_demod_latency_s if ctrl else 0.0
            return demod, {"readout_demod_s": demod}
        if op.kind == "call":
            # Broadcast delay when a decoder answer fans out to controllers.
            bcast = max((c.broadcast_latency_s for c in system.controllers), default=0.0)
            return bcast, {"broadcast_s": bcast}
        return 0.0, {}

    # Track worst-slack edge for critical-path highlighting
    for op in ir.ops:
        if op.kind == "call" and op.params.get("budget_s") is not None:
            budget = float(op.params["budget_s"])
            total_call = op.duration
            slack = budget - total_call
            passed = slack >= -1e-15
            hint = None
            if not passed:
                deficit = format_duration(-slack)
                hint = (
                    f"Decoder call '{op.params.get('name', 'call')}' exceeds its {format_duration(budget)} "
                    f"budget by {deficit}. Reduce link_latency_s / decoder compute or increase budget_s."
                )
                diagnostics.append(
                    Diagnostic("error", "LATENCY_BUDGET_EXCEEDED", hint, op_id=op.op_id, hint=hint)
                )
            checks.append(
                LatencyCheck(
                    producer_op_id=op.op_id,
                    consumer_op_id=op.op_id,
                    producer_label=f"call:{op.params.get('name', 'extern')}",
                    consumer_label="budget",
                    earliest_ready_s=op.start_time + total_call,
                    actual_start_s=op.start_time + budget,
                    budget_s=budget,
                    slack_s=slack,
                    passed=passed,
                    breakdown={
                        "compute_s": float(op.params.get("latency_s", 0.0)),
                        "link_s": float(op.params.get("link_latency_s", 0.0)),
                    },
                    fix_hint=hint,
                )
            )

        for dep_id in op.depends_on:
            prod = op_by_id.get(dep_id)
            if prod is None:
                continue
            extra, breakdown = _op_overhead_after(prod)
            # If producer -> consumer cross controllers during feedback, include sync/demod cleanly.
            ready = prod.end_time + extra
            actual = op.start_time
            slack = actual - ready
            passed = slack >= -1e-15
            hint = None
            if not passed:
                deficit = format_duration(-slack)
                hint = (
                    f"Insert wait({deficit}) or relax schedule before op %{op.op_id} ({op.kind}) "
                    f"so classical feedback from %{prod.op_id} ({prod.kind}) arrives in time."
                )
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "FEEDBACK_DEADLINE_MISSED",
                        f"Op %{op.op_id} ({op.kind}) starts at {format_duration(actual)} but "
                        f"feedback from %{prod.op_id} ({prod.kind}) is not ready until {format_duration(ready)} (deficit {deficit}).",
                        op_id=op.op_id,
                        hint=hint,
                    )
                )
            prod_label = prod.params.get("name", prod.kind) if prod.kind == "call" else prod.kind
            cons_label = op.params.get("name", op.kind) if op.kind == "call" else op.kind
            checks.append(
                LatencyCheck(
                    producer_op_id=prod.op_id,
                    consumer_op_id=op.op_id,
                    producer_label=str(prod_label),
                    consumer_label=str(cons_label),
                    earliest_ready_s=ready,
                    actual_start_s=actual,
                    budget_s=None,
                    slack_s=slack,
                    passed=passed,
                    breakdown={"producer_end_s": prod.end_time, **breakdown},
                    fix_hint=hint,
                )
            )

    # Reconstruct critical path ending at the latest-finishing op (reverse greedy walk).
    critical_path: list[int] = []
    if ir.ops:
        latest = max(ir.ops, key=lambda o: o.end_time)
        cursor: PulseOp | None = latest
        visited: set[int] = set()
        while cursor is not None and cursor.op_id not in visited:
            visited.add(cursor.op_id)
            critical_path.append(cursor.op_id)
            prev_candidates = [op_by_id[d] for d in cursor.depends_on if d in op_by_id]
            if prev_candidates:
                cursor = max(prev_candidates, key=lambda o: o.end_time)
            else:
                cursor = None
        critical_path.reverse()

    min_slack = min((c.slack_s for c in checks), default=None)
    passed_all = all(c.passed for c in checks)
    return LatencyReport(
        passed=passed_all,
        total_duration_s=ir.duration,
        checks=checks,
        critical_path_op_ids=critical_path,
        min_slack_s=min_slack,
        diagnostics=diagnostics,
    )
