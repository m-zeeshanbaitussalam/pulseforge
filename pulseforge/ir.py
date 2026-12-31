"""Open, JSON-serializable, human-readable PulseIR representation.

Uses ``__slots__`` on ``PulseOp`` so QEC-scale programs (10,000+ operations for
distance-31 surface codes) construct, transform, and schedule in tens of
milliseconds without LLVM/MLIR overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import json

from pulseforge.units import format_duration, format_frequency
from pulseforge.waveforms import Waveform


class PulseOp:
    """Single typed instruction in a PulseIR schedule."""

    __slots__ = (
        "op_id",
        "kind",
        "line_id",
        "controller_id",
        "qudit_ids",
        "waveform",
        "duration",
        "start_time",
        "end_time",
        "params",
        "depends_on",
        "label",
    )

    def __init__(
        self,
        op_id: int,
        kind: str,
        *,
        line_id: str | None = None,
        controller_id: str | None = None,
        qudit_ids: tuple[str, ...] = (),
        waveform: Waveform | None = None,
        duration: float = 0.0,
        start_time: float = 0.0,
        end_time: float = 0.0,
        params: dict[str, Any] | None = None,
        depends_on: tuple[int, ...] = (),
        label: str | None = None,
    ) -> None:
        self.op_id = op_id
        self.kind = kind
        self.line_id = line_id
        self.controller_id = controller_id
        self.qudit_ids = qudit_ids
        self.waveform = waveform
        self.duration = float(duration)
        self.start_time = float(start_time)
        self.end_time = float(end_time)
        self.params = {} if params is None else params
        self.depends_on = depends_on
        self.label = label

    def copy(self) -> PulseOp:
        return PulseOp(
            op_id=self.op_id,
            kind=self.kind,
            line_id=self.line_id,
            controller_id=self.controller_id,
            qudit_ids=self.qudit_ids,
            waveform=self.waveform,
            duration=self.duration,
            start_time=self.start_time,
            end_time=self.end_time,
            params=dict(self.params),
            depends_on=self.depends_on,
            label=self.label,
        )

    def to_dict(self, *, preview_samples: int = 0) -> dict[str, Any]:
        d: dict[str, Any] = {
            "op_id": self.op_id,
            "kind": self.kind,
            "line_id": self.line_id,
            "controller_id": self.controller_id,
            "qudit_ids": list(self.qudit_ids),
            "duration": self.duration,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "params": self.params,
        }
        if self.depends_on:
            d["depends_on"] = list(self.depends_on)
        if self.label:
            d["label"] = self.label
        if self.waveform is not None:
            d["waveform"] = self.waveform.to_dict(preview_samples=preview_samples)
        return d

    def format_line(self) -> str:
        t_str = f"[{format_duration(self.start_time)} -> {format_duration(self.end_time)}]"
        target = self.line_id or (",".join(self.qudit_ids) if self.qudit_ids else "global")
        ctrl = f"@{self.controller_id}" if self.controller_id else ""
        if self.kind in ("drive", "readout", "probe", "move") and self.waveform is not None:
            extra = ""
            if "cond" in self.params:
                extra = f" if({self.params['cond']})"
            return f"%{self.op_id:<4d} {t_str:<24s} {self.kind:<15s} {target}{ctrl} wf={self.waveform.kind}({format_duration(self.duration)}){extra}"
        if self.kind in ("set_frequency", "shift_frequency"):
            freq = float(self.params.get("frequency_hz", 0.0))
            return f"%{self.op_id:<4d} {t_str:<24s} {self.kind:<15s} {target}{ctrl} {format_frequency(freq)}"
        if self.kind in ("set_phase", "shift_phase"):
            phase = float(self.params.get("phase", 0.0))
            return f"%{self.op_id:<4d} {t_str:<24s} {self.kind:<15s} {target}{ctrl} {phase:.4g} rad"
        if self.kind == "call":
            fn = self.params.get("name", "extern")
            budget = self.params.get("budget_s")
            bstr = f" budget={format_duration(budget)}" if budget is not None else ""
            return f"%{self.op_id:<4d} {t_str:<24s} call            {fn} latency={format_duration(self.duration)}{bstr}"
        if self.kind == "sync":
            scope = ",".join(self.params.get("line_ids", ())) or "all"
            return f"%{self.op_id:<4d} {t_str:<24s} sync            [{scope}]"
        if self.kind == "acquire":
            key = self.params.get("register", f"r{self.op_id}")
            return f"%{self.op_id:<4d} {t_str:<24s} acquire         {target}{ctrl} -> {key} ({format_duration(self.duration)})"
        return f"%{self.op_id:<4d} {t_str:<24s} {self.kind:<15s} {target}{ctrl} ({format_duration(self.duration)})"


@dataclass
class Diagnostic:
    """Structured compiler warning, error, or hint."""

    severity: str  # "error", "warning", "info"
    code: str
    message: str
    op_id: int | None = None
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "op_id": self.op_id,
            "hint": self.hint,
        }


@dataclass
class PulseIR:
    """Mutable intermediate representation passed through the PulseForge compiler."""

    name: str
    system_name: str
    ops: list[PulseOp] = field(default_factory=list)
    duration: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    passes_run: list[str] = field(default_factory=list)

    def clone(self) -> PulseIR:
        return PulseIR(
            name=self.name,
            system_name=self.system_name,
            ops=[op.copy() for op in self.ops],
            duration=self.duration,
            metadata=dict(self.metadata),
            diagnostics=list(self.diagnostics),
            passes_run=list(self.passes_run),
        )

    def recompute_duration(self) -> float:
        self.duration = max((op.end_time for op in self.ops), default=0.0)
        return self.duration

    @property
    def has_errors(self) -> bool:
        return any(d.severity == "error" for d in self.diagnostics)

    @property
    def duration_str(self) -> str:
        return format_duration(self.duration)

    def to_text(self, *, max_ops: int = 200) -> str:
        lines = [
            f"pulse.module @{self.name} (system={self.system_name}, ops={len(self.ops)}, duration={self.duration_str})",
        ]
        if self.passes_run:
            lines.append(f"  // passes: {' -> '.join(self.passes_run)}")
        for op in self.ops[:max_ops]:
            lines.append("  " + op.format_line())
        if len(self.ops) > max_ops:
            lines.append(f"  ... ({len(self.ops) - max_ops} more ops omitted)")
        for diag in self.diagnostics:
            op_tag = f" [op %{diag.op_id}]" if diag.op_id is not None else ""
            lines.append(f"  // {diag.severity.upper()} {diag.code}{op_tag}: {diag.message}")
            if diag.hint:
                lines.append(f"  //   hint: {diag.hint}")
        return "\n".join(lines)

    def to_dict(self, *, preview_samples: int = 0) -> dict[str, Any]:
        return {
            "ir_version": "0.1",
            "name": self.name,
            "system_name": self.system_name,
            "duration": self.duration,
            "duration_str": self.duration_str,
            "num_ops": len(self.ops),
            "passes_run": self.passes_run,
            "metadata": self.metadata,
            "ops": [op.to_dict(preview_samples=preview_samples) for op in self.ops],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def to_json(self, *, indent: int = 2, preview_samples: int = 0) -> str:
        return json.dumps(self.to_dict(preview_samples=preview_samples), indent=indent)

    def __str__(self) -> str:
        return self.to_text()
