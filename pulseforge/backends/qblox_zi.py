"""Abstract hardware instruction emitters (Q1ASM-like & SeqC-like styles)."""

from __future__ import annotations

from typing import TYPE_CHECKING
import math

if TYPE_CHECKING:
    from pulseforge.compiler import CompiledProgram


def export_hardware_asm(program: CompiledProgram, *, style: str = "q1asm") -> str:
    """Emit readable vendor-inspired sequencer assembly (``'q1asm'`` or ``'seqc'``)."""
    style_l = style.lower()
    if style_l not in ("q1asm", "seqc"):
        raise ValueError(f"Unknown hardware asm style {style!r}; choose 'q1asm' or 'seqc'.")

    ir = program.ir
    lines: list[str] = []
    if style_l == "q1asm":
        lines.append(f"# PulseForge Q1ASM-style abstract schedule: @{ir.name} ({program.duration_str})")
        for op in sorted(ir.ops, key=lambda o: (o.start_time, o.op_id)):
            t_ns = int(round(op.start_time * 1e9))
            d_ns = max(4, int(round(op.duration * 1e9)))
            if op.kind in ("drive", "readout", "probe") and op.waveform is not None:
                lines.append(f"  play      wf_{op.op_id}, wf_{op.op_id}, {d_ns}  # @{t_ns}ns {op.line_id} ({op.waveform.kind})")
            elif op.kind == "wait" and op.duration > 0:
                lines.append(f"  wait      {d_ns}  # @{t_ns}ns {op.line_id}")
            elif op.kind == "shift_phase":
                deg_val = math.degrees(float(op.params.get("phase", 0.0)))
                lines.append(f"  set_ph_delta {deg_val:.4f}  # @{t_ns}ns {op.line_id}")
            elif op.kind == "set_phase":
                deg_val = math.degrees(float(op.params.get("phase", 0.0)))
                lines.append(f"  set_ph    {deg_val:.4f}  # @{t_ns}ns {op.line_id}")
            elif op.kind == "set_frequency":
                f_mhz = float(op.params.get("frequency_hz", 0.0)) / 1e6
                lines.append(f"  set_freq  {f_mhz:.4f}MHz  # @{t_ns}ns {op.line_id}")
            elif op.kind == "acquire":
                lines.append(f"  acquire   0, {op.params.get('register', 'r0')}, {d_ns}  # @{t_ns}ns {op.line_id}")
            elif op.kind == "sync":
                lines.append(f"  wait_sync {d_ns}  # @{t_ns}ns controllers={op.params.get('controller_ids', ())}")
            elif op.kind == "call":
                lines.append(f"  # call_extern {op.params.get('name')} lat={d_ns}ns")
        lines.append("  stop")
    else:
        lines.append(f"// PulseForge SeqC-style abstract schedule: @{ir.name} ({program.duration_str})")
        for op in sorted(ir.ops, key=lambda o: (o.start_time, o.op_id)):
            t_ns = int(round(op.start_time * 1e9))
            d_ns = int(round(op.duration * 1e9))
            if op.kind in ("drive", "readout", "probe") and op.waveform is not None:
                lines.append(f"playWave(1, wf_{op.op_id}); // @{t_ns}ns dur={d_ns}ns {op.line_id} ({op.waveform.kind})")
            elif op.kind == "wait" and op.duration > 0:
                lines.append(f"playZero({max(1, d_ns * 2)}); // @{t_ns}ns wait {d_ns}ns @2GS/s")
            elif op.kind == "shift_phase":
                deg_val = math.degrees(float(op.params.get("phase", 0.0)))
                lines.append(f"incrementOscPhase({deg_val:.4f}); // {op.line_id}")
            elif op.kind == "set_phase":
                deg_val = math.degrees(float(op.params.get("phase", 0.0)))
                lines.append(f"setOscPhase({deg_val:.4f}); // {op.line_id}")
            elif op.kind == "acquire":
                lines.append(f"startQA(QA_INT_ALL); // {op.params.get('register', 'r0')} {d_ns}ns")
            elif op.kind == "sync":
                lines.append(f"waitDigTrigger(1); // cross-controller sync {d_ns}ns")
            elif op.kind == "call":
                lines.append(f"// realtime_decode({op.params.get('name')}, lat={d_ns}ns);")

    return "\n".join(lines)
