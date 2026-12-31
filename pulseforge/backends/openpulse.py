"""OpenQASM 3 / OpenPulse exporter for PulseForge compiled programs."""

from __future__ import annotations

from typing import TYPE_CHECKING
import math

from pulseforge.units import format_duration

if TYPE_CHECKING:
    from pulseforge.compiler import CompiledProgram


def _wf_expr(wf) -> str:
    k = wf.kind
    dur_ns = wf.duration * 1e9
    p = wf.params
    if k == "gaussian":
        amp = complex(p["amplitude"])
        sig_ns = float(p["sigma"]) * 1e9
        return f"gaussian({amp.real:.6g} + {amp.imag:.6g}im, {dur_ns:.6g}ns, {sig_ns:.6g}ns)"
    if k == "gaussian_square":
        amp = complex(p["amplitude"])
        sig_ns = float(p["sigma"]) * 1e9
        width_ns = max(0.0, dur_ns - 2.0 * float(p["rise"]) * 1e9)
        return f"gaussian_square({amp.real:.6g} + {amp.imag:.6g}im, {dur_ns:.6g}ns, {width_ns:.6g}ns, {sig_ns:.6g}ns)"
    if k == "drag":
        amp = complex(p["amplitude"])
        sig_ns = float(p["sigma"]) * 1e9
        beta_ns = float(p["beta"]) * 1e9
        return f"drag({amp.real:.6g} + {amp.imag:.6g}im, {dur_ns:.6g}ns, {sig_ns:.6g}ns, {beta_ns:.6g})"
    if k == "square":
        amp = complex(p["amplitude"])
        return f"constant({amp.real:.6g} + {amp.imag:.6g}im, {dur_ns:.6g}ns)"
    # Fallback: emit truncated sampled array reference
    samples = wf.sample(num_samples=min(64, max(4, int(round(dur_ns)))))
    preview = ", ".join(f"{z.real:.4f}{z.imag:+.4f}im" for z in samples[:8])
    suffix = f", ... /* {len(samples)} pts */" if len(samples) > 8 else ""
    return f"[{preview}{suffix}]"


def export_openpulse(program: CompiledProgram) -> str:
    """Export a ``CompiledProgram`` to readable OpenQASM 3 + OpenPulse calibration text."""
    sys_obj = program.system
    ir = program.ir

    used_lines = sorted({op.line_id for op in ir.ops if op.line_id})
    used_qudits = sorted({q for op in ir.ops for q in op.qudit_ids})

    out: list[str] = [
        "OPENQASM 3.0;",
        'defcalgrammar "openpulse";',
        f"// Exported by PulseForge 0.1.0 from @{ir.name} (system={sys_obj.name}, duration={program.duration_str})",
        "",
        "cal {",
    ]

    for lid in used_lines:
        lspec = sys_obj.line_map.get(lid)
        if lspec is None:
            continue
        q_tag = lspec.qudit_ids[0] if lspec.qudit_ids else "sys"
        out.append(f"  port {lid}_port;  // {lspec.kind} @ {lspec.controller_id}")
        out.append(f"  frame {lid}_frame = newframe({lid}_port, {lspec.frequency_hz:.6e}, 0.0);  // {q_tag}")

    out.append("")
    if used_qudits:
        out.append(f"  // Active qudits: {', '.join(used_qudits)}")

    for op in sorted(ir.ops, key=lambda o: (o.start_time, o.op_id)):
        t_comment = f"// @{format_duration(op.start_time)}"
        cond = op.params.get("cond")
        indent = "    " if cond else "  "
        if cond:
            out.append(f"  if ({cond}) {{")

        if op.kind in ("drive", "readout", "probe", "move") and op.waveform is not None and op.line_id:
            wf_var = f"wf_{op.op_id}"
            out.append(f"{indent}waveform {wf_var} = {_wf_expr(op.waveform)};")
            out.append(f"{indent}play({op.line_id}_frame, {wf_var});  {t_comment}")
        elif op.kind == "wait" and op.line_id:
            out.append(f"{indent}delay[{op.duration * 1e9:.6g}ns] {op.line_id}_frame;  {t_comment}")
        elif op.kind == "shift_phase" and op.line_id:
            phi = float(op.params.get("phase", 0.0))
            out.append(f"{indent}shift_phase({op.line_id}_frame, {phi:.8g});  {t_comment}")
        elif op.kind == "set_phase" and op.line_id:
            phi = float(op.params.get("phase", 0.0))
            out.append(f"{indent}set_phase({op.line_id}_frame, {phi:.8g});  {t_comment}")
        elif op.kind == "shift_frequency" and op.line_id:
            df = float(op.params.get("frequency_hz", 0.0))
            out.append(f"{indent}shift_frequency({op.line_id}_frame, {df:.6e});  {t_comment}")
        elif op.kind == "set_frequency" and op.line_id:
            f_hz = float(op.params.get("frequency_hz", 0.0))
            out.append(f"{indent}set_frequency({op.line_id}_frame, {f_hz:.6e});  {t_comment}")
        elif op.kind == "acquire" and op.line_id:
            reg = op.params.get("register", f"m_{op.op_id}")
            out.append(f"{indent}bit {reg} = capture_v2({op.line_id}_frame, {op.duration * 1e9:.6g}ns);  {t_comment}")
        elif op.kind == "sync":
            scope = ", ".join(f"{lid}_frame" for lid in op.params.get("line_ids", ()))
            out.append(f"{indent}barrier {scope};  {t_comment} (overhead={format_duration(op.duration)})")
        elif op.kind == "call":
            fn = op.params.get("name", "extern")
            out.append(f"{indent}// extern call {fn}({', '.join(op.params.get('args', ()))}) latency={format_duration(op.duration)}")

        if cond:
            out.append("  }")

    out.append("}")
    return "\n".join(out)
