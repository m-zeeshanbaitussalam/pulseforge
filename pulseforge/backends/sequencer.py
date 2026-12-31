"""Portable multi-controller sequencer JSON exporter & contract validator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import math

import numpy as np

if TYPE_CHECKING:
    from pulseforge.compiler import CompiledProgram


def export_sequencer_bundle(
    program: CompiledProgram,
    *,
    dt: float | None = None,
) -> dict[str, Any]:
    """Export a ``CompiledProgram`` into a controller-partitioned sequencer bundle."""
    system = program.system
    ir = program.ir

    controllers_out: dict[str, dict[str, Any]] = {}
    for ctrl in system.controllers:
        controllers_out[ctrl.id] = {
            "controller_id": ctrl.id,
            "sample_rate_hz": ctrl.sample_rate_hz,
            "timing_grid_s": ctrl.timing_grid_s,
            "max_amplitude": ctrl.max_amplitude,
            "max_waveform_memory_samples": ctrl.max_waveform_memory_samples,
            "instructions": [],
            "waveforms": {},
            "total_samples": 0,
        }

    sync_barriers: list[dict[str, Any]] = []
    branch_table: list[dict[str, Any]] = []

    for op in sorted(ir.ops, key=lambda o: (o.start_time, o.op_id)):
        if op.kind == "sync":
            sync_barriers.append(
                {
                    "op_id": op.op_id,
                    "start_time_s": op.start_time,
                    "end_time_s": op.end_time,
                    "duration_s": op.duration,
                    "line_ids": list(op.params.get("line_ids", ())),
                    "controller_ids": list(op.params.get("controller_ids", ())),
                }
            )
            continue

        if op.kind == "call":
            branch_table.append(
                {
                    "op_id": op.op_id,
                    "name": op.params.get("name", "extern"),
                    "start_time_s": op.start_time,
                    "end_time_s": op.end_time,
                    "depends_on": list(op.depends_on),
                    "budget_s": op.params.get("budget_s"),
                }
            )
            continue

        cid = op.controller_id
        if not cid or cid not in controllers_out:
            continue
        bucket = controllers_out[cid]
        ctrl_dt = dt if dt is not None else (1.0 / bucket["sample_rate_hz"])

        instr: dict[str, Any] = {
            "op_id": op.op_id,
            "kind": op.kind,
            "line_id": op.line_id,
            "start_sample": int(round(op.start_time / ctrl_dt)),
            "start_time_s": op.start_time,
            "duration_s": op.duration,
        }
        if "cond" in op.params:
            instr["cond"] = op.params["cond"]

        if op.waveform is not None:
            wf_id = f"wf_{op.op_id}"
            samples = op.waveform.sample(dt=ctrl_dt)
            bucket["waveforms"][wf_id] = {
                "kind": op.waveform.kind,
                "num_samples": int(samples.size),
                "peak_amplitude": float(np.max(np.abs(samples))) if samples.size else 0.0,
                "i": np.round(samples.real, 6).tolist(),
                "q": np.round(samples.imag, 6).tolist(),
            }
            bucket["total_samples"] += int(samples.size)
            instr["waveform_id"] = wf_id
            instr["num_samples"] = int(samples.size)
        elif op.kind in ("set_phase", "shift_phase"):
            instr["phase_rad"] = float(op.params.get("phase", 0.0))
        elif op.kind in ("set_frequency", "shift_frequency"):
            instr["frequency_hz"] = float(op.params.get("frequency_hz", 0.0))
        elif op.kind == "acquire":
            instr["register"] = op.params.get("register", f"m_{op.op_id}")

        bucket["instructions"].append(instr)

    # Filter out idle controllers to keep bundles clean
    active_ctrls = {k: v for k, v in controllers_out.items() if v["instructions"]}
    return {
        "schema": "pulseforge.sequencer.v1",
        "program": ir.name,
        "system": system.name,
        "duration_s": program.duration,
        "controllers": active_ctrls,
        "sync_barriers": sync_barriers,
        "branch_table": branch_table,
    }


def validate_sequencer_bundle(bundle: dict[str, Any]) -> list[str]:
    """Validate hardware contract invariants of an exported sequencer bundle.

    Returns a list of error strings (empty list == valid contract).
    """
    errors: list[str] = []
    if bundle.get("schema") != "pulseforge.sequencer.v1":
        errors.append(f"Unexpected schema {bundle.get('schema')!r}")

    for cid, cdata in bundle.get("controllers", {}).items():
        max_amp = float(cdata.get("max_amplitude", 1.0))
        max_mem = int(cdata.get("max_waveform_memory_samples", 1_000_000_000))
        if int(cdata.get("total_samples", 0)) > max_mem:
            errors.append(f"{cid}: waveform memory {cdata['total_samples']} exceeds limit {max_mem}")

        for wf_id, wf in cdata.get("waveforms", {}).items():
            peak = float(wf.get("peak_amplitude", 0.0))
            if peak > max_amp + 1e-9:
                errors.append(f"{cid}/{wf_id}: peak amplitude {peak:.5f} exceeds DAC limit {max_amp:.5f}")
            i_arr = wf.get("i", [])
            q_arr = wf.get("q", [])
            if len(i_arr) != len(q_arr):
                errors.append(f"{cid}/{wf_id}: I/Q length mismatch ({len(i_arr)} vs {len(q_arr)})")
            if any(not math.isfinite(x) for x in i_arr) or any(not math.isfinite(x) for x in q_arr):
                errors.append(f"{cid}/{wf_id}: non-finite DAC sample detected")

        # Check non-overlapping timed pulses per line
        last_end_by_line: dict[str, float] = {}
        for ins in sorted(cdata.get("instructions", []), key=lambda x: (x["start_time_s"], x["op_id"])):
            lid = ins.get("line_id")
            if not lid or ins["duration_s"] <= 0:
                continue
            prev_end = last_end_by_line.get(lid, 0.0)
            if ins["start_time_s"] < prev_end - 1e-12:
                errors.append(
                    f"{cid}/{lid}: op %{ins['op_id']} overlaps prior op "
                    f"({ins['start_time_s']:.3e} < {prev_end:.3e})"
                )
            last_end_by_line[lid] = max(prev_end, ins["start_time_s"] + ins["duration_s"])

    return errors
