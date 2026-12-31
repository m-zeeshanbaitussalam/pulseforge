"""FastAPI backend powering the offline PulseForge Studio web app."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import math
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import pulseforge as pf
from pulseforge.backends.sequencer import validate_sequencer_bundle
from pulseforge.cli import _run_surface_code_bench

STATIC_DIR = Path(__file__).resolve().parent / "static"

PRESETS: dict[str, dict[str, Any]] = {
    "rabi_pi": {
        "title": "Rabi π-Pulse",
        "system": "transmon_single",
        "mode": "single",
        "shape": "gaussian",
        "duration_ns": 32.0,
        "amplitude": 0.164,
        "sigma_ns": 8.0,
        "beta_ns": 0.0,
        "phase_deg": 0.0,
        "detuning_mhz": 0.0,
        "noise": False,
        "decoder_latency_ns": 320.0,
        "link_latency_ns": 140.0,
        "budget_ns": 700.0,
    },
    "drag_clean": {
        "title": "DRAG Leakage Suppression",
        "system": "transmon_single",
        "mode": "single",
        "shape": "drag",
        "duration_ns": 16.0,
        "amplitude": 0.328,
        "sigma_ns": 4.0,
        "beta_ns": -0.31,
        "phase_deg": 0.0,
        "detuning_mhz": 0.0,
        "noise": False,
        "decoder_latency_ns": 320.0,
        "link_latency_ns": 140.0,
        "budget_ns": 700.0,
    },
    "ramsey": {
        "title": "Ramsey Fringes (Detuned + T₂)",
        "system": "transmon_single",
        "mode": "ramsey",
        "shape": "drag",
        "duration_ns": 20.0,
        "amplitude": 0.131,
        "sigma_ns": 5.0,
        "beta_ns": -0.31,
        "phase_deg": 0.0,
        "detuning_mhz": 4.0,
        "noise": True,
        "wait_ns": 180.0,
        "decoder_latency_ns": 320.0,
        "link_latency_ns": 140.0,
        "budget_ns": 700.0,
    },
    "qec_pass": {
        "title": "QEC Surface-17 Feedback (Pass)",
        "system": "transmon_surface17",
        "mode": "qec_feedback",
        "shape": "drag",
        "duration_ns": 28.0,
        "amplitude": 0.188,
        "sigma_ns": 7.0,
        "beta_ns": -0.31,
        "phase_deg": 0.0,
        "detuning_mhz": 0.0,
        "noise": True,
        "decoder_latency_ns": 340.0,
        "link_latency_ns": 160.0,
        "budget_ns": 700.0,
    },
    "qec_violation": {
        "title": "QEC Feedback Deadline Violation",
        "system": "transmon_surface17",
        "mode": "qec_feedback",
        "shape": "drag",
        "duration_ns": 28.0,
        "amplitude": 0.188,
        "sigma_ns": 7.0,
        "beta_ns": -0.31,
        "phase_deg": 0.0,
        "detuning_mhz": 0.0,
        "noise": True,
        "decoder_latency_ns": 520.0,
        "link_latency_ns": 280.0,
        "budget_ns": 600.0,
    },
    "zz_pair": {
        "title": "2-Qubit ZZ Crosstalk",
        "system": "transmon_pair_zz",
        "mode": "pair",
        "shape": "drag",
        "duration_ns": 28.0,
        "amplitude": 0.188,
        "sigma_ns": 7.0,
        "beta_ns": -0.31,
        "phase_deg": 0.0,
        "detuning_mhz": 0.0,
        "noise": False,
        "wait_ns": 120.0,
        "decoder_latency_ns": 320.0,
        "link_latency_ns": 140.0,
        "budget_ns": 700.0,
    },
    "rydberg": {
        "title": "Neutral-Atom Rydberg Blockade",
        "system": "neutral_atom_rydberg",
        "mode": "pair",
        "shape": "gaussian",
        "duration_ns": 60.0,
        "amplitude": 0.42,
        "sigma_ns": 16.0,
        "beta_ns": 0.0,
        "phase_deg": 0.0,
        "detuning_mhz": 0.0,
        "noise": False,
        "wait_ns": 40.0,
        "decoder_latency_ns": 320.0,
        "link_latency_ns": 140.0,
        "budget_ns": 700.0,
    },
}


class RunRequest(BaseModel):
    system: str = "transmon_single"
    mode: str = "single"  # "single", "ramsey", "qec_feedback", "pair"
    shape: str = "gaussian"
    duration_ns: float = Field(default=32.0, gt=0.5, le=2000.0)
    amplitude: float = Field(default=0.164, ge=-1.0, le=1.0)
    sigma_ns: float = Field(default=8.0, gt=0.1, le=500.0)
    beta_ns: float = Field(default=0.0, ge=-5.0, le=5.0)
    phase_deg: float = Field(default=0.0, ge=-720.0, le=720.0)
    detuning_mhz: float = Field(default=0.0, ge=-100.0, le=100.0)
    wait_ns: float = Field(default=120.0, ge=0.0, le=2000.0)
    noise: bool = False
    decoder_latency_ns: float = Field(default=320.0, ge=0.0, le=5000.0)
    link_latency_ns: float = Field(default=140.0, ge=0.0, le=5000.0)
    budget_ns: float = Field(default=700.0, gt=0.0, le=10000.0)
    custom_samples_i: list[float] | None = None
    custom_samples_q: list[float] | None = None
    include_shots: bool = True
    schedule_mode: str = "asap"


class GrapeRequest(BaseModel):
    system: str = "transmon_single"
    gate: str = "X"
    duration_ns: float = Field(default=28.0, gt=2.0, le=200.0)
    num_slices: int = Field(default=28, ge=6, le=96)
    max_amplitude: float = Field(default=0.65, gt=0.05, le=1.0)
    iterations: int = Field(default=220, ge=20, le=600)
    smoothness: float = Field(default=0.02, ge=0.0, le=0.5)


class BenchRequest(BaseModel):
    distances: list[int] = Field(default_factory=lambda: [3, 7, 15, 21, 31])


def _make_waveform(req: RunRequest) -> pf.Waveform:
    dur = req.duration_ns * pf.ns
    if req.shape == "custom_samples" and req.custom_samples_i and req.custom_samples_q:
        n = min(len(req.custom_samples_i), len(req.custom_samples_q))
        arr = [req.custom_samples_i[i] + 1j * req.custom_samples_q[i] for i in range(n)]
        return pf.custom_samples(dur, arr)

    sig = min(req.sigma_ns * pf.ns, dur * 0.45)
    amp = req.amplitude
    k = req.shape.lower()
    if k == "gaussian":
        return pf.gaussian(dur, amp, sig, zero_ends=False)
    if k == "drag":
        return pf.drag(dur, amp, sig, req.beta_ns * pf.ns, zero_ends=False)
    if k == "gaussian_square":
        rise = min(dur * 0.25, max(sig * 1.5, 1.0 * pf.ns))
        return pf.gaussian_square(dur, amp, sig, rise)
    if k == "square":
        return pf.square(dur, amp)
    if k == "cosine":
        return pf.cosine(dur, amp)
    if k == "blackman":
        return pf.blackman(dur, amp)
    if k == "tanh_ramp":
        return pf.tanh_ramp(dur, amp, min(dur * 0.25, max(sig, 1.0 * pf.ns)))
    if k == "chirp":
        return pf.chirp(dur, amp, -25.0 * pf.MHz, 25.0 * pf.MHz)
    raise HTTPException(status_code=400, detail=f"Unsupported waveform shape: {req.shape}")


def _build_kernel_and_sim(req: RunRequest) -> dict[str, Any]:
    if req.system not in pf.list_systems():
        raise HTTPException(status_code=404, detail=f"Unknown system {req.system!r}")
    sys_obj = pf.quantum_system(req.system)
    wf = _make_waveform(req)
    phase_rad = req.phase_deg * pf.deg
    detune_hz = req.detuning_mhz * pf.MHz

    if req.mode == "ramsey":
        q0 = sys_obj.qudits[0]

        @pf.kernel(name="ramsey_sequence")
        def ramsey(q):
            dl = pf.get_drive_line(q)
            if detune_hz != 0.0:
                pf.shift_frequency(dl, detune_hz)
            if phase_rad != 0.0:
                pf.shift_phase(dl, phase_rad)
            pf.drive(dl, wf, label="pi/2 #1")
            pf.wait(dl, req.wait_ns * pf.ns, label="free_evolution")
            pf.drive(dl, wf, label="pi/2 #2")

        prog = ramsey.lower(q0, schedule_mode=req.schedule_mode)
        sim_res = pf.simulate(prog, qudits=[q0], noise=req.noise)
        sim_qudits = [q0]

    elif req.mode == "qec_feedback":
        anc = sys_obj.ancilla_qudits[0] if sys_obj.ancilla_qudits else sys_obj.qudits[0]
        data = sys_obj.data_qudits[0]
        wf_ro = pf.gaussian_square(duration=260 * pf.ns, amplitude=0.14, sigma=12 * pf.ns, rise=24 * pf.ns)

        @pf.kernel(name="qec_syndrome_feedback")
        def qec_fb(a_q, d_q):
            d_anc = pf.get_drive_line(a_q)
            r_anc = pf.get_readout_line(a_q)
            d_data = pf.get_drive_line(d_q)
            if phase_rad != 0.0:
                pf.shift_phase(d_anc, phase_rad)
            pf.drive(d_anc, wf, label="syndrome_prep")
            pf.sync(a_q, d_q)
            pf.readout(r_anc, wf_ro, label="resonator_drive")
            m = pf.acquire(r_anc, duration=260 * pf.ns, register="syndrome_0")
            corr = pf.call(
                "nvqlink_decoder",
                m,
                latency_s=req.decoder_latency_ns * pf.ns,
                link_latency_s=req.link_latency_ns * pf.ns,
                budget_s=req.budget_ns * pf.ns,
            )
            with pf.when(corr):
                pf.drive(d_data, wf, label="recovery_X")

        prog = qec_fb.lower(anc, data, schedule_mode=req.schedule_mode)
        # Simulate the active ancilla prep cleanly (dense sim fast path)
        sim_res = pf.simulate(prog, qudits=[anc], noise=req.noise)
        sim_qudits = [anc]

    elif req.mode == "pair" and len(sys_obj.qudits) >= 2:
        q0, q1 = sys_obj.qudits[0], sys_obj.qudits[1]

        @pf.kernel(name="two_qudit_coupled")
        def pair_k(qa, qb):
            dla = pf.get_drive_line(qa)
            dlb = pf.get_drive_line(qb)
            if phase_rad != 0.0:
                pf.shift_phase(dla, phase_rad)
            if detune_hz != 0.0:
                pf.shift_frequency(dla, detune_hz)
            if sys_obj.modality == "neutral_atom":
                pf.drive(dla, wf, label="global_rydberg_0")
                pf.drive(dlb, wf, label="global_rydberg_1")
            else:
                pf.drive(dla, wf, label="control_drive")
                pf.drive(dlb, wf, label="target_drive")
            if req.wait_ns > 0:
                pf.wait(dla, req.wait_ns * pf.ns, label="entangle_wait")
                pf.wait(dlb, req.wait_ns * pf.ns, label="entangle_wait")

        prog = pair_k.lower(q0, q1, schedule_mode=req.schedule_mode)
        sim_res = pf.simulate(prog, qudits=[q0, q1], noise=req.noise)
        sim_qudits = [q0, q1]

    else:
        q0 = sys_obj.qudits[0]

        @pf.kernel(name="single_qudit_pulse")
        def single_k(q):
            dl = pf.get_drive_line(q)
            if detune_hz != 0.0:
                pf.shift_frequency(dl, detune_hz)
            if phase_rad != 0.0:
                pf.shift_phase(dl, phase_rad)
            pf.drive(dl, wf, label="primary_pulse")

        prog = single_k.lower(q0, schedule_mode=req.schedule_mode)
        sim_res = pf.simulate(prog, qudits=[q0], noise=req.noise)
        sim_qudits = [q0]

    seq_bundle = prog.to_sequencer()
    seq_errors = validate_sequencer_bundle(seq_bundle)
    shots = None
    if req.include_shots:
        shots = sim_res.sample_shots(
            num_shots=512,
            qudit=sim_qudits[0],
            include_iq=True,
            seed=42,
        )

    bw_mhz = wf.occupied_bandwidth_hz() / 1e6
    peak = wf.peak_amplitude()
    area = wf.area()

    return {
        "compiled": prog.to_dict(preview_samples=96),
        "simulation": sim_res.to_dict(max_points=220),
        "shots": shots,
        "waveform_metrics": {
            "shape": wf.kind,
            "duration_ns": round(wf.duration * 1e9, 4),
            "peak_amplitude": round(peak, 5),
            "rms_amplitude": round(wf.rms_amplitude(), 5),
            "area_re_rad": round(area.real * 1e9, 5),
            "area_im_rad": round(area.imag * 1e9, 5),
            "bandwidth_99_mhz": round(bw_mhz, 2),
        },
        "exports": {
            "ir_text": prog.ir_text(max_ops=120),
            "openpulse": prog.to_openpulse(),
            "q1asm": prog.to_hardware_asm("q1asm"),
            "seqc": prog.to_hardware_asm("seqc"),
            "sequencer_valid": len(seq_errors) == 0,
            "sequencer_errors": seq_errors,
        },
    }


def create_app() -> FastAPI:
    app = FastAPI(title="PulseForge Studio", version=pf.__version__)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=500, detail="Studio static assets missing.")
        return FileResponse(str(idx))

    @app.get("/api/meta")
    def get_meta():
        return {
            "version": pf.__version__,
            "systems": [pf.quantum_system(name).summary() for name in pf.list_systems()],
            "presets": PRESETS,
            "waveforms": [
                "gaussian",
                "drag",
                "gaussian_square",
                "square",
                "cosine",
                "blackman",
                "tanh_ramp",
                "chirp",
            ],
        }

    @app.post("/api/run")
    def run_experiment(req: RunRequest):
        t0 = time.perf_counter()
        result = _build_kernel_and_sim(req)
        result["server_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result

    @app.post("/api/grape")
    def run_grape(req: GrapeRequest):
        if req.system not in pf.list_systems():
            raise HTTPException(status_code=404, detail=f"Unknown system {req.system!r}")
        sys_obj = pf.quantum_system(req.system)
        q0 = sys_obj.qudits[0]
        t0 = time.perf_counter()
        res = pf.optimize_gate_grape(
            q0,
            req.gate,
            duration_s=req.duration_ns * pf.ns,
            num_slices=req.num_slices,
            max_amplitude=req.max_amplitude,
            iterations=req.iterations,
            smoothness=req.smoothness,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        # Also simulate the synthesized pulse through the full physics engine!
        sim_res = pf.simulate(res.to_kernel(), q0, noise=False)
        data = res.to_dict()
        data["elapsed_ms"] = elapsed_ms
        data["verified_populations"] = [round(p, 5) for p in sim_res.level_populations(q0)]
        data["verified_leakage"] = round(sim_res.leakage(q0), 6)
        data["python_snippet"] = (
            f"import pulseforge as pf\n\n"
            f"sys = pf.quantum_system({req.system!r})\n"
            f"q0 = sys.qudits[0]\n"
            f"res = pf.optimize_gate_grape(\n"
            f"    q0, {req.gate!r},\n"
            f"    duration_s={req.duration_ns} * pf.ns,\n"
            f"    num_slices={req.num_slices},\n"
            f"    max_amplitude={req.max_amplitude},\n"
            f"    smoothness={req.smoothness},\n"
            f")\n"
            f"print(f'fidelity={{res.fidelity:.6f}} leakage={{res.leakage:.6f}}')\n"
        )
        return data

    @app.post("/api/bench")
    def run_bench(req: BenchRequest):
        rows = []
        for d in req.distances:
            if d < 3 or d % 2 == 0 or d > 35:
                raise HTTPException(status_code=400, detail=f"Distance must be odd in [3, 35], got {d}")
            rows.append(_run_surface_code_bench(d))
        return {"results": rows}

    return app


app = create_app()


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    print(f"PulseForge Studio running at http://{host}:{port}  (100% offline, zero CDN)")
    uvicorn.run(app, host=host, port=port, log_level="info")
