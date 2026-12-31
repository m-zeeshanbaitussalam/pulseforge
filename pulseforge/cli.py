"""Command-line interface for PulseForge (compile, simulate, optimize, bench, export, studio)."""

from __future__ import annotations

import argparse
import json
import sys
import time

import pulseforge as pf
from pulseforge.backends.sequencer import validate_sequencer_bundle


def _build_demo_rabi(system_name: str, amplitude: float, duration_ns: float, beta_ns: float):
    sys_obj = pf.quantum_system(system_name)
    q0 = sys_obj.qudits[0]

    @pf.kernel
    def demo_pulse(q):
        dur = duration_ns * pf.ns
        if beta_ns != 0.0:
            wf = pf.drag(duration=dur, amplitude=amplitude, sigma=dur / 4.0, beta=beta_ns * pf.ns)
        else:
            wf = pf.gaussian(duration=dur, amplitude=amplitude, sigma=dur / 4.0)
        pf.drive(pf.get_drive_line(q), wf)

    return sys_obj, q0, demo_pulse


def _run_surface_code_bench(distance: int) -> dict:
    t_gen0 = time.perf_counter()
    sys_obj = pf.surface_code(distance)
    t_gen = time.perf_counter() - t_gen0

    ancillas = sys_obj.ancilla_qudits
    data = sys_obj.data_qudits
    wf_x = pf.drag(duration=28 * pf.ns, amplitude=0.18, sigma=7 * pf.ns, beta=-0.31 * pf.ns)
    wf_cz = pf.gaussian_square(duration=40 * pf.ns, amplitude=0.22, sigma=6 * pf.ns, rise=10 * pf.ns)
    wf_ro = pf.gaussian_square(duration=300 * pf.ns, amplitude=0.12, sigma=12 * pf.ns, rise=24 * pf.ns)

    # Pre-index coupler lines per ancilla (4 nearest-neighbor layers per stabilizer round).
    cpl_by_anc: dict[str, list[pf.LineRef]] = {}
    for cp in sys_obj.couplings:
        if cp.coupling_line_id:
            cpl_by_anc.setdefault(cp.qudit_a, []).append(pf.LineRef(sys_obj, cp.coupling_line_id))

    @pf.kernel
    def syndrome_cycle(data_q, anc_q):
        for q in anc_q:
            pf.drive(pf.get_drive_line(q), wf_x)
        # Full 4-layer entangling stabilizer schedule across coupling lines
        for layer in range(4):
            for q in anc_q:
                cpls = cpl_by_anc.get(q.id, ())
                if layer < len(cpls):
                    pf.drive(cpls[layer], wf_cz)
        for q in anc_q:
            pf.drive(pf.get_drive_line(q), wf_x)
        pf.sync(*anc_q)
        meas = []
        for q in anc_q:
            rl = pf.get_readout_line(q)
            pf.readout(rl, wf_ro)
            meas.append(pf.acquire(rl, duration=300 * pf.ns, register=f"s_{q.id}"))
        corr = pf.call(
            "nvqlink_mwpm_decoder",
            *meas,
            latency_s=sys_obj.decoder_latency_s,
            link_latency_s=180 * pf.ns,
            budget_s=1.2 * pf.us,
        )
        with pf.when(corr):
            for q in data_q[: min(8, len(data_q))]:
                pf.drive(pf.get_drive_line(q), wf_x)

    compiled = syndrome_cycle.lower(data, ancillas)
    return {
        "distance": distance,
        "qudits": len(sys_obj.qudits_spec),
        "data_qubits": len(data),
        "ancilla_readouts": len(ancillas),
        "controllers": len(sys_obj.controllers),
        "ir_ops": len(compiled.ops),
        "cycle_duration": compiled.duration_str,
        "system_gen_ms": round(t_gen * 1000.0, 2),
        "compile_ms": round(compiled.compile_time_s * 1000.0, 2),
        "latency_passed": compiled.latency_report.passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pulseforge", description="PulseForge quantum pulse control CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-systems", help="List built-in quantum systems")

    p_sim = sub.add_parser("simulate", help="Compile & simulate a Gaussian/DRAG Rabi pulse")
    p_sim.add_argument("--system", default="transmon_surface17")
    p_sim.add_argument("--amp", type=float, default=0.16)
    p_sim.add_argument("--duration-ns", type=float, default=32.0)
    p_sim.add_argument("--beta-ns", type=float, default=0.0)
    p_sim.add_argument("--noise", action="store_true")

    p_opt = sub.add_parser("optimize", help="Synthesize a gate using analytical GRAPE")
    p_opt.add_argument("--system", default="transmon_single")
    p_opt.add_argument("--gate", default="X")
    p_opt.add_argument("--duration-ns", type=float, default=28.0)
    p_opt.add_argument("--slices", type=int, default=28)
    p_opt.add_argument("--iters", type=int, default=220)

    p_exp = sub.add_parser("export", help="Export a compiled pulse to OpenPulse, IR, Q1ASM, SeqC, or Sequencer JSON")
    p_exp.add_argument("--system", default="transmon_single")
    p_exp.add_argument("--format", choices=["ir", "openpulse", "q1asm", "seqc", "sequencer"], default="openpulse")
    p_exp.add_argument("--amp", type=float, default=0.16)
    p_exp.add_argument("--duration-ns", type=float, default=32.0)

    p_bench = sub.add_parser("bench", help="Benchmark surface-code cycle compilation speed")
    p_bench.add_argument("--distance", type=int, default=31)

    p_studio = sub.add_parser("studio", help="Launch the offline interactive Pulse Studio web app")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)

    if args.cmd == "list-systems":
        for name in pf.list_systems():
            s = pf.quantum_system(name).summary()
            print(f"{name:<22s} modality={s['modality']:<13s} qudits={s['num_qudits']:<4d} controllers={s['num_controllers']}")
        return 0

    if args.cmd == "simulate":
        sys_obj, q0, k = _build_demo_rabi(args.system, args.amp, args.duration_ns, args.beta_ns)
        prog = k.lower(q0)
        res = pf.simulate(prog, noise=args.noise)
        print(prog.summary())
        print(f"populations: {[round(p, 4) for p in res.level_populations(q0)]}")
        print(f"leakage:     {res.leakage(q0):.6f}")
        print(f"purity:      {res.purity():.6f}")
        print(f"bloch:       {[round(x, 4) for x in res.bloch_vector(q0)]}")
        return 0

    if args.cmd == "optimize":
        sys_obj = pf.quantum_system(args.system)
        q0 = sys_obj.qudits[0]
        res = pf.optimize_gate_grape(q0, args.gate, duration_s=args.duration_ns * pf.ns, num_slices=args.slices, iterations=args.iters)
        print(f"GRAPE @{args.gate} on {args.system}/{q0.id}: fidelity={res.fidelity:.6f} leakage={res.leakage:.6f} iters={res.iterations} bw={res.waveform.occupied_bandwidth_hz()/1e6:.1f} MHz")
        return 0

    if args.cmd == "export":
        _, q0, k = _build_demo_rabi(args.system, args.amp, args.duration_ns, 0.0)
        prog = k.lower(q0)
        if args.format == "ir":
            print(prog.ir_text())
        elif args.format == "openpulse":
            print(prog.to_openpulse())
        elif args.format in ("q1asm", "seqc"):
            print(prog.to_hardware_asm(style=args.format))
        else:
            bundle = prog.to_sequencer()
            errs = validate_sequencer_bundle(bundle)
            print(json.dumps({"valid": not errs, "errors": errs, "bundle": bundle}, indent=2))
        return 0

    if args.cmd == "bench":
        report = _run_surface_code_bench(args.distance)
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "studio":
        from pulseforge.studio.server import run_studio

        run_studio(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
