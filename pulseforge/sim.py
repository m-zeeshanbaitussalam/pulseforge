"""Pure-NumPy quantum pulse physics engine (unitary & open-system Lindblad).

Features:
- Multi-level qudits (e.g. 3-level transmons with anharmonicity leakage)
- Coupled systems: ZZ crosstalk, XY exchange, cat-qubit dispersive shift,
  and neutral-atom Rydberg C6/r^6 blockade
- Exact eigendecomposition propagator (``eigh``) for unitary evolution
- Adaptive-substep RK4 Lindblad master equation for ``T1``, ``T2*``/``T_phi``,
  and finite thermal excitation ``n_th``
- Virtual-Z frame tracking & carrier frequency offsets
- Bloch sphere trajectories, leakage metrics, state fidelity, and noisy IQ shots
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math

import numpy as np

from pulseforge.compiler import CompiledProgram, compile_ir
from pulseforge.dsl import PulseKernel
from pulseforge.system import QuantumSystem, QuditRef, QuditSpec
from pulseforge.units import TWO_PI


def _destroy(dim: int) -> np.ndarray:
    a = np.zeros((dim, dim), dtype=np.complex128)
    for j in range(dim - 1):
        a[j, j + 1] = math.sqrt(j + 1)
    return a


def _embed_op(op: np.ndarray, idx: int, dims: list[int]) -> np.ndarray:
    result = np.array([[1.0]], dtype=np.complex128)
    for i, d in enumerate(dims):
        result = np.kron(result, op if i == idx else np.eye(d, dtype=np.complex128))
    return result


def _partial_trace(rho: np.ndarray, keep_idx: int, dims: list[int]) -> np.ndarray:
    """Trace out every subsystem except ``keep_idx``."""
    n = len(dims)
    if n == 1:
        return rho
    reshaped = rho.reshape(*dims, *dims)
    # Build einsum indices: trace all axes != keep_idx
    ket_axes = list(range(n))
    bra_axes = [n + i for i in range(n)]
    for i in range(n):
        if i != keep_idx:
            bra_axes[i] = ket_axes[i]
    out_axes = [ket_axes[keep_idx], bra_axes[keep_idx]]
    return np.einsum(reshaped, ket_axes + bra_axes, out_axes)


def _bloch_from_reduced(rho_q: np.ndarray) -> np.ndarray:
    """Extract Bloch vector ``(x, y, z)`` of the computational ``{|0>, |1>}`` subspace."""
    r00 = float(rho_q[0, 0].real)
    r11 = float(rho_q[1, 1].real)
    r01 = rho_q[0, 1]
    # sigma_x = |0><1| + |1><0| -> Tr(rho sigma_x) = 2 Re(rho_01)
    # sigma_y = -i|0><1| + i|1><0| -> Tr(rho sigma_y) = 2 Im(rho_01)
    # Wait: check Tr(|+i><+i| sigma_y) where |+i> = (|0> + i|1>)/sqrt(2):
    # rho_01 = -i/2 -> -2 Im(rho_01) = +1! Good catch verifying sign!
    x = 2.0 * float(r01.real)
    y = -2.0 * float(r01.imag)
    z = r00 - r11
    return np.array([x, y, z], dtype=np.float64)


@dataclass
class SimulationResult:
    """Full physics output from simulating a compiled pulse program."""

    system_name: str
    kernel_name: str
    qudit_ids: list[str]
    dims: list[int]
    time_s: np.ndarray
    final_density_matrix: np.ndarray
    final_statevector: np.ndarray | None
    populations_by_qudit: dict[str, np.ndarray]
    population_history: dict[str, np.ndarray]
    bloch_history: dict[str, np.ndarray]
    waveform_traces: dict[str, dict[str, np.ndarray]]
    noisy: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def _resolve_id(self, qudit: QuditRef | str) -> str:
        return qudit.id if isinstance(qudit, QuditRef) else qudit

    def level_populations(self, qudit: QuditRef | str | None = None) -> list[float]:
        """Return final populations ``[P(|0>), P(|1>), ...]`` for ``qudit``."""
        qid = self.qudit_ids[0] if qudit is None else self._resolve_id(qudit)
        return [float(x) for x in self.populations_by_qudit[qid]]

    def leakage(self, qudit: QuditRef | str | None = None) -> float:
        """Population outside the computational ``{|0>, |1>}`` subspace."""
        pops = self.level_populations(qudit)
        return float(sum(pops[2:])) if len(pops) > 2 else 0.0

    def bloch_vector(self, qudit: QuditRef | str | None = None) -> np.ndarray:
        qid = self.qudit_ids[0] if qudit is None else self._resolve_id(qudit)
        return self.bloch_history[qid][-1].copy()

    def fidelity(self, target_state: np.ndarray) -> float:
        """State fidelity ``<psi|rho|psi>`` (or ``|<psi|phi>|^2`` for pure states)."""
        psi = np.asarray(target_state, dtype=np.complex128).reshape(-1)
        norm = np.linalg.norm(psi)
        if norm == 0:
            raise ValueError("target_state must be non-zero")
        psi = psi / norm
        return float(max(0.0, min(1.0, (psi.conj() @ self.final_density_matrix @ psi).real)))

    def purity(self) -> float:
        """State purity ``Tr(rho^2)`` (1.0 for pure states, < 1 under decoherence)."""
        return float(np.real(np.trace(self.final_density_matrix @ self.final_density_matrix)))

    def sample_shots(
        self,
        num_shots: int = 1024,
        *,
        qudit: QuditRef | str | None = None,
        error_01: float = 0.015,
        error_10: float = 0.025,
        seed: int = 42,
        include_iq: bool = False,
    ) -> dict[str, Any]:
        """Sample measurement bitstrings with asymmetric readout confusion errors."""
        rng = np.random.default_rng(seed)
        if qudit is not None or len(self.qudit_ids) == 1:
            qid = self.qudit_ids[0] if qudit is None else self._resolve_id(qudit)
            probs = np.clip(self.populations_by_qudit[qid], 0.0, 1.0)
            probs = probs / probs.sum()
            outcomes = rng.choice(len(probs), size=num_shots, p=probs)
            # Apply binary confusion matrix on computational states 0/1
            if error_01 > 0 or error_10 > 0:
                u = rng.random(num_shots)
                flip_0 = (outcomes == 0) & (u < error_01)
                flip_1 = (outcomes == 1) & (u < error_10)
                outcomes = outcomes.copy()
                outcomes[flip_0] = 1
                outcomes[flip_1] = 0
            counts: dict[str, int] = {}
            for k in range(len(probs)):
                c = int(np.sum(outcomes == k))
                if c > 0:
                    counts[str(k)] = c
            out: dict[str, Any] = {"counts": counts, "num_shots": num_shots, "qudit": qid}
            if include_iq:
                # Realistic separated Gaussian IQ blobs in arbitrary ADC units
                centers = {0: (-1.0, 0.25), 1: (1.0, -0.25), 2: (0.0, 1.35)}
                iq_i = np.empty(num_shots, dtype=np.float64)
                iq_q = np.empty(num_shots, dtype=np.float64)
                for idx_s, label in enumerate(outcomes):
                    cx, cy = centers.get(int(label), (0.0, 1.8))
                    iq_i[idx_s] = rng.normal(cx, 0.32)
                    iq_q[idx_s] = rng.normal(cy, 0.32)
                out["iq"] = {
                    "i": np.round(iq_i, 4).tolist(),
                    "q": np.round(iq_q, 4).tolist(),
                    "labels": outcomes.astype(int).tolist(),
                }
            return out

        # Multi-qudit joint sampling from diagonal of rho
        probs = np.clip(np.real(np.diag(self.final_density_matrix)), 0.0, 1.0)
        probs = probs / probs.sum()
        flat_outcomes = rng.choice(len(probs), size=num_shots, p=probs)
        counts = {}
        for idx_flat in flat_outcomes:
            # Decode mixed-radix digit string
            digits = []
            rem = int(idx_flat)
            for d in reversed(self.dims):
                digits.append(str(rem % d))
                rem //= d
            key = "".join(reversed(digits))
            counts[key] = counts.get(key, 0) + 1
        return {"counts": dict(sorted(counts.items())), "num_shots": num_shots, "qudits": list(self.qudit_ids)}

    def to_dict(self, *, max_points: int = 240) -> dict[str, Any]:
        """Serialize simulation results for the Studio UI or JSON storage."""
        n = len(self.time_s)
        stride = max(1, math.ceil(n / max_points)) if n > max_points else 1
        idx = list(range(0, n, stride))
        if idx and idx[-1] != n - 1:
            idx.append(n - 1)

        return {
            "system_name": self.system_name,
            "kernel_name": self.kernel_name,
            "qudit_ids": self.qudit_ids,
            "dims": self.dims,
            "noisy": self.noisy,
            "purity": round(self.purity(), 6),
            "time_ns": np.round(self.time_s[idx] * 1e9, 4).tolist(),
            "final_populations": {q: [round(float(x), 6) for x in p] for q, p in self.populations_by_qudit.items()},
            "leakage": {q: round(self.leakage(q), 6) for q in self.qudit_ids},
            "population_history": {
                q: np.round(hist[idx], 6).tolist() for q, hist in self.population_history.items()
            },
            "bloch_history": {
                q: np.round(bh[idx], 5).tolist() for q, bh in self.bloch_history.items()
            },
            "waveforms": {
                lid: {
                    "i": np.round(tr["i"][idx[:-1]] if len(tr["i"]) == n - 1 else tr["i"][: len(idx) - 1], 6).tolist()
                    if n > 1
                    else [],
                    "q": np.round(tr["q"][idx[:-1]] if len(tr["q"]) == n - 1 else tr["q"][: len(idx) - 1], 6).tolist()
                    if n > 1
                    else [],
                }
                for lid, tr in self.waveform_traces.items()
            },
            "metadata": self.metadata,
        }


def _cond_active(cond_expr: str | None, classical_inputs: dict[str, int] | None) -> bool:
    if cond_expr is None:
        return True
    if not classical_inputs:
        return False
    if cond_expr.startswith("!"):
        key = cond_expr[1:]
        return not bool(classical_inputs.get(key, 0))
    return bool(classical_inputs.get(cond_expr, 0))


def _build_collapse_ops(q_specs: list[QuditSpec], dims: list[int], a_ops: list[np.ndarray]) -> list[np.ndarray]:
    """Construct Lindblad collapse operators for T1, thermal excitation, and pure dephasing."""
    c_ops: list[np.ndarray] = []
    for i, qs in enumerate(q_specs):
        a = a_ops[i]
        n_op = a.conj().T @ a
        if math.isfinite(qs.t1_s) and qs.t1_s > 0:
            gamma1 = 1.0 / qs.t1_s
            n_th = max(0.0, float(qs.thermal_population))
            c_ops.append(math.sqrt(gamma1 * (1.0 + n_th)) * a)
            if n_th > 0:
                c_ops.append(math.sqrt(gamma1 * n_th) * a.conj().T)
        t_phi = qs.t_phi_s
        if math.isfinite(t_phi) and t_phi > 0:
            gamma_phi = 1.0 / t_phi
            # L = sqrt(2 * gamma_phi) * n damps rho_01 at rate gamma_phi = 1 / T_phi
            c_ops.append(math.sqrt(2.0 * gamma_phi) * n_op)
    return c_ops


def _lindblad_rhs(
    rho: np.ndarray,
    H: np.ndarray,
    c_ops: list[np.ndarray],
    c_dag_c_half: list[np.ndarray],
) -> np.ndarray:
    drho = -1j * (H @ rho - rho @ H)
    for L, Ldc_half in zip(c_ops, c_dag_c_half):
        drho += L @ rho @ L.conj().T - Ldc_half @ rho - rho @ Ldc_half
    return drho


def simulate(
    program: CompiledProgram | PulseKernel,
    *args: Any,
    qudits: list[QuditRef | str] | None = None,
    dt: float | None = None,
    noise: bool = False,
    initial_state: np.ndarray | None = None,
    classical_inputs: dict[str, int] | None = None,
    frame_frequencies_hz: dict[str, float] | None = None,
    max_hilbert_dim: int = 64,
    **kwargs: Any,
) -> SimulationResult:
    """Simulate a ``CompiledProgram`` or ``@pulse_kernel`` on CPU using pure NumPy."""
    if isinstance(program, PulseKernel):
        compiled = program.lower(*args, **kwargs)
    else:
        compiled = program

    system: QuantumSystem = compiled.system
    ir = compiled.ir

    # Determine which qudits participate in the simulation.
    if qudits is not None:
        q_ids = [q.id if isinstance(q, QuditRef) else q for q in qudits]
    else:
        touched: list[str] = []
        for op in ir.ops:
            for qid in op.qudit_ids:
                if qid not in touched and qid in system.qudit_map:
                    touched.append(qid)
        if not touched:
            touched = [system.qudits_spec[0].id]
        q_ids = touched

    q_specs = [system.qudit_map[qid] for qid in q_ids]
    dims = [qs.levels for qs in q_specs]
    total_dim = 1
    for d in dims:
        total_dim *= d
    if total_dim > max_hilbert_dim:
        raise ValueError(
            f"Dense simulation Hilbert dimension {total_dim} exceeds max_hilbert_dim={max_hilbert_dim}. "
            "Pass a smaller qudits=[...] subset or raise max_hilbert_dim."
        )

    idx_map = {qid: i for i, qid in enumerate(q_ids)}
    a_ops = [_embed_op(_destroy(d), i, dims) for i, d in enumerate(dims)]
    adag_ops = [a.conj().T for a in a_ops]
    n_ops = [adag @ a for adag, a in zip(adag_ops, a_ops)]

    # Build static rotating-frame Hamiltonian H0 (in rad/s).
    H0 = np.zeros((total_dim, total_dim), dtype=np.complex128)
    for i, qs in enumerate(q_specs):
        f_frame = frame_frequencies_hz.get(qs.id, qs.frequency_hz) if frame_frequencies_hz else qs.frequency_hz
        detuning = TWO_PI * (qs.frequency_hz - f_frame)
        if abs(detuning) > 0:
            H0 += detuning * n_ops[i]
        alpha = qs.anharmonicity_rad_s
        if abs(alpha) > 0 and qs.levels >= 3:
            H0 += 0.5 * alpha * (n_ops[i] @ (n_ops[i] - np.eye(total_dim)))

    # Add pairwise couplings among simulated qudits.
    for cp in system.couplings:
        if cp.qudit_a in idx_map and cp.qudit_b in idx_map:
            ia = idx_map[cp.qudit_a]
            ib = idx_map[cp.qudit_b]
            rate = TWO_PI * cp.strength_hz
            if cp.kind in ("zz", "dispersive", "rydberg"):
                H0 += rate * (n_ops[ia] @ n_ops[ib])
            elif cp.kind == "xy":
                H0 += rate * (adag_ops[ia] @ a_ops[ib] + a_ops[ia] @ adag_ops[ib])

    # Time grid selection: align exactly with ZOH custom_samples slices when present.
    total_dur = compiled.duration
    if total_dur <= 0:
        n_steps = 0
        step_dt = 1.0e-9
    else:
        if dt is None:
            drive_ops = [
                op for op in ir.ops
                if op.kind == "drive" and op.waveform is not None and op.duration > 0
            ]
            if (
                len(drive_ops) == 1
                and drive_ops[0].waveform is not None
                and drive_ops[0].waveform.kind == "custom_samples"
                and drive_ops[0].start_time == 0.0
                and abs(drive_ops[0].duration - total_dur) < 1e-15
            ):
                count = int(drive_ops[0].waveform.params.get("count", 1))
                n_steps = max(1, count)
                step_dt = total_dur / n_steps
            else:
                base_dt = min(0.5e-9, total_dur / 64.0)
                step_dt = max(base_dt, total_dur / 800.0)
                n_steps = max(1, int(math.ceil(total_dur / step_dt)))
                step_dt = total_dur / n_steps
        else:
            step_dt = float(dt)
            n_steps = max(1, int(math.ceil(total_dur / step_dt)))
            step_dt = total_dur / n_steps

    # Pre-sample drive line envelopes + virtual-Z frames across the grid.
    drive_lines = sorted(
        {
            op.line_id
            for op in ir.ops
            if op.kind == "drive" and op.line_id is not None and op.waveform is not None
        }
    )
    envelopes: dict[str, np.ndarray] = {lid: np.zeros(n_steps, dtype=np.complex128) for lid in drive_lines}
    line_target_idx: dict[str, int] = {}
    line_gain: dict[str, float] = {}

    if n_steps > 0:
        # Process ops in chronological order so virtual-Z / frequency updates apply cleanly!
        sorted_ops = sorted(ir.ops, key=lambda o: (o.start_time, o.op_id))
        phase_by_line: dict[str, float] = {}
        freq_offset_by_line: dict[str, float] = {}
        t_centers = (np.arange(n_steps, dtype=np.float64) + 0.5) * step_dt

        for op in sorted_ops:
            if not _cond_active(op.params.get("cond"), classical_inputs):
                continue
            lid = op.line_id
            if lid is None or lid not in system.line_map:
                continue
            lspec = system.line_map[lid]
            if op.kind == "set_phase":
                phase_by_line[lid] = float(op.params["phase"])
            elif op.kind == "shift_phase":
                phase_by_line[lid] = phase_by_line.get(lid, 0.0) + float(op.params["phase"])
            elif op.kind == "set_frequency":
                q_freq = system.qudit_map[lspec.qudit_ids[0]].frequency_hz if lspec.qudit_ids else 0.0
                freq_offset_by_line[lid] = float(op.params["frequency_hz"]) - q_freq
            elif op.kind == "shift_frequency":
                freq_offset_by_line[lid] = freq_offset_by_line.get(lid, 0.0) + float(op.params["frequency_hz"])
            elif op.kind == "drive" and op.waveform is not None and op.duration > 0:
                if not lspec.qudit_ids or lspec.qudit_ids[0] not in idx_map:
                    continue
                q_id = lspec.qudit_ids[0]
                line_target_idx[lid] = idx_map[q_id]
                line_gain[lid] = lspec.drive_strength_rad_s

                s_idx = max(0, int(math.floor(op.start_time / step_dt)))
                e_idx = min(n_steps, int(math.ceil(op.end_time / step_dt)))
                if e_idx <= s_idx:
                    continue
                t_local = t_centers[s_idx:e_idx] - op.start_time
                raw = op.waveform.evaluate(t_local)
                phi = phase_by_line.get(lid, 0.0)
                df = freq_offset_by_line.get(lid, 0.0)
                if df != 0.0:
                    carrier = np.exp(1j * (TWO_PI * df * t_local + phi))
                elif phi != 0.0:
                    carrier = np.exp(1j * phi)
                else:
                    carrier = 1.0
                envelopes[lid][s_idx:e_idx] += raw * carrier

    # Initial state setup.
    if initial_state is not None:
        arr = np.asarray(initial_state, dtype=np.complex128)
        if arr.ndim == 1:
            psi = arr / np.linalg.norm(arr)
            rho = np.outer(psi, psi.conj())
        elif arr.ndim == 2:
            psi = None
            rho = arr.copy()
        else:
            raise ValueError("initial_state must be a 1D statevector or 2D density matrix")
    else:
        psi = np.zeros(total_dim, dtype=np.complex128)
        psi[0] = 1.0
        rho = np.outer(psi, psi.conj())

    c_ops = _build_collapse_ops(q_specs, dims, a_ops) if noise else []
    c_dag_c_half = [0.5 * (L.conj().T @ L) for L in c_ops]
    use_lindblad = bool(noise and c_ops)

    time_s = np.linspace(0.0, total_dur, n_steps + 1)
    pop_hist: dict[str, np.ndarray] = {q: np.zeros((n_steps + 1, dims[i]), dtype=np.float64) for i, q in enumerate(q_ids)}
    bloch_hist: dict[str, np.ndarray] = {q: np.zeros((n_steps + 1, 3), dtype=np.float64) for q in q_ids}

    def _record(step_i: int, rho_cur: np.ndarray) -> None:
        for i, qid in enumerate(q_ids):
            rho_q = _partial_trace(rho_cur, i, dims)
            pop_hist[qid][step_i] = np.clip(np.real(np.diag(rho_q)), 0.0, 1.0)
            bloch_hist[qid][step_i] = _bloch_from_reduced(rho_q)

    _record(0, rho)

    # Pre-check static fast path for H0 diagonalization if no drive is active.
    active_lines = [lid for lid in drive_lines if lid in line_target_idx and np.any(envelopes[lid] != 0)]

    for k in range(n_steps):
        H = H0.copy() if active_lines else H0
        for lid in active_lines:
            omega = envelopes[lid][k]
            if omega == 0:
                continue
            qi = line_target_idx[lid]
            coeff = 0.5 * line_gain[lid] * omega
            H += coeff * adag_ops[qi] + coeff.conjugate() * a_ops[qi]

        if not use_lindblad:
            # Exact Hermitian matrix exponential exp(-i H dt) via eigh
            evals, evecs = np.linalg.eigh(H)
            phases = np.exp(-1j * evals * step_dt)
            if psi is not None:
                psi = evecs @ (phases * (evecs.conj().T @ psi))
                rho = np.outer(psi, psi.conj())
            else:
                U = (evecs * phases) @ evecs.conj().T
                rho = U @ rho @ U.conj().T
        else:
            # Stability-adaptive RK4 sub-stepping
            psi = None
            h_norm = float(np.max(np.abs(H))) * total_dim * 0.5 + 1e-6
            rate_norm = sum(float(np.max(np.abs(Ldc))) * 2.0 for Ldc in c_dag_c_half)
            substeps = max(1, int(math.ceil(step_dt * (h_norm + rate_norm) / 0.4)))
            substeps = min(substeps, 32)
            h_sub = step_dt / substeps
            for _ in range(substeps):
                k1 = _lindblad_rhs(rho, H, c_ops, c_dag_c_half)
                k2 = _lindblad_rhs(rho + 0.5 * h_sub * k1, H, c_ops, c_dag_c_half)
                k3 = _lindblad_rhs(rho + 0.5 * h_sub * k2, H, c_ops, c_dag_c_half)
                k4 = _lindblad_rhs(rho + h_sub * k3, H, c_ops, c_dag_c_half)
                rho = rho + (h_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # Re-Hermitianize and re-normalize to suppress floating-point drift
            rho = 0.5 * (rho + rho.conj().T)
            tr = float(np.real(np.trace(rho)))
            if tr > 0:
                rho /= tr

        _record(k + 1, rho)

    final_pops = {qid: pop_hist[qid][-1].copy() for qid in q_ids}
    wf_traces = {
        lid: {"i": envelopes[lid].real.copy(), "q": envelopes[lid].imag.copy()}
        for lid in active_lines
    }

    return SimulationResult(
        system_name=system.name,
        kernel_name=ir.name,
        qudit_ids=q_ids,
        dims=dims,
        time_s=time_s,
        final_density_matrix=rho,
        final_statevector=psi,
        populations_by_qudit=final_pops,
        population_history=pop_hist,
        bloch_history=bloch_hist,
        waveform_traces=wf_traces,
        noisy=use_lindblad,
        metadata={"dt_s": step_dt, "n_steps": n_steps, "hilbert_dim": total_dim},
    )
