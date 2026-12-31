"""Analytical Fréchet-derivative GRAPE optimal control synthesizer.

Uses exact Daleckii-Krein matrix-exponential derivatives in the eigenbasis of
each piecewise-constant slice ``H_k`` — zero finite-difference noise and zero
PyTorch/JAX dependency. Supports computational-subspace projection on 3-level
transmons to synthesize high-fidelity, low-leakage, smooth, amplitude-clamped
hardware pulses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math

import numpy as np

from pulseforge.dsl import drive, get_drive_line, pulse_kernel
from pulseforge.system import QuditRef
from pulseforge.units import TWO_PI, ns
from pulseforge.waveforms import Waveform, custom_samples


def _destroy(dim: int) -> np.ndarray:
    a = np.zeros((dim, dim), dtype=np.complex128)
    for j in range(dim - 1):
        a[j, j + 1] = math.sqrt(j + 1)
    return a


def target_gate_matrix(name: str, dim: int = 2) -> np.ndarray:
    """Return a standard single-qubit gate embedded in a ``dim``-level qudit."""
    key = name.upper()
    if key == "X":
        g = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    elif key == "Y":
        g = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    elif key == "Z":
        g = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    elif key in ("SX", "SQRTX", "RX90"):
        g = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
    elif key in ("SY", "SQRTY", "RY90"):
        g = (1.0 / math.sqrt(2.0)) * np.array([[1, -1], [1, 1]], dtype=np.complex128)
    elif key == "H":
        g = (1.0 / math.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
    elif key == "T":
        g = np.array([[1, 0], [0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
    elif key == "I":
        g = np.eye(2, dtype=np.complex128)
    else:
        raise ValueError(f"Unknown gate {name!r}. Supported: X, Y, Z, SX, SY, H, T, I")

    if dim == 2:
        return g
    full = np.eye(dim, dtype=np.complex128)
    full[:2, :2] = g
    return full


@dataclass
class GrapeResult:
    """Result from analytical GRAPE pulse optimization."""

    gate_name: str
    qudit_id: str
    duration_s: float
    num_slices: int
    waveform: Waveform
    samples: np.ndarray
    fidelity: float
    leakage: float
    iterations: int
    fidelity_history: list[float]
    max_amplitude: float
    drive_strength_rad_s: float
    anharmonicity_hz: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_kernel(self, name: str | None = None):
        wf = self.waveform
        kname = name or f"grape_{self.gate_name.lower()}"

        @pulse_kernel(name=kname)
        def _k(qudit: QuditRef):
            drive(get_drive_line(qudit), wf)

        return _k

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_name": self.gate_name,
            "qudit_id": self.qudit_id,
            "duration_ns": self.duration_s * 1e9,
            "num_slices": self.num_slices,
            "fidelity": round(self.fidelity, 6),
            "leakage": round(self.leakage, 6),
            "iterations": self.iterations,
            "max_amplitude": round(float(np.max(np.abs(self.samples))), 6),
            "amplitude_limit": self.max_amplitude,
            "fidelity_history": [round(float(x), 6) for x in self.fidelity_history],
            "samples_i": np.round(self.samples.real, 6).tolist(),
            "samples_q": np.round(self.samples.imag, 6).tolist(),
            "time_ns": np.round(
                (np.arange(self.num_slices) + 0.5) * (self.duration_s / self.num_slices) * 1e9, 4
            ).tolist(),
            "bandwidth_mhz": round(self.waveform.occupied_bandwidth_hz() / 1e6, 3),
        }


def _slice_propagator_and_frechet(
    H: np.ndarray,
    Hx: np.ndarray,
    Hy: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ``U = exp(-i H dt)`` and exact Fréchet derivatives ``dU/du_x``, ``dU/du_y``."""
    evals, V = np.linalg.eigh(H)
    Vh = V.conj().T
    exp_l = np.exp(-1j * evals * dt)
    U = (V * exp_l) @ Vh

    # Daleckii-Krein divided-difference matrix D_mn = (exp(-i l_m dt) - exp(-i l_n dt)) / (l_m - l_n)
    diff = evals[:, None] - evals[None, :]
    small = np.abs(diff * dt) < 1e-7
    safe_diff = np.where(small, 1.0, diff)
    D = np.where(
        small,
        -1j * dt * (exp_l[:, None] + exp_l[None, :]) * 0.5,
        (exp_l[:, None] - exp_l[None, :]) / safe_diff,
    )

    Hx_e = Vh @ Hx @ V
    Hy_e = Vh @ Hy @ V
    dU_x = V @ (D * Hx_e) @ Vh
    dU_y = V @ (D * Hy_e) @ Vh
    return U, dU_x, dU_y


def optimize_gate_grape(
    qudit: QuditRef | None = None,
    target: str | np.ndarray = "X",
    *,
    duration_s: float = 28.0 * ns,
    num_slices: int = 28,
    max_amplitude: float = 0.65,
    iterations: int = 220,
    learning_rate: float = 0.03,
    smoothness: float = 0.02,
    zero_ends: bool = True,
    target_fidelity: float = 0.9995,
    seed: int = 7,
    levels: int | None = None,
    anharmonicity_hz: float | None = None,
    drive_strength_rad_s: float | None = None,
) -> GrapeResult:
    """Synthesize a high-fidelity single-qudit gate using analytical GRAPE.

    Works both bound to a ``QuditRef`` and standalone (with explicit
    ``levels``, ``anharmonicity_hz``, ``drive_strength_rad_s``).
    """
    if qudit is not None:
        qs = qudit.spec
        dim = levels if levels is not None else qs.levels
        alpha_hz = anharmonicity_hz if anharmonicity_hz is not None else qs.anharmonicity_hz
        dl = qs.drive_line_id
        lspec = qudit.system.line_map[dl] if dl else None
        gain = drive_strength_rad_s if drive_strength_rad_s is not None else (lspec.drive_strength_rad_s if lspec else 1.0e9)
        qid = qudit.id
    else:
        dim = levels if levels is not None else 3
        alpha_hz = anharmonicity_hz if anharmonicity_hz is not None else -260.0e6
        gain = drive_strength_rad_s if drive_strength_rad_s is not None else 1.0e9
        qid = "q0"

    if isinstance(target, str):
        gate_name = target.upper()
        U_target = target_gate_matrix(gate_name, dim=dim)
    else:
        gate_name = "CUSTOM"
        mat = np.asarray(target, dtype=np.complex128)
        if mat.shape == (2, 2) and dim > 2:
            U_target = np.eye(dim, dtype=np.complex128)
            U_target[:2, :2] = mat
        else:
            U_target = mat

    # Computational subspace projector (|0>, |1>)
    sub_dim = min(2, dim)
    proj = np.zeros((dim, dim), dtype=np.complex128)
    proj[:sub_dim, :sub_dim] = np.eye(sub_dim, dtype=np.complex128)
    U_sub = proj @ U_target @ proj

    a = _destroy(dim)
    adag = a.conj().T
    n_op = adag @ a
    H0 = 0.5 * (TWO_PI * alpha_hz) * (n_op @ (n_op - np.eye(dim))) if dim >= 3 else np.zeros((dim, dim), dtype=np.complex128)
    # Match sim.py drive convention: H_drive = 0.5 * gain * ((I + iQ) a^dag + (I - iQ) a)
    Hx = 0.5 * gain * (adag + a)
    Hy = 0.5 * gain * (1j * adag - 1j * a)

    dt = duration_s / num_slices
    rng = np.random.default_rng(seed)

    # Smart warm-start: smooth Gaussian seed scaled near nominal pi/2..pi rotation
    t_norm = (np.arange(num_slices) + 0.5) / num_slices
    env = np.sin(math.pi * t_norm) ** 2 if zero_ends else np.ones(num_slices)
    nom_amp = min(max_amplitude * 0.5, math.pi / max(gain * duration_s * 0.5, 1e-12))
    u_x = nom_amp * env + rng.normal(0.0, 0.02 * max_amplitude, size=num_slices)
    u_y = rng.normal(0.0, 0.02 * max_amplitude, size=num_slices)
    if zero_ends:
        u_x[0] = u_x[-1] = 0.0
        u_y[0] = u_y[-1] = 0.0

    # Adam moments
    m_x = np.zeros(num_slices)
    v_x = np.zeros(num_slices)
    m_y = np.zeros(num_slices)
    v_y = np.zeros(num_slices)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_fid = -1.0
    best_leak = 1.0
    best_ux = u_x.copy()
    best_uy = u_y.copy()
    history: list[float] = []

    def _clamp_box(ux: np.ndarray, uy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mag = np.hypot(ux, uy)
        scale = np.where(mag > max_amplitude, max_amplitude / np.maximum(mag, 1e-15), 1.0)
        ux_c = ux * scale
        uy_c = uy * scale
        if zero_ends and num_slices >= 3:
            ux_c[0] = ux_c[-1] = 0.0
            uy_c[0] = uy_c[-1] = 0.0
        return ux_c, uy_c

    u_x, u_y = _clamp_box(u_x, u_y)

    it_run = 0
    for it in range(1, iterations + 1):
        it_run = it
        U_list: list[np.ndarray] = []
        dUx_list: list[np.ndarray] = []
        dUy_list: list[np.ndarray] = []
        X_list: list[np.ndarray] = [np.eye(dim, dtype=np.complex128)]

        for k in range(num_slices):
            Hk = H0 + u_x[k] * Hx + u_y[k] * Hy
            Uk, dUxk, dUyk = _slice_propagator_and_frechet(Hk, Hx, Hy, dt)
            U_list.append(Uk)
            dUx_list.append(dUxk)
            dUy_list.append(dUyk)
            X_list.append(Uk @ X_list[-1])

        X_final = X_list[-1]
        # Subspace phase-invariant fidelity F = |Tr(U_sub^dag X_final)|^2 / sub_dim^2
        overlap = np.trace(U_sub.conj().T @ X_final)
        fid = float((abs(overlap) ** 2) / (sub_dim * sub_dim))

        # Average computational leakage across |0> and |1>
        if dim > 2:
            leak_0 = float(np.sum(np.abs(X_final[2:, 0]) ** 2))
            leak_1 = float(np.sum(np.abs(X_final[2:, 1]) ** 2))
            leak = 0.5 * (leak_0 + leak_1)
        else:
            leak = 0.0

        history.append(fid)
        if fid > best_fid:
            best_fid = fid
            best_leak = leak
            best_ux = u_x.copy()
            best_uy = u_y.copy()

        if fid >= target_fidelity:
            break

        # Backward propagation P_k
        P_list: list[np.ndarray] = [np.zeros((dim, dim), dtype=np.complex128)] * num_slices
        P_cur = U_sub
        for k in range(num_slices - 1, -1, -1):
            P_list[k] = P_cur
            P_cur = U_list[k].conj().T @ P_cur

        # Exact gradient of fidelity (ascent) minus L2 smoothness penalty (descent)
        grad_x = np.zeros(num_slices, dtype=np.float64)
        grad_y = np.zeros(num_slices, dtype=np.float64)
        pref = 2.0 / (sub_dim * sub_dim)
        ov_conj = overlap.conjugate()

        for k in range(num_slices):
            Pk_dag = P_list[k].conj().T
            Xk = X_list[k]
            tr_x = np.trace(Pk_dag @ dUx_list[k] @ Xk)
            tr_y = np.trace(Pk_dag @ dUy_list[k] @ Xk)
            grad_x[k] = pref * (ov_conj * tr_x).real
            grad_y[k] = pref * (ov_conj * tr_y).real

        if smoothness > 0 and num_slices >= 3:
            # Penalty: -smoothness * sum (u[k+1] - u[k])^2 / max_amp^2
            s_coeff = smoothness / max(max_amplitude * max_amplitude, 1e-12)
            diff_x = np.zeros(num_slices)
            diff_y = np.zeros(num_slices)
            diff_x[1:-1] = u_x[:-2] - 2.0 * u_x[1:-1] + u_x[2:]
            diff_y[1:-1] = u_y[:-2] - 2.0 * u_y[1:-1] + u_y[2:]
            grad_x += s_coeff * diff_x
            grad_y += s_coeff * diff_y

        # Adam ascent step with cosine decay
        lr = learning_rate * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(iterations, 1))))
        m_x = beta1 * m_x + (1.0 - beta1) * grad_x
        v_x = beta2 * v_x + (1.0 - beta2) * (grad_x * grad_x)
        m_y = beta1 * m_y + (1.0 - beta1) * grad_y
        v_y = beta2 * v_y + (1.0 - beta2) * (grad_y * grad_y)
        m_xh = m_x / (1.0 - beta1 ** it)
        v_xh = v_x / (1.0 - beta2 ** it)
        m_yh = m_y / (1.0 - beta1 ** it)
        v_yh = v_y / (1.0 - beta2 ** it)

        u_x = u_x + lr * m_xh / (np.sqrt(v_xh) + eps)
        u_y = u_y + lr * m_yh / (np.sqrt(v_yh) + eps)
        u_x, u_y = _clamp_box(u_x, u_y)

    samples = best_ux + 1j * best_uy
    wf = custom_samples(duration_s, samples)
    return GrapeResult(
        gate_name=gate_name,
        qudit_id=qid,
        duration_s=duration_s,
        num_slices=num_slices,
        waveform=wf,
        samples=samples,
        fidelity=best_fid,
        leakage=best_leak,
        iterations=it_run,
        fidelity_history=history,
        max_amplitude=max_amplitude,
        drive_strength_rad_s=gain,
        anharmonicity_hz=alpha_hz,
        metadata={"dt_s": dt, "smoothness": smoothness, "zero_ends": zero_ends},
    )
