"""Tests for analytical Fréchet-derivative GRAPE optimal control."""

import numpy as np
import pytest

import pulseforge as pf
from pulseforge.optimize import _slice_propagator_and_frechet


def test_frechet_derivative_matches_finite_difference():
    H0 = np.diag([0.0, 0.0, -2.0 * np.pi * 250e6])
    Hx = 0.5 * 1e9 * np.array([[0, 1, 0], [1, 0, np.sqrt(2)], [0, np.sqrt(2), 0]], dtype=np.complex128)
    Hy = 0.5 * 1e9 * np.array([[0, -1j, 0], [1j, 0, -1j * np.sqrt(2)], [0, 1j * np.sqrt(2), 0]], dtype=np.complex128)
    dt = 1e-9
    ux, uy = 0.17, -0.09
    H = H0 + ux * Hx + uy * Hy
    _, dUx, dUy = _slice_propagator_and_frechet(H, Hx, Hy, dt)

    eps = 1e-6
    def _expm(mat):
        w, v = np.linalg.eigh(mat)
        return (v * np.exp(-1j * w * dt)) @ v.conj().T

    fd_x = (_expm(H + eps * Hx) - _expm(H - eps * Hx)) / (2 * eps)
    fd_y = (_expm(H + eps * Hy) - _expm(H - eps * Hy)) / (2 * eps)
    assert np.allclose(dUx, fd_x, atol=1e-5)
    assert np.allclose(dUy, fd_y, atol=1e-5)


@pytest.mark.parametrize("gate", ["X", "SX", "H"])
def test_grape_reaches_high_fidelity_on_3level_transmon(gate):
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]
    res = pf.optimize_gate_grape(
        q0,
        gate,
        duration_s=28 * pf.ns,
        num_slices=28,
        max_amplitude=0.65,
        iterations=220,
        smoothness=0.015,
    )
    assert res.fidelity > 0.995
    assert res.leakage < 0.01
    assert np.max(np.abs(res.samples)) <= 0.65 + 1e-9

    # Verify synthesized kernel runs through the full PulseForge simulator
    sim_res = pf.simulate(res.to_kernel(), q0)
    if gate == "X":
        assert sim_res.level_populations(q0)[1] > 0.99
    elif gate in ("SX", "H"):
        assert sim_res.level_populations(q0)[0] == pytest.approx(0.5, abs=0.03)
        assert sim_res.level_populations(q0)[1] == pytest.approx(0.5, abs=0.03)
