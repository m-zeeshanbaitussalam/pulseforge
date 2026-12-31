"""Physics correctness tests for PulseForge unitary & Lindblad simulator."""

import math
import numpy as np
import pytest

import pulseforge as pf


def test_rabi_pi_pulse_and_unitarity():
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]

    @pf.kernel
    def rabi(q, amp):
        pf.drive(pf.get_drive_line(q), pf.gaussian(32 * pf.ns, amp, 8 * pf.ns))

    res = pf.simulate(rabi, q0, 0.164, noise=False)
    pops = res.level_populations(q0)
    assert sum(pops) == pytest.approx(1.0, abs=1e-9)
    assert pops[1] > 0.97
    assert res.purity() == pytest.approx(1.0, abs=1e-9)


def test_drag_suppresses_leakage_vs_gaussian():
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]
    beta = pf.drag_beta_for_anharmonicity(q0.spec.anharmonicity_rad_s, lam=0.5)

    @pf.kernel
    def gauss_k(q):
        pf.drive(pf.get_drive_line(q), pf.gaussian(8 * pf.ns, 0.655, 2 * pf.ns))

    @pf.kernel
    def drag_k(q):
        pf.drive(pf.get_drive_line(q), pf.drag(8 * pf.ns, 0.655, 2 * pf.ns, beta=beta))

    res_g = pf.simulate(gauss_k, q0)
    res_d = pf.simulate(drag_k, q0)
    # DRAG should reduce |2> leakage by >10x on a fast 8 ns transmon pulse
    assert res_d.leakage(q0) < res_g.leakage(q0) * 0.1


def test_virtual_z_rotates_bloch_axis():
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]

    # pi/2 pulse along +X -> Bloch vector near (0, -1, 0)
    # pi/2 pulse with shift_phase(+pi/2) along +Y -> Bloch vector near (+1, 0, 0)
    @pf.kernel
    def rx90(q):
        pf.drive(pf.get_drive_line(q), pf.gaussian(32 * pf.ns, 0.082, 8 * pf.ns))

    @pf.kernel
    def ry90(q):
        dl = pf.get_drive_line(q)
        pf.shift_phase(dl, math.pi / 2.0)
        pf.drive(dl, pf.gaussian(32 * pf.ns, 0.082, 8 * pf.ns))

    bx = pf.simulate(rx90, q0).bloch_vector(q0)
    by = pf.simulate(ry90, q0).bloch_vector(q0)
    assert abs(bx[1]) > 0.95
    assert abs(by[0]) > 0.95
    assert np.dot(bx, by) == pytest.approx(0.0, abs=0.08)


def test_lindblad_t1_decay_matches_exponential():
    ctrl = pf.ControllerSpec("c0", sample_rate_hz=2 * pf.GHz, timing_grid_s=1 * pf.ns)
    t1 = 200 * pf.ns
    q_spec = pf.QuditSpec("q0", levels=2, t1_s=t1, t2_s=2 * t1, drive_line_id="d0")
    line = pf.LineSpec("d0", "drive", ("q0",), "c0", 5 * pf.GHz)
    sys_obj = pf.QuantumSystem("t1_test", "transmon", [ctrl], [q_spec], [line])
    q0 = sys_obj.qudits[0]

    @pf.kernel
    def idle(q):
        pf.wait(pf.get_drive_line(q), 200 * pf.ns)

    res = pf.simulate(idle, q0, initial_state=np.array([0.0, 1.0]), noise=True, dt=2 * pf.ns)
    p1_final = res.level_populations(q0)[1]
    assert p1_final == pytest.approx(math.exp(-1.0), abs=0.015)
    assert res.purity() < 0.99


def test_rydberg_blockade_suppresses_double_excitation():
    sys_obj = pf.neutral_atom_rydberg(num_atoms=2, spacing_um=4.0)
    a0, a1 = sys_obj.qudits[0], sys_obj.qudits[1]

    @pf.kernel
    def drive_both(qa, qb):
        wf = pf.gaussian(60 * pf.ns, 0.45, 16 * pf.ns)
        pf.drive(pf.get_drive_line(qa), wf)
        pf.drive(pf.get_drive_line(qb), wf)

    res = pf.simulate(drive_both, a0, a1)
    p_rr = float(res.final_density_matrix[3, 3].real)
    assert p_rr < 0.02  # Blockaded!


def test_iq_shot_sampling():
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]

    @pf.kernel
    def flip(q):
        pf.drive(pf.get_drive_line(q), pf.gaussian(32 * pf.ns, 0.164, 8 * pf.ns))

    res = pf.simulate(flip, q0)
    shots = res.sample_shots(256, qudit=q0, include_iq=True, seed=1)
    assert sum(shots["counts"].values()) == 256
    assert len(shots["iq"]["i"]) == 256
    assert shots["counts"].get("1", 0) > 200
