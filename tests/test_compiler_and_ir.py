"""Tests for PulseIR, DSL thread safety, optimization passes, and scheduling."""

from concurrent.futures import ThreadPoolExecutor
import math
import pytest

import pulseforge as pf


def test_virtual_z_coalescing_and_wait_merging():
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]

    @pf.kernel
    def redundant_vz(q):
        dl = pf.get_drive_line(q)
        pf.shift_phase(dl, 0.4)
        pf.shift_phase(dl, 0.6)
        pf.wait(dl, 10 * pf.ns)
        pf.wait(dl, 15 * pf.ns)
        pf.wait(dl, 0.0)
        pf.drive(dl, pf.gaussian(20 * pf.ns, 0.15, 5 * pf.ns))

    prog = redundant_vz.lower(q0, optimize=True)
    phase_ops = [op for op in prog.ops if op.kind == "shift_phase"]
    wait_ops = [op for op in prog.ops if op.kind == "wait"]
    assert len(phase_ops) == 1
    assert phase_ops[0].params["phase"] == pytest.approx(1.0)
    assert len(wait_ops) == 1
    assert wait_ops[0].duration == pytest.approx(25 * pf.ns)
    assert prog.duration == pytest.approx(45 * pf.ns)


def test_hardware_bounds_diagnostics():
    sys_obj = pf.quantum_system("transmon_single")
    q0 = sys_obj.qudits[0]

    @pf.kernel
    def bad_pulse(q):
        dl = pf.get_drive_line(q)
        pf.drive(dl, pf.square(20 * pf.ns, 1.5))  # exceeds DAC full scale 1.0
        pf.set_frequency(dl, 99 * pf.GHz)         # exceeds frequency range

    prog = bad_pulse.lower(q0)
    codes = {d.code for d in prog.diagnostics}
    assert "AMPLITUDE_LIMIT" in codes
    assert "FREQUENCY_OUT_OF_RANGE" in codes


def test_alap_matches_asap_duration():
    sys_obj = pf.quantum_system("transmon_pair_zz")
    q0, q1 = sys_obj.qudits[0], sys_obj.qudits[1]

    @pf.kernel
    def asym(qa, qb):
        pf.drive(pf.get_drive_line(qa), pf.gaussian(20 * pf.ns, 0.2, 5 * pf.ns))
        pf.drive(pf.get_drive_line(qb), pf.gaussian(60 * pf.ns, 0.1, 15 * pf.ns))

    p_asap = asym.lower(q0, q1, schedule_mode="asap")
    p_alap = asym.lower(q0, q1, schedule_mode="alap")
    assert p_alap.duration == pytest.approx(p_asap.duration)
    op_a_alap = [o for o in p_alap.ops if o.line_id == "drive_q0"][0]
    assert op_a_alap.end_time == pytest.approx(60 * pf.ns)


def test_concurrent_kernel_tracing_thread_safe():
    sys_obj = pf.quantum_system("transmon_surface17")

    @pf.kernel
    def pulse_one(q, amp):
        pf.drive(pf.get_drive_line(q), pf.gaussian(24 * pf.ns, amp, 6 * pf.ns))

    def worker(i):
        q = sys_obj.qudits[i % len(sys_obj.qudits)]
        prog = pulse_one.lower(q, 0.1 + 0.01 * i)
        assert len(prog.ops) == 1
        assert prog.ops[0].qudit_ids == (q.id,)
        return prog.duration

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, range(32)))
    assert all(math.isclose(r, 24 * pf.ns) for r in results)
