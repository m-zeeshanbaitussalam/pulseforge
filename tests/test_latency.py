"""Tests for real-time feedback & critical-path latency verification."""

import pytest
import pulseforge as pf


def test_qec_feedback_latency_pass_and_violation():
    sys_obj = pf.quantum_system("transmon_surface17")
    anc = sys_obj.ancilla_qudits[0]
    data = sys_obj.data_qudits[0]
    wf_x = pf.drag(28 * pf.ns, 0.188, 7 * pf.ns, 0.31 * pf.ns)
    wf_ro = pf.gaussian_square(260 * pf.ns, 0.14, 12 * pf.ns, 24 * pf.ns)

    def make_prog(dec_ns, link_ns, budget_ns):
        @pf.kernel
        def qec_fb(a_q, d_q):
            pf.drive(pf.get_drive_line(a_q), wf_x)
            pf.sync(a_q, d_q)
            rl = pf.get_readout_line(a_q)
            pf.readout(rl, wf_ro)
            m = pf.acquire(rl, duration=260 * pf.ns, register="s0")
            c = pf.call(
                "gpu_decoder",
                m,
                latency_s=dec_ns * pf.ns,
                link_latency_s=link_ns * pf.ns,
                budget_s=budget_ns * pf.ns,
            )
            with pf.when(c):
                pf.drive(pf.get_drive_line(d_q), wf_x)

        return qec_fb.lower(anc, data)

    ok_prog = make_prog(300, 150, 600)
    assert ok_prog.latency_report.passed
    assert ok_prog.latency_report.min_slack_s >= 0.0

    bad_prog = make_prog(500, 250, 600)
    assert not bad_prog.latency_report.passed
    assert bad_prog.latency_report.min_slack_s < 0.0
    assert any(d.code == "LATENCY_BUDGET_EXCEEDED" for d in bad_prog.diagnostics)
    assert any(c.fix_hint for c in bad_prog.latency_report.checks if not c.passed)


def test_strict_latency_raises_on_violation():
    sys_obj = pf.quantum_system("transmon_surface17")
    anc = sys_obj.ancilla_qudits[0]

    @pf.kernel
    def impossible(a_q):
        rl = pf.get_readout_line(a_q)
        m = pf.acquire(rl, duration=100 * pf.ns)
        pf.call("slow_dec", m, latency_s=900 * pf.ns, budget_s=200 * pf.ns)

    with pytest.raises(RuntimeError, match="VIOLATION"):
        impossible.lower(anc, strict_latency=True)
