"""Tests for OpenPulse, sequencer JSON validator, and Q1ASM/SeqC exporters."""

import pulseforge as pf
from pulseforge.backends.sequencer import validate_sequencer_bundle


def test_all_backends_export_and_validate():
    sys_obj = pf.quantum_system("transmon_surface17")
    anc = sys_obj.ancilla_qudits[0]
    data = sys_obj.data_qudits[0]

    @pf.kernel
    def fb(a_q, d_q):
        dl = pf.get_drive_line(a_q)
        rl = pf.get_readout_line(a_q)
        pf.shift_phase(dl, 0.5)
        pf.drive(dl, pf.drag(28 * pf.ns, 0.18, 7 * pf.ns, 0.3 * pf.ns))
        pf.sync(a_q, d_q)
        pf.readout(rl, pf.gaussian_square(200 * pf.ns, 0.14, 12 * pf.ns, 24 * pf.ns))
        m = pf.acquire(rl, duration=200 * pf.ns, register="syn0")
        c = pf.call("dec", m, latency_s=240 * pf.ns, budget_s=400 * pf.ns)
        with pf.when(c):
            pf.drive(pf.get_drive_line(d_q), pf.gaussian(28 * pf.ns, 0.18, 7 * pf.ns))

    prog = fb.lower(anc, data)

    openpulse = prog.to_openpulse()
    assert "OPENQASM 3.0;" in openpulse
    assert 'defcalgrammar "openpulse";' in openpulse
    assert "capture_v2" in openpulse

    bundle = prog.to_sequencer()
    assert validate_sequencer_bundle(bundle) == []
    assert len(bundle["controllers"]) >= 1
    assert len(bundle["sync_barriers"]) == 1
    assert len(bundle["branch_table"]) == 1

    q1asm = prog.to_hardware_asm("q1asm")
    seqc = prog.to_hardware_asm("seqc")
    assert "play" in q1asm and "stop" in q1asm
    assert "playWave" in seqc
