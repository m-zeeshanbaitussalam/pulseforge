"""Example 2: Surface-17 syndrome extraction with real-time GPU decoder feedback."""

import pulseforge as pf

sys_obj = pf.quantum_system("transmon_surface17")
anc = sys_obj.ancilla_qudits[0]
data = sys_obj.data_qudits[0]

wf_x = pf.drag(duration=28 * pf.ns, amplitude=0.188, sigma=7 * pf.ns, beta=0.31 * pf.ns)
wf_ro = pf.gaussian_square(duration=260 * pf.ns, amplitude=0.14, sigma=12 * pf.ns, rise=24 * pf.ns)


def build_cycle(decoder_latency_ns: float, link_latency_ns: float, budget_ns: float):
    @pf.kernel
    def syndrome_fb(a_q, d_q):
        pf.drive(pf.get_drive_line(a_q), wf_x, label="anc_prep")
        pf.sync(a_q, d_q)
        rl = pf.get_readout_line(a_q)
        pf.readout(rl, wf_ro, label="resonator")
        syndrome = pf.acquire(rl, duration=260 * pf.ns, register="s0")
        corr = pf.call(
            "nvqlink_mwpm_decoder",
            syndrome,
            latency_s=decoder_latency_ns * pf.ns,
            link_latency_s=link_latency_ns * pf.ns,
            budget_s=budget_ns * pf.ns,
        )
        with pf.when(corr):
            pf.drive(pf.get_drive_line(d_q), wf_x, label="recovery_X")

    return syndrome_fb.lower(anc, data)


print("=== Passing budget ===")
ok_prog = build_cycle(decoder_latency_ns=340, link_latency_ns=160, budget_ns=700)
print(ok_prog.latency_report.summary())

print("\n=== Tight budget (violation with fix hint) ===")
bad_prog = build_cycle(decoder_latency_ns=520, link_latency_ns=280, budget_ns=600)
print(bad_prog.latency_report.summary())
