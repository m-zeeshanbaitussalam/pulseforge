"""Example 1: Rabi pi-pulse and DRAG leakage suppression on a 3-level transmon."""

import pulseforge as pf

sys_obj = pf.quantum_system("transmon_single")
q0 = sys_obj.qudits[0]

# Fast 16 ns Gaussian pulse (causes noticeable |2> leakage due to anharmonicity)
@pf.kernel
def fast_gaussian(q):
    wf = pf.gaussian(duration=16 * pf.ns, amplitude=0.328, sigma=4 * pf.ns)
    pf.drive(pf.get_drive_line(q), wf)

# Matching DRAG pulse with beta = +0.5 / alpha (minimizes |2> leakage)
beta = pf.drag_beta_for_anharmonicity(q0.spec.anharmonicity_rad_s, lam=0.5)

@pf.kernel
def fast_drag(q):
    wf = pf.drag(duration=8 * pf.ns, amplitude=0.655, sigma=2 * pf.ns, beta=beta)
    pf.drive(pf.get_drive_line(q), wf)

@pf.kernel
def fast_gaussian_8ns(q):
    wf = pf.gaussian(duration=8 * pf.ns, amplitude=0.655, sigma=2 * pf.ns)
    pf.drive(pf.get_drive_line(q), wf)

res_g = pf.simulate(fast_gaussian_8ns, q0)
res_d = pf.simulate(fast_drag, q0)

print(f"Gaussian 8 ns | pops={[round(p, 4) for p in res_g.level_populations(q0)]} | |2> leak={res_g.leakage(q0)*100:.4f}%")
print(f"DRAG     8 ns | pops={[round(p, 4) for p in res_d.level_populations(q0)]} | |2> leak={res_d.leakage(q0)*100:.4f}% (beta={beta*1e9:+.3f} ns)")
