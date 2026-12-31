"""Example 3: Analytical GRAPE synthesis + multi-physics (ZZ crosstalk & Rydberg blockade)."""

import pulseforge as pf

# 1. Analytical GRAPE on 3-level transmon
t_sys = pf.quantum_system("transmon_single")
q0 = t_sys.qudits[0]
grape = pf.optimize_gate_grape(q0, "X", duration_s=28 * pf.ns, num_slices=28, iterations=220)
print(f"GRAPE X gate | F={grape.fidelity:.6f} | leakage={grape.leakage:.6f} | iters={grape.iterations}")

# 2. Neutral-atom Rydberg blockade suppresses |11> double excitation
ryd = pf.quantum_system("neutral_atom_rydberg")
a0, a1 = ryd.qudits[0], ryd.qudits[1]

@pf.kernel
def rydberg_drive(q_a, q_b):
    wf = pf.gaussian(duration=60 * pf.ns, amplitude=0.45, sigma=16 * pf.ns)
    pf.drive(pf.get_drive_line(q_a), wf)
    pf.drive(pf.get_drive_line(q_b), wf)

res_ryd = pf.simulate(rydberg_drive, a0, a1)
p_rr = float(abs(res_ryd.final_density_matrix[3, 3]))
print(f"Rydberg blockade | P(|g,g>)={res_ryd.final_density_matrix[0,0].real:.3f} | P(|r,r>)={p_rr:.5f}")
