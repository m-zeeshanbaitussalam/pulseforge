# PulseForge

A **cross-platform, zero-LLVM** pulse-level quantum control framework, open IR compiler, unitary & Lindblad physics simulator, analytical Fréchet-derivative GRAPE optimizer, hardware backend exporter, and **offline interactive Web Studio**.

Runs natively on **Windows, Linux, and macOS** with only `numpy` required for the core SDK (no LLVM/MLIR 22, CMake, Ninja, or C++ compiler toolchain needed).

---

## How PulseForge Compares to `cudaq-pulse` (Alpha)

| Capability | `cudaq-pulse` (Alpha spec) | PulseForge |
|---|---|---|
| **Operating Systems** | Linux (`x86_64`/`aarch64`), macOS (`arm64` compiler-only) | **Windows, Linux, macOS** natively |
| **Build / Install Footprint** | LLVM/MLIR 22.1.8 + CMake/Ninja/nanobind | Pure Python + NumPy (seconds to install) |
| **Python Pulse DSL** | `@pulse.kernel` static trace | `@pf.kernel` thread-safe (`contextvars`) DSL + operator algebra (`+`, `-`, `*`, `-wf`) |
| **Waveforms** | `gaussian`, `gaussian_square`, `drag`, `square`, `cosine`, `tanh_ramp`, `derivative`, `custom`, `custom_samples` | All of the above **plus** `blackman`, `chirp`, `wf_phase_shift`, and 99% occupied bandwidth metrics |
| **IR & Compiler Passes** | Alpha MLIR dialect | Open JSON/text **PulseIR**, virtual-Z coalescing, wait merging, hardware bounds validation, `ASAP` & `ALAP` schedulers |
| **Real-Time Latency Verifier** | Budget pass/fail check | Full critical-path edge analyzer (`acquire → demod → decoder call → broadcast → feedback`), per-edge slack, and actionable fix hints |
| **Optimal Control** | Not listed | **Analytical Fréchet-derivative GRAPE** (exact Daleckii-Krein derivatives, 3-level leakage-aware, amplitude clamping & smoothness penalty) |
| **Physics Simulator** | CPU level populations; optional GPU `cuDensityMat` | Pure-NumPy **multi-level unitary (`eigh`)** + **open-system Lindblad (`T1`, `T2*`, `n_th`)** + **ZZ / XY / dispersive / Rydberg blockade** + Bloch trajectories & IQ readout shots |
| **Interoperability & Exporters** | Custom Python backend guide | Built-in **OpenQASM 3 / OpenPulse**, **multi-controller Sequencer JSON + contract validator**, **Q1ASM-style**, and **SeqC-style** emitters |
| **Interactive Visual Studio** | None (`matplotlib` extra) | **Offline zero-CDN Web Studio** (`pulseforge studio`): pulse timeline, draggable 3D Bloch sphere, population curves, latency Gantt, IQ shots, GRAPE workbench & live scaling bench |

---

## Honest Scope Notes

- PulseForge does **not** replace NVIDIA's GPU `cuDensityMat` density-matrix engine or native LLVM/MLIR compilation pipelines for massive GPU-accelerated open-system simulation (`dim > 64`). Dense CPU simulation targets single- and few-qudit calibration, gate synthesis, crosstalk, Rydberg blockade, and syndrome-prep verification.
- Hardware assembly emitters (`q1asm`, `seqc`) are abstract instruction views meant as clean porting targets rather than drop-in vendor firmware binaries.

---

## Quick Start

```bash
# Core SDK (Windows, Linux, macOS)
pip install -e .

# With interactive Web Studio + test suite
pip install -e ".[all]"
```

```python
import pulseforge as pf

@pf.kernel
def rabi(qudit, amplitude: float):
    flip = pf.gaussian(duration=32 * pf.ns, amplitude=amplitude, sigma=8 * pf.ns)
    pf.drive(pf.get_drive_line(qudit), flip)

qubit = pf.quantum_system("transmon_surface17").qudits[0]
compiled = rabi.lower(qubit, 0.164)
print("length:", compiled.duration_str)
result = pf.simulate(compiled, noise=True)
print("populations:", [round(p, 4) for p in result.level_populations(qubit)])
print(compiled.to_openpulse())
```

---

## CLI & Interactive Studio

```bash
pulseforge list-systems
pulseforge simulate --system transmon_surface17 --amp 0.164 --duration-ns 32 --noise
pulseforge optimize --system transmon_single --gate X --duration-ns 28
pulseforge export --format openpulse
pulseforge bench --distance 31
pulseforge studio --port 8765
```

---

## Project Layout

```text
pulseforge/
├── units.py          # Physical units (s, ms, us, ns, ps, Hz..GHz, rad, deg)
├── waveforms.py      # Analytic/composite/sampled waveforms & spectral metrics
├── system.py         # Data-driven systems + scalable surface_code(distance)
├── ir.py             # __slots__-backed open PulseIR (text + JSON)
├── dsl.py            # Thread-safe @pulse_kernel DSL (contextvars)
├── compiler.py       # PassManager, optimization passes, ASAP/ALAP schedulers
├── latency.py        # Critical-path feedback & budget verifier with fix hints
├── sim.py            # Pure-NumPy unitary (eigh) + Lindblad RK4 simulator
├── optimize.py       # Analytical Fréchet-derivative GRAPE optimizer
├── backends/         # OpenPulse, sequencer JSON + validator, Q1ASM/SeqC emitters
├── cli.py            # `pulseforge` CLI
└── studio/           # FastAPI backend + offline zero-CDN Web Studio UI
examples/             # Runnable demos & distance-31 benchmark
tests/                # Comprehensive unit, physics, gradient, scaling & API tests
```

## License

Apache License 2.0
