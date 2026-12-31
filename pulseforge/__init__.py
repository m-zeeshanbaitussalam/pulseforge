"""PulseForge — cross-platform, zero-LLVM pulse-level quantum control framework."""

from pulseforge.compiler import CompiledProgram, PassManager, compile_ir
from pulseforge.dsl import (
    ClassicalValue,
    PulseKernel,
    acquire,
    barrier,
    call,
    drive,
    get_coupling_line,
    get_drive_line,
    get_move_line,
    get_readout_line,
    if_cond,
    kernel,
    move,
    probe,
    pulse_kernel,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    sync,
    wait,
    when,
)
from pulseforge.ir import Diagnostic, PulseIR, PulseOp
from pulseforge.latency import LatencyCheck, LatencyReport, verify_latency_budgets
from pulseforge.optimize import GrapeResult, optimize_gate_grape, target_gate_matrix
from pulseforge.sim import SimulationResult, simulate
from pulseforge.system import (
    ControllerSpec,
    CouplingSpec,
    LineRef,
    LineSpec,
    QuantumSystem,
    QuditRef,
    QuditSpec,
    cat_qubit_storage,
    list_systems,
    neutral_atom_rydberg,
    quantum_system,
    surface_code,
    transmon_pair_zz,
    transmon_single,
)
from pulseforge.units import (
    GHz,
    Hz,
    MHz,
    TWO_PI,
    deg,
    format_duration,
    format_frequency,
    kHz,
    ms,
    ns,
    ps,
    rad,
    s,
    us,
)
from pulseforge.waveforms import (
    Waveform,
    blackman,
    chirp,
    cosine,
    custom,
    custom_samples,
    derivative,
    drag,
    drag_beta_for_anharmonicity,
    gaussian,
    gaussian_square,
    square,
    tanh_ramp,
    wf_add,
    wf_mul,
    wf_neg,
    wf_phase_shift,
    wf_scale,
    wf_sub,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Units
    "s", "ms", "us", "ns", "ps", "Hz", "kHz", "MHz", "GHz", "rad", "deg", "TWO_PI",
    "format_duration", "format_frequency",
    # Waveforms
    "Waveform", "gaussian", "gaussian_square", "drag", "drag_beta_for_anharmonicity",
    "square", "cosine", "tanh_ramp", "blackman", "chirp", "derivative",
    "custom", "custom_samples", "wf_add", "wf_sub", "wf_mul", "wf_neg", "wf_scale", "wf_phase_shift",
    # Systems
    "QuantumSystem", "QuditSpec", "QuditRef", "LineSpec", "LineRef", "ControllerSpec", "CouplingSpec",
    "quantum_system", "list_systems", "surface_code",
    "transmon_single", "transmon_pair_zz", "cat_qubit_storage", "neutral_atom_rydberg",
    # IR & Compiler
    "PulseIR", "PulseOp", "Diagnostic", "CompiledProgram", "PassManager", "compile_ir",
    "LatencyCheck", "LatencyReport", "verify_latency_budgets",
    # DSL
    "pulse_kernel", "kernel", "PulseKernel", "ClassicalValue",
    "get_drive_line", "get_readout_line", "get_coupling_line", "get_move_line",
    "drive", "readout", "probe", "move", "acquire", "wait", "sync", "barrier",
    "set_frequency", "shift_frequency", "set_phase", "shift_phase", "call", "when", "if_cond",
    # Simulation & Optimal Control
    "SimulationResult", "simulate",
    "GrapeResult", "optimize_gate_grape", "target_gate_matrix",
]
