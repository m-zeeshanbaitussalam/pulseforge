"""Data-driven quantum system modeling: qudits, lines, controllers, and presets.

Includes:
- ``transmon_surface17``: 17-qudit (9 data + 8 ancilla) rotated surface code across 3 controllers
- ``transmon_single``: Single 3-level transmon tuned for Rabi/Ramsey/DRAG/GRAPE demos
- ``transmon_pair_zz``: Two coupled 3-level transmons with ZZ crosstalk & XY exchange
- ``cat_qubit_storage``: Transmon ancilla coupled to a bosonic storage cavity mode
- ``neutral_atom_rydberg``: 2-atom / N-atom Rydberg blockade array
- ``surface_code(distance)``: Scalable rotated surface-code generator (e.g. d=31 -> 1,921 qudits, 960 readouts)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math

from pulseforge.units import GHz, MHz, TWO_PI, kHz, ns, us


@dataclass(frozen=True)
class ControllerSpec:
    """Hardware control electronics unit (AWG / digitizer / sequencer)."""

    id: str
    sample_rate_hz: float = 2.0 * GHz  # 2 GS/s (0.5 ns sample grid)
    timing_grid_s: float = 4.0 * ns  # Sequencer instruction alignment
    max_waveform_memory_samples: int = 1_048_576
    max_amplitude: float = 1.0  # DAC normalized full-scale
    sync_latency_s: float = 24.0 * ns  # Cross-controller trigger skew / barrier overhead
    readout_demod_latency_s: float = 120.0 * ns
    broadcast_latency_s: float = 40.0 * ns

    @property
    def dt(self) -> float:
        return 1.0 / self.sample_rate_hz

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sample_rate_hz": self.sample_rate_hz,
            "timing_grid_s": self.timing_grid_s,
            "max_waveform_memory_samples": self.max_waveform_memory_samples,
            "max_amplitude": self.max_amplitude,
            "sync_latency_s": self.sync_latency_s,
            "readout_demod_latency_s": self.readout_demod_latency_s,
            "broadcast_latency_s": self.broadcast_latency_s,
        }


@dataclass(frozen=True)
class LineSpec:
    """Physical or logical control/readout line attached to a controller."""

    id: str
    kind: str  # "drive", "readout", "coupling", "move"
    qudit_ids: tuple[str, ...]
    controller_id: str
    frequency_hz: float
    min_frequency_hz: float = 0.0
    max_frequency_hz: float = 12.0 * GHz
    max_amplitude: float = 1.0
    # Converts dimensionless waveform amplitude -> angular Rabi frequency (rad/s).
    # 1.0e9 rad/s (1 rad/ns) makes a 32 ns, sigma=8 ns Gaussian with amp=0.16 yield ~pi rad!
    drive_strength_rad_s: float = 1.0e9
    readout_duration_s: float = 300.0 * ns
    readout_error_01: float = 0.015
    readout_error_10: float = 0.025

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "qudit_ids": list(self.qudit_ids),
            "controller_id": self.controller_id,
            "frequency_hz": self.frequency_hz,
            "min_frequency_hz": self.min_frequency_hz,
            "max_frequency_hz": self.max_frequency_hz,
            "max_amplitude": self.max_amplitude,
            "drive_strength_rad_s": self.drive_strength_rad_s,
            "readout_duration_s": self.readout_duration_s,
            "readout_error_01": self.readout_error_01,
            "readout_error_10": self.readout_error_10,
        }


@dataclass(frozen=True)
class QuditSpec:
    """Physical qudit or bosonic mode parameters."""

    id: str
    role: str = "data"  # "data", "ancilla_x", "ancilla_z", "storage", "atom"
    levels: int = 3
    frequency_hz: float = 5.0 * GHz
    anharmonicity_hz: float = -250.0 * MHz
    t1_s: float = 60.0 * us
    t2_s: float = 45.0 * us
    thermal_population: float = 0.0
    position: tuple[float, float] = (0.0, 0.0)
    drive_line_id: str | None = None
    readout_line_id: str | None = None
    move_line_id: str | None = None

    @property
    def anharmonicity_rad_s(self) -> float:
        return TWO_PI * self.anharmonicity_hz

    @property
    def t_phi_s(self) -> float:
        """Pure dephasing time derived from ``1/T2 = 1/(2*T1) + 1/T_phi``."""
        if not math.isfinite(self.t2_s):
            return math.inf
        inv_t2 = 1.0 / self.t2_s
        inv_2t1 = 0.0 if not math.isfinite(self.t1_s) else 0.5 / self.t1_s
        inv_tphi = inv_t2 - inv_2t1
        if inv_tphi <= 1e-18:
            return math.inf
        return 1.0 / inv_tphi

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "levels": self.levels,
            "frequency_hz": self.frequency_hz,
            "anharmonicity_hz": self.anharmonicity_hz,
            "t1_s": None if not math.isfinite(self.t1_s) else self.t1_s,
            "t2_s": None if not math.isfinite(self.t2_s) else self.t2_s,
            "thermal_population": self.thermal_population,
            "position": list(self.position),
            "drive_line_id": self.drive_line_id,
            "readout_line_id": self.readout_line_id,
            "move_line_id": self.move_line_id,
        }


@dataclass(frozen=True)
class CouplingSpec:
    """Pairwise interaction between two qudits/modes."""

    qudit_a: str
    qudit_b: str
    kind: str  # "zz", "xy", "dispersive", "rydberg"
    strength_hz: float  # ZZ/dispersive/XY/blockade coupling rate in Hz
    coupling_line_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "qudit_a": self.qudit_a,
            "qudit_b": self.qudit_b,
            "kind": self.kind,
            "strength_hz": self.strength_hz,
            "coupling_line_id": self.coupling_line_id,
        }


@dataclass(frozen=True)
class QuditRef:
    """Lightweight handle bound to a ``QuantumSystem`` for DSL kernels."""

    system: QuantumSystem
    id: str

    @property
    def spec(self) -> QuditSpec:
        return self.system.qudit_map[self.id]

    def __repr__(self) -> str:
        return f"QuditRef({self.id!r})"


@dataclass(frozen=True)
class LineRef:
    """Lightweight handle representing a control/readout/coupling/move line."""

    system: QuantumSystem
    id: str

    @property
    def spec(self) -> LineSpec:
        return self.system.line_map[self.id]

    def __repr__(self) -> str:
        return f"LineRef({self.id!r}, {self.spec.kind!r})"


@dataclass
class QuantumSystem:
    """Complete data-driven description of a multi-controller quantum processor."""

    name: str
    modality: str  # "transmon", "cat", "neutral_atom"
    controllers: list[ControllerSpec]
    qudits_spec: list[QuditSpec]
    lines: list[LineSpec]
    couplings: list[CouplingSpec] = field(default_factory=list)
    decoder_latency_s: float = 400.0 * ns
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.controller_map: dict[str, ControllerSpec] = {c.id: c for c in self.controllers}
        self.qudit_map: dict[str, QuditSpec] = {q.id: q for q in self.qudits_spec}
        self.line_map: dict[str, LineSpec] = {ln.id: ln for ln in self.lines}
        self.coupling_map: dict[tuple[str, str], CouplingSpec] = {}
        for cp in self.couplings:
            self.coupling_map[(cp.qudit_a, cp.qudit_b)] = cp
            self.coupling_map[(cp.qudit_b, cp.qudit_a)] = cp
        self._qudit_refs = [QuditRef(self, q.id) for q in self.qudits_spec]

    @property
    def qudits(self) -> list[QuditRef]:
        return self._qudit_refs

    @property
    def data_qudits(self) -> list[QuditRef]:
        return [q for q in self._qudit_refs if q.spec.role == "data"]

    @property
    def ancilla_qudits(self) -> list[QuditRef]:
        return [q for q in self._qudit_refs if q.spec.role.startswith("ancilla")]

    def qudit(self, qudit_id: str) -> QuditRef:
        if qudit_id not in self.qudit_map:
            raise KeyError(f"Unknown qudit {qudit_id!r} in system {self.name!r}")
        return QuditRef(self, qudit_id)

    def drive_line(self, qudit: QuditRef | str) -> LineRef:
        qid = qudit.id if isinstance(qudit, QuditRef) else qudit
        lid = self.qudit_map[qid].drive_line_id
        if not lid:
            raise ValueError(f"Qudit {qid!r} has no drive line in {self.name!r}")
        return LineRef(self, lid)

    def readout_line(self, qudit: QuditRef | str) -> LineRef:
        qid = qudit.id if isinstance(qudit, QuditRef) else qudit
        lid = self.qudit_map[qid].readout_line_id
        if not lid:
            raise ValueError(f"Qudit {qid!r} has no readout line in {self.name!r}")
        return LineRef(self, lid)

    def move_line(self, qudit: QuditRef | str) -> LineRef:
        qid = qudit.id if isinstance(qudit, QuditRef) else qudit
        lid = self.qudit_map[qid].move_line_id
        if not lid:
            raise ValueError(f"Qudit {qid!r} has no move line in {self.name!r}")
        return LineRef(self, lid)

    def coupling_line(self, q_a: QuditRef | str, q_b: QuditRef | str) -> LineRef:
        aid = q_a.id if isinstance(q_a, QuditRef) else q_a
        bid = q_b.id if isinstance(q_b, QuditRef) else q_b
        cp = self.coupling_map.get((aid, bid))
        if cp and cp.coupling_line_id:
            return LineRef(self, cp.coupling_line_id)
        raise ValueError(f"No coupling line between {aid!r} and {bid!r} in {self.name!r}")

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "num_qudits": len(self.qudits_spec),
            "num_data": sum(1 for q in self.qudits_spec if q.role == "data"),
            "num_ancilla": sum(1 for q in self.qudits_spec if q.role.startswith("ancilla")),
            "num_lines": len(self.lines),
            "num_controllers": len(self.controllers),
            "num_couplings": len(self.couplings),
            "decoder_latency_s": self.decoder_latency_s,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "controllers": [c.to_dict() for c in self.controllers],
            "qudits": [q.to_dict() for q in self.qudits_spec],
            "lines": [ln.to_dict() for ln in self.lines],
            "couplings": [cp.to_dict() for cp in self.couplings],
            "metadata": self.metadata,
        }


def transmon_single() -> QuantumSystem:
    """Single 3-level superconducting transmon for fast experiments & GRAPE."""
    ctrl = ControllerSpec(id="ctrl_0", sample_rate_hz=2.0 * GHz, timing_grid_s=1.0 * ns)
    q0 = QuditSpec(
        id="q0",
        role="data",
        levels=3,
        frequency_hz=5.02 * GHz,
        anharmonicity_hz=-260.0 * MHz,
        t1_s=65.0 * us,
        t2_s=50.0 * us,
        drive_line_id="drive_q0",
        readout_line_id="ro_q0",
    )
    lines = [
        LineSpec(id="drive_q0", kind="drive", qudit_ids=("q0",), controller_id="ctrl_0", frequency_hz=5.02 * GHz),
        LineSpec(id="ro_q0", kind="readout", qudit_ids=("q0",), controller_id="ctrl_0", frequency_hz=7.12 * GHz),
    ]
    return QuantumSystem(
        name="transmon_single",
        modality="transmon",
        controllers=[ctrl],
        qudits_spec=[q0],
        lines=lines,
        metadata={"description": "Single 3-level transmon with DRAG/GRAPE-friendly calibration"},
    )


def transmon_pair_zz() -> QuantumSystem:
    """Two coupled 3-level transmons with ZZ crosstalk and tunable coupler."""
    ctrl0 = ControllerSpec(id="ctrl_0", sample_rate_hz=2.0 * GHz, timing_grid_s=1.0 * ns)
    ctrl1 = ControllerSpec(id="ctrl_1", sample_rate_hz=2.0 * GHz, timing_grid_s=1.0 * ns)
    qudits = [
        QuditSpec(
            id="q0",
            role="data",
            levels=3,
            frequency_hz=5.02 * GHz,
            anharmonicity_hz=-260.0 * MHz,
            t1_s=60.0 * us,
            t2_s=45.0 * us,
            position=(0.0, 0.0),
            drive_line_id="drive_q0",
            readout_line_id="ro_q0",
        ),
        QuditSpec(
            id="q1",
            role="data",
            levels=3,
            frequency_hz=5.21 * GHz,
            anharmonicity_hz=-250.0 * MHz,
            t1_s=55.0 * us,
            t2_s=40.0 * us,
            position=(1.0, 0.0),
            drive_line_id="drive_q1",
            readout_line_id="ro_q1",
        ),
    ]
    lines = [
        LineSpec(id="drive_q0", kind="drive", qudit_ids=("q0",), controller_id="ctrl_0", frequency_hz=5.02 * GHz),
        LineSpec(id="ro_q0", kind="readout", qudit_ids=("q0",), controller_id="ctrl_0", frequency_hz=7.10 * GHz),
        LineSpec(id="drive_q1", kind="drive", qudit_ids=("q1",), controller_id="ctrl_1", frequency_hz=5.21 * GHz),
        LineSpec(id="ro_q1", kind="readout", qudit_ids=("q1",), controller_id="ctrl_1", frequency_hz=7.25 * GHz),
        LineSpec(id="coupler_q0_q1", kind="coupling", qudit_ids=("q0", "q1"), controller_id="ctrl_0", frequency_hz=6.10 * GHz),
    ]
    couplings = [
        CouplingSpec("q0", "q1", kind="zz", strength_hz=2.5 * MHz, coupling_line_id="coupler_q0_q1"),
        CouplingSpec("q0", "q1", kind="xy", strength_hz=4.0 * MHz, coupling_line_id="coupler_q0_q1"),
    ]
    return QuantumSystem(
        name="transmon_pair_zz",
        modality="transmon",
        controllers=[ctrl0, ctrl1],
        qudits_spec=qudits,
        lines=lines,
        couplings=couplings,
        metadata={"description": "Two coupled 3-level transmons with 2.5 MHz ZZ crosstalk and 4 MHz XY coupling"},
    )


def surface_code(distance: int = 3, *, name: str | None = None, controllers_per_row: int = 1) -> QuantumSystem:
    """Generate a rotated surface-code processor for odd distance ``d >= 3``.

    - Distance 3 -> ``d^2 = 9`` data + ``d^2 - 1 = 8`` ancillas = **17 qudits** (Surface-17).
    - Distance 31 -> ``961`` data + ``960`` ancillas = **1,921 qudits, 960 readouts**.
    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"Surface code distance must be an odd integer >= 3, got {distance}")

    n_data = distance * distance
    n_anc = distance * distance - 1
    num_ctrls = max(3, math.ceil(distance / max(1, controllers_per_row))) if distance >= 5 else 3
    if distance >= 15:
        num_ctrls = min(64, max(8, distance))

    controllers = [
        ControllerSpec(
            id=f"ctrl_{i}",
            sample_rate_hz=2.0 * GHz,
            timing_grid_s=4.0 * ns,
            sync_latency_s=24.0 * ns,
            readout_demod_latency_s=120.0 * ns,
            broadcast_latency_s=40.0 * ns,
        )
        for i in range(num_ctrls)
    ]

    qudits: list[QuditSpec] = []
    lines: list[LineSpec] = []
    couplings: list[CouplingSpec] = []

    data_grid: dict[tuple[int, int], str] = {}
    idx = 0
    for r in range(distance):
        for c in range(distance):
            qid = f"q{idx}"
            data_grid[(r, c)] = qid
            cid = f"ctrl_{idx % num_ctrls}"
            freq = 4.90 * GHz + ((r * 3 + c * 5) % 11) * 45.0 * MHz
            dl = f"drive_{qid}"
            rl = f"ro_{qid}"
            qudits.append(
                QuditSpec(
                    id=qid,
                    role="data",
                    levels=3,
                    frequency_hz=freq,
                    anharmonicity_hz=-255.0 * MHz,
                    t1_s=58.0 * us + (idx % 7) * 2.0 * us,
                    t2_s=42.0 * us + (idx % 5) * 1.5 * us,
                    position=(float(c), float(r)),
                    drive_line_id=dl,
                    readout_line_id=rl,
                )
            )
            lines.append(LineSpec(id=dl, kind="drive", qudit_ids=(qid,), controller_id=cid, frequency_hz=freq))
            lines.append(LineSpec(id=rl, kind="readout", qudit_ids=(qid,), controller_id=cid, frequency_hz=6.95 * GHz + (idx % 12) * 35.0 * MHz))
            idx += 1

    # Add exactly d^2 - 1 stabilizer ancillas with nearest-neighbor couplings.
    anc_coords: list[tuple[int, int, str]] = []
    for r in range(distance - 1):
        for c in range(distance - 1):
            role = "ancilla_x" if (r + c) % 2 == 0 else "ancilla_z"
            anc_coords.append((r, c, role))
    # Boundary stabilizers: 2 * (d - 1) total -> total = (d-1)^2 + 2*(d-1) = d^2 - 1!
    for i in range(0, distance - 1, 2):
        anc_coords.append((-1, i, "ancilla_x"))
        anc_coords.append((distance - 1, i + 1, "ancilla_x"))
        anc_coords.append((i + 1, -1, "ancilla_z"))
        anc_coords.append((i, distance - 1, "ancilla_z"))

    anc_coords = anc_coords[:n_anc]
    # Fast construction for large distances (d >= 15 skips O(d^2) duplicate coupling objects if unnecessary,
    # keeping exact nearest-neighbor coupler lines).
    for a_i, (r, c, role) in enumerate(anc_coords):
        qid = f"a{a_i}"
        cid = f"ctrl_{(n_data + a_i) % num_ctrls}"
        freq = 5.35 * GHz + (a_i % 9) * 38.0 * MHz
        dl = f"drive_{qid}"
        rl = f"ro_{qid}"
        qudits.append(
            QuditSpec(
                id=qid,
                role=role,
                levels=3,
                frequency_hz=freq,
                anharmonicity_hz=-245.0 * MHz,
                t1_s=52.0 * us,
                t2_s=38.0 * us,
                position=(c + 0.5, r + 0.5),
                drive_line_id=dl,
                readout_line_id=rl,
            )
        )
        lines.append(LineSpec(id=dl, kind="drive", qudit_ids=(qid,), controller_id=cid, frequency_hz=freq))
        lines.append(LineSpec(id=rl, kind="readout", qudit_ids=(qid,), controller_id=cid, frequency_hz=7.30 * GHz + (a_i % 10) * 30.0 * MHz))

        for dr in (0, 1):
            for dc in (0, 1):
                nbr = data_grid.get((r + dr, c + dc))
                if nbr is not None:
                    cpl_id = f"cpl_{qid}_{nbr}"
                    lines.append(
                        LineSpec(
                            id=cpl_id,
                            kind="coupling",
                            qudit_ids=(qid, nbr),
                            controller_id=cid,
                            frequency_hz=6.0 * GHz,
                        )
                    )
                    couplings.append(
                        CouplingSpec(qid, nbr, kind="zz", strength_hz=150.0 * kHz, coupling_line_id=cpl_id)
                    )

    sys_name = name or ("transmon_surface17" if distance == 3 else f"transmon_surface_d{distance}")
    return QuantumSystem(
        name=sys_name,
        modality="transmon",
        controllers=controllers,
        qudits_spec=qudits,
        lines=lines,
        couplings=couplings,
        decoder_latency_s=320.0 * ns + distance * 12.0 * ns,
        metadata={"surface_code_distance": distance, "data_qubits": n_data, "ancilla_qubits": len(anc_coords)},
    )


def cat_qubit_storage() -> QuantumSystem:
    """Transmon ancilla dispersively coupled to a Kerr-cat storage mode (Fock N=8)."""
    ctrl = ControllerSpec(id="ctrl_0", sample_rate_hz=2.0 * GHz, timing_grid_s=2.0 * ns)
    qudits = [
        QuditSpec(
            id="ancilla",
            role="ancilla_z",
            levels=2,
            frequency_hz=5.40 * GHz,
            anharmonicity_hz=-240.0 * MHz,
            t1_s=80.0 * us,
            t2_s=55.0 * us,
            drive_line_id="drive_anc",
            readout_line_id="ro_anc",
        ),
        QuditSpec(
            id="storage",
            role="storage",
            levels=8,
            frequency_hz=6.80 * GHz,
            anharmonicity_hz=-3.0 * MHz,  # Self-Kerr K
            t1_s=500.0 * us,
            t2_s=400.0 * us,
            drive_line_id="drive_storage",
            readout_line_id=None,
        ),
    ]
    lines = [
        LineSpec(id="drive_anc", kind="drive", qudit_ids=("ancilla",), controller_id="ctrl_0", frequency_hz=5.40 * GHz),
        LineSpec(id="ro_anc", kind="readout", qudit_ids=("ancilla",), controller_id="ctrl_0", frequency_hz=7.40 * GHz),
        LineSpec(
            id="drive_storage",
            kind="drive",
            qudit_ids=("storage",),
            controller_id="ctrl_0",
            frequency_hz=6.80 * GHz,
            drive_strength_rad_s=2.5e8,
        ),
        LineSpec(id="cpl_disp", kind="coupling", qudit_ids=("ancilla", "storage"), controller_id="ctrl_0", frequency_hz=6.10 * GHz),
    ]
    couplings = [CouplingSpec("ancilla", "storage", kind="dispersive", strength_hz=-2.0 * MHz, coupling_line_id="cpl_disp")]
    return QuantumSystem(
        name="cat_qubit_storage",
        modality="cat",
        controllers=[ctrl],
        qudits_spec=qudits,
        lines=lines,
        couplings=couplings,
        metadata={"description": "Transmon ancilla + 8-level storage mode with chi=-2 MHz dispersive shift"},
    )


def neutral_atom_rydberg(num_atoms: int = 2, spacing_um: float = 4.0) -> QuantumSystem:
    """Neutral-atom Rydberg blockade array with distance-dependent C6 / r^6 coupling."""
    if num_atoms < 1:
        raise ValueError("num_atoms must be >= 1")
    ctrl = ControllerSpec(id="ctrl_laser_0", sample_rate_hz=1.0 * GHz, timing_grid_s=4.0 * ns)
    qudits: list[QuditSpec] = []
    lines: list[LineSpec] = []
    couplings: list[CouplingSpec] = []

    for i in range(num_atoms):
        aid = f"atom{i}"
        dl = f"drive_{aid}"
        rl = f"ro_{aid}"
        ml = f"move_{aid}"
        qudits.append(
            QuditSpec(
                id=aid,
                role="atom",
                levels=2,
                frequency_hz=0.0,
                anharmonicity_hz=0.0,
                t1_s=100.0 * us,
                t2_s=60.0 * us,
                position=(i * spacing_um, 0.0),
                drive_line_id=dl,
                readout_line_id=rl,
                move_line_id=ml,
            )
        )
        lines.append(
            LineSpec(
                id=dl,
                kind="drive",
                qudit_ids=(aid,),
                controller_id="ctrl_laser_0",
                frequency_hz=0.0,
                drive_strength_rad_s=TWO_PI * 20.0 * MHz,
            )
        )
        lines.append(LineSpec(id=rl, kind="readout", qudit_ids=(aid,), controller_id="ctrl_laser_0", frequency_hz=0.0, readout_duration_s=5.0 * us))
        lines.append(LineSpec(id=ml, kind="move", qudit_ids=(aid,), controller_id="ctrl_laser_0", frequency_hz=0.0))

    # Typical Rb-87 C6 / h ≈ 862.69 GHz * um^6; at 4 um -> ~210 MHz blockade!
    c6_hz_um6 = 862.69 * GHz
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            dx = qudits[i].position[0] - qudits[j].position[0]
            dy = qudits[i].position[1] - qudits[j].position[1]
            r = math.hypot(dx, dy)
            v_hz = c6_hz_um6 / (r ** 6)
            couplings.append(CouplingSpec(qudits[i].id, qudits[j].id, kind="rydberg", strength_hz=v_hz))

    return QuantumSystem(
        name="neutral_atom_rydberg",
        modality="neutral_atom",
        controllers=[ctrl],
        qudits_spec=qudits,
        lines=lines,
        couplings=couplings,
        metadata={"spacing_um": spacing_um, "c6_hz_um6": c6_hz_um6},
    )


_PRESET_FACTORIES = {
    "transmon_single": transmon_single,
    "transmon_pair_zz": transmon_pair_zz,
    "transmon_surface17": lambda: surface_code(3, name="transmon_surface17"),
    "cat_qubit_storage": cat_qubit_storage,
    "neutral_atom_rydberg": neutral_atom_rydberg,
}


def list_systems() -> list[str]:
    return list(_PRESET_FACTORIES.keys())


def quantum_system(name: str, **kwargs: Any) -> QuantumSystem:
    """Instantiate a built-in quantum system by name (e.g. ``'transmon_surface17'``)."""
    if name in _PRESET_FACTORIES:
        return _PRESET_FACTORIES[name]() if not kwargs else _PRESET_FACTORIES[name](**kwargs)
    if name.startswith("transmon_surface_d"):
        d = int(name.removeprefix("transmon_surface_d"))
        return surface_code(d, **kwargs)
    raise KeyError(f"Unknown quantum system {name!r}. Available: {list_systems()}")
