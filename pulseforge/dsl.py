"""Thread-safe Python Pulse DSL (``@pulse_kernel``) using contextvars.

Unlike global-mutable tracers, ``contextvars`` keeps tracing completely safe on
concurrent threads and free-threaded Python (``Py_GIL_DISABLED``) builds.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence
import functools

from pulseforge.ir import PulseIR, PulseOp
from pulseforge.system import LineRef, QuantumSystem, QuditRef
from pulseforge.waveforms import Waveform


@dataclass
class ClassicalValue:
    """Symbolic handle for a readout result or external decoder decision."""

    name: str
    producer_op_id: int
    kind: str = "bool"  # "bool", "int", "syndrome", "correction"

    def __repr__(self) -> str:
        return f"ClassicalValue({self.name!r}, op=%{self.producer_op_id})"


class _TraceContext:
    """Per-invocation trace recorder collecting PulseOps into a PulseIR."""

    __slots__ = (
        "name",
        "system",
        "ops",
        "_next_id",
        "_active_cond",
        "_active_deps",
        "_last_acquire_by_line",
        "_last_call_id",
    )

    def __init__(self, name: str, system: QuantumSystem | None = None) -> None:
        self.name = name
        self.system = system
        self.ops: list[PulseOp] = []
        self._next_id = 0
        self._active_cond: str | None = None
        self._active_deps: tuple[int, ...] = ()
        self._last_acquire_by_line: dict[str, int] = {}
        self._last_call_id: int | None = None

    def bind_system(self, system: QuantumSystem) -> None:
        if self.system is None:
            self.system = system
        elif self.system is not system and self.system.name != system.name:
            raise ValueError(
                f"Kernel {self.name!r} mixes references from {self.system.name!r} and {system.name!r}"
            )

    def emit(
        self,
        kind: str,
        *,
        line: LineRef | None = None,
        qudits: tuple[QuditRef, ...] = (),
        waveform: Waveform | None = None,
        duration: float = 0.0,
        params: dict[str, Any] | None = None,
        depends_on: tuple[int, ...] = (),
        label: str | None = None,
    ) -> int:
        op_id = self._next_id
        self._next_id += 1
        line_id: str | None = None
        ctrl_id: str | None = None
        q_ids: tuple[str, ...] = tuple(q.id for q in qudits)
        if line is not None:
            self.bind_system(line.system)
            line_id = line.id
            ctrl_id = line.spec.controller_id
            if not q_ids:
                q_ids = line.spec.qudit_ids
        elif qudits:
            self.bind_system(qudits[0].system)

        merged_params = {} if params is None else dict(params)
        if self._active_cond is not None and "cond" not in merged_params:
            merged_params["cond"] = self._active_cond

        all_deps = tuple(dict.fromkeys((*self._active_deps, *depends_on)))
        self.ops.append(
            PulseOp(
                op_id=op_id,
                kind=kind,
                line_id=line_id,
                controller_id=ctrl_id,
                qudit_ids=q_ids,
                waveform=waveform,
                duration=float(duration),
                params=merged_params,
                depends_on=all_deps,
                label=label,
            )
        )
        return op_id


_CURRENT_CTX: ContextVar[_TraceContext | None] = ContextVar("_pulseforge_trace_ctx", default=None)


def _require_ctx() -> _TraceContext:
    ctx = _CURRENT_CTX.get()
    if ctx is None:
        raise RuntimeError(
            "Pulse DSL operation called outside a @pulse_kernel or trace_kernel() context."
        )
    return ctx


# ---------------------------------------------------------------------------
# Hardware Line Lookups (mirrors & extends CUDA-Q Pulse)
# ---------------------------------------------------------------------------


def get_drive_line(qudit: QuditRef) -> LineRef:
    return qudit.system.drive_line(qudit)


def get_readout_line(qudit: QuditRef) -> LineRef:
    return qudit.system.readout_line(qudit)


def get_coupling_line(qudit_a: QuditRef, qudit_b: QuditRef) -> LineRef:
    return qudit_a.system.coupling_line(qudit_a, qudit_b)


def get_move_line(qudit: QuditRef) -> LineRef:
    return qudit.system.move_line(qudit)


# ---------------------------------------------------------------------------
# Pulse & Control Operations
# ---------------------------------------------------------------------------


def drive(line: LineRef, waveform: Waveform, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("drive", line=line, waveform=waveform, duration=waveform.duration, label=label)


def readout(line: LineRef, waveform: Waveform, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("readout", line=line, waveform=waveform, duration=waveform.duration, label=label)


def probe(line: LineRef, waveform: Waveform, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("probe", line=line, waveform=waveform, duration=waveform.duration, label=label)


def move(line: LineRef, waveform: Waveform, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("move", line=line, waveform=waveform, duration=waveform.duration, label=label)


def acquire(
    line: LineRef,
    duration: float | None = None,
    *,
    register: str | None = None,
    label: str | None = None,
) -> ClassicalValue:
    ctx = _require_ctx()
    dur = line.spec.readout_duration_s if duration is None else float(duration)
    reg = register or f"m_{len(ctx.ops)}"
    op_id = ctx.emit("acquire", line=line, duration=dur, params={"register": reg}, label=label)
    ctx._last_acquire_by_line[line.id] = op_id
    return ClassicalValue(reg, op_id, kind="bool")


def wait(target: LineRef | QuditRef, duration: float, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    if isinstance(target, QuditRef):
        line = get_drive_line(target)
    else:
        line = target
    return ctx.emit("wait", line=line, duration=float(duration), label=label)


def sync(*targets: LineRef | QuditRef, label: str | None = None) -> int:
    ctx = _require_ctx()
    line_ids: list[str] = []
    qudits: list[QuditRef] = []
    ctrl_ids: list[str] = []
    for t in targets:
        if isinstance(t, QuditRef):
            ctx.bind_system(t.system)
            qudits.append(t)
            if t.spec.drive_line_id:
                line_ids.append(t.spec.drive_line_id)
                ctrl_ids.append(t.system.line_map[t.spec.drive_line_id].controller_id)
        else:
            ctx.bind_system(t.system)
            line_ids.append(t.id)
            ctrl_ids.append(t.spec.controller_id)
    unique_lines = tuple(dict.fromkeys(line_ids))
    unique_ctrls = tuple(dict.fromkeys(ctrl_ids))
    return ctx.emit(
        "sync",
        qudits=tuple(qudits),
        duration=0.0,
        params={"line_ids": unique_lines, "controller_ids": unique_ctrls},
        label=label,
    )


def barrier(*targets: LineRef | QuditRef, label: str | None = None) -> int:
    """Alias for ``sync`` matching Qiskit/OpenQASM conventions."""
    return sync(*targets, label=label)


def set_frequency(line: LineRef, frequency_hz: float, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("set_frequency", line=line, duration=0.0, params={"frequency_hz": float(frequency_hz)}, label=label)


def shift_frequency(line: LineRef, delta_hz: float, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("shift_frequency", line=line, duration=0.0, params={"frequency_hz": float(delta_hz)}, label=label)


def set_phase(line: LineRef, phase_rad: float, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("set_phase", line=line, duration=0.0, params={"phase": float(phase_rad)}, label=label)


def shift_phase(line: LineRef, delta_rad: float, *, label: str | None = None) -> int:
    ctx = _require_ctx()
    return ctx.emit("shift_phase", line=line, duration=0.0, params={"phase": float(delta_rad)}, label=label)


def call(
    name: str,
    *args: Any,
    latency_s: float = 0.0,
    budget_s: float | None = None,
    link_latency_s: float = 0.0,
    label: str | None = None,
) -> ClassicalValue:
    """Invoke a real-time external classical function (e.g., GPU QEC decoder)."""
    ctx = _require_ctx()
    deps: list[int] = []
    arg_names: list[str] = []
    for a in args:
        if isinstance(a, ClassicalValue):
            deps.append(a.producer_op_id)
            arg_names.append(a.name)
        elif isinstance(a, (list, tuple)):
            for item in a:
                if isinstance(item, ClassicalValue):
                    deps.append(item.producer_op_id)
                    arg_names.append(item.name)
        else:
            arg_names.append(repr(a))
    params: dict[str, Any] = {
        "name": name,
        "args": arg_names,
        "latency_s": float(latency_s),
        "link_latency_s": float(link_latency_s),
    }
    if budget_s is not None:
        params["budget_s"] = float(budget_s)
    op_id = ctx.emit(
        "call",
        duration=float(latency_s) + float(link_latency_s),
        params=params,
        depends_on=tuple(deps),
        label=label,
    )
    ctx._last_call_id = op_id
    return ClassicalValue(f"{name}_out_{op_id}", op_id, kind="correction")


@contextmanager
def when(cond: ClassicalValue, *, negated: bool = False) -> Iterator[None]:
    """Context manager marking enclosed pulse ops conditional on a classical decision."""
    ctx = _require_ctx()
    prev_cond = ctx._active_cond
    prev_deps = ctx._active_deps
    ctx._active_cond = f"!{cond.name}" if negated else cond.name
    ctx._active_deps = tuple(dict.fromkeys((*prev_deps, cond.producer_op_id)))
    try:
        yield
    finally:
        ctx._active_cond = prev_cond
        ctx._active_deps = prev_deps


def if_cond(
    cond: ClassicalValue,
    then_fn: Callable[[], Any],
    else_fn: Callable[[], Any] | None = None,
) -> None:
    """Functional conditional branch helper for measure-and-react kernels."""
    with when(cond, negated=False):
        then_fn()
    if else_fn is not None:
        with when(cond, negated=True):
            else_fn()


def _infer_system(args: tuple[Any, ...], kwargs: dict[str, Any]) -> QuantumSystem | None:
    def _scan(obj: Any) -> QuantumSystem | None:
        if isinstance(obj, (QuditRef, LineRef)):
            return obj.system
        if isinstance(obj, QuantumSystem):
            return obj
        if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for item in obj:
                found = _scan(item)
                if found is not None:
                    return found
        return None

    for a in args:
        found = _scan(a)
        if found is not None:
            return found
    for v in kwargs.values():
        found = _scan(v)
        if found is not None:
            return found
    return None


class PulseKernel:
    """Wrapped ``@pulse_kernel`` callable supporting ``.trace()``, ``.lower()``, and ``.compile()``."""

    def __init__(self, fn: Callable[..., Any], *, name: str | None = None) -> None:
        self._fn = fn
        self.name = name or fn.__name__
        functools.update_wrapper(self, fn)

    def trace(self, *args: Any, system: QuantumSystem | None = None, **kwargs: Any) -> tuple[PulseIR, QuantumSystem]:
        inferred = system or _infer_system(args, kwargs)
        ctx = _TraceContext(self.name, inferred)
        token = _CURRENT_CTX.set(ctx)
        try:
            self._fn(*args, **kwargs)
        finally:
            _CURRENT_CTX.reset(token)
        if ctx.system is None:
            raise ValueError(
                f"Could not infer QuantumSystem for kernel {self.name!r}. Pass a QuditRef/LineRef or system=..."
            )
        ir = PulseIR(
            name=self.name,
            system_name=ctx.system.name,
            ops=ctx.ops,
            metadata={"source_fn": self.name},
        )
        return ir, ctx.system

    def lower(
        self,
        *args: Any,
        system: QuantumSystem | None = None,
        schedule_mode: str = "asap",
        optimize: bool = True,
        strict_latency: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Trace, optimize, schedule, and verify latency budgets — returning ``CompiledProgram``."""
        from pulseforge.compiler import compile_ir

        ir, sys_obj = self.trace(*args, system=system, **kwargs)
        return compile_ir(
            ir,
            sys_obj,
            schedule_mode=schedule_mode,
            optimize=optimize,
            strict_latency=strict_latency,
        )

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        return self.lower(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # If called inside another @pulse_kernel, inline-trace into the active context!
        if _CURRENT_CTX.get() is not None:
            return self._fn(*args, **kwargs)
        return self.lower(*args, **kwargs)


def pulse_kernel(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Decorator defining a PulseForge quantum pulse kernel."""
    if fn is not None:
        return PulseKernel(fn, name=name)
    return lambda f: PulseKernel(f, name=name)


# Alias for ergonomic parity with CUDA-Q Pulse
kernel = pulse_kernel
