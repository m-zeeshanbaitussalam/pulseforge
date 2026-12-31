"""Analytic, composite, and sampled pulse waveforms with spectral diagnostics.

Supports every waveform primitive and combinator from CUDA-Q Pulse plus Python
operator overloads (``+``, ``-``, ``*``, unary ``-``), ``blackman``, ``chirp``,
and hardware-oriented metrics (peak amplitude, pulse area, RMS power, and
estimated 99% occupied bandwidth).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import math

import numpy as np


@dataclass(frozen=True)
class Waveform:
    """Immutable pulse envelope specification with lazy vectorized evaluation."""

    kind: str
    duration: float
    params: dict[str, Any] = field(default_factory=dict)
    _custom_fn: Callable[[np.ndarray], np.ndarray] | None = field(
        default=None, repr=False, compare=False
    )
    _samples: np.ndarray | None = field(default=None, repr=False, compare=False)
    _children: tuple[Waveform, ...] = field(default_factory=tuple, repr=False)

    def __post_init__(self) -> None:
        if self.duration < 0:
            raise ValueError(f"Waveform duration must be non-negative, got {self.duration}")

    def sample(self, dt: float | None = None, *, num_samples: int | None = None) -> np.ndarray:
        """Evaluate complex envelope ``I(t) + i Q(t)`` at sample centers."""
        if self.duration == 0:
            return np.zeros(0, dtype=np.complex128)
        if num_samples is None:
            if dt is None or dt <= 0:
                raise ValueError("Provide either a positive dt or num_samples.")
            num_samples = max(1, int(round(self.duration / dt)))
        if num_samples <= 0:
            return np.zeros(0, dtype=np.complex128)
        step = self.duration / num_samples
        t = (np.arange(num_samples, dtype=np.float64) + 0.5) * step
        return self.evaluate(t)

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the complex waveform at arbitrary timestamps ``t`` in ``[0, duration]``."""
        t = np.asarray(t, dtype=np.float64)
        out = np.zeros(t.shape, dtype=np.complex128)
        if self.duration <= 0 or t.size == 0:
            return out
        in_window = (t >= 0.0) & (t <= self.duration)
        if not np.any(in_window):
            return out
        tw = t[in_window]
        k = self.kind
        p = self.params

        if k == "square":
            amp = complex(p["amplitude"])
            out[in_window] = amp

        elif k == "gaussian":
            amp = complex(p["amplitude"])
            sigma = float(p["sigma"])
            t0 = float(p.get("center", 0.5 * self.duration))
            g = np.exp(-0.5 * ((tw - t0) / sigma) ** 2)
            if p.get("zero_ends", False):
                edge = math.exp(-0.5 * ((0.0 - t0) / sigma) ** 2)
                denom = max(1.0 - edge, 1e-12)
                g = (g - edge) / denom
            out[in_window] = amp * g

        elif k == "gaussian_square":
            amp = complex(p["amplitude"])
            sigma = float(p["sigma"])
            rise = float(p["rise"])
            env = np.ones_like(tw)
            left = tw < rise
            right = tw > (self.duration - rise)
            if np.any(left):
                env[left] = np.exp(-0.5 * ((tw[left] - rise) / sigma) ** 2)
            if np.any(right):
                env[right] = np.exp(-0.5 * ((tw[right] - (self.duration - rise)) / sigma) ** 2)
            out[in_window] = amp * env

        elif k == "drag":
            amp = complex(p["amplitude"])
            sigma = float(p["sigma"])
            beta = float(p["beta"])
            t0 = float(p.get("center", 0.5 * self.duration))
            g = np.exp(-0.5 * ((tw - t0) / sigma) ** 2)
            if p.get("zero_ends", False):
                edge = math.exp(-0.5 * ((0.0 - t0) / sigma) ** 2)
                denom = max(1.0 - edge, 1e-12)
                g_scaled = (g - edge) / denom
                dg = -((tw - t0) / (sigma * sigma)) * g / denom
                out[in_window] = amp * (g_scaled + 1j * beta * dg)
            else:
                dg = -((tw - t0) / (sigma * sigma)) * g
                out[in_window] = amp * (g + 1j * beta * dg)

        elif k == "cosine":
            amp = complex(p["amplitude"])
            phase = float(p.get("phase", 0.0))
            cycles = float(p.get("cycles", 0.5))
            if cycles == 0.5 and phase == 0.0:
                # Raised cosine envelope (starts and ends at 0)
                out[in_window] = amp * 0.5 * (1.0 - np.cos(2.0 * math.pi * tw / self.duration))
            else:
                out[in_window] = amp * np.cos(2.0 * math.pi * cycles * tw / self.duration + phase)

        elif k == "tanh_ramp":
            amp = complex(p["amplitude"])
            rise = float(p["rise"])
            steepness = float(p.get("steepness", 2.0 / max(rise, 1e-15)))
            up = 0.5 * (1.0 + np.tanh(steepness * (tw - 0.5 * rise)))
            down = 0.5 * (1.0 + np.tanh(steepness * ((self.duration - 0.5 * rise) - tw)))
            out[in_window] = amp * (up * down)

        elif k == "blackman":
            amp = complex(p["amplitude"])
            x = 2.0 * math.pi * tw / self.duration
            env = 0.42 - 0.5 * np.cos(x) + 0.08 * np.cos(2.0 * x)
            out[in_window] = amp * np.clip(env, 0.0, 1.0)

        elif k == "chirp":
            amp = complex(p["amplitude"])
            f_start = float(p["f_start"])
            f_end = float(p["f_end"])
            slope = (f_end - f_start) / self.duration
            phase = 2.0 * math.pi * (f_start * tw + 0.5 * slope * tw * tw)
            env = 0.5 * (1.0 - np.cos(2.0 * math.pi * tw / self.duration)) if p.get("windowed", True) else 1.0
            out[in_window] = amp * env * np.exp(1j * phase)

        elif k == "custom":
            if self._custom_fn is None:
                raise ValueError("Custom waveform missing callable.")
            vals = np.asarray(self._custom_fn(tw), dtype=np.complex128)
            out[in_window] = vals

        elif k == "custom_samples":
            if self._samples is None or self._samples.size == 0:
                return out
            interp_mode = p.get("interpolation", "zoh")
            n = self._samples.size
            if interp_mode == "zoh":
                idx = np.floor((tw / self.duration) * n).astype(np.int64)
                idx = np.clip(idx, 0, n - 1)
                out[in_window] = self._samples[idx]
            else:
                xs = np.linspace(0.0, self.duration, n, endpoint=True)
                re = np.interp(tw, xs, self._samples.real)
                im = np.interp(tw, xs, self._samples.imag)
                out[in_window] = re + 1j * im

        elif k == "derivative":
            child = self._children[0]
            eps = max(self.duration * 1e-4, 1e-13)
            scale = float(p.get("scale", 1.0))
            val_p = child.evaluate(np.clip(tw + eps, 0.0, self.duration))
            val_m = child.evaluate(np.clip(tw - eps, 0.0, self.duration))
            out[in_window] = scale * (val_p - val_m) / (2.0 * eps)

        elif k == "add":
            a, b = self._children
            out[in_window] = a.evaluate(tw) + b.evaluate(tw)

        elif k == "sub":
            a, b = self._children
            out[in_window] = a.evaluate(tw) - b.evaluate(tw)

        elif k == "mul":
            a, b = self._children
            out[in_window] = a.evaluate(tw) * b.evaluate(tw)

        elif k == "neg":
            out[in_window] = -self._children[0].evaluate(tw)

        elif k == "scale":
            factor = complex(p["factor"])
            out[in_window] = factor * self._children[0].evaluate(tw)

        elif k == "phase_shift":
            phi = float(p["phase"])
            out[in_window] = self._children[0].evaluate(tw) * np.exp(1j * phi)

        else:
            raise ValueError(f"Unknown waveform kind: {k!r}")

        return out

    def peak_amplitude(self, dt: float | None = None) -> float:
        """Maximum ``|Ω(t)|`` across the waveform."""
        if self.duration <= 0:
            return 0.0
        samples = self.sample(num_samples=256) if dt is None else self.sample(dt=dt)
        return float(np.max(np.abs(samples))) if samples.size else 0.0

    def area(self, num_samples: int = 256) -> complex:
        """Integrated complex pulse area ``∫ Ω(t) dt``."""
        if self.duration <= 0:
            return 0j
        samples = self.sample(num_samples=num_samples)
        return complex(np.sum(samples) * (self.duration / num_samples))

    def rms_amplitude(self, num_samples: int = 256) -> float:
        """Root-mean-square envelope amplitude."""
        if self.duration <= 0:
            return 0.0
        samples = self.sample(num_samples=num_samples)
        return float(np.sqrt(np.mean(np.abs(samples) ** 2)))

    def occupied_bandwidth_hz(self, fraction: float = 0.99, num_samples: int = 512) -> float:
        """Estimate two-sided occupied bandwidth containing ``fraction`` of pulse energy."""
        if self.duration <= 0:
            return 0.0
        samples = self.sample(num_samples=num_samples)
        if np.allclose(samples, 0.0):
            return 0.0
        dt = self.duration / num_samples
        pad = max(2048, num_samples * 4)
        spec = np.fft.fftshift(np.fft.fft(samples, n=pad))
        freqs = np.fft.fftshift(np.fft.fftfreq(pad, d=dt))
        power = np.abs(spec) ** 2
        total = float(np.sum(power))
        if total <= 0:
            return 0.0
        cdf = np.cumsum(power) / total
        lo = float(freqs[np.searchsorted(cdf, 0.5 * (1.0 - fraction))])
        hi = float(freqs[min(len(freqs) - 1, np.searchsorted(cdf, 1.0 - 0.5 * (1.0 - fraction)))])
        return max(0.0, hi - lo)

    def to_dict(self, *, preview_samples: int = 0) -> dict[str, Any]:
        """Serialize waveform specification to a JSON-safe dictionary."""
        data: dict[str, Any] = {
            "kind": self.kind,
            "duration": self.duration,
            "params": {
                k: ({"re": v.real, "im": v.imag} if isinstance(v, complex) else v)
                for k, v in self.params.items()
            },
        }
        if self._children:
            data["children"] = [c.to_dict() for c in self._children]
        if self._samples is not None:
            data["samples_re"] = self._samples.real.tolist()
            data["samples_im"] = self._samples.imag.tolist()
        if preview_samples > 0 and self.duration > 0:
            s = self.sample(num_samples=preview_samples)
            data["preview"] = {
                "i": np.round(s.real, 8).tolist(),
                "q": np.round(s.imag, 8).tolist(),
            }
        return data

    # Operator overloads for ergonomic waveform algebra
    def __add__(self, other: Waveform) -> Waveform:
        return wf_add(self, other)

    def __sub__(self, other: Waveform) -> Waveform:
        return wf_sub(self, other)

    def __mul__(self, other: Waveform | float | complex) -> Waveform:
        if isinstance(other, Waveform):
            return wf_mul(self, other)
        return wf_scale(self, complex(other))

    def __rmul__(self, other: float | complex) -> Waveform:
        return wf_scale(self, complex(other))

    def __neg__(self) -> Waveform:
        return wf_neg(self)


def _match_duration(a: Waveform, b: Waveform) -> float:
    return max(a.duration, b.duration)


def gaussian(
    duration: float,
    amplitude: complex,
    sigma: float,
    *,
    center: float | None = None,
    zero_ends: bool = False,
) -> Waveform:
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    params: dict[str, Any] = {"amplitude": complex(amplitude), "sigma": float(sigma), "zero_ends": bool(zero_ends)}
    if center is not None:
        params["center"] = float(center)
    return Waveform("gaussian", float(duration), params)


def gaussian_square(
    duration: float,
    amplitude: complex,
    sigma: float,
    rise: float,
) -> Waveform:
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if rise < 0 or 2.0 * rise > duration:
        raise ValueError(f"rise={rise} must satisfy 0 <= 2*rise <= duration={duration}")
    return Waveform(
        "gaussian_square",
        float(duration),
        {"amplitude": complex(amplitude), "sigma": float(sigma), "rise": float(rise)},
    )


def drag(
    duration: float,
    amplitude: complex,
    sigma: float,
    beta: float,
    *,
    center: float | None = None,
    zero_ends: bool = False,
) -> Waveform:
    """DRAG pulse ``Ω(t) = A * (g(t) + i * beta * dg/dt)`` (``beta`` in seconds)."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    params: dict[str, Any] = {
        "amplitude": complex(amplitude),
        "sigma": float(sigma),
        "beta": float(beta),
        "zero_ends": bool(zero_ends),
    }
    if center is not None:
        params["center"] = float(center)
    return Waveform("drag", float(duration), params)


def drag_beta_for_anharmonicity(anharmonicity_rad_s: float, lam: float = 0.5) -> float:
    """Compute leakage-minimizing DRAG coefficient ``beta = +lam / alpha`` in seconds.

    For ``H0 = (alpha/2) n(n-1)`` (transmon ``alpha < 0``) and ``Omega = g + i beta g'``,
    positive ``lam`` yields ``beta < 0``, suppressing ``|2>`` leakage by ~10-20x on fast pulses.
    """
    if anharmonicity_rad_s == 0:
        raise ValueError("anharmonicity_rad_s must be non-zero")
    return float(lam) / float(anharmonicity_rad_s)


def square(duration: float, amplitude: complex) -> Waveform:
    return Waveform("square", float(duration), {"amplitude": complex(amplitude)})


def cosine(
    duration: float,
    amplitude: complex,
    *,
    phase: float = 0.0,
    cycles: float = 0.5,
) -> Waveform:
    return Waveform(
        "cosine",
        float(duration),
        {"amplitude": complex(amplitude), "phase": float(phase), "cycles": float(cycles)},
    )


def tanh_ramp(
    duration: float,
    amplitude: complex,
    rise: float,
    *,
    steepness: float | None = None,
) -> Waveform:
    if rise <= 0:
        raise ValueError(f"rise must be positive, got {rise}")
    params: dict[str, Any] = {"amplitude": complex(amplitude), "rise": float(rise)}
    if steepness is not None:
        params["steepness"] = float(steepness)
    return Waveform("tanh_ramp", float(duration), params)


def blackman(duration: float, amplitude: complex) -> Waveform:
    """Blackman window envelope with low sidelobe leakage."""
    return Waveform("blackman", float(duration), {"amplitude": complex(amplitude)})


def chirp(
    duration: float,
    amplitude: complex,
    f_start: float,
    f_end: float,
    *,
    windowed: bool = True,
) -> Waveform:
    """Linear frequency-swept chirp pulse (frequencies in Hz relative to carrier)."""
    return Waveform(
        "chirp",
        float(duration),
        {
            "amplitude": complex(amplitude),
            "f_start": float(f_start),
            "f_end": float(f_end),
            "windowed": bool(windowed),
        },
    )


def derivative(wf: Waveform, *, scale: float = 1.0) -> Waveform:
    return Waveform("derivative", wf.duration, {"scale": float(scale)}, _children=(wf,))


def custom(duration: float, fn: Callable[[np.ndarray], np.ndarray], *, name: str = "custom") -> Waveform:
    return Waveform("custom", float(duration), {"name": name}, _custom_fn=fn)


def custom_samples(
    duration: float,
    samples: np.ndarray | list[complex],
    *,
    interpolation: str = "zoh",
) -> Waveform:
    """Piecewise-sampled waveform (defaults to ``'zoh'`` zero-order hold matching AWG/GRAPE)."""
    arr = np.asarray(samples, dtype=np.complex128).copy()
    if arr.ndim != 1:
        raise ValueError(f"custom_samples expects a 1D array, got shape {arr.shape}")
    if interpolation not in ("zoh", "linear"):
        raise ValueError(f"interpolation must be 'zoh' or 'linear', got {interpolation!r}")
    return Waveform(
        "custom_samples",
        float(duration),
        {"count": int(arr.size), "interpolation": interpolation},
        _samples=arr,
    )


def wf_add(a: Waveform, b: Waveform) -> Waveform:
    return Waveform("add", _match_duration(a, b), _children=(a, b))


def wf_sub(a: Waveform, b: Waveform) -> Waveform:
    return Waveform("sub", _match_duration(a, b), _children=(a, b))


def wf_mul(a: Waveform, b: Waveform) -> Waveform:
    return Waveform("mul", _match_duration(a, b), _children=(a, b))


def wf_neg(wf: Waveform) -> Waveform:
    return Waveform("neg", wf.duration, _children=(wf,))


def wf_scale(wf: Waveform, factor: complex) -> Waveform:
    return Waveform("scale", wf.duration, {"factor": complex(factor)}, _children=(wf,))


def wf_phase_shift(wf: Waveform, phase: float) -> Waveform:
    """Multiply waveform by constant complex phase ``exp(i * phase)``."""
    return Waveform("phase_shift", wf.duration, {"phase": float(phase)}, _children=(wf,))
