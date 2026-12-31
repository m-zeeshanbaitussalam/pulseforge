"""Physical unit constants and human-readable formatting helpers.

All durations inside PulseForge IR are stored in seconds (float) and all angular
frequencies in rad/s (float). Ordinary frequencies (Hz, kHz, MHz, GHz) are
provided for readability and converted explicitly with ``2 * pi`` when entering
Hamiltonian expressions.
"""

from __future__ import annotations

import math

# Time units (base: seconds)
s: float = 1.0
ms: float = 1e-3
us: float = 1e-6
ns: float = 1e-9
ps: float = 1e-12

# Frequency units (base: Hz)
Hz: float = 1.0
kHz: float = 1e3
MHz: float = 1e6
GHz: float = 1e9

# Angle units (base: radians)
rad: float = 1.0
deg: float = math.pi / 180.0
TWO_PI: float = 2.0 * math.pi


def format_duration(seconds: float) -> str:
    """Format a duration in seconds using the cleanest SI prefix."""
    abs_s = abs(seconds)
    if abs_s == 0.0:
        return "0 ns"
    if abs_s < 1e-9:
        val = seconds / ps
        return f"{val:.3g} ps"
    if abs_s < 1e-6:
        val = seconds / ns
        return f"{val:.4g} ns"
    if abs_s < 1e-3:
        val = seconds / us
        return f"{val:.4g} µs"
    if abs_s < 1.0:
        val = seconds / ms
        return f"{val:.4g} ms"
    return f"{seconds:.4g} s"


def format_frequency(hz: float) -> str:
    """Format a frequency in Hz using the cleanest SI prefix."""
    abs_hz = abs(hz)
    if abs_hz == 0.0:
        return "0 Hz"
    if abs_hz >= 1e9:
        return f"{hz / GHz:.4g} GHz"
    if abs_hz >= 1e6:
        return f"{hz / MHz:.4g} MHz"
    if abs_hz >= 1e3:
        return f"{hz / kHz:.4g} kHz"
    return f"{hz:.4g} Hz"


def quantize_to_grid(seconds: float, dt: float) -> int:
    """Convert a duration in seconds to an integer sample count on grid ``dt``."""
    if dt <= 0:
        raise ValueError(f"Sample step dt must be positive, got {dt}")
    return max(0, int(round(seconds / dt)))


def align_duration(seconds: float, grid: float, mode: str = "nearest") -> float:
    """Align a duration in seconds to a hardware timing grid."""
    if grid <= 0:
        return seconds
    ratio = seconds / grid
    if mode == "ceil":
        steps = math.ceil(ratio - 1e-12)
    elif mode == "floor":
        steps = math.floor(ratio + 1e-12)
    else:
        steps = round(ratio)
    return max(0, steps) * grid
