"""Tests for PulseForge waveform primitives, algebra, and spectral metrics."""

import math
import numpy as np
import pytest

import pulseforge as pf


def test_waveform_shapes_and_zero_ends():
    dur = 40 * pf.ns
    g = pf.gaussian(dur, 0.25, 8 * pf.ns, zero_ends=True)
    assert abs(g.evaluate(np.array([0.0]))[0]) < 1e-12
    assert abs(g.evaluate(np.array([dur]))[0]) < 1e-12
    assert g.peak_amplitude() == pytest.approx(0.25, rel=1e-2)

    gs = pf.gaussian_square(80 * pf.ns, 0.2, 6 * pf.ns, rise=16 * pf.ns)
    assert gs.evaluate(np.array([40 * pf.ns]))[0] == pytest.approx(0.2)

    blk = pf.blackman(dur, 0.3)
    assert abs(blk.evaluate(np.array([0.0]))[0]) < 1e-3
    assert blk.peak_amplitude() == pytest.approx(0.3, rel=1e-2)

    ch = pf.chirp(dur, 0.2, -20 * pf.MHz, 20 * pf.MHz)
    assert ch.occupied_bandwidth_hz() > 5 * pf.MHz

    th = pf.tanh_ramp(dur, 0.25, rise=8 * pf.ns)
    assert th.peak_amplitude() > 0.2

    cos_w = pf.cosine(dur, 0.2)
    assert abs(cos_w.evaluate(np.array([0.0]))[0]) < 1e-12


def test_waveform_combinators_and_operators():
    dur = 20 * pf.ns
    a = pf.square(dur, 0.2)
    b = pf.square(dur, 0.05)

    assert np.allclose((a + b).sample(num_samples=8), 0.25)
    assert np.allclose((a - b).sample(num_samples=8), 0.15)
    assert np.allclose((-a).sample(num_samples=8), -0.2)
    assert np.allclose((2.0 * b).sample(num_samples=8), 0.1)
    assert np.allclose((a * b).sample(num_samples=8), 0.01)
    assert np.allclose(pf.wf_add(a, b).sample(num_samples=8), 0.25)
    assert np.allclose(pf.wf_sub(a, b).sample(num_samples=8), 0.15)
    assert np.allclose(pf.wf_mul(a, b).sample(num_samples=8), 0.01)
    assert np.allclose(pf.wf_neg(a).sample(num_samples=8), -0.2)
    assert np.allclose(pf.wf_scale(b, 3.0).sample(num_samples=8), 0.15)


def test_derivative_and_custom_samples():
    dur = 32 * pf.ns
    g = pf.gaussian(dur, 1.0, 8 * pf.ns)
    dg = pf.derivative(g)
    mid_val = dg.evaluate(np.array([16 * pf.ns]))[0]
    assert abs(mid_val) < 1e-3  # derivative of symmetric Gaussian vanishes at center
    assert dg.evaluate(np.array([8 * pf.ns]))[0].real > 0  # rising edge

    arr = np.linspace(0, 0.5, 16) + 1j * np.linspace(-0.2, 0.2, 16)
    cs = pf.custom_samples(dur, arr)
    assert cs.sample(num_samples=16).shape == (16,)

    cust = pf.custom(dur, lambda t: 0.1 * np.sin(math.pi * t / dur))
    assert cust.peak_amplitude() == pytest.approx(0.1, rel=1e-2)


def test_drag_has_imaginary_quadrature():
    dur = 24 * pf.ns
    d = pf.drag(dur, 0.25, 6 * pf.ns, beta=0.3 * pf.ns)
    s = d.sample(num_samples=48)
    # Analytical peak of |amp * beta * dg/dt| = 0.25 * 0.3 / 6 * exp(-0.5) ≈ 0.00758
    assert np.max(np.abs(s.imag)) == pytest.approx(0.25 * 0.3 / 6.0 * math.exp(-0.5), rel=0.02)
    assert s[11].imag > 0 and s[36].imag < 0
