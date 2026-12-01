"""Core invariants only. Offline, no network, no model files."""
import numpy as np
import pytest

from upthrum2 import classical, phase
from upthrum2.api import enhance


def _gray(h=64, w=64):
    rng = np.random.default_rng(0)
    return rng.random((h, w), dtype=np.float32)


def test_scale1_identity_phase():
    y = _gray()
    out = phase.upscale_plane(y, 1.0)
    assert out.shape == y.shape
    assert np.abs(out - y).max() < 0.05, np.abs(out - y).max()


def test_dc_preserved_phase():
    y = _gray()
    out = phase.upscale_plane(y, 2.0)
    assert abs(float(out.mean()) - float(y.mean())) < 0.01


def test_nyquist_not_attenuated():
    # Sinusoid at a band centre (0.10 cycles/px), 2x upscale.
    x = np.arange(64, dtype=np.float32)
    y = 0.5 + 0.4 * np.sin(2 * np.pi * 0.10 * x)[None, :].repeat(64, axis=0)
    out = phase.upscale_plane(y.astype(np.float32), 2.0)
    assert out.max() - out.min() > 0.4, out.max() - out.min()  # was 0.8 in, must not collapse


def test_step_edge_sharper_than_lanczos():
    from upthrum2.ops import resize_float

    y = np.zeros((64, 64), dtype=np.float32)
    y[:, 32:] = 1.0
    p = phase.upscale_plane(y, 2.0)
    l = resize_float(y, 128, 128)

    def edge_width(a):
        row = a[64]
        i10 = np.argmax(row > 0.1)
        i90 = np.argmax(row > 0.9)
        return i90 - i10

    assert edge_width(p) <= edge_width(l) + 1, (edge_width(p), edge_width(l))


def test_classical_fallback_runs():
    y = _gray()
    out = classical.upscale_plane(y, 4.0)
    assert out.shape == (256, 256)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_api_rgb_2x():
    rng = np.random.default_rng(1)
    rgb = rng.random((32, 48, 3), dtype=np.float32)
    out = enhance(rgb, scale=2.0, backend="phase")
    assert out.shape == (64, 96, 3)
    assert abs(float(out.mean()) - float(rgb.mean())) < 0.05
