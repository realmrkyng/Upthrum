"""Python API, used by the HTTP service in server.py.

    from upthrum2 import enhance, enhance_file
    enhance_file("photo.jpg", "photo_4x.png", scale=4)  # phase backend
    enhance_file("photo.jpg", "photo_4x.png", scale=2, backend="classical")
"""
from dataclasses import dataclass

import numpy as np

from . import classical, phase
from .imageio import load, save
from .ops import box_filter

MAX_PIXELS_PHASE = 4_000_000  # phase backend is whole-image FFT; above this, classical


@dataclass
class EnhanceOptions:
    scale: float = 2.0
    backend: str = "phase"  # "phase" | "classical" | "auto"


def _rgb_to_ycbcr(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y.astype(np.float32), cb.astype(np.float32), cr.astype(np.float32)


def _ycbcr_to_rgb(y, cb, cr):
    cb = cb - 0.5
    cr = cr - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def enhance(rgb, scale=2.0, backend="phase"):
    """Upscale a float RGB array in [0, 1], shape (h, w, 3). Returns float RGB."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("enhance() expects an RGB array of shape (h, w, 3)")
    if not (1.0 <= scale <= 8.0):
        raise ValueError("scale must be between 1 and 8")
    use = backend
    if backend == "auto":
        use = "phase" if rgb.shape[0] * rgb.shape[1] <= MAX_PIXELS_PHASE else "classical"
    if use == "phase" and rgb.shape[0] * rgb.shape[1] > MAX_PIXELS_PHASE:
        use = "classical"  # whole-image FFT would blow memory; fall back
    y, cb, cr = _rgb_to_ycbcr(np.clip(rgb, 0.0, 1.0))
    fn = phase.upscale_plane if use == "phase" else classical.upscale_plane
    y2 = fn(y, scale)
    oh, ow = y2.shape
    # Chroma is smooth: plain Lanczos is correct here, no phase work needed.
    from .ops import resize_float

    cb2 = resize_float(cb, oh, ow)
    cr2 = resize_float(cr, oh, ow)
    # Chroma cleanup: light blur of chroma removes colour speckle.
    cb2 = box_filter(cb2, 1)
    cr2 = box_filter(cr2, 1)
    return np.clip(_ycbcr_to_rgb(y2, cb2, cr2), 0.0, 1.0).astype(np.float32)


def enhance_file(in_path, out_path, scale=2.0, backend="phase"):
    """Upscale one image file. Returns (out_path, (out_h, out_w))."""
    rgb, alpha, icc, exif = load(in_path)
    out = enhance(rgb, scale=scale, backend=backend)
    alpha2 = None
    if alpha is not None:
        from .ops import resize_float

        alpha2 = resize_float(alpha, out.shape[0], out.shape[1])
    save(out_path, out, alpha=alpha2, icc=icc, exif=exif)
    return out_path, (out.shape[0], out.shape[1])
