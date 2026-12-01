"""Classical backend — the fallback. Lanczos + guided-filter detail.

Pure numpy/Pillow, always available. Used when the phase backend cannot
run (image too large for whole-image FFT) and as an explicit choice.
Tiled with cosine feathering so peak memory is ~one tile, not the output.
"""
import numpy as np

from .ops import box_filter, denoise, detail_reinject, resize_float


def _feather(h, w, overlap):
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if overlap:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap, dtype=np.float32))
        wy[:overlap] = ramp
        wy[-overlap:] = ramp[::-1]
        wx[:overlap] = ramp
        wx[-overlap:] = ramp[::-1]
    return wy[:, None] * wx[None, :]


def upscale_tiled(y, scale, tile=512, overlap=32):
    """Upscale a float (h, w) plane in tiles. scale may be fractional."""
    h, w = y.shape
    oh, ow = int(round(h * scale)), int(round(w * scale))
    out = np.zeros((oh, ow), dtype=np.float32)
    acc = np.zeros((oh, ow), dtype=np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            sy0, sx0 = max(0, y0 - overlap), max(0, x0 - overlap)
            sy1, sx1 = min(h, y1 + overlap), min(w, x1 + overlap)
            part = resize_float(
                y[sy0:sy1, sx0:sx1],
                int(round((sy1 - sy0) * scale)),
                int(round((sx1 - sx0) * scale)),
            )
            # crop back to the core tile in output coordinates
            oy0 = int(round((y0 - sy0) * scale))
            ox0 = int(round((x0 - sx0) * scale))
            ch, cw = int(round((y1 - y0) * scale)), int(round((x1 - x0) * scale))
            core = part[oy0:oy0 + ch, ox0:ox0 + cw]
            wgt = _feather(ch, cw, min(overlap, ch // 2, cw // 2) if min(ch, cw) > 4 else 0)
            ty0, tx0 = int(round(y0 * scale)), int(round(x0 * scale))
            out[ty0:ty0 + ch, tx0:tx0 + cw] += core * wgt
            acc[ty0:ty0 + ch, tx0:tx0 + cw] += wgt
    return np.clip(out / np.maximum(acc, 1e-6), 0.0, 1.0).astype(np.float32)


def upscale_plane(y, scale):
    """Classical upscale of one float plane: denoise -> Lanczos -> detail."""
    y = denoise(y, strength=0.3)
    if max(y.shape) * scale <= 1024:
        up = resize_float(y, int(round(y.shape[0] * scale)), int(round(y.shape[1] * scale)))
    else:
        up = upscale_tiled(y, scale)
    return detail_reinject(up, k=0.3)
