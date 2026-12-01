"""Small numpy/Pillow helpers. No scipy, no torch, no ONNX."""
import numpy as np
from PIL import Image


def resize_float(a, out_h, out_w):
    """Lanczos resize of a float32 array, shape (h, w). Identity is exact."""
    a = np.asarray(a, dtype=np.float32)
    if a.shape == (out_h, out_w):
        return a.copy()
    im = Image.fromarray(a, mode="F")
    return np.array(im.resize((out_w, out_h), Image.LANCZOS), dtype=np.float32)


def box_filter(a, r):
    """Box blur with edge replication, O(n) via cumulative sums."""
    if r <= 0:
        return a.copy()
    a = np.asarray(a, dtype=np.float32)
    h, w = a.shape
    ap = np.pad(a, r, mode="edge")
    # horizontal
    c = np.cumsum(ap, axis=1, dtype=np.float64)
    c = np.concatenate([np.zeros((h + 2 * r, 1)), c], axis=1)
    k = 2 * r + 1
    hsum = (c[:, k:] - c[:, :-k]) / k
    # vertical
    c = np.cumsum(hsum, axis=0, dtype=np.float64)
    c = np.concatenate([np.zeros((1, w)), c], axis=0)
    return ((c[k:, :] - c[:-k, :]) / k).astype(np.float32)


def guided_filter(I, p, r=2, eps=0.01):
    """Edge-preserving smoothing. I, p: float arrays in [0, 1]."""
    mean_I = box_filter(I, r)
    mean_p = box_filter(p, r)
    mean_Ip = box_filter(I * p, r)
    mean_II = box_filter(I * I, r)
    var_I = mean_II - mean_I * mean_I
    cov_Ip = mean_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return box_filter(a, r) * I + box_filter(b, r)


def denoise(a, strength=0.5):
    """Mild edge-preserving denoise. strength in [0, 1]."""
    if strength <= 0:
        return a.copy()
    base = guided_filter(a, a, r=2, eps=0.01)
    return np.clip(a + strength * (base - a), 0.0, 1.0).astype(np.float32)


def detail_reinject(a, k=0.3, r=2):
    """Guided-filter detail: base + k * (a - base). No edge halos."""
    base = guided_filter(a, a, r=r, eps=0.005)
    return np.clip(base + k * (a - base), 0.0, 1.0).astype(np.float32)
