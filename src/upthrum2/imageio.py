"""Load / save images. Pillow only. Alpha and ICC/EXIF are passed through."""
import numpy as np
from PIL import Image


def load(path):
    """Return (rgb_float_array [0,1] (h,w,3), alpha_float_or_None, icc, exif)."""
    im = Image.open(path)
    icc = im.info.get("icc_profile")
    exif = im.info.get("exif")
    alpha = None
    if im.mode in ("RGBA", "LA", "PA"):
        alpha = np.asarray(im.getchannel("A"), dtype=np.float32) / 255.0
    rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return arr, alpha, icc, exif


def save(path, arr, alpha=None, icc=None, exif=None, format=None):
    """Save a float RGB array in [0, 1]; alpha, ICC and EXIF passed through.
    ``format`` is only needed when ``path`` is a file object (e.g. BytesIO)."""
    rgb = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    rgb8 = (rgb * 255.0 + 0.5).astype(np.uint8)
    if alpha is not None:
        a8 = (np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        rgba = np.dstack([rgb8, a8])
        im = Image.fromarray(rgba, mode="RGBA")
    else:
        im = Image.fromarray(rgb8, mode="RGB")
    kw = {}
    if icc:
        kw["icc_profile"] = icc
    if exif:
        kw["exif"] = exif
    if format:
        kw["format"] = format
    im.save(path, **kw)
