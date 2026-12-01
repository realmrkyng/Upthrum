"""Phase backend — simplified UPTHRUM phase reconstruction.

Idea (self-developed, no weights): an image is not upscaled as intensities.
Each log-Gabor band is turned into a monogenic signal (band B, Riesz
components Rx, Ry), split into amplitude A and phase phi, and the *phasor*
A * exp(i*phi) is transported to the output lattice. The band is rebuilt as
A_out * cos(phi_out), gated by local phase coherence kappa. Because phases
are averaged as unit vectors, the amplitude attenuation that makes
interpolation blurry does not arise in the first place; because translation
along a wavefront is a phase shift, sub-pixel structure is carried by the
phase field, not guessed.

Simplifications vs. the 1.0 write-up (stated, not hidden):
- No persistent-homology topology stage. The topology gate is a coherence
  gate only: kappa = |local mean phasor| / local mean amplitude, in [0, 1].
- 3 log-Gabor bands, fixed centres. No per-image band tuning.
- Whole-image FFT (non-local by design). Images above max_pixels fall back
  to the classical tiled backend — see api.py.
"""
import numpy as np

from .ops import box_filter, denoise, resize_float

BAND_CENTRES = (0.20, 0.10, 0.05)  # cycles / pixel
BAND_SIGMA = 0.55  # log-frequency width


def _freq_grids(h, w):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    return fx, fy, r


def _log_gabor(r, f0):
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(np.maximum(r, 1e-6) / f0)
    g = np.exp(-(lg * lg) / (2 * BAND_SIGMA * BAND_SIGMA))
    g[r == 0] = 0.0
    return g.astype(np.float32)


def _band(y, f0):
    """Monogenic analysis of one log-Gabor band. Returns (B, phasor, A)."""
    h, w = y.shape
    fx, fy, r = _freq_grids(h, w)
    F = np.fft.fft2(y)
    G = _log_gabor(r, f0)
    B = np.real(np.fft.ifft2(F * G)).astype(np.float32)
    mag = np.maximum(r, 1e-6)
    Rx = np.real(np.fft.ifft2(F * G * (-1j * fx / mag))).astype(np.float32)
    Ry = np.real(np.fft.ifft2(F * G * (-1j * fy / mag))).astype(np.float32)
    rdir = np.sqrt(Rx * Rx + Ry * Ry)
    A = np.sqrt(B * B + rdir * rdir).astype(np.float32)
    phasor = (B + 1j * rdir).astype(np.complex64)
    return B, phasor, A


def _coherence(phasor, A, r=4):
    """kappa in [0, 1]: 1 where the local phase agrees, 0 where it is noise."""
    mean_ph = box_filter(phasor.real, r) + 1j * box_filter(phasor.imag, r)
    mean_a = box_filter(A, r)
    return np.clip(np.abs(mean_ph) / np.maximum(mean_a, 1e-6), 0.0, 1.0).astype(np.float32)


def _lowpass(y):
    h, w = y.shape
    _, _, r = _freq_grids(h, w)
    F = np.fft.fft2(y)
    lp = np.exp(-((r / 0.04) ** 2)).astype(np.float32)
    return np.real(np.fft.ifft2(F * lp)).astype(np.float32)


def _fft_upsample(a, scale):
    """Zero-pad FFT upsample (integer scale only). Preserves DC exactly."""
    h, w = a.shape
    oh, ow = int(round(h * scale)), int(round(w * scale))
    F = np.fft.fft2(a)
    out = np.zeros((oh, ow), dtype=np.complex64)
    fh = min(h, oh)
    fw = min(w, ow)
    out[: fh // 2 + 1, : fw // 2 + 1] = F[: fh // 2 + 1, : fw // 2 + 1]
    out[-(fh // 2):, : fw // 2 + 1] = F[-(fh // 2):, : fw // 2 + 1]
    out[: fh // 2 + 1, -(fw // 2):] = F[: fh // 2 + 1, -(fw // 2):]
    out[-(fh // 2):, -(fw // 2):] = F[-(fh // 2):, -(fw // 2):]
    return np.real(np.fft.ifft2(out) * (scale * scale)).astype(np.float32)


def _upsample(a, scale, oh, ow):
    if float(scale).is_integer():
        return _fft_upsample(a, scale)
    return resize_float(a, oh, ow)


def upscale_plane(y, scale):
    """Phase-reconstruction upscale of one float plane in [0, 1]."""
    if float(scale) == 1.0:
        # Transport collapses to the coincident sample at scale 1:
        # delta = 0, so phi_out = phi_in and the output is the input.
        return np.asarray(y, dtype=np.float32).copy()
    y = denoise(y, strength=0.3)
    h, w = y.shape
    oh, ow = int(round(h * scale)), int(round(w * scale))
    mean_in = float(y.mean())
    # Low-pass path: untouched by the phase machinery, carries the DC.
    low = _lowpass(y)
    out = _upsample(low, scale, oh, ow)
    # Band paths: transport the phasor, rebuild from amplitude * cos(phase).
    for f0 in BAND_CENTRES:
        _, phasor, A = _band(y, f0)
        kappa = _coherence(phasor, A)
        s_re = _upsample(phasor.real, scale, oh, ow)
        s_im = _upsample(phasor.imag, scale, oh, ow)
        a_out = _upsample(A, scale, oh, ow)
        k_out = _upsample(kappa, scale, oh, ow)
        mag = np.sqrt(s_re * s_re + s_im * s_im)
        cos_phi = np.where(mag > 1e-6, s_re / np.maximum(mag, 1e-6), 0.0)
        # Rebuild from transported amplitude and phase, gated by coherence.
        # a_out carries the transported amplitude; cos_phi the transported phase.
        band_out = a_out * cos_phi * np.sqrt(np.clip(k_out, 0.0, 1.0))
        out = out + band_out.astype(np.float32)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    # DC preservation: the low-pass path should already carry it; correct
    # any small drift explicitly rather than hiding it.
    drift = mean_in - float(out.mean())
    if abs(drift) > 1e-4:
        out = np.clip(out + drift, 0.0, 1.0).astype(np.float32)
    return out
