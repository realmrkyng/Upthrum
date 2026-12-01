"""Upthrum 2.0 — minimal, self-developed image enhancement, served as an API.

Two backends, no learned weights, no model files:
- ``phase``: simplified phase reconstruction (log-Gabor bands, monogenic
  phase, phase transport, coherence gate). Default.
- ``classical``: Lanczos + guided-filter detail, pure numpy/Pillow.
  Fallback when the phase backend cannot run.
The product is the FastAPI service in ``server.py`` (``upthrum2 serve``).
"""
from .api import EnhanceOptions, enhance, enhance_file

__version__ = "2.0.0"
__all__ = ["EnhanceOptions", "enhance", "enhance_file", "__version__"]
