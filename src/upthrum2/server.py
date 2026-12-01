"""HTTP backend for Upthrum 2.0 — this is the product, not an add-on.

Run with ``upthrum2 serve``. No auth, no job queue, no database:
one synchronous upscale per request, using ``api.enhance``.

Endpoints:
    GET  /         short info
    GET  /health   {"status": "ok", ...}
    POST /upscale  multipart image upload -> upscaled PNG image
"""
import io

from PIL import Image

from .api import enhance
from .imageio import save

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB upload limit


def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import Response

    app = FastAPI(title="Upthrum 2.0", version="2.0.0")

    @app.get("/")
    def index():
        return {
            "name": "Upthrum 2.0",
            "description": "Self-developed image enhancement. No learned weights.",
            "endpoints": ["GET /", "GET /health", "POST /upscale"],
            "backends": ["phase", "classical", "auto"],
            "scale_range": [1, 8],
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        }

    @app.get("/health")
    def health():
        return {"status": "ok", "version": "2.0.0", "backends": ["phase", "classical", "auto"]}

    @app.post("/upscale")
    async def upscale(
        file: UploadFile = File(...),
        scale: float = Form(2.0),
        backend: str = Form("phase"),
    ):
        if backend not in ("phase", "classical", "auto"):
            raise HTTPException(400, "backend must be phase, classical or auto")
        if not (1.0 <= scale <= 8.0):
            raise HTTPException(400, "scale must be between 1 and 8")
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "upload larger than 20 MB")
        if not data:
            raise HTTPException(400, "empty upload")
        try:
            im = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            raise HTTPException(400, "not a readable image")
        import numpy as np

        rgb = np.asarray(im, dtype=np.float32) / 255.0
        try:
            out = enhance(rgb, scale=scale, backend=backend)
        except ValueError as e:
            raise HTTPException(400, str(e))
        buf = io.BytesIO()
        save(buf, out, format="PNG")
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={
                "X-Upthrum-Backend": backend,
                "X-Upthrum-Scale": str(scale),
                "X-Upthrum-Size": f"{out.shape[0]}x{out.shape[1]}",
            },
        )

    return app


def run(host="127.0.0.1", port=8000):
    """Start the server."""
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info")
