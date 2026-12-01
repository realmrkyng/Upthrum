# Upthrum 2.0

Self-developed image enhancement as a deployable API service. No learned
weights, no model files. Two backends, both built from scratch:

- **phase** (default): simplified phase reconstruction — log-Gabor bands,
  monogenic phase, phase transport, coherence gate. No topology /
  persistent-homology stage, just a coherence gate.
- **classical**: Lanczos + guided-filter detail, pure numpy/Pillow.
  Fallback when the image is too large for whole-image FFT.

## Install and start

```bash
pip install -e .
upthrum2 --port 8000                 # binds 127.0.0.1 by default
upthrum2 --host 0.0.0.0 --port 8000  # expose for deployment
```

Or without installing: `PYTHONPATH=src python3 -m upthrum2 --port 8000`,
or `make serve`.

## API

| Method | Path | |
| ------ | ---- | - |
| GET | `/` | service info |
| GET | `/health` | `{"status": "ok", ...}` |
| POST | `/upscale` | multipart image upload, returns upscaled PNG |

```bash
# health check
curl http://127.0.0.1:8000/health

# upscale 2x (default backend: phase)
curl -X POST http://127.0.0.1:8000/upscale \
  -F "file=@photo.jpg" -F "scale=2" -o photo_2x.png

# upscale 4x, classical backend
curl -X POST http://127.0.0.1:8000/upscale \
  -F "file=@photo.jpg" -F "scale=4" -F "backend=classical" -o photo_4x.png
```

`scale` is 1–8 (fractional works, e.g. `2.5`); `backend` is `phase`,
`classical` or `auto`. Upload limit 20 MB. Response is a PNG image,
with `X-Upthrum-Backend`, `X-Upthrum-Scale` and `X-Upthrum-Size`
(e.g. `480x640`) headers. Errors are plain HTTP codes: 400 bad image /
bad scale / bad backend, 413 upload over 20 MB.

## Deploy

Directly with uvicorn (production: put a reverse proxy in front, and
add auth — this service has none):

```bash
uvicorn upthrum2.server:create_app --factory --host 0.0.0.0 --port 8000 --workers 2
```

Or Docker:

```bash
docker build -t upthrum2:latest .
docker run --rm -p 8000:8000 upthrum2:latest
```

## Measured on this machine (not estimates)

- Tests: `make test` — **6 passed in 0.35 s**, offline, no model files.
- API, 320×240 test image: `GET /health` 200 in **0.002 s**;
  `POST /upscale` phase 2x → 640×480 in **0.32 s**; classical 4x →
  1280×960 in **1.06 s** (wall time incl. curl, measured during verification).

## Limits (honest)

- No auth, no job queue, no database: one synchronous upscale per
  request. Concurrent requests queue behind each other on one worker;
  use `--workers` for parallelism.
- CPU only. No GPU path.
- Phase backend is whole-image FFT: images over 4 MP fall back to the
  tiled classical backend automatically.
- Real-photo quality vs. Real-ESRGAN has **not** been compared — no
  side-by-side test was run. The invariants in `tests/test_invariants.py`
  (scale-1 identity, DC preservation, band-centre sinusoid not attenuated,
  step edge no wider than Lanczos) are the only quality claims verified.
- Docker image was **not** built here (no Docker on this machine); the
  Dockerfile is provided but untested.

## Layout

```
src/upthrum2/  server.py  cli.py  api.py  phase.py  classical.py  ops.py  imageio.py
tests/         test_invariants.py   # core invariants only
Dockerfile     # python:3.12-slim, runs `upthrum2 --host 0.0.0.0 --port 8000`
```

License: MIT.
