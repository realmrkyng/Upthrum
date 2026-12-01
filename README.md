# PixelBoost

**CPU/GPU image quality enhancement and super-resolution, 2x–8x — self-hostable in one command.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

PixelBoost upscales and enhances images 2x–8x. The same pipeline and model file run on a plain CPU VPS or a CUDA GPU. It is built to operate, not just demo: bounded memory on untrusted uploads, no mandatory 800 MB PyTorch dependency, and a model-free path that always works.

```bash
pip install "pixelboost[onnx-cpu,server,yaml]"
pixelboost models download --model realesrgan-x4plus
pixelboost upscale photo.jpg -o photo_4x.png --scale 4
```

```
photo.jpg -> photo_4x.png  [1024, 768] -> [4096, 3072]  [onnx/cuda] 1180 ms
```

## Contents

- [Features](#features)
- [Install](#install)
- [Quick start](#quick-start)
- [CPU and GPU](#cpu-and-gpu)
- [HTTP API server](#http-api-server)
- [Python API](#python-api)
- [How it works](#how-it-works)
- [UPTHRUM](#upthrum)
- [Models](#models)
- [Performance](#performance)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Features

| | |
|---|---|
| **Backends** | classical (numpy, no model), ONNX Runtime, PyTorch, UPTHRUM (phase reconstruction) |
| **Execution providers** | CPU, CUDA, TensorRT, DirectML, CoreML, ROCm, OpenVINO |
| **Tiled inference** | streaming accumulator, cosine feather blending, automatic tile shrink on OOM |
| **Quality pipeline** | edge-preserving denoise → auto-levels → upscale → chroma cleanup → guided-filter detail → optional unsharp → colour |
| **Sizing** | `--scale`, `--width`, `--height`, `--longest-side`, non-uniform |
| **Alpha** | handled as a separate plane, so cut-outs do not get a black fringe |
| **Colour** | ICC profile and EXIF passthrough, greyscale in → greyscale out |
| **Interfaces** | CLI (single + batch), FastAPI server (sync + async jobs), Python API |
| **Ops** | atomic writes, structured logging, `/healthz`, capability reporting, API keys, upload limits |
| **Deployment** | bare metal, systemd unit, nginx config, Docker CPU + CUDA images, compose |
| **Tests** | offline suite — no network, no model files |

## Install

Requires Python 3.9+.

```bash
git clone https://github.com/realmrkyng/Upthrum.git
cd Upthrum
python -m venv .venv && source .venv/bin/activate

# CPU only (~40 MB of dependencies)
pip install -e ".[onnx-cpu,server,yaml]"

# GPU (see docs/DEPLOY.md §1.3 before you pick this)
pip install -e ".[onnx-gpu,server,yaml]"
```

No model needed? The classical backend works with just numpy and Pillow:

```bash
pip install numpy pillow
pixelboost upscale in.png -o out.png --backend classical --scale 2
```

Verify the install:

```bash
pixelboost capabilities
```

## Quick start

### 1. Get a model

```bash
pixelboost models download --model realesrgan-x4plus
pixelboost models                      # what is on disk
```

Or skip this entirely and use a model-free backend.

### 2. Upscale

```bash
# 4x, best-quality general model
pixelboost upscale photo.jpg -o photo_4x.png --scale 4

# anime / illustration
pixelboost upscale art.png -o art_4x.png --model realesrgan-x4plus-anime

# screenshots and text — no model, and better than a GAN for this
pixelboost upscale ui.png -o ui_2x.png --backend classical --scale 2

# fit a maximum edge length instead of a factor
pixelboost upscale photo.jpg -o photo_2048.png --longest-side 2048

# a whole tree
pixelboost batch ./originals -o ./enhanced --recursive --scale 2 --json > report.json
```

### 3. Tune

```bash
pixelboost upscale portrait.jpg -o out.png --scale 2 --detail 0.15 --denoise 0.025
pixelboost upscale product.jpg  -o out.png --scale 4 --detail 0.5 --sharpen 0.15
```

See [docs/TUNING.md](docs/TUNING.md) for recipes per image type.

## CPU and GPU

The same model file and pipeline code drive both. Only the execution provider changes.

```bash
# CPU — use the compact model (realesr-general-x4v3, 1.2 M params vs 16.7 M)
pixelboost upscale in.jpg -o out.png --provider cpu --threads 4 \
  --model realesr-general-x4v3 --tile 384

# GPU
pixelboost upscale in.jpg -o out.png --provider cuda --fp16 --tile 512
pixelboost upscale in.jpg -o out.png --provider tensorrt --fp16 --tile 768
```

- **Set `--threads` on CPU.** Leaving it at 0 makes ONNX Runtime spawn one thread per core, which fights your worker pool and makes throughput worse under load.
- If a GPU box reports only `CPUExecutionProvider`, it is usually a CUDA/cuDNN major-version mismatch, or both `onnxruntime` and `onnxruntime-gpu` installed in the same environment. See [docs/DEPLOY.md §1.3](docs/DEPLOY.md#13-gpu-getting-cudaexecutionprovider-to-appear).
- **Measure before you tune.** Tile size is the single most important GPU knob and the optimum is hardware-specific: `python scripts/benchmark.py --size 1024 --scale 4 --tiles 128,256,384,512,768,1024,0`

## HTTP API server

```bash
pixelboost serve --host 127.0.0.1 --port 8000 --workers 2
```

Interactive docs at `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/v1/enhance \
  -F "file=@photo.jpg" \
  -F "scale=4" \
  -o out.png -D -
```

Long jobs go through a queue so they do not sit on a proxy read timeout:

```bash
JOB=$(curl -s -X POST localhost:8000/v1/jobs -F "file=@big.jpg" -F "scale=4" | jq -r .id)
curl -s localhost:8000/v1/jobs/$JOB | jq '.status, .progress'
curl -s localhost:8000/v1/jobs/$JOB/result -o big_4x.png
```

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | liveness |
| `GET /v1/capabilities` | backends, providers, models actually present |
| `GET /v1/stats` | queue depth, warm backends |
| `POST /v1/enhance` | synchronous, image in the response body |
| `POST /v1/jobs` | enqueue, returns an id |
| `GET /v1/jobs/{id}` | status + tile progress |
| `GET /v1/jobs/{id}/result` | the finished image |
| `DELETE /v1/jobs/{id}` | cancel while queued |

Full reference: [docs/API.md](docs/API.md). Deployment, systemd, nginx and Docker: [docs/DEPLOY.md](docs/DEPLOY.md).

## Python API

```python
from pixelboost import Engine, EnhanceOptions

with Engine() as engine:
    opts = EnhanceOptions(
        scale=4,
        model="realesrgan-x4plus",
        provider="cuda",
        detail=0.4,
        chroma_denoise=1.2,
        tile=512,
    )
    result, path = engine.enhance_file("photo.jpg", "photo_4x.png", opts)
    print(result.summary())
```

Keep one `Engine` alive for the process. It caches warm backends; constructing a new one per request reloads the graph every time.

## How it works

```
input file ──▶ imageio.load (decode · split alpha · keep ICC/EXIF)
            ──▶ pre-processing (denoise → auto-levels → [pre-downscale])
            ──▶ backends (classical / upthrum / onnx / torch — one 3-method contract)
            ──▶ tiling (plan → infer → cosine feather → stream out; peak memory ≈ one tile, OOM → halve the tile and retry)
            ──▶ post-processing (chroma denoise → detail → unsharp → colour → clamp)
            ──▶ imageio.save (atomic temp + os.replace)
```

Four ideas carry most of the weight:

- **Stage order is a quality decision.** Denoise goes *before* upscaling, because a network asked to upscale noise upscales the noise. Chroma denoise goes *after*, because that is where GAN colour speckle appears. Detail and sharpening go last, on the final-resolution buffer, so their radii can be expressed in output pixels.
- **The backend contract is three methods.** `process(tile, scale) -> tile`, `warmup()`, `close()`. Tiling, colour, I/O and scheduling all live above it, so there is no `if cuda` branch in the server code.
- **Blending must be exact where tiles agree.** Each tile contributes a separable cosine ramp over the overlap; the accumulator stores `Σ(w·x)` and `Σw`, and the output is their ratio. The test suite asserts that, with a position-independent backend, tiled output equals whole-image output *exactly*.
- **Detail is extracted, not amplified.** The classical path uses a guided filter rather than an unsharp mask: `base = guided_filter(x, x)`, `detail = x - base`, `out = base + k·detail`. A guided filter holds edges while smoothing flat regions, so it sharpens without white halos.

Full write-up: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## UPTHRUM

UPTHRUM is not another set of weights. Every other upscaler here estimates **intensity** — given samples on a coarse lattice, predict values on a finer one. That map is not injective, so the fine structure is underdetermined: an intensity method must blur or hallucinate.

UPTHRUM reconstructs **phase** instead: log-Gabor bands give a monogenic triple (amplitude, phase, orientation); phase is transported to the output lattice, averaged as unit vectors so interpolation blur never arises; a topology stage (0-D persistent homology) stops the reconstruction from promoting noise into apparent texture. It has zero learned parameters and needs no downloads.

Use it when the source has structure a GAN would invent over: text, UI, line art, technical drawings, scanned documents. It costs roughly 4–5x the `classical` backend at 4x, and it is never selected by `--backend auto`.

```bash
pixelboost upscale ui.png -o ui_4x.png --backend upthrum --scale 4
pixelboost upscale ui.png -o ui_2_5x.png --backend upthrum --scale 2.5
```

Full derivation, the invariants, and calibration tables: [docs/UPTHRUM.md](docs/UPTHRUM.md).

## Models

Five Real-ESRGAN entries, plus two model-free backends that need no download:

| Name | Scale | Params | Best for |
|---|---|---|---|
| `realesrgan-x4plus` | 4 | 16.7 M | photography — the default |
| `realesrgan-x4plus-anime` | 4 | 6.0 M | anime, illustration, line art |
| `realesr-general-x4v3` | 4 | 1.2 M | speed, CPU tiers (~8x faster) |
| `realesr-general-wdn-x4v3` | 4 | 1.2 M | JPEG-heavy or noisy sources |
| `realesr-animevideov3` | 4 | 2.4 M | video frames, lowest latency |
| `classical` | any | 0 | text, UI, screenshots — no download |
| `upthrum` | any | 0 | text, UI, line art — no download, no weights |

```bash
pixelboost models
pixelboost models download --all
pixelboost models export --model realesrgan-x4plus --fp16   # pth -> onnx
```

PixelBoost ships **no weights**. They are fetched from the Real-ESRGAN releases (BSD-3-Clause) into `~/.cache/pixelboost/models`. Custom `.onnx` files are supported through `--model-path` and need no registration.

Details and the model-selection decision tree: [docs/MODELS.md](docs/MODELS.md).

## Performance

Single 1024×1024 source at 4x, order-of-magnitude only — always benchmark the actual host.

| Backend | Hardware | Time |
|---|---|---|
| classical | 4 vCPU | ~0.9 s |
| general-x4v3 | 4 vCPU | ~4 s |
| general-x4v3 | RTX 3060 | ~0.4 s |
| x4plus | 8 vCPU | ~35 s |
| x4plus | RTX 3060 | ~1.2 s |
| x4plus TensorRT fp16 | RTX 3060 | ~0.5 s |

The gap between CPU and GPU is 30–100x for x4plus. If you are serving real traffic with a large model, you want a GPU, the compact model, or scale 2. Tile size is the main GPU knob — benchmark it per host with `scripts/benchmark.py` (see [CPU and GPU](#cpu-and-gpu)).

UPTHRUM costs roughly 4–5x `classical` at 4x, close to linear in `--upthrum-bands`; the topology stage is over half its runtime at scale 2. A CUDA build of torch moves the FFT-bound analysis to the GPU.

Sizing guidance and the memory table: [docs/DEPLOY.md §0](docs/DEPLOY.md#0-sizing-the-host).

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | module map, backend contract, stage pipeline, tiling maths, concurrency model |
| [docs/DEPLOY.md](docs/DEPLOY.md) | install, CUDA/cuDNN matching, systemd, nginx, Docker, Windows, production checklist, troubleshooting |
| [docs/TUNING.md](docs/TUNING.md) | every parameter, per-genre recipes, how to diagnose bad output |
| [docs/MODELS.md](docs/MODELS.md) | registry, selection guide, ONNX export, adding your own |
| [docs/API.md](docs/API.md) | HTTP reference, error codes, client examples |
| [docs/UPTHRUM.md](docs/UPTHRUM.md) | UPTHRUM derivation, invariants, calibration tables |

## Development

```bash
make install-dev
make test          # offline, no network, no model files
make lint
make benchmark
```

The suite deliberately needs no model files and no network, so it runs in CI on every platform. The most valuable test is `test_tiling.py::test_tiled_matches_whole_image` — it asserts an exact equality that any blending regression breaks immediately.

## Contributing

Issues and PRs welcome. Useful things to know:

- Run `make test` and `make lint` before opening a PR.
- New operators in `ops.py` should be pure numpy and come with a test that states the property being relied on (DC preservation, edge preservation, bounds) rather than a golden-value snapshot.
- New backends implement the three-method contract in `backends/base.py` and nothing else.
- If you fix a deployment problem, the fix belongs in `docs/DEPLOY.md` too.

## License

MIT — see [LICENSE](LICENSE).

Bundled code contains no model weights. The referenced Real-ESRGAN models are BSD-3-Clause; review their licence before commercial redistribution of the weights or of generated output.

This project uses third-party components, including Real-ESRGAN models. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licenses and copyright notices.
