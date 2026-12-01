# Upthrum 2.0


Image enhancement as a deployable API service. Two backends:

- **phase** (default): phase reconstruction.
- **classical**: Lanczos + guided-filter detail.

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

---

# 中文说明
图像增强，可部署的 API 服务。两个后端：

- **phase**（默认）：相位重建。
- **classical**：Lanczos + 导向滤波细节。

## 安装和启动

```bash
pip install -e .
upthrum2 --port 8000                 # 默认只绑 127.0.0.1
upthrum2 --host 0.0.0.0 --port 8000  # 对外提供服务
```

不安装也能跑：`PYTHONPATH=src python3 -m upthrum2 --port 8000`，或 `make serve`。

## 接口

| 方法 | 路径 | 说明 |
| ---- | ---- | ---- |
| GET | `/` | 服务信息 |
| GET | `/health` | `{"status": "ok", ...}` |
| POST | `/upscale` | 上传图片，返回放大后的 PNG |

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 放大 2 倍（默认后端：phase）
curl -X POST http://127.0.0.1:8000/upscale \
  -F "file=@photo.jpg" -F "scale=2" -o photo_2x.png

# 放大 4 倍，classical 后端
curl -X POST http://127.0.0.1:8000/upscale \
  -F "file=@photo.jpg" -F "scale=4" -F "backend=classical" -o photo_4x.png
```

`scale` 为 1–8（支持小数，如 `2.5`）；`backend` 为 `phase`、`classical` 或 `auto`。上传上限 20 MB。返回 PNG 图片，带 `X-Upthrum-Backend`、`X-Upthrum-Scale` 和 `X-Upthrum-Size`（如 `480x640`）响应头。错误就是普通的 HTTP 状态码：400 图片/倍数/后端不对，413 上传超过 20 MB。

## 部署

直接用 uvicorn（生产环境请在前面加反向代理，并加上鉴权——本服务没有鉴权）：

```bash
uvicorn upthrum2.server:create_app --factory --host 0.0.0.0 --port 8000 --workers 2
```

或用 Docker：

```bash
docker build -t upthrum2:latest .
docker run --rm -p 8000:8000 upthrum2:latest
```

## 在本机实测的数据（不是估计）

- 测试：`make test`——**6 个通过，0.35 秒**，离线跑，不用模型文件。
- 接口，320×240 测试图：`GET /health` 200，**0.002 秒**；`POST /upscale` phase 2 倍 → 640×480，**0.32 秒**；classical 4 倍 → 1280×960，**1.06 秒**（含 curl 的总耗时，实测时测的）。

## 限制（实话）

- 没有鉴权、没有任务队列、没有数据库：一次请求同步放大一张图。单 worker 下并发请求会排队；用 `--workers` 并行。
- 只有 CPU，没有 GPU。
- phase 后端是整图 FFT：超过 4 MP 的图会自动回落到分块 classical 后端。
- 真实照片画质和 Real-ESRGAN **没有对比过**——没有跑过并排测试。`tests/test_invariants.py` 里的不变量（1 倍恒等、DC 保持、带中心正弦不衰减、阶跃边缘不比 Lanczos 宽）是唯一已验证的质量说法。
- Docker 镜像**没有在这台机上打过**（没有装 Docker）；Dockerfile 给了，但没测过。

## 目录

```
src/upthrum2/  server.py  cli.py  api.py  phase.py  classical.py  ops.py  imageio.py
tests/         test_invariants.py   # 只留核心不变量测试
Dockerfile     # python:3.12-slim，跑 `upthrum2 --host 0.0.0.0 --port 8000`
```

许可证：MIT。
