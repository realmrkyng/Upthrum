"""CLI. Upthrum 2.0 is a deployable HTTP service; this is only the launcher.

    upthrum2 serve --port 8000
    upthrum2 serve --host 0.0.0.0 --port 8000   # expose for deployment
"""
import argparse
import sys

from .server import run


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="upthrum2",
        description="Upthrum 2.0 — deployable image-enhancement API server.",
    )
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; use 0.0.0.0 to expose)")
    p.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    a = p.parse_args(argv)
    print(f"Upthrum 2.0 server on http://{a.host}:{a.port}  (GET /health, POST /upscale)")
    run(host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
