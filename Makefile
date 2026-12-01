.PHONY: test install serve docker-build docker-run

test:
	PYTHONPATH=src .venv/bin/python -m pytest tests -q

install:
	pip install -e .

serve:
	PYTHONPATH=src .venv/bin/python -m upthrum2 --port 8000

docker-build:
	docker build -t upthrum2:latest .

docker-run:
	docker run --rm -p 8000:8000 upthrum2:latest
