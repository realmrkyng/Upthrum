# Upthrum 2.0 — deployable API service image.
# Build: docker build -t upthrum2:latest .
# Run:   docker run --rm -p 8000:8000 upthrum2:latest
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml LICENSE ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["upthrum2", "--host", "0.0.0.0", "--port", "8000"]
