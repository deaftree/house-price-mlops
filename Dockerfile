FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HP_MODEL_DIR=/app/docker_models

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY config ./config
COPY src ./src

# user non-root + folder yang perlu ditulis
RUN useradd --create-home appuser \
    && mkdir -p /app/docker_models /app/logs \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# data training di-mount dari host (./data); model dilatih otomatis saat pertama jalan
CMD ["python", "-m", "src.serve"]
