FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM python:3.11-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 HOST=0.0.0.0 PORT=8000 PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY models.py client.py inference.py support_triage_env.py openenv.yaml ./
COPY server server
COPY data data
COPY tasks tasks
COPY baseline baseline
RUN uv sync --locked --no-dev --no-editable
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=2).close()"
CMD ["server"]
