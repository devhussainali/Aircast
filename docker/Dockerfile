# syntax=docker/dockerfile:1.7
#
# One image, three roles (chosen by the container's command, see docker-compose.yml):
#   api      -> aircast serve            (default CMD)
#   mlflow   -> mlflow server            (tracking + registry + artifact proxy)
#   trainer  -> aircast ingest/.../train (one-off training job)
#
# Multi-stage build: the "builder" stage has uv and build caches; the final image only gets
# the finished virtualenv, so it is smaller and contains no build tooling.

ARG PYTHON_VERSION=3.12
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

# ---------------------------------------------------------------- builder
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# 1) Dependencies only (this layer is cached until pyproject.toml / uv.lock change).
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra api --extra dashboard --no-install-project

# 2) Our package, installed non-editable (a real copy, no .pth path tricks).
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra api --extra dashboard --no-editable

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
LABEL org.opencontainers.image.title="aircast" \
      org.opencontainers.image.description="AirCast 24h PM2.5 forecasting (API, MLflow, trainer)" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.licenses="MIT"

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AIRCAST_HOME=/app \
    AIRCAST_LOG_FORMAT=json \
    AIRCAST_DATABASE_URL=sqlite:////app/state/aircast.db \
    AIRCAST_GIT_COMMIT=${GIT_COMMIT} \
    AIRCAST_GIT_DIRTY=${GIT_DIRTY} \
    MLFLOW_DISABLE_AGENT_HINT=1

# Unprivileged user: a compromised process cannot modify the image or the host as root.
RUN groupadd --system --gid 10001 aircast \
 && useradd --system --uid 10001 --gid aircast --home-dir /app --shell /usr/sbin/nologin aircast

WORKDIR /app
COPY --from=builder --chown=aircast:aircast /app/.venv /app/.venv
COPY --chown=aircast:aircast configs ./configs

# Writable locations, pre-created with the right owner so named volumes inherit it.
RUN mkdir -p /app/state /app/data/raw /app/data/interim /app/reports /mlflow/artifacts \
 && chown -R aircast:aircast /app/state /app/data /app/reports /mlflow

USER aircast
EXPOSE 8000 5000 8501

# Healthy only when /health returns 200 (i.e. an approved model is loaded).
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["aircast", "serve", "--host", "0.0.0.0", "--port", "8000"]
