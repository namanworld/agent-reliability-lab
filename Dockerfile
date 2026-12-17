# ARL proxy image. Build:  docker compose build   (or: docker build -t arl .)
#
# Two stages:
#   build   has uv and installs the locked dependencies into /app/.venv
#   runtime gets only /app/.venv plus the code it runs; no uv, no build cache, no tests
#
# Secrets: none go into this image. The proxy forwards each caller's own x-api-key and keeps no
# key of its own. The HMAC key (used to hash tool content) is created at first start inside the
# /data volume, never at build time. Only the folders named in COPY lines below enter the image;
# .dockerignore is the second guard (it also keeps secrets out of the build context).

ARG PYTHON_IMAGE=python:3.12-slim

# ---------- build ----------
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv

# Use the image's own Python (never download one), copy files instead of hard-linking (the cache
# is a separate mount), and compile .pyc now so the read-only runtime never needs to write them.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# 1) Dependencies only. These files change rarely, so Docker reuses this layer on most rebuilds.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 2) Our own code, then install the project itself (fast: the dependencies are already there).
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# The proxy, plus what the offline demo needs (PulseAgent's CLI, the scripted model, its suite).
COPY scripts/run_proxy.py scripts/ask.py scripts/demo.py scripts/demo_model.py ./scripts/
COPY evals/suites/demo_offline.yaml ./evals/suites/demo_offline.yaml

# COPY keeps the file modes from the builder's disk. A private file or folder there (600/700) is
# owned by root in the image, so the `arl` user couldn't read it. Make everything readable (and
# folders enterable) by all, writable by nobody but root. Done here with chmod rather than
# `COPY --chmod=...`, which also applies the mode to the folders COPY creates (0644 on a folder
# means nobody can enter it).
RUN chmod -R a+rX,go-w /app/src /app/.venv /app/scripts /app/evals

# ---------- runtime ----------
FROM ${PYTHON_IMAGE} AS runtime

# A fixed, unprivileged user. Nothing in the container runs as root.
RUN groupadd --system --gid 10001 arl \
 && useradd --system --uid 10001 --gid arl --home-dir /home/arl --create-home arl \
 && mkdir -p /data \
 && chown arl:arl /data

WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/src ./src
COPY --from=build /app/scripts ./scripts
COPY --from=build /app/evals ./evals

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER arl
VOLUME ["/data"]
EXPOSE 8787

# Healthy = /healthz answers 200. Plain Python, so the image needs no curl.
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8787/healthz', timeout=2).status == 200 else 1)"]

# 0.0.0.0 INSIDE the container is required: Docker's port mapping arrives on the container's own
# network interface, not its loopback. Who can reach it from outside is decided by the `ports:`
# line in docker-compose.yml (127.0.0.1 only). The proxy prints a warning about this; expected.
ENTRYPOINT ["python", "scripts/run_proxy.py", \
            "--host", "0.0.0.0", "--port", "8787", \
            "--db", "/data/arl.db", \
            "--records", "/data/proxy_calls.jsonl", \
            "--hmac-key-file", "/data/hmac.key"]
CMD []
