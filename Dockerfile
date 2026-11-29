# Image for the KFP components: the hp package and its locked dependencies.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev && rm -rf /root/.cache
ENV PATH="/app/.venv/bin:$PATH" MLFLOW_DISABLE_AGENT_HINT=1
