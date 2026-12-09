FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.20 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Dépendances d'abord (couche mise en cache), exactement celles de uv.lock.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY mcp_server ./mcp_server
COPY corpus ./corpus
RUN uv sync --frozen --no-dev \
    && python -m mcp_server.seed_orders \
    && useradd --create-home app \
    && mkdir -p /app/data/index /app/data/web \
    && chown -R app /app/data
USER app

# Par défaut : l'agent. La clé OpenRouter est fournie à l'exécution, jamais dans l'image.
CMD ["python", "-m", "src.agent"]
