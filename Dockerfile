FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1

# Dependencies first (cached layer), then the project
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project
COPY README.md ./
COPY src ./src
COPY conf ./conf
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked

RUN useradd --create-home app && mkdir -p var && chown app var
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

# Hydra overrides can be appended: docker run ... data-agent llm.model=gpt-4o
CMD ["data-agent"]
