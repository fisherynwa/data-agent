# Deployment

## Docker

```bash
docker build -t data-agent .
docker run -p 8000:8000 -e GROQ_API_KEY data-agent data-agent llm=groq
docker run -p 8000:8000 data-agent data-agent llm=ollama \
  llm.base_url=http://host.docker.internal:11434/v1
```

Published images run the same way: replace `data-agent` (the image name) with
`ghcr.io/<owner>/<repo>:latest`.

## CI/CD

GitHub Actions, configured in `.github/`:

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | every pull request | `uv sync --locked`, ruff, pytest, synthetic eval gate (`eval.fail_under=0.85`), Docker build, container smoke test |
| `release.yml` | push to `main`, tags `v*` | runs `ci.yml`, then publishes `ghcr.io/<owner>/<repo>` tagged `latest`, `sha-…` and the version |
| `dependabot.yml` | weekly | update PRs for Python packages, GitHub Actions and the Docker base image |

The gate is 0.85 because outlier F1 is 0.87 today (see
[evaluation](evaluation.md#what-it-found-during-development)); raise it when
that improves.

Run the same checks locally before pushing:

```bash
uv sync --locked && uv run ruff check src tests && uv run pytest -q
uv run data-agent-eval eval.fail_under=0.85
uv run data-agent & bash .github/smoke_test.sh http://localhost:8000
```

## One-time setup on GitHub

1. Push the repo with a `main` branch. The release workflow then publishes the
   first image; find it under the repo's **Packages**.
2. **Settings → Branches → Add rule** for `main`: require a pull request and the
   status checks "Lint, tests, eval" and "Docker build and smoke test". From then
   on, nothing reaches `main` (or the registry) without passing them.
3. To release a version: `git tag v0.1.0 && git push --tags`.
4. For the README's "image pulls" badge: make the package public in its
   settings, and star [ipitio/backage](https://github.com/ipitio/backage), which
   then starts counting your public packages within a few hours.

Images are private by default. Automatic deployment to a server is the next
step, and depends on where it runs.
