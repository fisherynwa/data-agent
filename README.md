# data-agent

<!-- Replace OWNER with your GitHub user or organisation (and data-agent if the repo name differs). -->
[![build](https://img.shields.io/github/actions/workflow/status/OWNER/data-agent/release.yml?branch=main&label=build)](https://github.com/OWNER/data-agent/actions/workflows/release.yml)
[![image pulls](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fipitio.github.io%2Fbackage%2FOWNER%2Fdata-agent%2Fdata-agent.json&query=%24.downloads&label=image%20pulls&logo=docker&logoColor=white&color=2496ED)](https://github.com/OWNER/data-agent/pkgs/container/data-agent)
[![python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Upload a dataset in the browser. It is checked by pluggable rules, reviewed by
an LLM verifier agent, cleaned and profiled with skrub, charted, and summarised
in a downloadable PowerPoint report. A synthetic-data eval with ground truth
measures the whole pipeline.

## Screenshots

`sales_outliers.csv` (a generated sample with 10 planted outliers) uploaded with the `sales` schema:
verdict and checks, charts with computed facts, and slides from the PowerPoint report.

<p>
  <img src="docs/page.png" alt="Upload, verdict and check results" width="49%">
  <img src="docs/charts.png" alt="Data-quality and analysis charts" width="49%">
</p>
<p><img src="docs/report.png" alt="Slides from the PowerPoint report" width="80%"></p>

## Quick start

```bash
uv sync
uv run pytest -q             # no API key needed
uv run data-agent-eval       # synthetic ground-truth eval
uv run data-agent            # http://localhost:8000
uv run data-agent llm=groq   # with the verifier agent (needs GROQ_API_KEY)
```

Without an API key the app still works: verdicts come from the rules alone.

## How it works

- **A fixed pipeline, not one big agent:** load → checks → verify → process → charts → report.
  Plain Python decides the order; an LLM is called only where judgment is needed.
- **Pluggable checks:** schema, missing values, duplicates and outliers, each a function
  configured in `conf/config.yaml`. Every finding lists the exact rows it flags.
- **Verifier agent with guardrails:** it reviews the findings and can inspect rows, but it can't
  overturn a rule-level FAIL, and without a model the rules verdict is used.
- **Charts and report computed, not written:** every number on a chart, a fact or a slide comes
  from pandas, and the deck uses native, editable PowerPoint charts.
- **Measured on synthetic data:** generated datasets with planted defects score every check, the
  verdicts and the whole pipeline, and CI blocks changes that make them worse.

## Documentation

- [Architecture](docs/architecture.md): pipeline, checks, verifier, prompts, charts, report, multi-user, endpoints, layout
- [Configuration](docs/configuration.md): LLM providers, prompts, schemas, checks, charts and report settings
- [Evaluation](docs/evaluation.md): the synthetic eval, comparing settings and providers, findings
- [Deployment](docs/deployment.md): Docker, CI/CD, GitHub setup

## Roadmap

- **Analyst agent:** a chat on the page with data tools; its findings become report slides.
- **Evals for the analysis:** planted effects in the synthetic data, and a check that every number
  the analyst reports comes from a tool result.
- **Loader:** semicolon separators, non-UTF-8 encodings, `.xls` support, multi-sheet Excel files.
