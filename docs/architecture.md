# Architecture

## Pipeline, not one big agent

`run_pipeline` in `pipeline.py` fixes the order:

```
load → checks → verify → process → charts → report
```

An LLM is called only at steps that need judgment (today: the verifier). A
failed verdict skips processing and the analysis charts, but the quality charts
and the report are still made, so the user sees what to fix. The web app and
the evals call the same function, so the evals test what users get.

## Layout

```
conf/
  config.yaml          everything: server, llm, prompts, verifier, checks, charts, report, eval
  llm/*.yaml           provider presets: openai, groq, gemini, hf, openrouter, ollama
  prompts/verifier.md  the verifier agent's system prompt
  schemas/sales.yaml   an expected schema (+ `gen` hints for synthetic data)
src/data_agent/
  checks.py            check registry: schema, missing, duplicates, outliers  <- add checks here
  pipeline.py          loading + skrub, verifier agent, run_pipeline
  charts.py            chart specs, computed chart data, automatic selection, Plotly
  report.py            PowerPoint report with native (editable) charts
  harness.py           agent loop, OpenAI-compatible model, tool registry
  app.py               FastAPI web app + `data-agent` entry point
  evals.py             synthetic data + ground truth + `data-agent-eval`
  index.html           the page
docs/                  these docs and the README screenshots
tests/test_data_agent.py
```

Each module is split into sections with `# ===` banners, so a section can be
moved into its own file once it grows.

## Checks are plugins

A check is a function registered with `@register("name")` that returns a
`CheckResult` with findings. Each finding carries the exact rows it flags. The
`checks:` section of `config.yaml` decides which checks run, in what order,
with which thresholds. To add one, write the function and add a config block.

## Verifier guardrails

- A rule-level FAIL can't be overturned by the agent.
- Downgrading a WARN to PASS is allowed only if `verifier.allow_downgrade_warn`
  is set, and the verdict records it.
- If there's no model, the API errors, or the agent never submits a verdict,
  the rules verdict is used.
- Uploaded values are wrapped in `<data>` tags and treated as untrusted.

## Prompts are config

Each agent's system prompt is a markdown file in `conf/prompts/`, listed under
`prompts:` in `config.yaml`. The loader:
- strips `<!-- comments -->`, which are notes for humans;
- fills in `{{placeholders}}` (single braces are left alone);
- checks that every tool named in backticks exists, and that required tools
  are mentioned;
- fails loudly on a missing value or an unknown tool, at server startup.

Prompts are re-read on every run, so edits apply without a restart. Every
agent verdict and every eval result records the prompt as `file#hash`. Tool
descriptions stay in the code (docstrings), because the schema is generated
from them.

## Charts compute first, draw second

Each chart is a `ChartSpec` (kind, columns, aggregation). pandas computes its
numbers into `Chart.data`, and the bullet-point facts are computed from the
same table, so a chart and its text can't disagree. Plotly draws the table on
the page, using plotly.js served from the installed package (version-matched,
works offline). The deck draws the same table as native PowerPoint charts.

Charts are picked by rules (`charts:` in the config):
- **Quality charts:** rows affected per problem, empty cells per column, and
  where the outliers are.
- **Analysis charts** (only when the data passes): rows and the first measure
  over time, counts per category, an average per category, and distributions.
- **Two honesty rules:** bars start at zero, and histograms leave out values
  beyond the outlier fences (Q1 − 3·IQR, Q3 + 3·IQR), with a fact saying how
  many were left out.

## The report is built by code

`report.py` writes, in order: a title slide; a summary (verdict, key numbers,
main issues); the check-results table; one slide per chart, with its facts; and
next steps derived from the findings. No LLM writes slide text, so every number
traces back to a check result or a chart table; speaker notes say how each
chart was computed. Charts are native PowerPoint charts (editable, no browser
or image renderer needed).

## Multi-user

- Every upload gets a session whose random id works as its access token: the
  page URL `/#s=<id>` can be reloaded or shared.
- Sessions and their files expire after `server.session_ttl_minutes`.
- A bounded worker pool (`server.max_concurrent_pipelines`) keeps a burst of
  uploads from overloading the machine.
- Uploads are size-limited, and type and schema names are validated.
- The skrub report is shown in a sandboxed iframe.
- Sessions are in memory, so run a single process. To scale out, move
  `SessionStore` to Redis or Postgres and the pool to a job queue.
- There are no user accounts yet. Put it behind your SSO proxy, or add auth
  before exposing it.

## Endpoints

| Endpoint | Returns |
|---|---|
| `POST /api/sessions` | upload a file (`file`, optional `schema_name`); returns `session_id` |
| `GET /api/sessions/{id}` | status, checks, verdict, timings |
| `GET /api/sessions/{id}/events` | progress as Server-Sent Events |
| `GET /api/sessions/{id}/charts` | chart specs, facts and Plotly figures |
| `GET /api/sessions/{id}/report.pptx` | the PowerPoint report |
| `GET /api/sessions/{id}/profile` | skrub's data profile (HTML) |
| `GET /api/config` | schemas, formats, whether the agent is on |
