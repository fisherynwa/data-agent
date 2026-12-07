# data-agent

Upload a dataset in the browser. It is checked by pluggable rules, reviewed by
an LLM verifier agent, cleaned and profiled with skrub, charted, and summarised
in a downloadable PowerPoint report. A synthetic-data eval with ground truth
measures the whole pipeline.

Status: upload → checks → verifier agent → skrub → charts → PowerPoint report.
Next: the analyst chat agent (see Roadmap).

## Screenshots

Uploading `sales_outliers.csv`, a generated sample (1,000 rows with 10 planted outliers), with the
`sales` schema. The checks flag the outliers, the verdict is WARN, and the data
is cleaned, charted and summarised in a report.

![Upload, progress, verdict and check results](docs/page.png)

Charts on the page: data-quality charts first, then analysis charts. Each one
comes with facts computed from the same numbers it draws.

![Data-quality and analysis charts](docs/charts.png)

Six of the 14 slides in the downloaded PowerPoint report. The charts are native
PowerPoint charts, so they stay editable.

![Slides from the PowerPoint report](docs/report.png)

## Quick start

```bash
uv sync
uv run pytest -q                      # no API key needed
uv run data-agent-eval                # synthetic ground-truth eval (rules only)
uv run data-agent                     # http://localhost:8000
```

Without an API key the app still works: verdicts come from the rules alone.
The server prints which LLM preset is active and whether the agent is on.

## LLM providers

Provider presets live in `conf/llm/`. Each sets the model, URL and key variable:

| Preset | Key variable | Notes |
|---|---|---|
| `openai` (default) | `OPENAI_API_KEY` | also honours `OPENAI_BASE_URL` |
| `groq` | `GROQ_API_KEY` | free tier, rate-limited |
| `gemini` | `GEMINI_API_KEY` | free tier, key from Google AI Studio |
| `hf` | `HF_TOKEN` | Hugging Face router, small free monthly credit |
| `openrouter` | `OPENROUTER_API_KEY` | free models, limited requests per day |
| `ollama` | (none) | local, free, data stays on your machine |

```bash
uv run data-agent llm=groq
uv run data-agent llm=ollama llm.model=qwen2.5:14b           # preset + tweak
uv run data-agent llm=ollama llm.base_url=http://localhost:1234/v1   # LM Studio, vLLM, ...
```

Compare providers on the synthetic eval in one command. Hydra runs one job per
preset and writes one result file each, named after the preset:

```bash
uv run data-agent-eval -m llm=ollama,groq,gemini eval.use_llm=true eval.seeds=1
```

Model names change; check each provider's model list and override `llm.model`.
Free tiers may use your data for training. Users upload their own data here,
so read the provider's data policy before going to production.

Docker:

```bash
docker build -t data-agent .
docker run -p 8000:8000 -e GROQ_API_KEY data-agent data-agent llm=groq
docker run -p 8000:8000 data-agent data-agent llm=ollama \
  llm.base_url=http://host.docker.internal:11434/v1
```

## Layout

```
conf/
  config.yaml          everything: server, llm, prompts, verifier, checks, eval scenarios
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
docs/                  README screenshots
tests/test_data_agent.py
```

Each module is split into sections with `# ===` banners, so a section can be
moved into its own file once it grows.

## How it works

**Pipeline, not one big agent.** `run_pipeline` in `pipeline.py` fixes the order: load →
checks → verify → process → charts → report. A failed verdict skips processing
and the analysis charts, but the quality charts and the report are still made,
so the user sees what to fix. An LLM is
called only at steps that need judgment. The web app and the evals run the
same function, so the evals test what users get.

**Checks are plugins.** A check is a function registered with `@register("name")`
that returns a `CheckResult` with findings. Each finding carries the exact
rows it flags. The `checks:` section of `config.yaml` decides which checks run,
in what order, with which thresholds. To add one, write the function and add a
config block.

**Verifier guardrails.**
- A rule-level FAIL can't be overturned by the agent.
- Downgrading a WARN to PASS is allowed only if `verifier.allow_downgrade_warn`
  is set, and the verdict records it.
- If there's no model, the API errors, or the agent never submits a verdict,
  the rules verdict is used.
- Uploaded values are wrapped in `<data>` tags and treated as untrusted.

**Prompts are config.** Each agent's system prompt is a markdown file in
`conf/prompts/`, listed under `prompts:` in `config.yaml`. The loader:
- strips `<!-- comments -->`, which are notes for humans;
- fills in `{{placeholders}}` (single braces are left alone);
- checks that every tool named in backticks exists, and that required tools
  are mentioned;
- fails loudly on a missing value or an unknown tool, at server startup.

Prompts are re-read on every run, so edits apply without a restart. Every
agent verdict and every eval result records the prompt as `file#hash`. Tool
descriptions stay in the code (docstrings), because the schema is generated
from them.

Compare a prompt variant:

```bash
cp conf/prompts/verifier.md conf/prompts/verifier_v2.md   # edit it
uv run data-agent-eval eval.use_llm=true prompts.verifier=conf/prompts/verifier_v2.md
```

**Charts compute first, draw second.** Each chart is a `ChartSpec` (kind, columns,
aggregation). pandas computes its numbers into `Chart.data`, and the bullet-point
facts are computed from the same table, so a chart and its text can't disagree.
Plotly draws the table on the page, using plotly.js served from the installed
package (version-matched, works offline). The deck draws the same table as
native PowerPoint charts. Charts are picked by rules (`charts:` in the config):
- **Quality charts:** rows affected per problem, empty cells per column, and
  where the outliers are.
- **Analysis charts** (only when the data passes): rows and the first measure
  over time, counts per category, an average per category, and distributions.
- **Two honesty rules:** bars start at zero, and histograms leave out values
  beyond the outlier fences (Q1 − 3·IQR, Q3 + 3·IQR), with a fact saying how
  many were left out.

**The report is built by code.** `report.py` writes, in order: a title slide; a
summary (verdict, key numbers, main issues); the check-results table; one slide
per chart, with its facts; and next steps derived from the findings. No LLM
writes slide text, so every number traces back to a check result or a chart
table; speaker notes say how each chart was computed. Charts are native
PowerPoint charts (editable, no browser or image renderer needed).
`report.template` can point to a company `.pptx` (with no slides) for the theme
and layouts.

Endpoints: `/api/sessions/{id}/charts` (specs, facts, Plotly figures),
`/api/sessions/{id}/report.pptx` (download) and `/api/sessions/{id}/profile`
(skrub's report).

**Multi-user.**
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

## Synthetic evaluation

`uv run data-agent-eval` does the following for each scenario × seed:

1. Generates clean data from the schema's `gen` hints.
2. Injects known defects: outliers, missing values, type errors, out-of-range
   values, category typos, duplicate rows, a dropped column. Each defect is
   recorded as ground truth, including side effects a correct pipeline should
   also flag. For example, duplicate rows also break the unique `order_id` key.
3. Writes a CSV and runs the real pipeline on it.
4. Scores the run:
   - precision / recall / F1 per (check, kind), at cell level
   - verdict accuracy against the expected verdict (rules, and the agent with
     `eval.use_llm=true`)
   - type recovery after skrub processing

Results print as tables and are saved to `var/evals/*.json`.
`tests/test_data_agent.py` runs a smaller version as a regression test, and
`eval.fail_under=0.9` makes the CLI exit non-zero for CI.

Try changing settings and comparing:

```bash
uv run data-agent-eval checks.outliers.method=mad
uv run data-agent-eval checks.outliers.iqr_k=1.5 eval.seeds=10
```

**What it found during development:**
- The IQR rule flagged about 22 normal values in the lognormal `unit_price`
  column, so the `clean` scenario failed. Fix: `outlier_scale: log` in the
  schema, which brought false positives to 0.
- Remaining trade-off: on the log scale, moderate outliers in a skewed column
  are missed. `skewed_column_outliers` recall is 0.3 (9 of 30 found, 0 false
  alarms; one seed found none and got a PASS verdict), and overall outlier
  recall is 0.77. Whether that's acceptable is a product decision.
  `subtle_outliers` checks that values below the threshold are *not* flagged.

## CI/CD

GitHub Actions, configured in `.github/`:

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | every pull request | `uv sync --locked`, ruff, pytest, synthetic eval gate (`eval.fail_under=0.85`), Docker build, container smoke test |
| `release.yml` | push to `main`, tags `v*` | runs `ci.yml`, then publishes `ghcr.io/<owner>/<repo>` tagged `latest`, `sha-…` and the version |
| `dependabot.yml` | weekly | update PRs for Python packages, GitHub Actions and the Docker base image |

Run the same checks locally before pushing:

```bash
uv sync --locked && uv run ruff check src tests && uv run pytest -q
uv run data-agent-eval eval.fail_under=0.85
uv run data-agent & bash .github/smoke_test.sh http://localhost:8000
```

One-time setup on GitHub:
1. Push the repo with a `main` branch. The release workflow then publishes the
   first image; find it under the repo's **Packages**.
2. **Settings → Branches → Add rule** for `main`: require a pull request and the
   status checks "Lint, tests, eval" and "Docker build and smoke test". From then
   on, nothing reaches `main` (or the registry) without passing them.
3. To release a version: `git tag v0.1.0 && git push --tags`.

The image is private by default. Run it anywhere Docker runs, with
`docker run -p 8000:8000 -e GROQ_API_KEY ghcr.io/<owner>/<repo>:latest data-agent llm=groq`.
Automatic deployment to a server is the next step, and depends on where it runs.

## Roadmap

- **Analyst agent.** A chat on the page with data tools (profile, group-by,
  structured filters, chart, add finding). Every finding carries the tool
  results it's based on. Its charts go through `ChartSpec`, so they're checked
  and drawn like the automatic ones, and its findings become extra report slides.
- **Evals for the analysis.** The synthetic generator plants known effects
  (e.g. one region gets twice the discount); the eval measures how many the
  analyst finds and checks that every number it reports appears in a tool result.
- **Loader.** Detect semicolon separators and non-UTF-8 encodings, install
  `xlrd` for `.xls`, and choose the sheet for multi-sheet Excel files.
