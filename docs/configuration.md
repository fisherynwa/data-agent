# Configuration

Everything is in `conf/`, managed by [Hydra](https://hydra.cc). Any value can
be overridden on the command line:

```bash
uv run data-agent server.port=9000 checks.outliers.method=mad
```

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
uv run data-agent llm=ollama llm.model=qwen2.5:14b                   # preset + tweak
uv run data-agent llm=ollama llm.base_url=http://localhost:1234/v1   # LM Studio, vLLM, ...
```

Without an API key the app still works: verdicts come from the rules alone. The
server prints which preset is active and whether the agent is on.

Model names change; check each provider's model list and override `llm.model`.
Free tiers may use your data for training. Users upload their own data here,
so read the provider's data policy before going to production.

## Prompts

The verifier's system prompt is `conf/prompts/verifier.md` (how the loader
works: [architecture](architecture.md#prompts-are-config)). To try a variant,
copy it, edit the copy, and point the config at it:

```bash
cp conf/prompts/verifier.md conf/prompts/verifier_v2.md
uv run data-agent prompts.verifier=conf/prompts/verifier_v2.md
```

## Schemas

A schema describes the columns a dataset should have. To add one, copy
`conf/schemas/sales.yaml`; every `.yaml` file in that folder appears in the
page's "Expected schema" list.

- `dtype`: `int`, `float`, `datetime`, `category` or `string`
- optional per column: `required` (default true), `nullable` (default true),
  `unique`, `min`, `max`, `allowed`, `check_outliers` (default true for
  numbers), `outlier_scale: log` (for skewed positive values)
- `gen`: only used by the synthetic data generator in the evals

## Checks, charts and report

All in `conf/config.yaml`, with comments:
- `checks:`: which checks run, in which order, with which thresholds
- `verifier:`: whether the agent may downgrade a WARN to PASS
- `charts:`: how many analysis and outlier charts, histogram bins, top categories
- `report:`: switch the report off, or set `template` to a company `.pptx`
  (with no slides) for its theme and layouts
- `server:`: upload size, row limit, worker pool, session lifetime
