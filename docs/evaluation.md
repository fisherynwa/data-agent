# Synthetic evaluation

`uv run data-agent-eval` does the following for each scenario × seed (the
scenarios are in the `eval:` section of `conf/config.yaml`):

1. Generates clean data from the schema's `gen` hints.
2. Injects known defects: outliers, missing values, type errors, out-of-range
   values, category typos, duplicate rows, a dropped column. Each defect is
   recorded as ground truth, including side effects a correct pipeline should
   also flag. For example, duplicate rows also break the unique `order_id` key.
3. Writes a CSV and runs the real pipeline on it, including charts and the report.
4. Scores the run:
   - precision / recall / F1 per (check, kind), at cell level
   - verdict accuracy against the expected verdict (rules, and the agent with
     `eval.use_llm=true`)
   - type recovery after skrub processing

Results print as tables and are saved to `var/evals/*.json`, with the config,
the LLM preset and the prompt hashes. `tests/test_data_agent.py` runs a smaller
version as a regression test, and `eval.fail_under=<threshold>` makes the CLI
exit non-zero, which CI uses as a quality gate.

## Comparing settings, providers and prompts

```bash
uv run data-agent-eval checks.outliers.method=mad
uv run data-agent-eval checks.outliers.iqr_k=1.5 eval.seeds=10
uv run data-agent-eval -m llm=ollama,groq,gemini eval.use_llm=true eval.seeds=1
uv run data-agent-eval eval.use_llm=true prompts.verifier=conf/prompts/verifier_v2.md
```

With `-m` (multirun), Hydra runs one job per value and writes one result file
each, named after the preset.

## What it found during development

- The IQR rule flagged about 22 normal values in the lognormal `unit_price`
  column, so the `clean` scenario failed. Fix: `outlier_scale: log` in the
  schema, which brought false positives to 0.
- Remaining trade-off: on the log scale, moderate outliers in a skewed column
  are missed. `skewed_column_outliers` recall is 0.3 (9 of 30 found, 0 false
  alarms; one seed found none and got a PASS verdict), and overall outlier
  recall is 0.77 (F1 0.87). Whether that's acceptable is a product decision.
  `subtle_outliers` checks that values below the threshold are *not* flagged.
