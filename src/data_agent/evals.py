"""Synthetic data with ground truth, and the eval runner that scores the whole
pipeline against it.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import DictConfig, OmegaConf

from .pipeline import (
    dtype_kind,
    load_schema,
    make_model,
    prompt_id,
    rules_verdict,
    run_pipeline,
)

# ============================================================================
# Synthetic data
# ============================================================================
# Synthetic data with ground truth.
#
# `generate` builds a clean table from a schema's `gen` hints. `inject` adds
# known defects and returns a `Truth` record for every cell (or column) it broke,
# including side effects a correct pipeline *should* also flag. For example,
# duplicating rows also breaks a unique key, and blanking a non-nullable column
# is also a schema violation.
#
# Defects are placed so they don't interfere with each other: cell defects never
# hit rows involved in duplicates, and each cell is changed at most once.

JUNK = ["twelve", "#REF!", "12,5kg", "approx 3", "??", "tbd"]


@dataclass
class Truth:
    check: str
    kind: str
    column: str | None
    rows: list[int]
    expect_detected: bool = True   # False for defects deliberately below thresholds
    defect: str = ""


def generate(schema: dict, n: int, rng: np.random.Generator) -> pd.DataFrame:
    data = {}
    for col, spec in schema["columns"].items():
        g = spec.get("gen") or {}
        dist = g.get("dist")
        if dist == "sequence":
            data[col] = np.arange(g.get("start", 0), g.get("start", 0) + n)
        elif dist == "dates":
            start, end = pd.Timestamp(g["start"]), pd.Timestamp(g["end"])
            days = rng.integers(0, (end - start).days + 1, n)
            data[col] = start + pd.to_timedelta(days, unit="D")
        elif dist == "choice":
            w = np.array(g.get("weights") or [1] * len(g["values"]), dtype=float)
            data[col] = rng.choice(g["values"], n, p=w / w.sum())
        elif dist == "poisson":
            data[col] = rng.poisson(g["lam"], n) + g.get("offset", 0)
        elif dist == "lognormal":
            data[col] = rng.lognormal(g["mean"], g["sigma"], n).round(2)
        elif dist == "uniform":
            data[col] = rng.uniform(g["low"], g["high"], n).round(3)
        elif dist == "normal":
            data[col] = rng.normal(g["mean"], g["std"], n).round(3)
        else:
            raise ValueError(f"column '{col}': unknown gen dist '{dist}'")
    return pd.DataFrame(data)


def inject(df: pd.DataFrame, defects: list[dict], schema: dict, rng: np.random.Generator
           ) -> tuple[pd.DataFrame, list[Truth]]:
    df = df.copy()
    truths: list[Truth] = []
    cols = schema["columns"]

    # 1) duplicates first: they change the row count and positions
    protected: set[int] = set()
    for d in [d for d in defects if d["type"] == "duplicates"]:
        n = len(df)
        k = max(1, round(d["rate"] * n))
        src = rng.choice(n, k, replace=False)
        df = pd.concat([df, df.iloc[src]], ignore_index=True)
        perm = rng.permutation(len(df))           # scatter copies through the file
        df = df.iloc[perm].reset_index(drop=True)
        new_pos = np.argsort(perm)                 # old position -> new position
        involved = sorted(int(new_pos[i]) for i in [*src, *range(n, n + k)])
        protected |= set(involved)
        truths.append(Truth("duplicates", "duplicate", None, involved, defect="duplicates"))
        for col, spec in cols.items():
            if spec.get("unique"):
                truths.append(Truth("schema", "unique", col, involved, defect="duplicates"))

    # 2) cell-level defects on distinct, unprotected cells
    used: dict[str, set[int]] = {}

    def pick(col: str, rate: float) -> np.ndarray:
        free = np.array(sorted(set(range(len(df))) - protected - used.setdefault(col, set())))
        k = max(1, round(rate * len(df)))
        rows = np.sort(rng.choice(free, min(k, len(free)), replace=False))
        used[col] |= set(rows.tolist())
        return rows

    def to_object(col: str):
        if df[col].dtype != object:
            df[col] = df[col].astype(object)

    for d in defects:
        t, col = d["type"], d.get("column")
        if t in ("duplicates", "drop_column"):
            continue
        spec = cols[col]
        rows = pick(col, d["rate"])
        rl = rows.tolist()

        if t == "outliers":
            x = df[col].astype(float)
            q1, q3 = x.quantile([0.25, 0.75])
            vals = q3 + d["magnitude"] * (q3 - q1) * rng.uniform(1.0, 1.5, len(rows))
            if spec.get("dtype") == "int":
                vals = np.round(vals).astype(int)
            to_object(col)
            df.loc[rows, col] = vals
            detectable = d.get("expect_detected", True)
            truths.append(Truth("outliers", "outlier", col, rl, detectable, t))
            _implied_range(truths, spec, col, rows, vals, t)
        elif t == "missing":
            df.loc[rows, col] = None
            truths.append(Truth("missing", "missing", col, rl, defect=t))
            if spec.get("nullable", True) is False:
                truths.append(Truth("schema", "nullable", col, rl, defect=t))
        elif t == "type_errors":
            to_object(col)
            df.loc[rows, col] = rng.choice(JUNK, len(rows))
            truths.append(Truth("schema", "dtype", col, rl, defect=t))
        elif t == "out_of_range":
            # just past the boundary: a range violation, not a statistical outlier
            lo, hi = spec.get("min"), spec.get("max")
            width = (hi - lo) if lo is not None and hi is not None else 1.0
            vals = (hi + width * rng.uniform(0.01, 0.1, len(rows))) if hi is not None \
                else (lo - width * rng.uniform(0.01, 0.1, len(rows)))
            df.loc[rows, col] = np.round(vals, 3)
            truths.append(Truth("schema", "range", col, rl, defect=t))
        elif t == "bad_category":
            to_object(col)
            orig = df.loc[rows, col].astype(str)
            typo = [rng.choice([v[:-1], v.upper(), v + "x", v[0] + v]) for v in orig]
            df.loc[rows, col] = typo
            truths.append(Truth("schema", "allowed", col, rl, defect=t))
        else:
            raise ValueError(f"unknown defect type '{t}'")

    # 3) dropped columns last; earlier truths about them no longer apply
    for d in [d for d in defects if d["type"] == "drop_column"]:
        col = d["column"]
        df = df.drop(columns=[col])
        truths = [tr for tr in truths if tr.column != col]
        truths.append(Truth("schema", "missing_column", col, [], defect="drop_column"))

    return df, truths


def _implied_range(truths, spec, col, rows, vals, defect):
    lo, hi = spec.get("min", -np.inf), spec.get("max", np.inf)
    bad = [int(r) for r, v in zip(rows, vals) if v < lo or v > hi]
    if bad:
        truths.append(Truth("schema", "range", col, bad, defect=defect))


# ============================================================================
# Evaluation
# ============================================================================
# Evaluate the whole pipeline on synthetic data with ground truth.
#
#     uv run data-agent-eval                        # rules only, 3 seeds
#     uv run data-agent-eval eval.seeds=10 checks.outliers.method=mad
#     uv run data-agent-eval eval.use_llm=true      # also score the verifier agent
#     uv run data-agent-eval eval.fail_under=0.9    # exit 1 if any F1 < 0.9 (CI gate)
#
# For each scenario x seed: generate clean data, inject defects, write a CSV,
# run the real pipeline on it (same code path as the web app), then score:
# - detection: precision / recall / F1 per (check, kind), at cell level
# - verdict: rules verdict and agent verdict vs the expected verdict
# - processing: share of schema columns whose processed dtype matches the schema

Key = tuple[str, str]
CONF_DIR = str(Path.cwd() / "conf")


def cells(column: str | None, rows: list[int]) -> set[tuple]:
    return {(column, -1)} if not rows else {(column, r) for r in rows}


def score_detection(checks, truths: list[Truth]) -> dict[Key, dict[str, int]]:
    flagged: dict[Key, set] = defaultdict(set)
    for r in checks:
        for f in r.findings:  # every finding counts; severity is verdict policy, not detection
                flagged[(r.name, f.kind)] |= cells(f.column, f.rows)
    expected: dict[Key, set] = defaultdict(set)
    injected: dict[Key, set] = defaultdict(set)
    for t in truths:
        c = cells(t.column, t.rows)
        injected[(t.check, t.kind)] |= c
        if t.expect_detected:
            expected[(t.check, t.kind)] |= c
    out = {}
    for key in set(flagged) | set(injected):
        f, e, i = flagged[key], expected[key], injected[key]
        out[key] = {"tp": len(f & e), "fp": len(f - i), "fn": len(e - f)}
    return out


def prf(c: dict[str, int]) -> dict[str, float | None]:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if (p == 0 or r == 0) else None)
    return {"precision": p, "recall": r, "f1": f1}


def type_recovery(processed, schema: dict) -> float | None:
    if processed is None:
        return None
    want = {"int": "int", "float": "float", "datetime": "datetime"}
    cols = [c for c in schema["columns"] if c in processed.df.columns]
    ok = sum(dtype_kind(processed.df[c]) == want.get(schema["columns"][c]["dtype"], "string") for c in cols)
    return ok / len(cols) if cols else None


def run_eval(cfg: dict) -> dict:
    ev = cfg["eval"]
    model = make_model(cfg["llm"]) if ev.get("use_llm") else None
    totals: dict[Key, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    scenarios = []

    with tempfile.TemporaryDirectory() as tmp:
        for sc in ev["scenarios"]:
            schema = load_schema(cfg["schemas_dir"], sc["schema"])
            per_seed = []
            for seed in range(ev["seeds"]):
                rng = np.random.default_rng(seed)
                clean = generate(schema, sc.get("rows", ev["rows"]), rng)
                dirty, truths = inject(clean, sc["defects"], schema, rng)
                path = Path(tmp) / f"{sc['name']}_{seed}.csv"
                dirty.to_csv(path, index=False)      # round-trip through the real loader

                res = run_pipeline(path, schema, cfg, model, report_dir=tmp)  # charts + deck too
                if res.error:
                    per_seed.append({"seed": seed, "error": res.error})
                    continue
                det = score_detection(res.checks, truths)
                for k, c in det.items():
                    for m in c:
                        totals[k][m] += c[m]
                rules = rules_verdict(res.checks).status
                per_seed.append({
                    "seed": seed,
                    "rules_verdict": rules,
                    "agent_verdict": res.verdict.status if res.verdict and res.verdict.source == "agent" else None,
                    "type_recovery": type_recovery(res.processed, schema),
                    "detection": {f"{k[0]}/{k[1]}": c for k, c in det.items()},
                })
            scenarios.append(_summarize_scenario(sc, per_seed))

    detection = {f"{k[0]}/{k[1]}": {**c, **prf(c)} for k, c in sorted(totals.items())}
    return {"detection": detection, "scenarios": scenarios,
            "verdict_accuracy": {
                "rules": _mean([s["rules_accuracy"] for s in scenarios]),
                "agent": _mean([s["agent_accuracy"] for s in scenarios]),
            }}


def _summarize_scenario(sc: dict, runs: list[dict]) -> dict:
    ok = [r for r in runs if "error" not in r]
    exp = sc["expected_verdict"]
    agent = [r["agent_verdict"] for r in ok if r["agent_verdict"]]
    return {
        "name": sc["name"],
        "expected": exp,
        "rules_verdicts": [r["rules_verdict"] for r in ok],
        "rules_accuracy": _mean([r["rules_verdict"] == exp for r in ok]),
        "agent_verdicts": agent,
        "agent_accuracy": _mean([v == exp for v in agent]),
        "type_recovery": _mean([r["type_recovery"] for r in ok]),
        "errors": [r["error"] for r in runs if "error" in r],
        "runs": runs,
    }


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def _fmt(x):
    return "  -  " if x is None else f"{x:.2f}"


def print_report(rep: dict) -> None:
    print("\nDetection (cell level, summed over scenarios and seeds)")
    print(f"{'check/kind':<26}{'TP':>6}{'FP':>6}{'FN':>6}  {'prec':>5} {'rec':>5} {'F1':>5}")
    for k, d in rep["detection"].items():
        print(f"{k:<26}{d['tp']:>6}{d['fp']:>6}{d['fn']:>6}  {_fmt(d['precision']):>5} {_fmt(d['recall']):>5} {_fmt(d['f1']):>5}")
    print("\nVerdicts and processing per scenario")
    print(f"{'scenario':<26}{'expected':<10}{'rules':<22}{'acc':>5}  {'agent acc':>9}  {'types ok':>8}")
    for s in rep["scenarios"]:
        rv = ",".join(sorted(set(s["rules_verdicts"]))) or "ERROR"
        print(f"{s['name']:<26}{s['expected']:<10}{rv:<22}{_fmt(s['rules_accuracy']):>5}  "
              f"{_fmt(s['agent_accuracy']):>9}  {_fmt(s['type_recovery']):>8}")
        for e in s["errors"]:
            print(f"   error: {e}")
    va = rep["verdict_accuracy"]
    print(f"\nVerdict accuracy: rules {_fmt(va['rules'])}, agent {_fmt(va['agent'])}")


@hydra.main(version_base="1.3", config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    c = OmegaConf.to_container(cfg, resolve=True)
    t = time.perf_counter()
    llm = c["llm"]
    use_llm = c["eval"].get("use_llm")
    if use_llm:
        if make_model(llm) is None:
            print(f"WARNING: eval.use_llm=true, but preset '{llm['name']}' has no API key "
                  "(or llm.enabled=false): only the rules are scored.")
            use_llm = False
        else:
            print(f"LLM: {llm['name']} ({llm['model']})")
    rep = run_eval(c)
    print_report(rep)

    out = Path(c["eval"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    label = llm["name"] if use_llm else "rules"
    hc = HydraConfig.get()
    job = f"_job{hc.job.num}" if hc.mode == RunMode.MULTIRUN else ""   # one file per sweep job
    path = out / f"eval_{time.strftime('%Y%m%d_%H%M%S')}_{label}{job}.json"
    path.write_text(json.dumps({
        "config": {k: c[k] for k in ("checks", "verifier", "eval")},
        "llm": {"name": llm["name"], "model": llm["model"]} if use_llm else None,
        "prompts": {k: prompt_id(v) for k, v in c["prompts"].items()},
        **rep}, indent=1, default=str))
    print(f"\nWrote {path} ({time.perf_counter() - t:.1f}s)")

    gate = c["eval"].get("fail_under")
    if gate is not None:
        bad = [k for k, d in rep["detection"].items() if d["f1"] is not None and d["f1"] < gate]
        if bad or (rep["verdict_accuracy"]["rules"] or 0) < gate:
            print(f"FAILED gate {gate}: {bad or 'verdict accuracy'}")
            sys.exit(1)
