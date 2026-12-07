"""Pluggable data checks.

Every check is a function `(df, cfg, schema) -> CheckResult`, registered by
name. `run_checks` runs the checks listed in the `checks:` config section, in
that order, skipping disabled ones. To add a check:

    @register("freshness")
    def freshness(df, cfg, schema): ...

then add a `freshness:` block (with `enabled: true`) to conf/config.yaml.

Findings carry the exact positional row indices they flag. The UI and the
agent see truncated lists; the evals score against the full list.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

Status = Literal["pass", "warn", "fail", "error"]
SEVERITY = {"pass": 0, "warn": 1, "error": 1, "fail": 2}


@dataclass
class Finding:
    kind: str                 # e.g. "outlier", "dtype", "range", "missing_column"
    column: str | None
    rows: list[int]           # positional row indices (empty for column-level findings)
    message: str
    severity: Status = "warn"

    def to_dict(self, max_rows: int = 20) -> dict[str, Any]:
        d = asdict(self)
        d["n_rows"] = len(self.rows)
        d["rows"] = self.rows[:max_rows]
        return d


@dataclass
class CheckResult:
    name: str
    status: Status
    summary: str
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self, max_rows: int = 20) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "findings": [f.to_dict(max_rows) for f in self.findings],
        }


CheckFn = Callable[[pd.DataFrame, dict, dict | None], CheckResult]
REGISTRY: dict[str, CheckFn] = {}


def register(name: str):
    def wrap(fn: CheckFn) -> CheckFn:
        REGISTRY[name] = fn
        return fn
    return wrap


def run_checks(df: pd.DataFrame, checks_cfg: dict, schema: dict | None) -> list[CheckResult]:
    results = []
    for name, cfg in checks_cfg.items():
        cfg = cfg or {}
        if not cfg.get("enabled", True):
            continue
        if name not in REGISTRY:
            raise KeyError(f"check '{name}' is configured but not registered. Known: {sorted(REGISTRY)}")
        try:
            results.append(REGISTRY[name](df, cfg, schema))
        except Exception as e:  # a broken check must not take down the pipeline
            results.append(CheckResult(name, "error", f"check crashed: {type(e).__name__}: {e}"))
    return results


def worst(statuses) -> Status:
    statuses = list(statuses)
    if not statuses:
        return "pass"
    top = max(statuses, key=lambda s: SEVERITY[s])
    return "warn" if top == "error" else top


def _status_from_rate(rate: float, warn_above: float, fail_above: float) -> Status:
    if rate > fail_above:
        return "fail"
    if rate > warn_above:
        return "warn"
    return "pass"


def _rows(mask: pd.Series) -> list[int]:
    return np.flatnonzero(mask.to_numpy(dtype=bool)).tolist()


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
def parse_as(series: pd.Series, dtype: str) -> tuple[pd.Series, pd.Series]:
    """Coerce a column to the schema dtype. Returns (parsed, bad_mask) where
    bad_mask marks non-null cells that could not be parsed."""
    present = series.notna()
    if dtype in ("int", "float"):
        parsed = pd.to_numeric(series, errors="coerce")
        bad = present & parsed.isna()
        if dtype == "int":
            bad |= parsed.notna() & (parsed % 1 != 0)
    elif dtype == "datetime":
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        bad = present & parsed.isna()
    else:  # string / category: anything goes
        parsed = series
        bad = pd.Series(False, index=series.index)
    return parsed, bad


@register("schema")
def schema_check(df: pd.DataFrame, cfg: dict, schema: dict | None) -> CheckResult:
    if not schema:
        return CheckResult("schema", "pass", "No schema selected; skipped.")
    n = max(len(df), 1)
    max_rate = cfg.get("max_violation_rate", 0.05)
    findings: list[Finding] = []

    def add_rows(kind, col, mask, message):
        rows = _rows(mask)
        if rows:
            sev: Status = "fail" if len(rows) / n > max_rate else "warn"
            findings.append(Finding(kind, col, rows, f"{message} ({len(rows)} rows)", sev))

    for col, spec in schema["columns"].items():
        if col not in df.columns:
            if spec.get("required", True):
                findings.append(Finding("missing_column", col, [], f"required column '{col}' is missing", "fail"))
            continue
        s = df[col]
        dtype = spec.get("dtype", "string")
        parsed, bad = parse_as(s, dtype)
        add_rows("dtype", col, bad, f"'{col}' has values that are not {dtype}")

        if spec.get("nullable", True) is False:
            add_rows("nullable", col, s.isna(), f"'{col}' must not be empty")
        if "min" in spec or "max" in spec:
            lo, hi = spec.get("min", -np.inf), spec.get("max", np.inf)
            add_rows("range", col, parsed.notna() & ((parsed < lo) | (parsed > hi)),
                     f"'{col}' outside [{spec.get('min', '-inf')}, {spec.get('max', 'inf')}]")
        if "allowed" in spec:
            allowed = set(map(str, spec["allowed"]))
            add_rows("allowed", col, s.notna() & ~s.astype(str).isin(allowed),
                     f"'{col}' has values not in {sorted(allowed)}")
        if spec.get("unique"):
            dup = s.notna() & s.duplicated(keep=False)
            rows = _rows(dup)
            if rows:  # a broken key is always fatal for downstream joins/aggregations
                findings.append(Finding("unique", col, rows, f"'{col}' must be unique ({len(rows)} rows share a value)", "fail"))

    if not schema.get("allow_extra_columns", True):
        for col in df.columns:
            if col not in schema["columns"]:
                findings.append(Finding("extra_column", col, [], f"unexpected column '{col}'", "warn"))

    status = worst(f.severity for f in findings)
    summary = "Matches schema." if not findings else f"{len(findings)} schema issue(s)."
    return CheckResult("schema", status, summary, findings)


# ---------------------------------------------------------------------------
# missing values
# ---------------------------------------------------------------------------
@register("missing")
def missing_check(df: pd.DataFrame, cfg: dict, schema: dict | None) -> CheckResult:
    n = max(len(df), 1)
    warn_above, fail_above = cfg.get("warn_above", 0.05), cfg.get("fail_above", 0.5)
    findings = []
    for col in df.columns:
        mask = df[col].isna()
        k = int(mask.sum())
        if k:
            rate = k / n
            sev = _status_from_rate(rate, warn_above, fail_above)
            findings.append(Finding("missing", col, _rows(mask), f"'{col}' is {rate:.1%} empty",
                                    sev if sev != "pass" else "pass"))
    status = worst(f.severity for f in findings)
    worst_cols = sorted(findings, key=lambda f: -len(f.rows))[:3]
    summary = "No missing values." if not findings else \
        "Most empty: " + ", ".join(f"{f.column} ({len(f.rows) / n:.1%})" for f in worst_cols)
    return CheckResult("missing", status, summary, findings)


# ---------------------------------------------------------------------------
# duplicates
# ---------------------------------------------------------------------------
@register("duplicates")
def duplicates_check(df: pd.DataFrame, cfg: dict, schema: dict | None) -> CheckResult:
    extra = int(df.duplicated(keep="first").sum())
    rate = extra / max(len(df), 1)
    status = _status_from_rate(rate, cfg.get("warn_above", 0.0), cfg.get("fail_above", 0.2))
    if not extra:
        return CheckResult("duplicates", "pass", "No duplicate rows.")
    involved = _rows(df.duplicated(keep=False))
    return CheckResult("duplicates", status, f"{extra} duplicate row(s) ({rate:.1%}).",
                       [Finding("duplicate", None, involved, f"{len(involved)} rows are exact copies of another row", status)])


# ---------------------------------------------------------------------------
# outliers
# ---------------------------------------------------------------------------
def numeric_columns(df: pd.DataFrame, schema: dict | None) -> list[str]:
    if schema:
        return [c for c, s in schema["columns"].items()
                if c in df.columns and s.get("dtype") in ("int", "float")
                and not s.get("unique") and s.get("check_outliers", True)]
    cols = []
    for c in df.columns:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().mean() >= 0.9 and not (x.is_unique and x.is_monotonic_increasing):  # skip id-like
            cols.append(c)
    return cols


def outlier_mask(x: pd.Series, method: str, cfg: dict) -> pd.Series:
    x = x.astype(float)
    if method == "iqr":
        q1, q3 = x.quantile([0.25, 0.75])
        iqr, k = q3 - q1, cfg.get("iqr_k", 3.0)
        if iqr == 0:
            return pd.Series(False, index=x.index)
        return (x < q1 - k * iqr) | (x > q3 + k * iqr)
    if method == "zscore":
        sd = x.std()
        return (x - x.mean()).abs() / sd > cfg.get("z", 3.5) if sd else pd.Series(False, index=x.index)
    if method == "mad":
        med = x.median()
        mad = (x - med).abs().median()
        return 0.6745 * (x - med).abs() / mad > cfg.get("z", 3.5) if mad else pd.Series(False, index=x.index)
    raise ValueError(f"unknown outlier method: {method}")


@register("outliers")
def outliers_check(df: pd.DataFrame, cfg: dict, schema: dict | None) -> CheckResult:
    n = max(len(df), 1)
    method = cfg.get("method", "iqr")
    warn_above, fail_above = cfg.get("warn_above", 0.0), cfg.get("fail_above", 0.1)
    findings = []
    for col in numeric_columns(df, schema):
        x = pd.to_numeric(df[col], errors="coerce")
        scale = (schema or {}).get("columns", {}).get(col, {}).get("outlier_scale", "linear")
        # Skewed positive data (prices, durations): detect on the log scale,
        # otherwise the long right tail is flagged as outliers.
        xs = np.log(x.where(x > 0)) if scale == "log" else x
        mask = outlier_mask(xs, method, cfg).fillna(False)
        rows = _rows(mask)
        if rows:
            rate = len(rows) / n
            examples = ", ".join(f"{v:g}" for v in x.iloc[rows[:5]])
            findings.append(Finding("outlier", col, rows,
                                    f"'{col}': {len(rows)} outlier(s) by {method} (e.g. {examples})",
                                    _status_from_rate(rate, warn_above, fail_above)))
    status = worst(f.severity for f in findings)
    summary = "No outliers." if not findings else \
        "; ".join(f"{f.column}: {len(f.rows)}" for f in findings)
    return CheckResult("outliers", status, summary, findings)
