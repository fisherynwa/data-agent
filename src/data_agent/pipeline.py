"""Loading + skrub processing, the verifier agent, and the pipeline that ties
them together. The web app and the evals both call `run_pipeline`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import pandas as pd
import skrub
from omegaconf import OmegaConf

from .charts import Chart, analysis_charts, quality_charts
from .checks import SEVERITY, CheckResult, run_checks, worst
from .harness import (
    Agent,
    AgentConfig,
    Event,
    Model,
    OpenAICompatibleModel,
    ToolRegistry,
)
from .report import build_report

# ============================================================================
# Data: loading, schemas, skrub
# ============================================================================
# Loading, schemas and skrub processing.

logging.getLogger("matplotlib.category").setLevel(logging.ERROR)  # TableReport plot noise

SUPPORTED = {".csv", ".xlsx", ".xls", ".parquet"}


def load_table(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, nrows=max_rows)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, nrows=max_rows)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
        df = df.head(max_rows) if max_rows else df
    else:
        raise ValueError(f"unsupported file type '{suffix}'; use one of {sorted(SUPPORTED)}")
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)  # checks report positional row indices


def list_schemas(schemas_dir: str | Path) -> list[str]:
    return sorted(p.stem for p in Path(schemas_dir).glob("*.yaml"))


def load_schema(schemas_dir: str | Path, name: str | None) -> dict | None:
    if not name:
        return None
    if name not in list_schemas(schemas_dir):  # also blocks path traversal
        raise ValueError(f"unknown schema '{name}'")
    return OmegaConf.to_container(OmegaConf.load(Path(schemas_dir) / f"{name}.yaml"), resolve=True)


@dataclass
class Processed:
    df: pd.DataFrame
    report_html: str
    report_markdown: str
    dtypes: dict[str, str]


def process(df: pd.DataFrame) -> Processed:
    """skrub Cleaner (parse numbers/dates, normalize nulls, drop all-null
    columns) and a TableReport for the UI and the agents."""
    cleaned = skrub.Cleaner(parse_numbers=True).fit_transform(df)
    report = skrub.TableReport(cleaned, verbose=0)
    return Processed(
        df=cleaned,
        report_html=report.html(),
        report_markdown=report.markdown(),
        dtypes={c: str(t) for c, t in cleaned.dtypes.items()},
    )


def dtype_kind(series: pd.Series) -> str:
    """Map a pandas dtype onto the schema vocabulary (used by evals)."""
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        # skrub's Cleaner may store integers as float (e.g. when nulls exist)
        nonnull = series.dropna()
        return "int" if len(nonnull) and (nonnull % 1 == 0).all() else "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "string"


# ============================================================================
# Verifier
# ============================================================================
# Verifier: deterministic rules first, then an LLM agent that reviews them.
#
# Guardrails:
# - A rule-level FAIL is final. The agent can explain it but never overturn it.
# - The agent may downgrade WARN -> PASS only if config allows, and the
#   verdict records that it did so (`overrode_rules`).
# - If the agent never submits a verdict (or no model is configured), the rules
#   verdict is used. The pipeline always gets a verdict.
# - Cell values are untrusted user data. They're truncated and wrapped in
#   <data> tags, and the system prompt says to treat them as data only.

Verdict_ = Literal["pass", "warn", "fail"]

# Prompts live in conf/prompts/*.md (see the notes at the top of each file).
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_TOOL_REF = re.compile(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`")


@dataclass
class Prompt:
    text: str
    id: str  # "<file name>#<hash of the file>", recorded with results


def prompt_id(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    return f"{Path(path).name}#{hashlib.sha256(raw).hexdigest()[:8]}"


def load_prompt(
    path: str | Path,
    variables: dict[str, Any] | None = None,
    tools: Iterable[str] | None = None,
    require: Iterable[str] = (),
) -> Prompt:
    """Read a prompt file, strip <!-- comments -->, fill {{placeholders}}.

    Fails loudly if a placeholder has no value, or if the prompt names a tool
    (in backticks) that doesn't exist or omits a required one."""
    path = Path(path)
    template = _COMMENT.sub("", path.read_text()).strip()
    variables = variables or {}
    missing = sorted(set(_PLACEHOLDER.findall(template)) - set(variables))
    if missing:
        raise ValueError(f"{path}: no value for placeholder(s) {missing}; available: {sorted(variables)}")
    if tools is not None:
        refs = set(_TOOL_REF.findall(template))
        if unknown := sorted(refs - set(tools)):
            raise ValueError(f"{path}: refers to unknown tool(s) {unknown}; tools are {sorted(tools)}")
        if absent := sorted(set(require) - refs):
            raise ValueError(f"{path}: must mention tool(s) {absent} in backticks")
    text = _PLACEHOLDER.sub(lambda m: str(variables[m.group(1)]), template)
    return Prompt(text, prompt_id(path))


@dataclass
class Verdict:
    status: Verdict_
    summary: str
    issues: list[str] = field(default_factory=list)
    source: Literal["rules", "agent"] = "rules"
    overrode_rules: bool = False
    note: str | None = None
    prompt: str | None = None  # prompt id when the agent was used

    def to_dict(self) -> dict:
        return asdict(self)


def rules_verdict(results: list[CheckResult]) -> Verdict:
    status = worst(r.status for r in results)
    issues = [f"[{r.name}] {f.message}" for r in results for f in r.findings if f.severity != "pass"]
    summary = {"pass": "All checks passed.",
               "warn": "Usable, with warnings.",
               "fail": "Failed verification."}[status]
    return Verdict(status, summary, issues[:20])


def _cell(v, limit: int = 80) -> str:
    s = "" if pd.isna(v) else str(v)
    return s if len(s) <= limit else s[:limit] + "…"


def build_tools(df: pd.DataFrame, results: list[CheckResult], state: dict) -> ToolRegistry:
    reg = ToolRegistry()
    by_name = {r.name: r for r in results}

    @reg.register
    def list_checks() -> str:
        """List every check with its status, summary and number of findings."""
        rows = [{"check": r.name, "status": r.status, "summary": r.summary,
                 "findings": len(r.findings)} for r in results]
        return json.dumps({"n_rows": len(df), "n_columns": df.shape[1],
                           "columns": list(df.columns), "checks": rows}, indent=1)

    @reg.register
    def get_findings(check: str, column: str | None = None) -> str:
        """Get the detailed findings of one check (row indices are truncated to 20).

        Args:
            check: Check name, as returned by list_checks.
            column: Only return findings for this column.
        """
        if check not in by_name:
            return f"Error: no check named '{check}'. Available: {list(by_name)}"
        fs = [f.to_dict() for f in by_name[check].findings if column is None or f.column == column]
        return json.dumps(fs, indent=1) if fs else "No findings."

    @reg.register
    def get_rows(rows: list[int], columns: list[str] | None = None) -> str:
        """Show specific rows of the uploaded data (max 20 rows).

        Args:
            rows: Positional row indices, e.g. from get_findings.
            columns: Columns to include (default: all).
        """
        cols = columns or list(df.columns)
        unknown = [c for c in cols if c not in df.columns]
        if unknown:
            return f"Error: unknown columns {unknown}"
        valid = [r for r in rows[:20] if 0 <= r < len(df)]
        lines = [{"row": r, **{c: _cell(df.at[r, c]) for c in cols}} for r in valid]
        return "<data>\n" + "\n".join(json.dumps(line) for line in lines) + "\n</data>"

    @reg.register
    def column_profile(column: str) -> str:
        """Summary statistics, null count and most common values of a column.

        Args:
            column: Column name.
        """
        if column not in df.columns:
            return f"Error: unknown column '{column}'"
        s = df[column]
        num = pd.to_numeric(s, errors="coerce")
        out = {"dtype": str(s.dtype), "nulls": int(s.isna().sum()), "unique": int(s.nunique())}
        if num.notna().mean() > 0.5:
            out["stats"] = {k: round(float(v), 4) for k, v in num.describe().items()}
        out["top_values"] = {_cell(k, 40): int(v) for k, v in s.value_counts().head(8).items()}
        return "<data>\n" + json.dumps(out, indent=1) + "\n</data>"

    @reg.register
    def submit_verdict(status: Verdict_, summary: str, issues: list[str]) -> str:
        """Submit the final verdict. Call exactly once, at the end.

        Args:
            status: pass, warn or fail.
            summary: One or two sentences for the user.
            issues: Specific, actionable issues (empty list if none).
        """
        state["verdict"] = {"status": status, "summary": summary, "issues": issues}
        return "Verdict recorded."

    return reg


def verify(
    df: pd.DataFrame,
    results: list[CheckResult],
    model: Model | None,
    prompt: Prompt | None = None,
    allow_downgrade_warn: bool = True,
    max_turns: int = 12,
    on_event: Callable[[Event], None] | None = None,
) -> Verdict:
    base = rules_verdict(results)
    if model is None:
        return base
    if prompt is None:
        raise ValueError("verify() needs a prompt when a model is set")

    state: dict = {}
    agent = Agent(model, build_tools(df, results, state), prompt.text,
                  AgentConfig(max_turns=max_turns), on_event=on_event,
                  stop_when=lambda: "verdict" in state)
    try:
        agent.run("Verify this dataset and submit your verdict.")
        if "verdict" not in state:  # one nudge, then give up
            agent.run("You must call submit_verdict now.")
    except Exception as e:  # model/API failure: degrade to the rules
        base.note = f"agent unavailable ({type(e).__name__}); verdict from rules only"
        base.prompt = prompt.id
        return base

    if "verdict" not in state:
        base.note = "agent did not submit a verdict; verdict from rules only"
        base.prompt = prompt.id
        return base

    v = state["verdict"]
    status: Verdict_ = v["status"] if v["status"] in ("pass", "warn", "fail") else base.status
    note = None
    if SEVERITY[status] < SEVERITY[base.status]:
        if base.status == "fail" or not allow_downgrade_warn:
            note = f"agent proposed '{status}', but rules require '{base.status}'"
            status = base.status
    return Verdict(status, v["summary"], list(v["issues"])[:20], source="agent",
                   overrode_rules=status != base.status, note=note, prompt=prompt.id)


def verifier_tool_names() -> list[str]:
    return build_tools(pd.DataFrame(), [], {}).names()


def load_verifier_prompt(cfg: dict, schema: dict | None) -> Prompt:
    desc = f"{schema['name']} ({schema.get('description', '')})" if schema else "none (generic checks only)"
    return load_prompt(cfg["prompts"]["verifier"], {"schema": desc},
                       tools=verifier_tool_names(), require=["submit_verdict"])


# ============================================================================
# Pipeline
# ============================================================================
# The pipeline: plain Python decides the order; agents are called at steps
# that need judgment. Used by both the web app and the evals, so the evals test
# exactly what users run.

Emit = Callable[[dict[str, Any]], None]


@dataclass
class PipelineResult:
    raw: pd.DataFrame | None = None
    checks: list[CheckResult] = field(default_factory=list)
    verdict: Verdict | None = None
    processed: Processed | None = None
    charts: list[Chart] = field(default_factory=list)
    report_path: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None


def make_model(llm_cfg: dict) -> Model | None:
    # Hosted APIs need a key; a missing one would only fail at request time.
    # Local servers ignore the key, so their presets set a dummy one.
    if not llm_cfg.get("enabled") or not llm_cfg.get("api_key"):
        return None
    return OpenAICompatibleModel(llm_cfg["model"], base_url=llm_cfg.get("base_url"),
                                 api_key=llm_cfg.get("api_key"), temperature=llm_cfg.get("temperature"))


def agent_event_to_dict(e: Event) -> dict[str, Any]:
    """Harness events -> JSON-safe dicts for the browser."""
    if e.kind == "tool_call":
        c = e.data["call"]
        return {"type": "tool_call", "name": c.name, "arguments": c.arguments[:300]}
    if e.kind == "tool_result":
        return {"type": "tool_result", "name": e.data["call"].name, "output": e.data["output"][:400]}
    if e.kind == "assistant":
        return {"type": "agent_text", "text": e.data.get("text") or ""}
    return {"type": e.kind}


def run_pipeline(
    path: str | Path,
    schema: dict | None,
    cfg: dict,
    model: Model | None,
    emit: Emit = lambda e: None,
    report_dir: str | Path | None = None,
    filename: str | None = None,
) -> PipelineResult:
    """Run every stage. A failed verdict skips processing and the analysis
    charts, but quality charts and the report are still made, so the user
    sees what to fix. The report is written only when report_dir is given."""
    res = PipelineResult()

    def stage(name: str, fn):
        emit({"type": "stage", "stage": name, "state": "start"})
        t = time.perf_counter()
        out = fn()
        res.timings[name] = round(time.perf_counter() - t, 3)
        emit({"type": "stage", "stage": name, "state": "done", "seconds": res.timings[name]})
        return out

    try:
        res.raw = stage("load", lambda: load_table(path, cfg["server"].get("max_rows")))
        res.checks = stage("checks", lambda: run_checks(res.raw, cfg["checks"], schema))
        for r in res.checks:
            emit({"type": "check", **r.to_dict(max_rows=0)})

        def _verify():
            def on_agent_event(e: Event):
                d = agent_event_to_dict(e)
                if d["type"] != "agent_text" or d["text"]:
                    emit({**d, "agent": "verifier"})
            prompt = load_verifier_prompt(cfg, schema) if model else None
            return verify(res.raw, res.checks, model, prompt,
                          allow_downgrade_warn=cfg["verifier"]["allow_downgrade_warn"],
                          max_turns=cfg["llm"]["max_turns"], on_event=on_agent_event)

        res.verdict = stage("verify", _verify)
        emit({"type": "verdict", **res.verdict.to_dict()})
        if res.verdict.status != "fail":
            res.processed = stage("process", lambda: process(res.raw))

        def _charts():
            charts = quality_charts(res.raw, res.checks, cfg["charts"])
            if res.processed is not None:
                charts += analysis_charts(res.processed.df, schema, cfg["charts"])
            return charts

        res.charts = stage("charts", _charts)

        if report_dir is not None and cfg["report"]["enabled"]:
            name = filename or Path(path).name
            res.report_path = stage("report", lambda: build_report(
                Path(report_dir) / f"{Path(name).stem}_report.pptx",
                filename=name, schema_name=(schema or {}).get("name"), shape=res.raw.shape,
                checks=res.checks, verdict=res.verdict, charts=res.charts,
                template=cfg["report"].get("template")))
        # The analyst agent plugs in after "charts".
    except Exception as e:
        res.error = f"{type(e).__name__}: {e}"
        emit({"type": "error", "message": res.error})
    return res
