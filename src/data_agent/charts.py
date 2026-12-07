"""Charts: spec -> computed numbers -> drawings.

pandas computes every chart's numbers into `Chart.data` (columns x, y, plus
`flagged` for outlier charts). Renderers only draw that table: Plotly for the
web page here, native PowerPoint charts in report.py. Tests check the numbers
without looking at pictures, and the facts (bullet points) are computed from
the same table, so text and chart can't disagree.

Two sets of charts are picked automatically by plain rules:
- quality: problems found, empty cells per column, where the outliers are
- analysis (only when the data passed): trends over time, category counts,
  an average per category, distributions of numeric columns
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from .checks import CheckResult

Kind = Literal["histogram", "bar", "line", "outliers"]
Agg = Literal["count", "sum", "mean", "median"]

ACCENT, FLAG, MUTED = "#3c5bd8", "#b42d2d", "#a3a29c"


@dataclass
class ChartSpec:
    id: str
    kind: Kind
    title: str
    section: Literal["quality", "analysis"]
    x: str | None = None          # column to group / bin / plot over
    y: str | None = None          # measured column (None = count rows)
    agg: Agg = "count"
    bins: int = 20
    top: int = 10
    horizontal: bool = False      # bar charts with long labels
    flags: list[int] = field(default_factory=list)  # outliers: flagged row indices


@dataclass
class Chart:
    spec: ChartSpec
    data: pd.DataFrame            # x, y (+ flagged): exactly what is drawn
    x_label: str
    y_label: str
    facts: list[str]
    note: str = ""                # how it was computed (speaker notes, tooltips)

    def to_dict(self) -> dict[str, Any]:
        s = self.spec
        return {"id": s.id, "kind": s.kind, "title": s.title, "section": s.section,
                "facts": self.facts, "note": self.note, "figure": to_plotly(self)}


# ---------------------------------------------------------------------------
# Number formatting (shared by facts, web and slides)
# ---------------------------------------------------------------------------
def fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and float(v).is_integer()):
        return f"{int(v):,}"
    v = float(v)
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


# ---------------------------------------------------------------------------
# Computing the numbers
# ---------------------------------------------------------------------------
def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def display_values(x: pd.Series, k: float = 3.0) -> pd.Series:
    """Values inside Tukey's fences (Q1 - k*IQR, Q3 + k*IQR; k=3 as in the
    outliers check), so a few extreme values don't squash a histogram."""
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    if not iqr:
        return x
    return x[(x >= q1 - k * iqr) & (x <= q3 + k * iqr)]


def period_freq(t: pd.Series) -> tuple[str, str]:
    """Pick a time bucket from the span of the data: (pandas freq, label)."""
    span = (t.max() - t.min()).days if t.notna().any() else 0
    if span >= 180:
        return "M", "month"
    if span >= 21:
        return "W", "week"
    return "D", "day"


def compute(spec: ChartSpec, df: pd.DataFrame) -> pd.DataFrame:
    if spec.kind == "histogram":
        x = display_values(_numeric(df[spec.x]).dropna())
        if len(x) and (x % 1 == 0).all() and x.max() - x.min() <= 40:
            # small whole numbers (counts, ratings): one bar per value, gaps shown as 0
            values = np.arange(int(x.min()), int(x.max()) + 1)
            counts = x.astype(int).value_counts().reindex(values, fill_value=0)
            return pd.DataFrame({"x": values.astype(str), "y": counts.to_numpy(),
                                 "bin_start": values, "bin_end": values})
        counts, edges = np.histogram(x, bins=spec.bins)
        return pd.DataFrame({"x": [fmt(a) for a in edges[:-1]], "y": counts,
                             "bin_start": edges[:-1], "bin_end": edges[1:]})

    if spec.kind == "bar":
        keys = df[spec.x].astype("string").fillna("(empty)")
        if spec.agg == "count":
            s = keys.value_counts()
        else:
            s = _numeric(df[spec.y]).groupby(keys).agg(spec.agg).dropna().sort_values(ascending=False)
        s = s.head(spec.top)
        return pd.DataFrame({"x": s.index.astype(str), "y": s.to_numpy()})

    if spec.kind == "line":
        t = pd.to_datetime(df[spec.x], errors="coerce", format="mixed")
        freq, _ = period_freq(t)
        periods = t.dt.to_period(freq)
        if spec.agg == "count":
            s = periods.value_counts().sort_index()
        else:
            s = _numeric(df[spec.y]).groupby(periods).agg(spec.agg).sort_index()
        return pd.DataFrame({"x": s.index.astype(str), "y": s.to_numpy()})

    if spec.kind == "outliers":
        y = _numeric(df[spec.x])
        flagged = pd.Series(False, index=df.index)
        flagged.iloc[spec.flags] = True
        d = pd.DataFrame({"x": np.arange(len(df)), "y": y.to_numpy(), "flagged": flagged.to_numpy()}).dropna()
        normal = d[~d.flagged]
        if len(normal) > 5000:  # keep the page light; every flagged point is kept
            normal = normal.iloc[:: len(normal) // 5000 + 1]
        return pd.concat([normal, d[d.flagged]]).sort_values("x").reset_index(drop=True)

    raise ValueError(f"unknown chart kind '{spec.kind}'")


def build(spec: ChartSpec, df: pd.DataFrame) -> Chart:
    data = compute(spec, df)
    word = {"sum": "total", "mean": "average", "median": "median"}.get(spec.agg)
    y_name = "rows" if spec.agg == "count" else f"{word} {spec.y}"
    if spec.kind == "histogram":
        x = _numeric(df[spec.x]).dropna()
        q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
        facts = [f"Median {fmt(med)}; half of the values are between {fmt(q1)} and {fmt(q3)}.",
                 f"Range {fmt(x.min())} to {fmt(x.max())} across {fmt(len(x))} values."]
        hidden = len(x) - len(display_values(x))
        if hidden:
            facts.append(f"{fmt(hidden)} extreme value(s) are outside the range shown.")
        how = "one bar per value" if (data.bin_start == data.bin_end).all() else \
            f"{len(data)} equal-width bins labelled by their lower edge"
        return Chart(spec, data, spec.x, "rows", facts,
                     f"Histogram of {spec.x}, {how}; empty cells and values beyond Q1-3*IQR / Q3+3*IQR left out.")

    if spec.kind == "bar":
        n_distinct = df[spec.x].astype("string").fillna("(empty)").nunique()
        shown = f" (top {len(data)} of {n_distinct})" if n_distinct > len(data) else ""
        if spec.agg == "count":
            top = data.iloc[0]
            facts = [f"Most common: {top.x} with {fmt(top.y)} rows ({pct(top.y, len(df))}).",
                     f"{fmt(n_distinct)} distinct values{shown}."]
        else:
            hi, lo = data.iloc[0], data.iloc[-1]
            facts = [f"Highest {y_name}: {hi.x} ({fmt(hi.y)}).", f"Lowest: {lo.x} ({fmt(lo.y)}){shown}."]
            if lo.y:
                facts.append(f"The highest is {hi.y / lo.y:.2f}× the lowest.")
        return Chart(spec, data, spec.x, y_name, facts,
                     f"{y_name.capitalize()} by {spec.x}, sorted, top {spec.top}.")

    if spec.kind == "line":
        _, unit = period_freq(pd.to_datetime(df[spec.x], errors="coerce", format="mixed"))
        peak = data.loc[data.y.idxmax()]
        facts = [f"Highest {unit}: {peak.x} ({fmt(peak.y)}{' rows' if spec.agg == 'count' else ''}).",
                 f"Covers {len(data)} {unit}s, {data.x.iloc[0]} to {data.x.iloc[-1]}."]
        if len(data) >= 2 and data.y.iloc[0]:
            change = data.y.iloc[-1] / data.y.iloc[0] - 1
            facts.append(f"First to last {unit}: {change:+.0%} (edge {unit}s may be partial).")
        return Chart(spec, data, unit, y_name, facts, f"{y_name.capitalize()} per {unit} of {spec.x}.")

    if spec.kind == "outliers":
        flagged = data[data.flagged]
        normal = _numeric(df[spec.x]).drop(index=spec.flags, errors="ignore").dropna()
        facts = [f"{fmt(len(flagged))} of {fmt(_numeric(df[spec.x]).notna().sum())} values flagged as outliers.",
                 f"Flagged values range {fmt(flagged.y.min())} to {fmt(flagged.y.max())}; "
                 f"typical values {fmt(normal.quantile(0.05))} to {fmt(normal.quantile(0.95))}."]
        return Chart(spec, data, "row", spec.x, facts,
                     "Each point is a row; red points were flagged by the outliers check.")

    raise ValueError(spec.kind)


# ---------------------------------------------------------------------------
# Automatic selection
# ---------------------------------------------------------------------------
def _mostly_numeric(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s):
        return True
    present = s.dropna()
    return len(present) > 0 and _numeric(present).notna().mean() >= 0.9


def column_roles(df: pd.DataFrame, schema: dict | None) -> dict[str, list[str]]:
    cols = (schema or {}).get("columns", {})
    roles: dict[str, list[str]] = {"date": [], "category": [], "measure": []}
    for c in df.columns:
        s, spec = df[c], cols.get(c, {})
        if spec.get("unique") or c.lower() == "id" or c.lower().endswith("_id"):
            continue  # identifiers: nothing to chart
        if pd.api.types.is_datetime64_any_dtype(s) or spec.get("dtype") == "datetime":
            roles["date"].append(c)
        elif pd.api.types.is_bool_dtype(s):
            roles["category"].append(c)
        elif spec.get("dtype") in ("int", "float") or _mostly_numeric(s):
            # the schema's type wins; otherwise numbers stored as text/mixed (common in Excel) count too
            x = _numeric(s)
            if not (x.is_unique and x.is_monotonic_increasing and (x.dropna() % 1 == 0).all()):
                roles["measure"].append(c)
        elif 2 <= s.nunique() <= 30:
            roles["category"].append(c)
    return roles


def analysis_charts(df: pd.DataFrame, schema: dict | None, cfg: dict) -> list[Chart]:
    r = column_roles(df, schema)
    specs: list[ChartSpec] = []
    if r["date"]:
        d = r["date"][0]
        specs.append(ChartSpec("trend_rows", "line", f"Rows over time ({d})", "analysis", x=d))
        if r["measure"]:
            m = r["measure"][0]
            specs.append(ChartSpec(f"trend_{m}", "line", f"Total {m} over time", "analysis",
                                   x=d, y=m, agg="sum"))
    for c in r["category"][:3]:
        specs.append(ChartSpec(f"count_{c}", "bar", f"Rows by {c}", "analysis", x=c, top=cfg["top_categories"]))
    if r["category"] and r["measure"]:
        c, m = r["category"][0], r["measure"][0]
        specs.append(ChartSpec(f"mean_{m}_by_{c}", "bar", f"Average {m} by {c}", "analysis",
                               x=c, y=m, agg="mean", top=cfg["top_categories"]))
    for m in r["measure"][:4]:
        specs.append(ChartSpec(f"hist_{m}", "histogram", f"Distribution of {m}", "analysis",
                               x=m, bins=cfg["histogram_bins"]))
    return [build(s, df) for s in specs[: cfg["max_analysis"]]]


def quality_charts(df: pd.DataFrame, checks: list[CheckResult], cfg: dict) -> list[Chart]:
    charts: list[Chart] = []
    n = len(df)

    problems = [(f"{r.name}: {f.kind}" + (f" ({f.column})" if f.column else ""), len(f.rows))
                for r in checks for f in r.findings if f.severity != "pass" and f.rows]
    if problems:
        data = pd.DataFrame(problems, columns=["x", "y"]).sort_values("y", ascending=False).reset_index(drop=True)
        top = data.iloc[0]
        spec = ChartSpec("problems", "bar", "Rows affected by each problem", "quality", horizontal=True)
        charts.append(Chart(spec, data, "problem", "rows", [
            f"{len(data)} problem(s) affect at least one row.",
            f"Largest: {top.x}, {fmt(top.y)} rows ({pct(top.y, n)})."],
            "Rows flagged by each check finding (a row can appear under several problems)."))

    empty = df.isna().mean().mul(100).round(2)
    empty = empty[empty > 0].sort_values(ascending=False)
    if len(empty):
        data = pd.DataFrame({"x": empty.index.astype(str), "y": empty.to_numpy()})
        spec = ChartSpec("missing", "bar", "Empty cells per column (%)", "quality", horizontal=True)
        charts.append(Chart(spec, data, "column", "% empty", [
            f"{len(data)} column(s) have empty cells.",
            f"Most: {data.x.iloc[0]} ({data.y.iloc[0]:.1f}% of rows)."],
            "Share of empty cells in each column of the uploaded file."))

    outl = next((r for r in checks if r.name == "outliers"), None)
    if outl:
        for f in sorted(outl.findings, key=lambda f: -len(f.rows))[: cfg["max_outlier_charts"]]:
            spec = ChartSpec(f"outliers_{f.column}", "outliers", f"Outliers in {f.column}", "quality",
                             x=f.column, flags=f.rows)
            charts.append(build(spec, df))
    return charts


# ---------------------------------------------------------------------------
# Web rendering (Plotly)
# ---------------------------------------------------------------------------
def to_plotly(chart: Chart) -> dict:
    import plotly.graph_objects as go

    s, d = chart.spec, chart.data
    if s.kind == "outliers":
        normal, flagged = d[~d.flagged], d[d.flagged]
        traces = [go.Scattergl(x=normal.x, y=normal.y, mode="markers", name="normal",
                               marker=dict(color=MUTED, size=4)),
                  go.Scattergl(x=flagged.x, y=flagged.y, mode="markers", name="flagged",
                               marker=dict(color=FLAG, size=7))]
    elif s.kind == "line":
        traces = [go.Scatter(x=d.x, y=d.y, mode="lines+markers", line=dict(color=ACCENT))]
    elif s.horizontal:
        traces = [go.Bar(x=d.y[::-1], y=d.x[::-1], orientation="h", marker_color=ACCENT)]
    else:
        traces = [go.Bar(x=d.x, y=d.y, marker_color=ACCENT)]
    fig = go.Figure(traces)
    xl, yl = (chart.y_label, chart.x_label) if s.horizontal else (chart.x_label, chart.y_label)
    if s.kind in ("bar", "histogram"):  # bars start at zero, or small differences look large
        fig.update_xaxes(rangemode="tozero") if s.horizontal else fig.update_yaxes(rangemode="tozero")
    fig.update_layout(template="plotly_white", height=320, margin=dict(l=10, r=10, t=10, b=10),
                      showlegend=s.kind == "outliers",
                      bargap=0.05 if s.kind == "histogram" else (0.2 if len(d) > 3 else 0.6),
                      xaxis_title=xl, yaxis_title=yl, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=12))
    return json.loads(fig.to_json())
