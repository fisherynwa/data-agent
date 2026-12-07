"""PowerPoint report, built by code with python-pptx.

Slides: title, summary (verdict and key numbers), check results, one slide
per quality chart, one per analysis chart, next steps. Charts are native
PowerPoint charts drawn from `Chart.data`, so they stay editable and the deck
needs no browser or image renderer. Every number on a slide comes from the
check results or a chart's computed table; nothing is written by an LLM.

`report.template` can point to a .pptx whose theme and layouts to use (it
should contain no slides). Layouts are looked up by their usual names
("Title Slide", "Title Only") with index fallbacks.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from .charts import ACCENT, FLAG, MUTED, Chart, fmt, pct
from .checks import CheckResult

STATUS_COLOR = {"pass": "1D7A4F", "warn": "A86400", "error": "A86400", "fail": "B42D2D"}
TEXT, SUBTLE = RGBColor(0x1F, 0x1F, 0x1D), RGBColor(0x6B, 0x6A, 0x65)


def _flat(shape) -> None:
    """No shadow: an empty effect list (PowerPoint) and no style effect (LibreOffice)."""
    shape.shadow.inherit = False
    for ref in shape._element.xpath(".//a:effectRef"):
        ref.set("idx", "0")


def rgb(hex_: str) -> RGBColor:
    return RGBColor.from_string(hex_.lstrip("#").upper())


# Advice per finding kind, used for the "Next steps" slide.
ADVICE = {
    "missing_column": "Add the required column '{col}'.",
    "unique": "Make '{col}' unique again: {n} rows share a value.",
    "duplicate": "Remove the exact duplicate rows ({n} rows involved).",
    "dtype": "Fix {n} entries in '{col}' that are not of the expected type.",
    "nullable": "Fill {n} empty cells in '{col}'; the column must not be empty.",
    "range": "Check {n} values in '{col}' that are outside the allowed range.",
    "allowed": "Standardise {n} labels in '{col}' to the allowed values.",
    "extra_column": "Remove or document the unexpected column '{col}'.",
    "missing": "Fill or drop the empty cells in '{col}' ({n} rows, {share}).",
    "outlier": "Review {n} unusual values in '{col}': entry errors or real extremes?",
}


class Deck:
    def __init__(self, template: str | Path | None):
        self.prs = Presentation(str(template)) if template else Presentation()
        self.custom = template is not None
        if not self.custom:  # python-pptx's default is 4:3; use 16:9
            self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.W, self.H = self.prs.slide_width, self.prs.slide_height
        self.margin = Inches(0.5)
        self.top = Inches(1.35)

    def _layout(self, name: str, fallback: int):
        for layout in self.prs.slide_layouts:
            if layout.name == name:
                return layout
        layouts = self.prs.slide_layouts
        return layouts[min(fallback, len(layouts) - 1)]

    @property
    def content_w(self) -> Emu:
        return self.W - 2 * self.margin

    @property
    def content_h(self) -> Emu:
        return self.H - self.top - Inches(0.45)

    def slide(self, title: str):
        s = self.prs.slides.add_slide(self._layout("Title Only", 5))
        if s.shapes.title is None:
            self.text(s, self.margin, Inches(0.35), self.content_w, Inches(0.8), [title], size=28, bullets=False)
            return s
        t = s.shapes.title
        t.text = title
        if not self.custom:
            t.left, t.top, t.width, t.height = self.margin, Inches(0.35), self.content_w, Inches(0.8)
            tf = t.text_frame
            tf.vertical_anchor = MSO_ANCHOR.TOP
            for p in tf.paragraphs:
                p.alignment = PP_ALIGN.LEFT
                p.font.size, p.font.bold, p.font.color.rgb = Pt(28), True, TEXT
        return s

    def text(self, slide, x, y, w, h, lines, size=16, bullets=True, color=TEXT, bold_first=False):
        tf = slide.shapes.add_textbox(x, y, w, h).text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"•  {line}" if bullets and not (bold_first and i == 0) else line
            p.font.size, p.font.color.rgb = Pt(size), color
            p.font.bold = bold_first and i == 0
            p.space_after = Pt(8)
        return tf

    def notes(self, slide, text: str):
        slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------
# Native PowerPoint charts from Chart.data
# ---------------------------------------------------------------------------
def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else v  # NaN -> gap


def add_chart(slide, chart: Chart, x, y, w, h):
    s, d = chart.spec, chart.data
    if s.kind == "outliers":
        cd = XyChartData()
        normal, flagged = d[~d.flagged], d[d.flagged]
        if len(normal) > 2000:  # keep the file small; every flagged point stays
            normal = normal.iloc[:: len(normal) // 2000 + 1]
        for name, part in (("normal", normal), ("flagged", flagged)):
            series = cd.add_series(name)
            for xv, yv in zip(part.x, part.y):
                series.add_data_point(float(xv), float(yv))
        ch = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, x, y, w, h, cd).chart
        for series, color, size in zip(ch.plots[0].series, (MUTED, FLAG), (4, 7)):
            series.marker.style, series.marker.size = XL_MARKER_STYLE.CIRCLE, size
            series.marker.format.fill.solid()
            series.marker.format.fill.fore_color.rgb = rgb(color)
            series.marker.format.line.fill.background()
            series.format.line.fill.background()
        ch.has_legend = True
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    else:
        cats, vals = list(d.x), [_num(v) for v in d.y]
        if s.horizontal:  # PowerPoint draws the first category at the bottom
            cats, vals = cats[::-1], vals[::-1]
        cd = CategoryChartData()
        cd.categories = cats
        cd.add_series(chart.y_label, vals)
        kind = (XL_CHART_TYPE.LINE_MARKERS if s.kind == "line"
                else XL_CHART_TYPE.BAR_CLUSTERED if s.horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED)
        ch = slide.shapes.add_chart(kind, x, y, w, h, cd).chart
        series = ch.plots[0].series[0]
        if s.kind == "line":
            series.format.line.color.rgb = rgb(ACCENT)
            series.format.line.width = Pt(2.25)
            series.marker.style, series.marker.size = XL_MARKER_STYLE.CIRCLE, 6
            series.marker.format.fill.solid()
            series.marker.format.fill.fore_color.rgb = rgb(ACCENT)
        else:
            series.format.fill.solid()
            series.format.fill.fore_color.rgb = rgb(ACCENT)
            ch.plots[0].gap_width = 15 if s.kind == "histogram" else (60 if len(cats) > 3 else 180)
            ch.value_axis.minimum_scale = 0  # bars start at zero, or small differences look large
        ch.has_legend = False
        ch.category_axis.tick_labels.font.size = Pt(10 if len(cats) > 12 else 12)
    ch.font.size = Pt(12)
    ch.has_title = False
    for axis, label in ((ch.category_axis, chart.x_label),  # for scatter charts this is the x value axis
                        (ch.value_axis, chart.y_label)):
        axis.has_title = True
        axis.axis_title.text_frame.text = label
        axis.axis_title.text_frame.paragraphs[0].font.size = Pt(12)
        axis.axis_title.text_frame.paragraphs[0].font.bold = False
    ch.value_axis.has_major_gridlines = True
    ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE4, 0xE2, 0xDC)
    return ch


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def _title_slide(deck: Deck, filename, shape, schema_name, generated):
    s = deck.prs.slides.add_slide(deck._layout("Title Slide", 0))
    sub = (f"{filename}  ·  {shape[0]:,} rows × {shape[1]} columns  ·  "
           f"schema: {schema_name or 'none'}\nGenerated {generated:%d %B %Y, %H:%M}")
    if s.shapes.title is not None:
        s.shapes.title.text = "Data report"
    subtitle = next((p for p in s.placeholders if p.placeholder_format.idx == 1), None)
    if subtitle is not None:
        subtitle.text = sub
    else:
        deck.text(s, deck.margin, Inches(4.2), deck.content_w, Inches(1.2), sub.split("\n"), size=18, bullets=False)
    if not deck.custom and s.shapes.title is not None:
        t = s.shapes.title
        t.left, t.top, t.width, t.height = deck.margin, Inches(2.3), deck.content_w, Inches(1.4)
        t.text_frame.paragraphs[0].font.size, t.text_frame.paragraphs[0].font.bold = Pt(44), True
        if subtitle is not None:
            subtitle.left, subtitle.top, subtitle.width, subtitle.height = deck.margin, Inches(3.9), deck.content_w, Inches(1.2)
            for p in subtitle.text_frame.paragraphs:
                p.font.size, p.font.color.rgb = Pt(18), SUBTLE
    deck.notes(s, "Generated by data-agent. Numbers come from the check results and computed chart tables.")


def _summary_slide(deck: Deck, verdict, checks: list[CheckResult], shape):
    s = deck.slide("Summary")
    x, y = deck.margin, deck.top
    pill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, Inches(1.6), Inches(0.6))
    pill.fill.solid()
    pill.fill.fore_color.rgb = rgb(STATUS_COLOR[verdict.status])
    pill.line.fill.background()
    _flat(pill)
    p = pill.text_frame.paragraphs[0]
    p.text, p.alignment = verdict.status.upper(), PP_ALIGN.CENTER
    p.font.size, p.font.bold, p.font.color.rgb = Pt(20), True, RGBColor(0xFF, 0xFF, 0xFF)
    deck.text(s, x + Inches(1.9), y - Inches(0.05), deck.content_w - Inches(1.9), Inches(0.8),
              [verdict.summary], size=20, bullets=False)

    problems = sum(1 for r in checks for f in r.findings if f.severity != "pass")
    stats = [(fmt(shape[0]), "rows"), (fmt(shape[1]), "columns"), (fmt(problems), "problems found"),
             ("agent" if verdict.source == "agent" else "rules", "verdict by")]
    box_w, gap, sy = Inches(2.6), Inches(0.3), y + Inches(1.0)
    for i, (value, label) in enumerate(stats):
        bx = x + i * (box_w + gap)
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, bx, sy, box_w, Inches(1.1))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xF4, 0xF3, 0xEF)
        box.line.fill.background()
        _flat(box)
        tf = box.text_frame
        tf.paragraphs[0].text = value
        tf.paragraphs[0].font.size, tf.paragraphs[0].font.bold, tf.paragraphs[0].font.color.rgb = Pt(28), True, TEXT
        q = tf.add_paragraph()
        q.text = label
        q.font.size, q.font.color.rgb = Pt(13), SUBTLE

    iy = sy + Inches(1.45)
    issues = verdict.issues[:6] or ["No issues found."]
    deck.text(s, x, iy, deck.content_w, deck.H - iy - Inches(0.4), ["Main issues", *issues],
              size=15, bold_first=True)
    notes = f"Verdict source: {verdict.source}."
    if verdict.note:
        notes += f" Note: {verdict.note}."
    if verdict.prompt:
        notes += f" Prompt: {verdict.prompt}."
    deck.notes(s, notes)


def _checks_slide(deck: Deck, checks: list[CheckResult]):
    s = deck.slide("Check results")
    rows = len(checks) + 1
    row_h = Inches(0.55)
    tbl = s.shapes.add_table(rows, 4, deck.margin, deck.top, deck.content_w, row_h * rows).table
    widths = [Inches(2.0), Inches(1.3), deck.content_w - Inches(5.0), Inches(1.7)]
    for i, w in enumerate(widths):
        tbl.columns[i].width = w
    for j, head in enumerate(["Check", "Status", "Summary", "Findings"]):
        tbl.cell(0, j).text = head
    for i, r in enumerate(checks, start=1):
        values = [r.name, r.status.upper(), r.summary, fmt(len(r.findings))]
        for j, v in enumerate(values):
            cell = tbl.cell(i, j)
            cell.text = v
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(14)
            if j == 1:
                para.font.bold, para.font.color.rgb = True, rgb(STATUS_COLOR[r.status])
    for j in range(4):
        tbl.cell(0, j).text_frame.paragraphs[0].font.size = Pt(14)


def _chart_slide(deck: Deck, chart: Chart):
    s = deck.slide(chart.spec.title)
    chart_w = int(deck.content_w * 0.64)
    add_chart(s, chart, deck.margin, deck.top, chart_w, deck.content_h)
    fx = deck.margin + chart_w + Inches(0.35)
    deck.text(s, fx, deck.top + Inches(0.2), deck.margin + deck.content_w - fx, deck.content_h,
              ["Key facts", *chart.facts], size=16, bold_first=True)
    deck.notes(s, f"{chart.note} Chart id: {chart.spec.id}.")


def next_steps(checks: list[CheckResult], verdict, n_rows: int, max_items: int = 8) -> list[str]:
    findings = [f for r in checks for f in r.findings if f.severity != "pass"]
    findings.sort(key=lambda f: (f.severity != "fail", -len(f.rows)))
    steps = []
    for f in findings[:max_items]:
        tpl = ADVICE.get(f.kind, "{message}")
        text = tpl.format(col=f.column, n=fmt(len(f.rows)), share=pct(len(f.rows), n_rows), message=f.message)
        steps.append(("[blocking] " if f.severity == "fail" else "") + text)
    if verdict.status == "fail":
        steps.append("Upload the corrected file again: analysis slides are added once the data passes.")
    if not steps:
        steps.append("No fixes needed: the analysis slides show the main patterns in the data.")
    return steps


def build_report(
    out_path: str | Path,
    *,
    filename: str,
    schema_name: str | None,
    shape: tuple[int, int],
    checks: list[CheckResult],
    verdict,
    charts: list[Chart],
    template: str | Path | None = None,
    generated: _dt.datetime | None = None,
) -> Path:
    deck = Deck(template)
    _title_slide(deck, filename, shape, schema_name, generated or _dt.datetime.now())
    _summary_slide(deck, verdict, checks, shape)
    if checks:
        _checks_slide(deck, checks)
    for chart in [c for c in charts if c.spec.section == "quality"] + \
                 [c for c in charts if c.spec.section == "analysis"]:
        _chart_slide(deck, chart)
    s = deck.slide("Next steps")
    deck.text(s, deck.margin, deck.top, deck.content_w, deck.content_h,
              next_steps(checks, verdict, shape[0]), size=18)
    out_path = Path(out_path)
    deck.prs.save(out_path)
    return out_path
