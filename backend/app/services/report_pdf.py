"""PDF export of a benchmark report."""

import io
from collections.abc import Sequence
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.schemas.reports import ReportDetail, ReportObservation, ReportSection
from app.services.report_export import DEMO_NOTICE

INK = HexColor("#1a1f2b")
MUTED = HexColor("#5b6472")
RULE = HexColor("#d9dde4")
PANEL = HexColor("#f4f6f9")
ACCENT = HexColor("#1f4e8c")
DEMO = HexColor("#9a3412")
SEVERITY_COLORS = {"critical": "#b42318", "warning": "#9a5b00", "info": "#1f4e8c"}
VERDICT_COLORS = {"better": "#1b6e3c", "worse": "#b42318", "similar": "#5b6472"}

MARGIN = 18 * mm
WIDTH = A4[0] - 2 * MARGIN
DEMO_STRIP_HEIGHT = 8 * mm
MIN_SPACE_FOR_SECTION = 40 * mm
MIN_SPACE_FOR_NOTE = 15 * mm

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9, leading=12.5, textColor=INK)
LABEL = ParagraphStyle("label", BODY, textColor=MUTED, fontSize=8.5)
SMALL = ParagraphStyle("small", BODY, textColor=MUTED, fontSize=8, leading=11)
RIGHT = ParagraphStyle("right", BODY, alignment=TA_RIGHT)
HEAD_LEFT = ParagraphStyle("head", BODY, fontName="Helvetica-Bold", fontSize=8.5)
HEAD_RIGHT = ParagraphStyle("head-right", HEAD_LEFT, alignment=TA_RIGHT)
TITLE = ParagraphStyle("title", BODY, fontName="Helvetica-Bold", fontSize=18, leading=23)
HEADING = ParagraphStyle(
    "heading", BODY, fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=ACCENT
)
FIGURE = ParagraphStyle("figure", BODY, fontName="Helvetica-Bold", fontSize=13, leading=17)
BANNER = ParagraphStyle(
    "banner", BODY, fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=white
)

# Section title and row label of the figures repeated at the top.
HEADLINES = (
    ("Throughput and reliability", "Output throughput"),
    ("Latency", "Latency P95"),
    ("Time to first token (TTFT)", "TTFT P95"),
    ("Throughput and reliability", "Error rate"),
)


def _markup(text: str) -> str:
    """Report text can hold model names typed by users: escape the markup and
    replace characters that the built-in PDF fonts do not have."""
    return escape(text.encode("cp1252", "replace").decode("cp1252"))


def _text(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(_markup(text), style)


def _colored(text: str, color: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(f'<font color="{color}"><b>{_markup(text)}</b></font>', style)


def _table(
    rows: Sequence[Sequence[Any]], widths: Sequence[float], *extra: tuple, repeat: int = 0
) -> Table:
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        *extra,
    ]
    return Table(rows, colWidths=widths, style=TableStyle(style), repeatRows=repeat)


def _headline(report: ReportDetail) -> Table:
    values = {
        (section.title, row.label): row.value for section in report.sections for row in section.rows
    }
    cells = [
        [_text(label, LABEL), _text(values[(title, label)], FIGURE)] for title, label in HEADLINES
    ]
    return _table(
        [cells],
        [WIDTH / len(cells)] * len(cells),
        ("BACKGROUND", (0, 0), (-1, -1), PANEL),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    )


def _section(section: ReportSection) -> Flowable:
    """Two label and value pairs per line."""
    cells = [[_text(row.label, LABEL), _text(row.value)] for row in section.rows]
    padded = [*cells, ["", ""]] if len(cells) % 2 else cells
    rows = [padded[i] + padded[i + 1] for i in range(0, len(padded), 2)]
    widths = [WIDTH * share for share in (0.16, 0.37, 0.19, 0.28)]
    parts = [_text(section.title, HEADING), Spacer(1, 3), _table(rows, widths)]
    if section.note:
        parts += [Spacer(1, 3), _text(section.note, SMALL)]
    return KeepTogether([*parts, Spacer(1, 11)])


def _comparison(report: ReportDetail) -> list[Flowable]:
    parts: list[Flowable] = [
        CondPageBreak(MIN_SPACE_FOR_SECTION if report.baseline_label else MIN_SPACE_FOR_NOTE),
        _text("Comparison with baseline", HEADING),
        Spacer(1, 3),
        _text(report.baseline_note),
    ]
    if report.baseline_label is None:
        return [*parts, Spacer(1, 11)]
    header = [
        _text("Metric", HEAD_LEFT),
        *(_text(label, HEAD_RIGHT) for label in ("Baseline", "This run", "Change", "Result")),
    ]
    rows = [
        [
            _text(row.label),
            _text(row.baseline, RIGHT),
            _text(row.current, RIGHT),
            _text(row.change, RIGHT),
            (
                _colored(row.verdict.capitalize(), VERDICT_COLORS[row.verdict], RIGHT)
                if row.verdict
                else _text("-", RIGHT)
            ),
        ]
        for row in report.comparison
    ]
    widths = [WIDTH * share for share in (0.32, 0.19, 0.19, 0.17, 0.13)]
    parts += [
        _text(f"Baseline: {report.baseline_label}"),
        Spacer(1, 4),
        _table([header, *rows], widths, ("BACKGROUND", (0, 0), (-1, 0), PANEL), repeat=1),
        Spacer(1, 3),
        _text("Changes within 5% are shown as similar.", SMALL),
    ]
    if report.baseline_differences:
        differences = "; ".join(report.baseline_differences)
        parts.append(_text(f"Settings that differ: {differences}.", SMALL))
    return [*parts, Spacer(1, 11)]


def _observation(item: ReportObservation) -> list[Flowable]:
    lines: list[Flowable] = [
        _colored(item.title, SEVERITY_COLORS[item.severity]),
        _text(item.detail),
        *(_text(f"•  {advice}") for advice in item.recommendations),
    ]
    if item.caveat:
        lines.append(_text(item.caveat, SMALL))
    return [*lines, Spacer(1, 7)]


def _observations(report: ReportDetail) -> list[Flowable]:
    first, *rest = [_observation(item) for item in report.observations]
    heading = [_text("Key observations", HEADING), Spacer(1, 3)]
    # One flat block each: a nested KeepTogether always starts a new page.
    return [KeepTogether([*heading, *first]), *map(KeepTogether, rest), Spacer(1, 4)]


def _notes(report: ReportDetail) -> list[Flowable]:
    return [
        CondPageBreak(MIN_SPACE_FOR_SECTION),
        _text("How to read these numbers", HEADING),
        Spacer(1, 3),
        *(_text(f"•  {note}", SMALL) for note in report.notes),
    ]


def _story(report: ReportDetail) -> list[Flowable]:
    generated = report.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")
    intro: list[Flowable] = [
        _text(report.title, TITLE),
        Spacer(1, 4),
        _text(f"Benchmark {report.job_id}  ·  Report generated {generated}", SMALL),
        Spacer(1, 8),
    ]
    if report.is_demo:
        banner = _table(
            [[_text(DEMO_NOTICE, BANNER)]], [WIDTH], ("BACKGROUND", (0, 0), (-1, -1), DEMO)
        )
        intro += [banner, Spacer(1, 8)]
    return [
        *intro,
        _headline(report),
        Spacer(1, 12),
        *(_section(section) for section in report.sections),
        *_comparison(report),
        *_observations(report),
        *_notes(report),
    ]


def render_pdf(report: ReportDetail) -> bytes:
    def decorate(canvas: Canvas, document: SimpleDocTemplate) -> None:
        canvas.saveState()
        if report.is_demo:
            top = A4[1] - DEMO_STRIP_HEIGHT
            canvas.setFillColor(DEMO)
            canvas.rect(0, top, A4[0], DEMO_STRIP_HEIGHT, stroke=0, fill=1)
            canvas.setFillColor(white)
            canvas.setFont("Helvetica-Bold", 9)
            canvas.drawCentredString(A4[0] / 2, top + 2.7 * mm, "DEMO DATA")
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(MARGIN, 10 * mm, f"ModelBench Cloud  ·  Report {report.id}")
        canvas.drawRightString(A4[0] - MARGIN, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=f"DEMO DATA: {report.title}" if report.is_demo else report.title,
        author="ModelBench Cloud",
    )
    document.build(_story(report), onFirstPage=decorate, onLaterPages=decorate)
    return buffer.getvalue()
