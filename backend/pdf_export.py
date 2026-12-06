import asyncio
import io
import re
import textwrap
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from langsmith.run_helpers import trace as ls_trace  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import LETTER  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)
from sqlalchemy import select, update  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker  # noqa: E402

from database import S3StorageAdapter, get_logger  # noqa: E402
from models import (  # noqa: E402
    ChartArtifact,
    ChartPlanHint,
    ChartSpec,
    ChartType,
    Conversation,
    EvidenceCollectionResult,
    EvidenceEnvelope,
    Message,
    ReportExport,
)

logger = get_logger("pdf_export")

_EXPLICIT_CHART_RE = re.compile(
    r"\b(bar\s+(?:chart|graph|plot)|line\s+(?:chart|graph|plot)|pie\s+(?:chart|graph|plot)|scatter\s+(?:plot|chart|graph)|trend|over\s+time|time\s+series|chart|plot|graph)\b",
    re.IGNORECASE,
)
_TREND_RE = re.compile(
    r"\b(trend|monthly|quarterly|weekly|daily|over\s+time|time\s+series|by\s+month|per\s+month)\b",
    re.IGNORECASE,
)


# =============================================================================
# Chart Specification & Persistence
# =============================================================================


def detect_requested_chart_type(
    user_question: str, plan_hint: ChartPlanHint
) -> tuple[bool, ChartType | None]:
    lower = (user_question or "").lower()
    explicit_type: ChartType | None = None
    if any(p in lower for p in ("pie chart", "pie graph", "pie plot")):
        explicit_type = "pie"
    elif "scatter" in lower:
        explicit_type = "scatter"
    elif any(p in lower for p in ("bar chart", "bar graph", "bar plot")):
        explicit_type = "bar"
    elif any(p in lower for p in ("line chart", "line graph", "line plot")) or _TREND_RE.search(lower):
        explicit_type = "line"

    if explicit_type is not None:
        return True, explicit_type
    if _EXPLICIT_CHART_RE.search(lower):
        return True, plan_hint.requested_type
    if plan_hint.required:
        return True, plan_hint.requested_type
    return False, None


def _is_numeric_col(rows: list[dict[str, Any]], col: str) -> bool:
    seen_num = False
    for r in rows:
        val = r.get(col)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        seen_num = True
    return seen_num


def _choose_chart_type(
    rows: list[dict[str, Any]],
    x_col: str,
    y_col: str,
    preferred: ChartType | None,
) -> ChartType:
    x_vals = [r.get(x_col) for r in rows]
    x_is_numeric = all(
        not isinstance(v, bool) and isinstance(v, (int, float)) for v in x_vals
    )
    x_looks_temporal = any(
        tok in x_col.lower() for tok in ("month", "date", "year", "day", "week", "quarter")
    )

    if preferred is not None:
        if preferred == "scatter" and not x_is_numeric:
            return "bar"
        if preferred == "pie" and any(float(r[y_col]) < 0 for r in rows):
            return "bar"
        return preferred

    if x_looks_temporal:
        return "line"
    if x_is_numeric and len(rows) > 10:
        return "scatter"
    return "bar"


def _pick_chart_axes(
    user_question: str,
    cols: list[str],
    numeric_cols: list[str],
    non_numeric_cols: list[str],
) -> tuple[str | None, str | None]:
    """Select the exact X category/time column and Y metric matching the user question."""
    q_tokens = set(re.findall(r"[a-z0-9]+", (user_question or "").lower()))

    def _x_score(col: str) -> tuple[int, int]:
        cl = col.lower()
        parts = set(cl.split("_"))
        matches_q = len(q_tokens & parts)
        is_name_or_label = 1 if any(k in cl for k in ("name", "title", "category", "city", "store", "product", "month", "date", "tier")) else 0
        is_id = 1 if (cl == "id" or cl.endswith("_id")) else 0
        return (is_name_or_label - is_id, matches_q)

    if non_numeric_cols:
        cand_x = max(non_numeric_cols, key=_x_score)
    else:
        cand_x = cols[0]

    candidate_nums = [c for c in numeric_cols if c != cand_x]
    if not candidate_nums:
        return None, None

    def _y_score(col: str) -> tuple[int, int]:
        cl = col.lower()
        parts = set(cl.split("_"))
        matches_q = len(q_tokens & parts)
        if cl in {"matching_row_count", "record_count", "row_count"} and "count" not in q_tokens:
            return (-1, -1)
        is_metric = 1 if any(k in cl for k in ("value", "revenue", "amount", "spend", "purchase", "price", "total", "sales", "rate", "volume", "profit", "refund")) else 0
        return (matches_q, is_metric)

    cand_y = max(candidate_nums, key=_y_score)
    # Fallback to last aggregate numeric column if none matched explicitly
    if _y_score(cand_y) == (0, 0):
        cand_y = candidate_nums[-1]
    return cand_x, cand_y


def build_chart_spec_from_evidence(
    user_question: str,
    collection: EvidenceCollectionResult,
    plan_hint: ChartPlanHint,
) -> ChartSpec | None:
    should_chart, preferred_type = detect_requested_chart_type(user_question, plan_hint)
    if not should_chart:
        return None

    sql_envelopes: list[EvidenceEnvelope] = [
        e for e in collection.envelopes if e.source_type == "sql"
    ]
    if not sql_envelopes:
        return None

    chosen_env: EvidenceEnvelope | None = None
    x_col: str | None = None
    y_col: str | None = None
    for env in sql_envelopes:
        rows = env.content.get("rows") or []
        cols = env.content.get("columns") or (list(rows[0].keys()) if rows else [])
        if len(rows) < 1 or len(cols) < 2:
            continue
        numeric_cols = [c for c in cols if _is_numeric_col(rows, c)]
        non_numeric_cols = [c for c in cols if c not in numeric_cols]
        if not numeric_cols:
            continue
        cand_x, cand_y = _pick_chart_axes(
            user_question, cols, numeric_cols, non_numeric_cols
        )
        if cand_x and cand_y:
            chosen_env, x_col, y_col = env, cand_x, cand_y
            break

    if chosen_env is None or x_col is None or y_col is None:
        return None

    cleaned_rows = [
        {x_col: r[x_col], y_col: r[y_col]}
        for r in (chosen_env.content.get("rows") or [])[:100]
        if r.get(x_col) is not None and r.get(y_col) is not None
    ]
    if not cleaned_rows:
        return None

    chart_type = _choose_chart_type(cleaned_rows, x_col, y_col, preferred_type)
    annotations: list[str] = []
    evidence_ids = [chosen_env.evidence_id]
    for doc_env in collection.envelopes:
        if doc_env.source_type == "document":
            fname = doc_env.source_reference.get("original_filename")
            if fname:
                annotations.append(f"Context source: {fname}")
                evidence_ids.append(doc_env.evidence_id)
                break

    short_title = f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}"
    explanation = str(chosen_env.content.get("explanation") or "").strip()
    if explanation and len(explanation) <= 75:
        title = explanation
    else:
        title = short_title[:90]

    return ChartSpec(
        chart_id=uuid4(),
        type=chart_type,
        title=title,
        x_axis=x_col,
        y_axis=y_col,
        data=cleaned_rows,
        evidence_ids=evidence_ids,
        annotations=annotations,
    )


async def create_chart_artifact(
    db: AsyncSession,
    conversation_id: UUID,
    spec: ChartSpec,
) -> ChartArtifact:
    artifact = ChartArtifact(
        id=spec.chart_id,
        conversation_id=conversation_id,
        message_id=None,
        specification=spec.model_dump(mode="json"),
        evidence_ids=spec.evidence_ids,
        created_at=datetime.now(timezone.utc),
    )
    db.add(artifact)
    await db.flush()
    return artifact


# =============================================================================
# Matplotlib PNG & ReportLab Conversation PDF Export
# =============================================================================


def _truncate_tick(val: str, limit: int = 18) -> str:
    return (val[: limit - 1] + "…") if len(val) > limit else val


def render_chart_png(spec: ChartSpec) -> bytes:
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=150)
    try:
        x_vals = [_truncate_tick(str(row[spec.x_axis]), 18) for row in spec.data]
        y_vals = [float(row[spec.y_axis]) for row in spec.data]

        if spec.type == "bar":
            ax.bar(x_vals, y_vals, color="#2563eb")
        elif spec.type == "line":
            ax.plot(x_vals, y_vals, marker="o", linewidth=2.2, color="#2563eb")
        elif spec.type == "pie":
            ax.pie(
                y_vals,
                labels=x_vals,
                autopct="%1.1f%%",
                startangle=90,
                textprops={"fontsize": 8},
            )
        elif spec.type == "scatter":
            x_nums = [float(row[spec.x_axis]) for row in spec.data]
            ax.scatter(x_nums, y_vals, color="#2563eb")

        wrapped_title = textwrap.fill(spec.title, width=56)
        ax.set_title(wrapped_title, fontsize=10.5, fontweight="bold", pad=12)

        if spec.type != "pie":
            ax.set_xlabel(spec.x_axis.replace("_", " ").title(), fontsize=9, labelpad=8)
            ax.set_ylabel(spec.y_axis.replace("_", " ").title(), fontsize=9, labelpad=8)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            if spec.type in ("bar", "line"):
                plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8)
            if y_vals and max(abs(v) for v in y_vals) >= 1000:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x:,.0f}"))
            ax.tick_params(axis="y", labelsize=8)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", pad_inches=0.2)
        return buf.getvalue()
    finally:
        plt.close(fig)


def _safe_para_text(raw: str) -> str:
    return escape(raw).replace("\n", "<br/>")


def build_conversation_pdf_bytes(
    conversation_title: str,
    exported_at: datetime,
    messages: list[Message],
    charts_by_id: dict[str, ChartSpec],
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=conversation_title,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ConvTitle", parent=styles["Heading1"], fontSize=16, spaceAfter=6
    )
    meta_style = ParagraphStyle(
        "MetaLine",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#555555"),
        spaceAfter=10,
    )
    role_style = ParagraphStyle(
        "RoleHeader",
        parent=styles["Heading3"],
        fontSize=10.5,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "MsgBody", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=6
    )
    cite_style = ParagraphStyle(
        "CiteLine",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11,
        leftIndent=12,
        textColor=colors.HexColor("#374151"),
        spaceAfter=3,
    )

    story: list[Any] = [
        Paragraph(_safe_para_text(conversation_title), title_style),
        Paragraph(
            f"Exported at: {exported_at.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            meta_style,
        ),
        Spacer(1, 6),
    ]

    for msg in messages:
        ts_str = msg.created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        meta = msg.metadata_json or {}
        web_flag = meta.get("web_search_enabled")
        web_tag = (
            f" | Web search: {'ON' if web_flag else 'OFF'}"
            if web_flag is not None
            else ""
        )
        role_label = "User" if msg.role == "user" else "Assistant"
        story.append(
            Paragraph(
                f"<b>{role_label}</b> ({escape(ts_str)}{escape(web_tag)})",
                role_style,
            )
        )
        story.append(Paragraph(_safe_para_text(msg.content), body_style))

        chart_id_str = meta.get("chart_id")
        if chart_id_str and str(chart_id_str) in charts_by_id:
            png_bytes = render_chart_png(charts_by_id[str(chart_id_str)])
            story.append(Spacer(1, 4))
            story.append(RLImage(io.BytesIO(png_bytes), width=5.8 * inch, height=3.46 * inch))
            story.append(Spacer(1, 4))

        citations = meta.get("citations") or []
        if citations:
            story.append(Paragraph("<b>Citations:</b>", cite_style))
            for cite in citations:
                ev_id = cite.get("evidence_id", "")
                ctype = cite.get("source_type", "")
                ctitle = cite.get("title", "")
                ref = cite.get("source_reference") or {}
                details: list[str] = []
                if ctype == "document":
                    if ref.get("document_date"):
                        details.append(f"Date: {ref['document_date']}")
                    page_val = ref.get("page") if ref.get("page") is not None else ref.get("page_number")
                    if page_val is not None:
                        details.append(f"Page: {page_val}")
                    sec_val = ref.get("section") or ref.get("section_title")
                    if sec_val:
                        details.append(f"Section: {sec_val}")
                elif ctype == "sql":
                    if ref.get("tables"):
                        details.append(f"Tables: {', '.join(str(t) for t in ref['tables'])}")
                    if cite.get("excerpt"):
                        details.append(str(cite["excerpt"]))
                elif ctype == "web" and ref.get("url"):
                    details.append(f"URL: {ref['url']}")
                suffix = f" — {' | '.join(details)}" if details else ""
                story.append(
                    Paragraph(
                        _safe_para_text(f"[{ev_id}] ({ctype}) {ctitle}{suffix}"),
                        cite_style,
                    )
                )

        story.append(Spacer(1, 6))

    doc.build(story)
    return buf.getvalue()


async def process_pdf_export(
    export_id: UUID,
    storage: S3StorageAdapter,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as db:
        export = await db.get(ReportExport, export_id)
        if export is None or export.status == "COMPLETED":
            return
        export.status = "PROCESSING"
        export.error_message = None
        await db.commit()
        conversation_id = export.conversation_id
        snapshot_at = export.snapshot_created_at

    with ls_trace(
        name="pdf_export",
        run_type="chain",
        inputs={"export_id": str(export_id), "conversation_id": str(conversation_id)},
        metadata={"session_id": str(conversation_id)},
    ) as ls_pdf:
        try:
            async with session_factory() as db:
                conv = await db.get(Conversation, conversation_id)
                if conv is None:
                    raise ValueError("Conversation no longer exists")
                conv_title = conv.title

                messages = list(
                    (
                        await db.execute(
                            select(Message)
                            .where(
                                Message.conversation_id == conversation_id,
                                Message.status == "completed",
                                Message.created_at <= snapshot_at,
                            )
                            .order_by(Message.created_at.asc())
                        )
                    )
                    .scalars()
                    .all()
                )

                chart_ids = [
                    UUID(str((m.metadata_json or {})["chart_id"]))
                    for m in messages
                    if (m.metadata_json or {}).get("chart_id")
                ]
                charts_by_id: dict[str, ChartSpec] = {}
                if chart_ids:
                    c_res = await db.execute(
                        select(ChartArtifact).where(
                            ChartArtifact.id.in_(chart_ids),
                            ChartArtifact.conversation_id == conversation_id,
                        )
                    )
                    for art in c_res.scalars().all():
                        charts_by_id[str(art.id)] = ChartSpec.model_validate(art.specification)

            pdf_bytes = await asyncio.to_thread(
                build_conversation_pdf_bytes,
                conv_title,
                snapshot_at,
                messages,
                charts_by_id,
            )
            storage_key = f"conversations/{conversation_id}/exports/{export_id}.pdf"
            await asyncio.to_thread(
                storage.put_object, storage_key, pdf_bytes, "application/pdf"
            )

            async with session_factory() as db:
                await db.execute(
                    update(ReportExport)
                    .where(ReportExport.id == export_id)
                    .values(status="COMPLETED", storage_key=storage_key)
                )
                await db.commit()
            ls_pdf.set(
                outputs={
                    "status": "COMPLETED",
                    "message_count": len(messages),
                    "chart_count": len(charts_by_id),
                    "pdf_bytes": len(pdf_bytes),
                }
            )
        except Exception as exc:
            logger.warning("PDF export %s failed: %s", export_id, str(exc))
            safe_msg = str(exc)[:300] or "PDF export failed"
            ls_pdf.end(outputs={"status": "FAILED"}, error=safe_msg)
            async with session_factory() as db:
                await db.execute(
                    update(ReportExport)
                    .where(ReportExport.id == export_id)
                    .values(status="FAILED", error_message=safe_msg)
                )
                await db.commit()
