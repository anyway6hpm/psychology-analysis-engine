"""APA 第 7 版真·三线表 Word (.docx) 与图文混排出版级 HTML/Markdown 渲染引擎。"""

import base64
import html
import io
import re
from typing import Any, Dict, List, Optional, Sequence

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from ai import AIInterpreter
from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from reports.engine import APAReportEngine
from reports.models import APAReportConfig, APATable


_SYMBOL_PATTERN = re.compile(r"\[\[([^\]]+)\]\]")


def _set_run_font(run: Any, font_name: str = "Times New Roman", east_asia: str = "SimSun", size_pt: float = 11.0) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), east_asia)


def _add_formatted_runs(paragraph: Any, text: str, size_pt: float = 10.5, base_bold: bool = False, base_italic: bool = False) -> None:
    """解析 `[[M]]` 等 APA 统计符号占位符并渲染为斜体 Run。"""
    pos = 0
    for match in _SYMBOL_PATTERN.finditer(text):
        if match.start() > pos:
            r = paragraph.add_run(text[pos : match.start()])
            r.bold = base_bold
            r.italic = base_italic
            _set_run_font(r, size_pt=size_pt)
        sym = match.group(1)
        r_sym = paragraph.add_run(sym)
        r_sym.bold = base_bold
        r_sym.italic = True
        _set_run_font(r_sym, size_pt=size_pt)
        pos = match.end()
    if pos < len(text):
        r_tail = paragraph.add_run(text[pos:])
        r_tail.bold = base_bold
        r_tail.italic = base_italic
        _set_run_font(r_tail, size_pt=size_pt)


def _apply_three_line_borders(table: Any) -> None:
    """为 Word 表格设置标准 APA 7th 三线表边框（顶线 1.5pt、表头底线 0.75pt、表底线 1.5pt、无竖线）。"""
    tbl_pr = table._tbl.tblPr
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)

    borders_xml = (
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(parse_xml(borders_xml))

    if table.rows:
        for cell in table.rows[0].cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            old_cb = tc_pr.find(qn("w:tcBorders"))
            if old_cb is not None:
                tc_pr.remove(old_cb)
            cb_xml = (
                f'<w:tcBorders {nsdecls("w")}>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                "</w:tcBorders>"
            )
            tc_pr.append(parse_xml(cb_xml))


def _safe_build_apa_table(
    result: AnalysisResult,
    table_number: int,
    title: str,
    dataset_meta: Optional[DatasetMetadata] = None,
) -> tuple:
    """优先通过 APAReportEngine 构造 APA 表格；遇编码标签缺失等异常时自动用元信息或兜底构建。"""
    cat_labels: Dict[str, Dict[Any, str]] = {}
    if dataset_meta is not None:
        cat_labels = {k: dict(v) for k, v in dataset_meta.value_labels.items()}
    cfg = APAReportConfig(category_labels=cat_labels or None)
    try:
        rep = APAReportEngine(cfg).build(result, title=title, table_number=table_number)
        return rep.tables[0], rep.narrative
    except Exception:
        df = result.summary_table
        cols = [str(c) for c in df.columns]
        rows = []
        for _, r in df.head(40).iterrows():
            cells = []
            for c in df.columns:
                val = r[c]
                if isinstance(val, float):
                    cells.append(f"{val:.3f}" if abs(val) < 10 else f"{val:.2f}")
                else:
                    cells.append(str(val))
            rows.append(cells)
        return APATable(table_number, title, cols, rows, "Summary statistics table."), []


def build_publication_docx(
    report_title: str,
    author: str,
    history_items: Sequence[Dict[str, Any]],
    dataset_meta: Optional[DatasetMetadata] = None,
) -> bytes:
    """构建包含 APA 第 7 版真三线表、学术解读与高分辨率嵌入式统计图的 Word (.docx) 文档。"""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # 封面标题与作者
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    r_t = p_title.add_run(report_title or "心理学统计分析研究报告")
    r_t.bold = True
    _set_run_font(r_t, size_pt=16.0)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(18)
    r_a = p_auth.add_run(author or "心理学研究课题组")
    _set_run_font(r_a, size_pt=11.5)

    if not history_items:
        p_empty = doc.add_paragraph()
        _add_formatted_runs(p_empty, "当前会话尚未记录分析结果，请先运行统计分析后再导出完整论文报告。", size_pt=11.0)
    else:
        table_num = 1
        fig_num = 1

        for idx, item in enumerate(history_items, start=1):
            sec_title = str(item.get("title") or f"分析模块 {idx}")
            result: Optional[AnalysisResult] = item.get("result")
            charts = list(item.get("charts") or [])
            interp = str(item.get("interpretation") or "")

            p_h = doc.add_paragraph()
            p_h.paragraph_format.space_before = Pt(12)
            p_h.paragraph_format.space_after = Pt(4)
            r_h = p_h.add_run(f"{idx}. {sec_title}")
            r_h.bold = True
            _set_run_font(r_h, size_pt=13.0)

            if isinstance(result, AnalysisResult):
                apa_tbl, narrative = _safe_build_apa_table(result, table_num, sec_title, dataset_meta)

                if not interp:
                    try:
                        interp = AIInterpreter.interpret(result)
                    except Exception:
                        interp = ""

                for para in narrative:
                    p_n = doc.add_paragraph()
                    p_n.paragraph_format.line_spacing = 1.5
                    p_n.paragraph_format.space_after = Pt(4)
                    _add_formatted_runs(p_n, para, size_pt=10.5)

                # APA Table Number & Italic Title
                p_tnum = doc.add_paragraph()
                p_tnum.paragraph_format.space_before = Pt(8)
                p_tnum.paragraph_format.space_after = Pt(2)
                _add_formatted_runs(p_tnum, f"Table {apa_tbl.number}", size_pt=10.5, base_bold=True)

                p_ttitle = doc.add_paragraph()
                p_ttitle.paragraph_format.space_after = Pt(4)
                _add_formatted_runs(p_ttitle, apa_tbl.title, size_pt=10.5, base_italic=True)

                # 真 APA 三线表
                tbl = doc.add_table(rows=len(apa_tbl.rows) + 1, cols=len(apa_tbl.columns))
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                _apply_three_line_borders(tbl)

                for c_idx, col_name in enumerate(apa_tbl.columns):
                    cell = tbl.cell(0, c_idx)
                    p_c = cell.paragraphs[0]
                    p_c.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                    _add_formatted_runs(p_c, col_name, size_pt=9.5, base_bold=True)

                for r_idx, row_vals in enumerate(apa_tbl.rows, start=1):
                    for c_idx, val_txt in enumerate(row_vals):
                        cell = tbl.cell(r_idx, c_idx)
                        p_c = cell.paragraphs[0]
                        p_c.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                        _add_formatted_runs(p_c, val_txt, size_pt=9.5)

                p_tnote = doc.add_paragraph()
                p_tnote.paragraph_format.space_before = Pt(3)
                p_tnote.paragraph_format.space_after = Pt(8)
                _add_formatted_runs(p_tnote, f"[[Note.]] {apa_tbl.note}", size_pt=9.5)
                table_num += 1

            # 嵌入配套图表 (优先使用真 SPSS 27 原生导出图，否则使用 300/600 DPI Python 复刻/APA图)
            for ch in charts:
                img_bytes = getattr(ch, "native_spss_png_bytes", None) or getattr(ch, "png_bytes", None)
                if not img_bytes:
                    continue

                p_fnum = doc.add_paragraph()
                p_fnum.paragraph_format.space_before = Pt(8)
                p_fnum.paragraph_format.space_after = Pt(2)
                _add_formatted_runs(p_fnum, f"Figure {fig_num}", size_pt=10.5, base_bold=True)

                p_ftitle = doc.add_paragraph()
                p_ftitle.paragraph_format.space_after = Pt(4)
                _add_formatted_runs(p_ftitle, str(getattr(ch, "title", f"Figure {fig_num}")), size_pt=10.5, base_italic=True)

                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(io.BytesIO(img_bytes), width=Inches(5.6))

                note_txt = str(getattr(ch, "note_apa", "") or getattr(ch, "caption_apa", ""))
                if note_txt:
                    p_fnote = doc.add_paragraph()
                    p_fnote.paragraph_format.space_before = Pt(2)
                    p_fnote.paragraph_format.space_after = Pt(8)
                    _add_formatted_runs(p_fnote, f"[[Note.]] {note_txt}", size_pt=9.5)

                fig_num += 1

            if interp:
                clean_lines = [ln.strip() for ln in interp.splitlines() if ln.strip()]
                for ln in clean_lines:
                    p_i = doc.add_paragraph()
                    p_i.paragraph_format.line_spacing = 1.4
                    p_i.paragraph_format.space_after = Pt(3)
                    _add_formatted_runs(p_i, ln.replace("**", "").replace("`", ""), size_pt=10.0)

    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()


def build_publication_html(
    report_title: str,
    author: str,
    history_items: Sequence[Dict[str, Any]],
    dataset_meta: Optional[DatasetMetadata] = None,
) -> str:
    """构建带 CSS 三线表与内嵌 Base64 高清图表的独立出版级 HTML 报告。"""
    sections_html: List[str] = []
    table_num = 1
    fig_num = 1

    for idx, item in enumerate(history_items, start=1):
        sec_title = str(item.get("title") or f"分析模块 {idx}")
        result: Optional[AnalysisResult] = item.get("result")
        charts = list(item.get("charts") or [])
        interp = str(item.get("interpretation") or "")

        block = [f"<h2>{idx}. {html.escape(sec_title)}</h2>"]
        if isinstance(result, AnalysisResult):
            apa_tbl, narrative = _safe_build_apa_table(result, table_num, sec_title, dataset_meta)
            for p in narrative:
                p_esc = _SYMBOL_PATTERN.sub(lambda m: f"<em>{html.escape(m.group(1))}</em>", html.escape(p))
                block.append(f"<p>{p_esc}</p>")
            ths = "".join(
                f"<th>{_SYMBOL_PATTERN.sub(lambda m: f'<em>{html.escape(m.group(1))}</em>', html.escape(c))}</th>"
                for c in apa_tbl.columns
            )
            trs = "".join(
                "<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in row) + "</tr>"
                for row in apa_tbl.rows
            )
            block.append(
                f'<div class="apa-table-block">'
                f'<p class="table-number"><strong>Table {apa_tbl.number}</strong></p>'
                f'<p class="table-title"><em>{html.escape(apa_tbl.title)}</em></p>'
                f'<table class="apa-table"><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>'
                f'<p class="table-note"><em>Note.</em> {html.escape(apa_tbl.note)}</p>'
                f"</div>"
            )
            table_num += 1

        for ch in charts:
            img_bytes = getattr(ch, "native_spss_png_bytes", None) or getattr(ch, "png_bytes", None)
            if not img_bytes:
                continue
            b64 = base64.b64encode(img_bytes).decode("ascii")
            fig_title = str(getattr(ch, "title", f"Figure {fig_num}"))
            fig_note = str(getattr(ch, "note_apa", "") or getattr(ch, "caption_apa", ""))
            block.append(
                f'<div class="apa-fig-block">'
                f'<p class="fig-number"><strong>Figure {fig_num}</strong></p>'
                f'<p class="fig-title"><em>{html.escape(fig_title)}</em></p>'
                f'<img src="data:image/png;base64,{b64}" alt="{html.escape(fig_title)}" />'
                f'<p class="fig-note"><em>Note.</em> {html.escape(fig_note)}</p>'
                f"</div>"
            )
            fig_num += 1

        if interp:
            block.append(f'<div class="ai-interp"><pre>{html.escape(interp)}</pre></div>')
        sections_html.append("\n".join(block))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{html.escape(report_title)}</title>
  <style>
    body {{ font-family: "Times New Roman", "SimSun", serif; line-height: 1.75; max-width: 920px; margin: 40px auto; color: #111; padding: 0 20px; }}
    h1 {{ text-align: center; margin-bottom: 4px; }}
    .author {{ text-align: center; color: #555; margin-bottom: 32px; }}
    .apa-table-block {{ margin: 24px 0; }}
    .apa-table {{ width: 100%; border-collapse: collapse; border-top: 2px solid #111; border-bottom: 2px solid #111; }}
    .apa-table thead {{ border-bottom: 1px solid #111; }}
    .apa-table th, .apa-table td {{ padding: 5px 10px; text-align: right; border: 0; }}
    .apa-table th:first-child, .apa-table td:first-child {{ text-align: left; }}
    .apa-fig-block {{ margin: 26px 0; text-align: left; }}
    .apa-fig-block img {{ max-width: 100%; border: 1px solid #e5e7eb; display: block; margin: 8px 0; }}
    .ai-interp pre {{ white-space: pre-wrap; font-family: inherit; background: #f8fafc; padding: 12px; border-left: 3px solid #2563eb; }}
  </style>
</head>
<body>
  <h1>{html.escape(report_title)}</h1>
  <p class="author">{html.escape(author)}</p>
  {"".join(sections_html) if sections_html else "<p>暂无分析记录。</p>"}
</body>
</html>"""


def build_publication_markdown(
    report_title: str,
    author: str,
    history_items: Sequence[Dict[str, Any]],
    dataset_meta: Optional[DatasetMetadata] = None,
) -> str:
    """构建完整 APA 学术研究 Markdown 文本报告。"""
    lines = [f"# {report_title}", f"**Author / Team**: {author}", ""]
    table_num = 1
    for idx, item in enumerate(history_items, start=1):
        sec_title = str(item.get("title") or f"分析模块 {idx}")
        result: Optional[AnalysisResult] = item.get("result")
        interp = str(item.get("interpretation") or "")
        lines.append(f"## {idx}. {sec_title}")
        if isinstance(result, AnalysisResult):
            apa_tbl, narrative = _safe_build_apa_table(result, table_num, sec_title, dataset_meta)
            lines.extend(narrative)
            lines.append("")
            lines.append(f"**Table {apa_tbl.number}**")
            lines.append(f"*{apa_tbl.title}*")
            lines.append("")
            lines.append("| " + " | ".join(apa_tbl.columns) + " |")
            lines.append("| " + " | ".join(["---"] * len(apa_tbl.columns)) + " |")
            for row in apa_tbl.rows:
                lines.append("| " + " | ".join(row) + " |")
            lines.append(f"\n*Note.* {apa_tbl.note}\n")
            table_num += 1
        if interp:
            lines.append(interp)
            lines.append("")
    return "\n".join(lines)
