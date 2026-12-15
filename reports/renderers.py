"""APA 报告的 Markdown 与 HTML 渲染器。"""

import html
from typing import List

from reports.models import APAReport, APATable


def _markdown_escape(value: str) -> str:
    """转义 Markdown 表格中的竖线和换行。"""
    return value.replace("|", "\\|").replace("\n", " ")


def _markdown_style(value: str) -> str:
    """把统计符号占位符转换为 Markdown 斜体。"""
    escaped = _markdown_escape(value)
    for symbol in ("N", "n", "M", "SD"):
        escaped = escaped.replace(
            "[[{0}]]".format(symbol), "*{0}*".format(symbol)
        )
    return escaped


def _html_style(value: str) -> str:
    """转义 HTML 并把统计符号占位符转换为斜体。"""
    escaped = html.escape(value, quote=True)
    for symbol in ("N", "n", "M", "SD"):
        escaped = escaped.replace(
            "[[{0}]]".format(symbol), "<em>{0}</em>".format(symbol)
        )
    return escaped


class MarkdownRenderer:
    """把 APAReport 渲染为可复制的 Markdown 报告。"""

    @staticmethod
    def _render_table(table: APATable) -> str:
        """渲染单张 Markdown APA 语义表。"""
        headers = [_markdown_style(column) for column in table.columns]
        lines = [
            "**Table {0}**".format(table.number),
            "",
            "*{0}*".format(_markdown_escape(table.title)),
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in table.rows:
            lines.append(
                "| "
                + " | ".join(_markdown_style(value) for value in row)
                + " |"
            )
        lines.extend(["", "*Note.* " + _markdown_style(table.note)])
        return "\n".join(lines)

    def render(self, report: APAReport) -> str:
        """渲染完整 Markdown 报告。"""
        if not isinstance(report, APAReport):
            raise TypeError("report 必须是 APAReport。")
        sections = ["# " + _markdown_escape(report.title)]
        if report.narrative:
            sections.extend(
                ["## Results"]
                + [
                    _markdown_style(paragraph)
                    for paragraph in report.narrative
                ]
            )
        sections.extend(self._render_table(table) for table in report.tables)
        return "\n\n".join(sections) + "\n"


class HTMLRenderer:
    """把 APAReport 渲染为带三线表样式的独立 HTML 文档。"""

    @staticmethod
    def _render_table(table: APATable) -> str:
        """渲染单张符合 APA 三线表布局的 HTML 表。"""
        headers = "".join(
            "<th scope=\"col\">{0}</th>".format(_html_style(column))
            for column in table.columns
        )
        body_rows = []  # type: List[str]
        for row in table.rows:
            cells = "".join(
                "<td>{0}</td>".format(_html_style(value)) for value in row
            )
            body_rows.append("<tr>{0}</tr>".format(cells))
        return (
            "<section class=\"apa-table-block\">"
            "<p class=\"table-number\">Table {0}</p>"
            "<p class=\"table-title\"><em>{1}</em></p>"
            "<table class=\"apa-table\">"
            "<thead><tr>{2}</tr></thead><tbody>{3}</tbody></table>"
            "<p class=\"table-note\"><em>Note.</em> {4}</p>"
            "</section>"
        ).format(
            table.number,
            html.escape(table.title),
            headers,
            "".join(body_rows),
            _html_style(table.note),
        )

    def render(self, report: APAReport) -> str:
        """渲染包含 CSS、叙述和表格的完整 HTML 文档。"""
        if not isinstance(report, APAReport):
            raise TypeError("report 必须是 APAReport。")
        narrative = "".join(
            "<p>{0}</p>".format(_html_style(paragraph))
            for paragraph in report.narrative
        )
        tables = "".join(self._render_table(table) for table in report.tables)
        return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{0}</title>
  <style>
    body {{ font-family: "Times New Roman", serif; line-height: 2;
           max-width: 960px; margin: 40px auto; color: #111; }}
    h1, h2 {{ font-weight: 700; }}
    .apa-table-block {{ margin: 32px 0; }}
    .table-number, .table-title, .table-note {{ margin: 0; }}
    .apa-table {{ width: 100%; border-collapse: collapse;
                  border-top: 2px solid #111; border-bottom: 2px solid #111; }}
    .apa-table thead {{ border-bottom: 1px solid #111; }}
    .apa-table th, .apa-table td {{ border: 0; padding: 4px 10px;
                                    text-align: right; vertical-align: top; }}
    .apa-table th:first-child,
    .apa-table td:first-child {{ text-align: left; }}
    .table-note {{ margin-top: 6px; font-size: 0.95rem; }}
  </style>
</head>
<body>
  <h1>{0}</h1>
  {1}
  {2}
</body>
</html>
""".format(html.escape(report.title), narrative, tables)
