"""APA 报告层内部配置、表格和报告模型。"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from reports.exceptions import (
    ReportConfigurationError,
    ReportExportError,
)


FilePath = Union[str, Path]


class APAReportConfig:
    """集中管理 APA 报告的小数位和渲染选项。"""

    def __init__(
        self,
        decimals: int = 2,
        ci_decimals: int = 2,
        percentage_decimals: int = 1,
        missing_marker: str = "—",
        include_narrative: bool = True,
        locale: str = "zh-CN",
        category_labels: Optional[
            Mapping[str, Mapping[Any, str]]
        ] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """验证并保存报告格式配置，支持额外标题与元数据注入。"""
        self.title = str(kwargs.get("title", "心理学统计分析报告"))
        self.author = str(kwargs.get("author", "心理学研究课题组"))
        self.decimals = self._validate_decimals(decimals, "decimals")
        self.ci_decimals = self._validate_decimals(
            ci_decimals, "ci_decimals"
        )
        self.percentage_decimals = self._validate_decimals(
            percentage_decimals, "percentage_decimals"
        )
        if not isinstance(missing_marker, str) or not missing_marker:
            raise ReportConfigurationError(
                "missing_marker 必须是非空字符串。"
            )
        if not isinstance(include_narrative, bool):
            raise ReportConfigurationError(
                "include_narrative 必须是布尔值。"
            )
        if locale != "zh-CN":
            raise ReportConfigurationError("V1.5 目前仅支持 zh-CN。")
        self.missing_marker = missing_marker
        self.include_narrative = include_narrative
        self.locale = locale
        self.category_labels = self._validate_category_labels(
            category_labels
        )

    @staticmethod
    def _validate_decimals(value: int, name: str) -> int:
        """确认小数位参数是零至六之间的整数。"""
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value <= 6
        ):
            raise ReportConfigurationError(
                "{0} 必须是 0 至 6 之间的整数。".format(name)
            )
        return value

    @staticmethod
    def _validate_category_labels(
        labels: Optional[Mapping[str, Mapping[Any, str]]]
    ) -> Dict[str, Dict[str, str]]:
        """验证并复制分类变量值标签映射。"""
        if labels is None:
            return {}
        if not isinstance(labels, Mapping):
            raise ReportConfigurationError(
                "category_labels 必须是变量到标签映射的字典。"
            )
        normalized = {}  # type: Dict[str, Dict[str, str]]
        for variable, mapping in labels.items():
            if not isinstance(variable, str) or not variable.strip():
                raise ReportConfigurationError("值标签变量名必须是非空字符串。")
            if not isinstance(mapping, Mapping):
                raise ReportConfigurationError("每个变量的值标签必须是字典。")
            normalized[variable] = {
                str(code): str(label) for code, label in mapping.items()
            }
            if any(not label for label in normalized[variable].values()):
                raise ReportConfigurationError("类别标签不能是空字符串。")
        return normalized


class APATable:
    """保存一张与输出格式无关的 APA 语义表。"""

    def __init__(
        self,
        number: int,
        title: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[str]],
        note: str,
    ) -> None:
        """验证表号、标题、列、行和注释。"""
        invalid_number = (
            not isinstance(number, int)
            or isinstance(number, bool)
            or number < 1
        )
        if invalid_number:
            raise ReportConfigurationError("APA 表号必须是正整数。")
        if not isinstance(title, str) or not title.strip():
            raise ReportConfigurationError("APA 表题必须是非空字符串。")
        if not columns:
            raise ReportConfigurationError("APA 表至少需要一列。")
        normalized_columns = [str(column) for column in columns]
        normalized_rows = [
            [str(value) for value in row] for row in rows
        ]
        if any(len(row) != len(normalized_columns) for row in normalized_rows):
            raise ReportConfigurationError("APA 表中每行的单元格数量必须一致。")
        self.number = number
        self.title = title.strip()
        self.columns = normalized_columns
        self.rows = normalized_rows
        self.note = str(note)


class APAReport:
    """保存可渲染为 Markdown 或 HTML 的完整 APA 报告。"""

    def __init__(
        self,
        analysis_type: str,
        title: str,
        narrative: Sequence[str],
        tables: Sequence[APATable],
    ) -> None:
        """验证并复制报告内容。"""
        if not isinstance(analysis_type, str) or not analysis_type:
            raise ReportConfigurationError("analysis_type 必须是非空字符串。")
        if not isinstance(title, str) or not title.strip():
            raise ReportConfigurationError("报告标题必须是非空字符串。")
        valid_tables = tables and all(
            isinstance(table, APATable) for table in tables
        )
        if not valid_tables:
            raise ReportConfigurationError("报告必须包含至少一张 APATable。")
        self.analysis_type = analysis_type
        self.title = title.strip()
        self.narrative = [str(paragraph) for paragraph in narrative]
        self.tables = list(tables)  # type: List[APATable]

    def __str__(self) -> str:
        """转字符串时自动导出 Markdown 格式文本。"""
        try:
            return self.to_markdown()
        except Exception:
            return getattr(self, "title", "")

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def content(self) -> str:
        """导出报告内容。"""
        return self.to_markdown()

    @property
    def text(self) -> str:
        """导出报告内容。"""
        return self.to_markdown()

    @property
    def markdown_content(self) -> str:
        """导出报告内容。"""
        return self.to_markdown()

    def to_markdown(self) -> str:
        """使用报告层 Markdown 渲染器生成 APA 报告。"""
        from reports.renderers import MarkdownRenderer

        return MarkdownRenderer().render(self)

    def to_html(self) -> str:
        """使用报告层 HTML 渲染器生成独立 APA 文档。"""
        from reports.renderers import HTMLRenderer

        return HTMLRenderer().render(self)

    def export(self, file_path: FilePath) -> Path:
        """将报告导出为 UTF-8 Markdown 或 HTML 文件。"""
        try:
            path = Path(file_path).expanduser()
        except (TypeError, ValueError) as exc:
            raise ReportExportError("报告路径必须是字符串或 Path。") from exc
        if not path.parent.exists():
            raise ReportExportError(
                "报告输出文件夹不存在：{0}".format(path.parent)
            )
        suffix = path.suffix.lower()
        if suffix not in (".md", ".markdown", ".html", ".htm"):
            raise ReportExportError("报告仅支持 Markdown 或 HTML 格式。")
        content = (
            self.to_markdown()
            if suffix in (".md", ".markdown")
            else self.to_html()
        )
        try:
            path.write_text(content, encoding="utf-8")
        except (OSError, PermissionError) as exc:
            raise ReportExportError(
                "无法写入报告文件：{0}".format(path)
            ) from exc
        except Exception as exc:
            raise ReportExportError("导出报告时发生未知错误。") from exc
        return path
