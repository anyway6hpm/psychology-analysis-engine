"""所有统计分析模块共享的统一结果与导出结构。"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd


FilePath = Union[str, Path]


class AnalysisResultError(Exception):
    """统一分析结果在验证或导出失败时抛出的异常。"""


class AnalysisResult:
    """保存分析表、元数据，并提供统一格式转换与导出接口。"""

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        analysis_type: str,
        tables: Dict[str, pd.DataFrame],
        metadata: Dict[str, Any],
    ) -> None:
        """验证并复制分析结果，防止外部代码修改内部数据。"""
        if not isinstance(analysis_type, str) or not analysis_type.strip():
            raise AnalysisResultError("analysis_type 必须是非空字符串。")
        if not isinstance(tables, dict) or not tables:
            raise AnalysisResultError("tables 必须是非空字典。")
        if not isinstance(metadata, dict):
            raise AnalysisResultError("metadata 必须是字典。")
        invalid_tables = [
            name
            for name, table in tables.items()
            if not isinstance(name, str) or not isinstance(table, pd.DataFrame)
        ]
        if invalid_tables:
            raise AnalysisResultError("所有分析表必须有字符串名称和 DataFrame 值。")
        self.analysis_type = analysis_type
        self._tables = {
            name: table.copy(deep=True) for name, table in tables.items()
        }
        self._metadata = dict(metadata)

    @property
    def summary_table(self) -> pd.DataFrame:
        """安全导出默认 summary 分析表 DataFrame。"""
        if "summary" in self._tables:
            return self._tables["summary"].copy(deep=True)
        if self._tables:
            return next(iter(self._tables.values())).copy(deep=True)
        return pd.DataFrame()

    @property
    def table(self) -> pd.DataFrame:
        """安全导出默认分析表 DataFrame。"""
        return self.summary_table

    @property
    def df(self) -> pd.DataFrame:
        """安全导出默认分析表 DataFrame。"""
        return self.summary_table

    @property
    def summary(self) -> pd.DataFrame:
        """安全导出默认分析表 DataFrame。"""
        return self.summary_table

    @property
    def data(self) -> pd.DataFrame:
        """安全导出默认分析表 DataFrame。"""
        return self.summary_table

    @property
    def result(self) -> pd.DataFrame:
        """安全导出默认分析表 DataFrame。"""
        return self.summary_table

    @property
    def metrics(self) -> Dict[str, Any]:
        """安全返回元数据字典中的指标。"""
        return self._metadata.get("metrics", self._metadata)

    @property
    def interpretation(self) -> str:
        """安全返回自动解读文本。"""
        return str(self._metadata.get("interpretation", ""))


    @staticmethod
    def _json_safe(value: Any) -> Any:
        """递归转换 numpy、日期和缺失值，使结果成为标准 JSON。"""
        if isinstance(value, dict):
            return {
                str(key): AnalysisResult._json_safe(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [AnalysisResult._json_safe(item) for item in value]
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "item"):
            try:
                return value.item()
            except (AttributeError, TypeError, ValueError):
                pass
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    @staticmethod
    def _format_markdown_value(value: Any) -> str:
        """把单元格转换为适合 Markdown 表格的安全文本。"""
        safe_value = AnalysisResult._json_safe(value)
        if safe_value is None:
            return ""
        if isinstance(safe_value, float):
            text = "{0:.6f}".format(safe_value).rstrip("0").rstrip(".")
        else:
            text = str(safe_value)
        return text.replace("|", "\\|").replace("\n", " ")

    def get_table(self, table_name: str = "summary") -> pd.DataFrame:
        """按名称返回分析表副本，默认返回 summary 表。"""
        if not isinstance(table_name, str):
            raise AnalysisResultError("table_name 必须是字符串。")
        if table_name not in self._tables:
            raise AnalysisResultError(
                "不存在分析表：{0}。可用表：{1}".format(
                    table_name, ", ".join(self._tables.keys())
                )
            )
        return self._tables[table_name].copy(deep=True)

    def to_dataframe(self, table_name: str = "summary") -> pd.DataFrame:
        """以 DataFrame 格式返回指定分析表。"""
        return self.get_table(table_name)

    def to_dict(self) -> Dict[str, Any]:
        """转换为适合程序和 AI 接口调用的标准字典。"""
        try:
            table_records = {
                name: self._json_safe(table.to_dict(orient="records"))
                for name, table in self._tables.items()
            }
            return {
                "schema_version": self.SCHEMA_VERSION,
                "analysis_type": self.analysis_type,
                "metadata": self._json_safe(self._metadata),
                "tables": table_records,
            }
        except Exception as exc:
            raise AnalysisResultError("无法把分析结果转换为字典。") from exc

    def to_json(self, indent: int = 2) -> str:
        """生成不包含 NaN 非标准值的 UTF-8 JSON 字符串。"""
        invalid_indent = (
            not isinstance(indent, int)
            or isinstance(indent, bool)
            or indent < 0
        )
        if invalid_indent:
            raise AnalysisResultError("indent 必须是非负整数。")
        try:
            return json.dumps(
                self.to_dict(),
                ensure_ascii=False,
                indent=indent,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise AnalysisResultError("无法生成标准 JSON。") from exc

    def to_markdown(self, table_name: str = "summary") -> str:
        """把指定分析表转换为无需额外依赖的 Markdown 表格。"""
        table = self.get_table(table_name)
        headers = [self._format_markdown_value(item) for item in table.columns]
        header_line = "| " + " | ".join(headers) + " |"
        separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        rows = []  # type: List[str]
        for values in table.itertuples(index=False, name=None):
            cells = [self._format_markdown_value(value) for value in values]
            rows.append("| " + " | ".join(cells) + " |")
        return "\n".join([header_line, separator_line] + rows)

    def to_apa_markdown(self) -> str:
        """通过报告层把当前结果渲染为 APA Markdown 报告。"""
        from reports import generate_apa_report

        return generate_apa_report(self).to_markdown()

    def to_apa_html(self) -> str:
        """通过报告层把当前结果渲染为 APA HTML 报告。"""
        from reports import generate_apa_report

        return generate_apa_report(self).to_html()

    def export_report(self, file_path: FilePath) -> Path:
        """通过报告层导出 APA Markdown 或 HTML 报告。"""
        from reports import generate_apa_report

        return generate_apa_report(self).export(file_path)

    def export(
        self, file_path: FilePath, table_name: str = "summary"
    ) -> Path:
        """根据扩展名把结果导出为 CSV、Excel、JSON 或 Markdown。"""
        try:
            path = Path(file_path).expanduser()
        except (TypeError, ValueError) as exc:
            raise AnalysisResultError("输出路径必须是字符串或 Path。") from exc
        if not path.parent.exists():
            raise AnalysisResultError(
                "输出文件夹不存在：{0}".format(path.parent)
            )
        suffix = path.suffix.lower()
        if suffix not in (
            ".csv",
            ".xlsx",
            ".json",
            ".md",
            ".markdown",
            ".html",
            ".htm",
        ):
            raise AnalysisResultError(
                "仅支持 .csv、.xlsx、.json、.md、.markdown 和 .html。"
            )
        try:
            if suffix == ".csv":
                self.get_table(table_name).to_csv(
                    path, index=False, encoding="utf-8-sig"
                )
            elif suffix == ".xlsx":
                self.get_table(table_name).to_excel(path, index=False)
            elif suffix == ".json":
                path.write_text(self.to_json(), encoding="utf-8")
            elif suffix in (".md", ".markdown"):
                path.write_text(
                    self.to_markdown(table_name), encoding="utf-8"
                )
            else:
                self.export_report(path)
        except AnalysisResultError:
            raise
        except (OSError, PermissionError, ImportError) as exc:
            raise AnalysisResultError(
                "无法导出分析结果：{0}".format(path)
            ) from exc
        except Exception as exc:
            raise AnalysisResultError("导出分析结果时发生未知错误。") from exc
        return path
