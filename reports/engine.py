"""根据 AnalysisResult 类型调度 APA 报告适配器。"""

from typing import Callable, Dict, Optional, Tuple, List

from analysis.result import AnalysisResult
from reports.exceptions import (
    ReportConfigurationError,
    UnsupportedReportTypeError,
)
from reports.formatters import (
    format_advanced_table,
    format_categorical_table,
    format_continuous_table,
    format_likert_table,
    format_process_table,
    format_regression_table,
    format_reliability_table,
    format_statistics_table,
    format_validity_table,
)
from reports.models import APAReport, APAReportConfig, APATable


Formatter = Callable[
    [AnalysisResult, APAReportConfig, int, str],
    Tuple[APATable, List[str]],
]


class APAReportEngine:
    """把统一 AnalysisResult 转换为 APAReport。"""

    DEFAULT_TITLES = {
        "continuous_descriptive": (
            "Descriptive Statistics for Continuous Variables"
        ),
        "categorical_descriptive": "Frequencies for Categorical Variables",
        "likert_descriptive": "Descriptive Statistics for Likert Scale Items",
        "reliability": "Reliability Analysis for Scale Items",
        "validity": "Exploratory Factor Analysis & Validity Test",
        "statistics": "Inferential Statistical Test Results",
        "correlation": "Correlation Matrix & Bivariate Tests",
        "regression": "Regression Model Results",
        "advanced": "Advanced Psychological Statistical Analysis",
        "process_mediation": "Hayes PROCESS Model 4 Mediation Analysis",
        "process_moderation": "Hayes PROCESS Model 1 Moderation Analysis",
        "process_moderated_mediation": "Hayes PROCESS Moderated Mediation Analysis",
    }

    def __init__(self, config: Optional[APAReportConfig] = None) -> None:
        """保存报告配置并注册适配器。"""
        if config is not None and not isinstance(config, APAReportConfig):
            raise ReportConfigurationError("config 必须是 APAReportConfig。")
        self.config = config or APAReportConfig()
        self._formatters = {
            "continuous_descriptive": format_continuous_table,
            "categorical_descriptive": format_categorical_table,
            "likert_descriptive": format_likert_table,
            "reliability": format_reliability_table,
            "validity": format_validity_table,
            "statistics": format_statistics_table,
            "correlation": format_regression_table,
            "regression": format_regression_table,
            "advanced": format_advanced_table,
            "process_mediation": format_process_table,
            "process_moderation": format_process_table,
            "process_moderated_mediation": format_process_table,
        }  # type: Dict[str, Formatter]





    def build(
        self,
        result: AnalysisResult,
        title: Optional[str] = None,
        table_number: int = 1,
    ) -> APAReport:
        """根据分析类型生成包含叙述和 APA 表格的报告。"""
        if not isinstance(result, AnalysisResult):
            raise TypeError("result 必须是 AnalysisResult。")
        if (
            not isinstance(table_number, int)
            or isinstance(table_number, bool)
            or table_number < 1
        ):
            raise ReportConfigurationError("table_number 必须是正整数。")
        if title is not None and (
            not isinstance(title, str) or not title.strip()
        ):
            raise ReportConfigurationError("title 必须是非空字符串或 None。")
        if result.analysis_type not in self._formatters:
            raise UnsupportedReportTypeError(
                "尚不支持分析类型：{0}".format(result.analysis_type)
            )
        report_title = title or self.DEFAULT_TITLES[result.analysis_type]
        table, narrative = self._formatters[result.analysis_type](
            result, self.config, table_number, report_title
        )
        if not self.config.include_narrative:
            narrative = []
        return APAReport(
            result.analysis_type,
            report_title,
            narrative,
            [table],
        )


def generate_apa_report(
    result: AnalysisResult,
    config: Optional[APAReportConfig] = None,
    title: Optional[str] = None,
    table_number: int = 1,
) -> APAReport:
    """使用默认引擎配置生成 APA 报告。"""
    return APAReportEngine(config).build(result, title, table_number)
