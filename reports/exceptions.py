"""APA 报告生成模块的异常类型。"""


class ReportError(Exception):
    """所有报告层异常的基础类型。"""


class ReportConfigurationError(ReportError):
    """报告配置无效时抛出的异常。"""


class UnsupportedReportTypeError(ReportError):
    """分析类型尚无报告适配器时抛出的异常。"""


class ReportDataError(ReportError):
    """分析结果缺少报告所需字段时抛出的异常。"""


class ReportExportError(ReportError):
    """报告无法写入目标文件时抛出的异常。"""
