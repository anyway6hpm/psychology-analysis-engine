"""对外公开变量识别模块的稳定接口。"""

from variable_analyzer.analyzer import (
    VariableAnalysisError,
    VariableAnalyzer,
    VariableNotFoundError,
    VariableTypeError,
)

__all__ = [
    "VariableAnalysisError",
    "VariableAnalyzer",
    "VariableNotFoundError",
    "VariableTypeError",
]
