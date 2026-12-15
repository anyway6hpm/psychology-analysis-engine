"""对外公开描述统计和统一分析结果接口。"""

from analysis.dataset_meta import (
    DatasetMetadata,
    generate_psychology_demo_dataset,
    normalize_code_key,
)
from analysis.descriptive import (
    DescriptiveStatisticsError,
    describe_categorical,
    describe_continuous,
    describe_likert,
)
from analysis.result import AnalysisResult, AnalysisResultError

__all__ = [
    "AnalysisResult",
    "AnalysisResultError",
    "DatasetMetadata",
    "DescriptiveStatisticsError",
    "describe_categorical",
    "describe_continuous",
    "describe_likert",
    "generate_psychology_demo_dataset",
    "normalize_code_key",
]
