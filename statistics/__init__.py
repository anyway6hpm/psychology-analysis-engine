"""推断统计分析模块公开接口。"""

from statistics.inferential import (
    StatisticsError,
    ancova,
    anova_oneway,
    anova_twoway,
    crosstab_chisquare,
    nonparametric_test,
    ttest_independent,
    ttest_paired,
)

__all__ = [
    "StatisticsError",
    "ancova",
    "anova_oneway",
    "anova_twoway",
    "crosstab_chisquare",
    "nonparametric_test",
    "ttest_independent",
    "ttest_paired",
]
