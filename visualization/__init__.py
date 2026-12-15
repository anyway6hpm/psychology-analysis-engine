"""Psychology Analysis Engine 双引擎 SPSS 原生 & APA 7th 可视化模块公开接口。"""

from visualization.chart_builder import (
    CHART_BUILDER_TEMPLATES,
    build_custom_chart,
    generate_charts_for_result,
    package_charts_to_zip,
)
from visualization.models import ChartArtifact, ChartOptions, render_figure_to_artifact
from visualization.spss_bridge import detect_local_spss, run_real_spss_charts
from visualization.themes import THEME_LABELS, THEMES, get_theme

__all__ = [
    "CHART_BUILDER_TEMPLATES",
    "ChartArtifact",
    "ChartOptions",
    "THEME_LABELS",
    "THEMES",
    "build_custom_chart",
    "detect_local_spss",
    "generate_charts_for_result",
    "get_theme",
    "package_charts_to_zip",
    "render_figure_to_artifact",
    "run_real_spss_charts",
]
