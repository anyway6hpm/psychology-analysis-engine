"""可视化引擎的数据模型与多格式（PNG / PDF / SVG）渲染输出工具。"""

import io
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


@dataclass
class ChartOptions:
    """控制图表样式、统计标注与自定义标题的选项集合。"""

    theme: str = "spss_classic"
    dpi: int = 300
    error_bar: str = "ci95"  # "ci95" | "se1" | "sd1" | "none"
    show_data_labels: bool = False
    show_sig_stars: bool = True
    show_normal_curve: bool = True
    custom_title: str = ""
    custom_xlabel: str = ""
    custom_ylabel: str = ""
    figsize: Optional[Tuple[float, float]] = None

    def normalized_theme(self) -> str:
        valid = {"spss_classic", "spss_modern", "apa_color", "apa_gray"}
        return self.theme if self.theme in valid else "spss_classic"


@dataclass
class ChartArtifact:
    """单张统计图表的多格式字节流、APA 图注及对应 SPSS 语法包。"""

    chart_id: str
    title: str
    chart_type: str
    caption_apa: str
    note_apa: str
    png_bytes: bytes
    pdf_bytes: bytes
    svg_bytes: bytes
    spss_syntax: str
    native_spss_png_bytes: Optional[bytes] = None
    native_spv_bytes: Optional[bytes] = None
    engine_used: str = "python_replica"
    extra: Dict[str, Any] = field(default_factory=dict)


def render_figure_to_artifact(
    fig: Figure,
    chart_id: str,
    title: str,
    chart_type: str,
    caption_apa: str,
    note_apa: str,
    spss_syntax: str,
    dpi: int = 300,
    extra: Optional[Dict[str, Any]] = None,
) -> ChartArtifact:
    """使用线程安全的 FigureCanvasAgg 将 Matplotlib Figure 导出为 PNG/PDF/SVG 字节流。"""
    FigureCanvasAgg(fig)
    fig.canvas.draw()

    png_buf = io.BytesIO()
    fig.savefig(
        png_buf,
        format="png",
        dpi=max(100, int(dpi)),
        bbox_inches="tight",
        pad_inches=0.14,
        facecolor=fig.get_facecolor(),
    )

    pdf_buf = io.BytesIO()
    fig.savefig(
        pdf_buf,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.14,
        facecolor=fig.get_facecolor(),
    )

    svg_buf = io.BytesIO()
    fig.savefig(
        svg_buf,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.14,
        facecolor=fig.get_facecolor(),
    )

    fig.clf()
    return ChartArtifact(
        chart_id=chart_id,
        title=title,
        chart_type=chart_type,
        caption_apa=caption_apa,
        note_apa=note_apa,
        png_bytes=png_buf.getvalue(),
        pdf_bytes=pdf_buf.getvalue(),
        svg_bytes=svg_buf.getvalue(),
        spss_syntax=spss_syntax,
        engine_used="python_replica",
        extra=dict(extra or {}),
    )
