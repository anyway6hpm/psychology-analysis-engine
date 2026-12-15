"""SPSS 原生（经典灰底 LegacyDefault & 27 现代蓝）与 APA 7th 期刊出版级双视觉主题体系。"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import matplotlib
from matplotlib import font_manager, rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure


THEME_LABELS: Dict[str, str] = {
    "spss_classic": "SPSS 经典原生灰底风 (LegacyDefault)",
    "spss_modern": "SPSS 27 现代原生蓝风 (chart_style)",
    "apa_color": "APA 7th 学术期刊彩图风",
    "apa_gray": "APA 7th / 心理学报黑白灰风",
}


@dataclass(frozen=True)
class ThemeSpec:
    """定义单套视觉主题的全部颜色、边框、字体、线型与标记规范。"""

    key: str
    display_name: str
    outer_bg: str
    plot_bg: str
    spine_color: str
    spine_width: float
    all_spines: bool
    grid: bool
    grid_color: str
    single_fill: str
    single_edge: str
    boxplot_fill: str
    boxplot_edge: str
    line_primary: str
    palette: Tuple[str, ...]
    dashes: Tuple[object, ...]
    markers: Tuple[str, ...]
    hatches: Tuple[str, ...]
    tick_dir: str
    tick_len: float
    value_box: bool
    font_family: Tuple[str, ...]
    title_weight: str
    label_weight: str


def _detect_available_fonts(preferred: Sequence[str]) -> Tuple[str, ...]:
    """扫描系统已安装字体，确保中文与西文统计符号零方框乱码。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen: List[str] = [f for f in preferred if f in available]
    for fallback in (
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial",
        "Times New Roman",
        "DejaVu Sans",
    ):
        if fallback in available and fallback not in chosen:
            chosen.append(fallback)
    if not chosen:
        chosen = ["DejaVu Sans"]
    return tuple(chosen)


_SANS_FONTS = _detect_available_fonts(
    ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Arial", "DejaVu Sans"]
)
_SERIF_ACADEMIC_FONTS = _detect_available_fonts(
    ["Microsoft YaHei", "Times New Roman", "SimSun", "DejaVu Serif", "DejaVu Sans"]
)


THEMES: Dict[str, ThemeSpec] = {
    "spss_classic": ThemeSpec(
        key="spss_classic",
        display_name=THEME_LABELS["spss_classic"],
        outer_bg="#FFFFFF",
        plot_bg="#F0F0F0",
        spine_color="#000000",
        spine_width=0.85,
        all_spines=True,
        grid=False,
        grid_color="#DCDCDC",
        single_fill="#D3CE97",
        single_edge="#000000",
        boxplot_fill="#5575BE",
        boxplot_edge="#000000",
        line_primary="#000000",
        palette=(
            "#282A73",
            "#2EB848",
            "#D3CE97",
            "#7C287D",
            "#EF3338",
            "#48C2C5",
            "#7AAAD5",
            "#F8981D",
            "#0A562C",
            "#BB3F7F",
        ),
        dashes=("-", "-.", "--", ":", (0, (5, 2)), (0, (3, 1, 1, 1))),
        markers=("o", "s", "^", "D", "v", "P"),
        hatches=("", "//", "..", "\\\\", "xx", "++"),
        tick_dir="out",
        tick_len=4.0,
        value_box=True,
        font_family=_SANS_FONTS,
        title_weight="bold",
        label_weight="bold",
    ),
    "spss_modern": ThemeSpec(
        key="spss_modern",
        display_name=THEME_LABELS["spss_modern"],
        outer_bg="#FFFFFF",
        plot_bg="#FFFFFF",
        spine_color="#000000",
        spine_width=0.75,
        all_spines=True,
        grid=True,
        grid_color="#E5E7EB",
        single_fill="#1192E8",
        single_edge="#000000",
        boxplot_fill="#1192E8",
        boxplot_edge="#000000",
        line_primary="#1192E8",
        palette=(
            "#1192E8",
            "#005D5D",
            "#9F1853",
            "#FA4D56",
            "#198038",
            "#002D9C",
            "#EE538B",
            "#B28600",
            "#009D9A",
            "#8A3800",
        ),
        dashes=("-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1))),
        markers=("o", "s", "^", "D", "v", "X"),
        hatches=("", "//", "..", "\\\\", "xx", "++"),
        tick_dir="out",
        tick_len=3.5,
        value_box=True,
        font_family=_SANS_FONTS,
        title_weight="bold",
        label_weight="normal",
    ),
    "apa_color": ThemeSpec(
        key="apa_color",
        display_name=THEME_LABELS["apa_color"],
        outer_bg="#FFFFFF",
        plot_bg="#FFFFFF",
        spine_color="#1A1A1A",
        spine_width=0.9,
        all_spines=False,
        grid=False,
        grid_color="#EEEEEE",
        single_fill="#2B5B84",
        single_edge="#1A1A1A",
        boxplot_fill="#4E79A7",
        boxplot_edge="#1A1A1A",
        line_primary="#2B5B84",
        palette=(
            "#2B5B84",
            "#D95F02",
            "#1B9E77",
            "#7570B3",
            "#E7298A",
            "#66A61E",
            "#E6AB02",
            "#A6761D",
        ),
        dashes=("-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1))),
        markers=("o", "s", "^", "D", "v", "P"),
        hatches=("", "", "", "", "", ""),
        tick_dir="out",
        tick_len=4.0,
        value_box=False,
        font_family=_SERIF_ACADEMIC_FONTS,
        title_weight="bold",
        label_weight="normal",
    ),
    "apa_gray": ThemeSpec(
        key="apa_gray",
        display_name=THEME_LABELS["apa_gray"],
        outer_bg="#FFFFFF",
        plot_bg="#FFFFFF",
        spine_color="#000000",
        spine_width=0.9,
        all_spines=False,
        grid=False,
        grid_color="#E6E6E6",
        single_fill="#7F7F7F",
        single_edge="#000000",
        boxplot_fill="#A6A6A6",
        boxplot_edge="#000000",
        line_primary="#000000",
        palette=(
            "#4D4D4D",
            "#969696",
            "#CCCCCC",
            "#1F1F1F",
            "#737373",
            "#E5E5E5",
        ),
        dashes=("-", "--", "-.", ":", (0, (4, 1.5)), (0, (2, 1))),
        markers=("o", "s", "^", "D", "v", "x"),
        hatches=("", "///", "...", "\\\\\\", "xxx", "+++"),
        tick_dir="out",
        tick_len=4.0,
        value_box=False,
        font_family=_SERIF_ACADEMIC_FONTS,
        title_weight="bold",
        label_weight="normal",
    ),
}


def get_theme(theme_key: str) -> ThemeSpec:
    """根据主题标识获取 ThemeSpec，未知标识回退为 spss_classic。"""
    return THEMES.get(theme_key, THEMES["spss_classic"])


@contextmanager
def theme_rc_context(theme_key: str) -> Iterator[ThemeSpec]:
    """线程安全的局部 rcParams 上下文管理器，确保导出字体和负号正确。"""
    spec = get_theme(theme_key)
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": list(spec.font_family),
        "axes.unicode_minus": False,
        "figure.facecolor": spec.outer_bg,
        "axes.facecolor": spec.plot_bg,
        "axes.edgecolor": spec.spine_color,
        "axes.linewidth": spec.spine_width,
        "axes.titlesize": 11.5,
        "axes.titleweight": spec.title_weight,
        "axes.labelsize": 10.0,
        "axes.labelweight": spec.label_weight,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.direction": spec.tick_dir,
        "ytick.direction": spec.tick_dir,
        "xtick.major.size": spec.tick_len,
        "ytick.major.size": spec.tick_len,
        "legend.fontsize": 8.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    with rc_context(rc):
        yield spec


def create_themed_figure(
    theme_key: str,
    figsize: Tuple[float, float] = (7.2, 4.8),
) -> Tuple[Figure, ThemeSpec]:
    """创建已应用外框背景的主题 Figure 对象。"""
    spec = get_theme(theme_key)
    fig = Figure(figsize=figsize, facecolor=spec.outer_bg)
    return fig, spec


def apply_spss_frame(
    ax: Axes,
    spec: ThemeSpec,
    grid_axis: str = "y",
) -> None:
    """应用 SPSS 4 边黑框（含可选灰底）或 APA 7th 开放双轴框样式。"""
    ax.set_facecolor(spec.plot_bg)
    for side in ("top", "right", "bottom", "left"):
        spine = ax.spines[side]
        if not spec.all_spines and side in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_visible(True)
            spine.set_color(spec.spine_color)
            spine.set_linewidth(spec.spine_width)

    ax.tick_params(
        axis="both",
        which="major",
        direction=spec.tick_dir,
        length=spec.tick_len,
        colors="#000000",
        top=False,
        right=False,
    )
    if spec.grid and grid_axis in ("x", "y", "both"):
        ax.set_axisbelow(True)
        ax.grid(True, axis=grid_axis, color=spec.grid_color, linewidth=0.65, linestyle="-")
    else:
        ax.grid(False)


def draw_spss_stats_panel(
    ax_stats: Axes,
    lines: Sequence[str],
    spec: ThemeSpec,
) -> None:
    """在直方图右侧独立面板渲染 SPSS 原生 `Mean / Std. Dev. / N` 统计框，绝不遮挡柱子与曲线。"""
    ax_stats.set_axis_off()
    ax_stats.set_xlim(0.0, 1.0)
    ax_stats.set_ylim(0.0, 1.0)
    text_block = "\n".join(lines)
    bbox_kw = (
        dict(boxstyle="square,pad=0.35", facecolor="#FFFFFF", edgecolor="#BFBFBF", linewidth=0.6)
        if spec.key.startswith("spss")
        else dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.6)
    )
    ax_stats.text(
        0.04,
        0.96,
        text_block,
        va="top",
        ha="left",
        fontsize=8.6,
        color="#111111",
        linespacing=1.45,
        bbox=bbox_kw,
    )


def draw_value_label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    spec: ThemeSpec,
    va: str = "bottom",
    dy_points: float = 4.0,
) -> None:
    """绘制 SPSS 经典白底黑框数据标签或 APA 轻量数字标注。"""
    bbox_kw = (
        dict(boxstyle="square,pad=0.18", facecolor="#FFFFFF", edgecolor="#000000", linewidth=0.55)
        if spec.value_box
        else None
    )
    offset = dy_points if va == "bottom" else -dy_points
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(0, offset),
        textcoords="offset points",
        ha="center",
        va=va,
        fontsize=7.8,
        color="#000000",
        bbox=bbox_kw,
        zorder=6,
    )


def p_to_stars(p_val: float) -> str:
    """将 p 值转换为学术显著性星号。"""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def draw_significance_brackets(
    ax: Axes,
    pairs: Sequence[Tuple[float, float, float]],
    y_base: float,
    y_span: float,
    show_ns: bool = False,
) -> float:
    """在分组柱图/误差棒图顶部绘制不重叠的阶梯式显著性比较括号，返回最终上界。"""
    sig_pairs = [
        (x1, x2, p) for x1, x2, p in pairs if show_ns or p < 0.05
    ]
    if not sig_pairs:
        return y_base

    step = max(y_span * 0.09, 1e-4)
    tick_h = max(y_span * 0.025, 1e-4)
    current_y = y_base + step * 0.55

    # 跨度窄的画在下方，跨度宽的画在上方
    sig_pairs_sorted = sorted(sig_pairs, key=lambda item: abs(item[1] - item[0]))
    for x1, x2, p_val in sig_pairs_sorted:
        label = p_to_stars(p_val)
        ax.plot(
            [x1, x1, x2, x2],
            [current_y - tick_h, current_y, current_y, current_y - tick_h],
            color="#111111",
            linewidth=1.0,
            clip_on=False,
        )
        ax.text(
            (x1 + x2) / 2.0,
            current_y + tick_h * 0.25,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5 if label != "ns" else 8.0,
            fontweight="bold" if label != "ns" else "normal",
            color="#111111",
        )
        current_y += step
    return current_y + step * 0.45
