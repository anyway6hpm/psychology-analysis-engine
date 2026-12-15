"""描述统计与分布诊断图表生成器（直方图+正态曲线、SPSS箱线图含异常值编号、正态Q-Q图、分类柱/饼图、Likert堆叠图）。"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats

from analysis.dataset_meta import DatasetMetadata
from visualization.models import ChartArtifact, ChartOptions, render_figure_to_artifact
from visualization.spss_syntax import (
    syntax_boxplot,
    syntax_categorical_bar,
    syntax_histogram,
    syntax_likert_stacked,
    syntax_pie,
    syntax_qq_plot,
)
from visualization.themes import (
    apply_spss_frame,
    create_themed_figure,
    draw_spss_stats_panel,
    draw_value_label,
    theme_rc_context,
)


def plot_spss_histogram(
    df: pd.DataFrame,
    col: str,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 SPSS 1:1 复刻带正态拟合曲线与右侧统计框的直方图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    var_label = meta_obj.display_var(col, include_code=False)

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    vals = series.values.astype(float)
    n = len(vals)
    mean_v = float(np.mean(vals)) if n > 0 else 0.0
    sd_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.5, 4.6))
        gs = fig.add_gridspec(1, 2, width_ratios=[4.3, 1.18], wspace=0.05)
        ax = fig.add_subplot(gs[0, 0])
        ax_stats = fig.add_subplot(gs[0, 1])

        apply_spss_frame(ax, spec, grid_axis="y")
        n_bins = int(np.clip(np.ceil(np.log2(max(n, 2)) + 1) * 1.4, 8, 22))
        counts, bin_edges, patches = ax.hist(
            vals,
            bins=n_bins,
            color=spec.single_fill,
            edgecolor=spec.single_edge,
            linewidth=0.75,
            zorder=3,
        )

        if opts.show_normal_curve and n >= 3 and sd_v > 1e-12:
            bin_w = float(bin_edges[1] - bin_edges[0])
            x_grid = np.linspace(float(bin_edges[0]), float(bin_edges[-1]), 250)
            y_norm = stats.norm.pdf(x_grid, loc=mean_v, scale=sd_v) * n * bin_w
            curve_color = "#000000" if theme_key.startswith("spss") else "#B91C1C"
            ax.plot(x_grid, y_norm, color=curve_color, linewidth=1.6, zorder=4, label="Normal")

        if opts.show_data_labels:
            for rect in patches:
                h = rect.get_height()
                if h > 0:
                    draw_value_label(ax, rect.get_x() + rect.get_width() / 2.0, h, f"{int(round(h))}", spec)

        max_y = max([float(c) for c in counts] + [1.0])
        ax.set_ylim(0, max_y * 1.14)
        ax.set_title(opts.custom_title or f"直方图：{var_label}", pad=10)
        ax.set_xlabel(opts.custom_xlabel or var_label)
        ax.set_ylabel(opts.custom_ylabel or "Frequency (频数)")

        stat_lines = [
            f"Mean = {mean_v:.2f}",
            f"Std. Dev. = {sd_v:.3f}",
            f"N = {n}",
        ]
        draw_spss_stats_panel(ax_stats, stat_lines, spec)

        return render_figure_to_artifact(
            fig,
            chart_id=f"hist_{col}",
            title=opts.custom_title or f"直方图 - {var_label}",
            chart_type="histogram",
            caption_apa=f"Distribution histogram of {var_label} with overlaid normal curve (N = {n}).",
            note_apa=f"M = {mean_v:.2f}, SD = {sd_v:.2f}, N = {n}.",
            spss_syntax=syntax_histogram(col, show_normal=opts.show_normal_curve),
            dpi=opts.dpi,
        )


def plot_spss_boxplot(
    df: pd.DataFrame,
    col: str,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
    group_var: Optional[str] = None,
) -> ChartArtifact:
    """绘制 SPSS Tukey 箱线图，精确标注温和离群值 (o) 与极端离群值 (*) 及被试行号。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    var_label = meta_obj.display_var(col)

    work_df = df[[col] + ([group_var] if group_var else [])].copy()
    work_df[col] = pd.to_numeric(work_df[col], errors="coerce")
    work_df = work_df.dropna(subset=[col])

    groups_data: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if group_var and group_var in work_df.columns:
        work_df = work_df.dropna(subset=[group_var])
        unique_g = sorted(work_df[group_var].unique().tolist(), key=lambda x: str(x))
        for g in unique_g:
            sub = work_df[work_df[group_var] == g]
            groups_data.append(
                (meta_obj.display_val(group_var, g), sub[col].values.astype(float), sub.index.to_numpy())
            )
    else:
        groups_data.append((var_label, work_df[col].values.astype(float), work_df.index.to_numpy()))

    with theme_rc_context(theme_key) as spec:
        width = max(5.6, 2.6 + 1.5 * len(groups_data))
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (width, 4.7))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        box_w = 0.42 if len(groups_data) > 1 else 0.32
        all_vals: List[float] = []

        for idx, (g_label, vals, row_indices) in enumerate(groups_data):
            x_pos = idx + 1.0
            if len(vals) == 0:
                continue
            all_vals.extend(vals.tolist())
            q1 = float(np.percentile(vals, 25))
            med = float(np.percentile(vals, 50))
            q3 = float(np.percentile(vals, 75))
            iqr = q3 - q1
            lo_fence = q1 - 1.5 * iqr
            hi_fence = q3 + 1.5 * iqr
            ext_lo = q1 - 3.0 * iqr
            ext_hi = q3 + 3.0 * iqr

            inliers = vals[(vals >= lo_fence) & (vals <= hi_fence)]
            w_lo = float(np.min(inliers)) if len(inliers) else q1
            w_hi = float(np.max(inliers)) if len(inliers) else q3

            fill_c = spec.boxplot_fill if len(groups_data) == 1 else spec.palette[idx % len(spec.palette)]
            if theme_key == "spss_classic" and len(groups_data) > 1:
                fill_c = spec.boxplot_fill

            rect = Rectangle(
                (x_pos - box_w / 2.0, q1),
                box_w,
                max(q3 - q1, 1e-6),
                facecolor=fill_c,
                edgecolor=spec.boxplot_edge,
                linewidth=0.9,
                zorder=3,
            )
            ax.add_patch(rect)
            # 中位数粗黑线
            ax.plot(
                [x_pos - box_w / 2.0, x_pos + box_w / 2.0],
                [med, med],
                color="#000000",
                linewidth=2.0,
                zorder=4,
            )
            # 须线与端帽
            ax.plot([x_pos, x_pos], [q3, w_hi], color="#000000", linewidth=0.95, zorder=2)
            ax.plot([x_pos, x_pos], [q1, w_lo], color="#000000", linewidth=0.95, zorder=2)
            cap_w = box_w * 0.45
            ax.plot([x_pos - cap_w / 2.0, x_pos + cap_w / 2.0], [w_hi, w_hi], color="#000000", linewidth=0.95, zorder=2)
            ax.plot([x_pos - cap_w / 2.0, x_pos + cap_w / 2.0], [w_lo, w_lo], color="#000000", linewidth=0.95, zorder=2)

            # 离群值 (o) 与极端值 (*) + Case Row ID
            outlier_items: List[Tuple[float, int, bool]] = []
            for v_val, r_id in zip(vals, row_indices):
                if v_val < ext_lo or v_val > ext_hi:
                    outlier_items.append((float(v_val), int(r_id) + 1, True))
                elif v_val < lo_fence or v_val > hi_fence:
                    outlier_items.append((float(v_val), int(r_id) + 1, False))

            outlier_items.sort(key=lambda item: item[0])
            for o_i, (ov, case_no, is_ext) in enumerate(outlier_items[:12]):
                marker = "*" if is_ext else "o"
                msize = 7.5 if is_ext else 5.5
                ax.plot(
                    x_pos,
                    ov,
                    marker=marker,
                    markersize=msize,
                    markerfacecolor="#000000" if is_ext else "#FFFFFF",
                    markeredgecolor="#000000",
                    markeredgewidth=0.9,
                    linestyle="None",
                    zorder=5,
                )
                dx_off = 6 if (o_i % 2 == 0) else -6
                ha_align = "left" if dx_off > 0 else "right"
                ax.annotate(
                    str(case_no),
                    xy=(x_pos, ov),
                    xytext=(dx_off, 0),
                    textcoords="offset points",
                    va="center",
                    ha=ha_align,
                    fontsize=7.6,
                    color="#000000",
                )

        ax.set_xticks([i + 1.0 for i in range(len(groups_data))])
        ax.set_xticklabels([g[0] for g in groups_data])
        ax.set_xlim(0.35, len(groups_data) + 0.65)
        if all_vals:
            y_lo, y_hi = min(all_vals), max(all_vals)
            pad = max((y_hi - y_lo) * 0.12, 0.2)
            ax.set_ylim(y_lo - pad, y_hi + pad)

        g_title = f"按 {meta_obj.display_var(group_var)} 分组的箱线图：{var_label}" if group_var else f"箱线图：{var_label}"
        ax.set_title(opts.custom_title or g_title, pad=10)
        ax.set_xlabel(opts.custom_xlabel or (meta_obj.display_var(group_var) if group_var else ""))
        ax.set_ylabel(opts.custom_ylabel or var_label)

        return render_figure_to_artifact(
            fig,
            chart_id=f"boxplot_{col}_{group_var or 'single'}",
            title=opts.custom_title or g_title,
            chart_type="boxplot",
            caption_apa=f"Tukey boxplot of {var_label}" + (f" across {meta_obj.display_var(group_var)}." if group_var else "."),
            note_apa="Circles (o) indicate mild outliers (1.5–3.0 × IQR); asterisks (*) indicate extreme outliers (> 3.0 × IQR) labeled by case number.",
            spss_syntax=syntax_boxplot(col, group_var=group_var),
            dpi=opts.dpi,
        )


def plot_spss_qq(
    df: pd.DataFrame,
    col: str,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 SPSS 经典双联正态 Q-Q 图与去趋势 Q-Q 图 (Normal & Detrended Normal Q-Q Plot)。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    var_label = meta_obj.display_var(col)

    vals = np.sort(pd.to_numeric(df[col], errors="coerce").dropna().values.astype(float))
    n = len(vals)
    # Blom 正态分位近似（SPSS 默认方法）
    probs = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    expected_z = stats.norm.ppf(probs)
    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=1)) if n > 1 else 1.0
    observed_z = (vals - mean_v) / max(sd_v, 1e-9)
    detrended = observed_z - expected_z

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (9.6, 4.3))
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        apply_spss_frame(ax1, spec, grid_axis="both")
        apply_spss_frame(ax2, spec, grid_axis="both")

        pt_color = spec.single_fill if not theme_key.startswith("spss_classic") else "#FFFFFF"
        pt_edge = "#000000" if theme_key.startswith("spss") else spec.single_fill

        ax1.scatter(vals, expected_z, s=26, facecolor=pt_color, edgecolor=pt_edge, linewidth=0.85, zorder=4)
        line_x = np.array([vals[0], vals[-1]])
        line_y = (line_x - mean_v) / max(sd_v, 1e-9)
        ax1.plot(line_x, line_y, color="#000000", linewidth=1.2, zorder=3)
        ax1.set_title(opts.custom_title or f"Normal Q-Q Plot of {var_label}", pad=8)
        ax1.set_xlabel(opts.custom_xlabel or f"Observed Value ({var_label})")
        ax1.set_ylabel(opts.custom_ylabel or "Expected Normal")

        ax2.scatter(vals, detrended, s=26, facecolor=pt_color, edgecolor=pt_edge, linewidth=0.85, zorder=4)
        ax2.axhline(0.0, color="#000000", linewidth=1.1, zorder=3)
        ax2.set_title(f"Detrended Normal Q-Q Plot of {var_label}", pad=8)
        ax2.set_xlabel(f"Observed Value ({var_label})")
        ax2.set_ylabel("Dev from Normal")
        fig.subplots_adjust(wspace=0.28)

        return render_figure_to_artifact(
            fig,
            chart_id=f"qq_{col}",
            title=opts.custom_title or f"正态 Q-Q 诊断图 - {var_label}",
            chart_type="qq_plot",
            caption_apa=f"Normal Q-Q and detrended Q-Q diagnostic plots for {var_label} (N = {n}).",
            note_apa="Expected normal scores computed via Blom's proportional estimation formula.",
            spss_syntax=syntax_qq_plot(col),
            dpi=opts.dpi,
        )


def plot_categorical_bar(
    df: pd.DataFrame,
    col: str,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
    as_percent: bool = True,
) -> ChartArtifact:
    """绘制分类变量频数/百分比柱状图，自动映射 SPSS 值标签。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    var_label = meta_obj.display_var(col)

    s = df[col].dropna()
    counts_s = s.value_counts()
    try:
        ordered_keys = sorted(counts_s.index.tolist(), key=lambda x: float(x))
    except (TypeError, ValueError):
        ordered_keys = counts_s.index.tolist()

    labels = [meta_obj.display_val(col, k) for k in ordered_keys]
    counts = [int(counts_s[k]) for k in ordered_keys]
    total = max(sum(counts), 1)
    y_vals = [c / total * 100.0 if as_percent else float(c) for c in counts]

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (6.8, 4.5))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        x = np.arange(len(labels))
        bars = ax.bar(
            x,
            y_vals,
            width=0.56,
            color=spec.single_fill,
            edgecolor=spec.single_edge,
            linewidth=0.8,
            zorder=3,
        )
        for idx, b in enumerate(bars):
            if opts.show_data_labels or True:
                txt = f"{y_vals[idx]:.1f}% ({counts[idx]})" if as_percent else f"{counts[idx]}"
                draw_value_label(ax, b.get_x() + b.get_width() / 2.0, b.get_height(), txt, spec)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, max(y_vals + [1.0]) * 1.2)
        ax.set_title(opts.custom_title or f"分类分布柱状图：{var_label}", pad=10)
        ax.set_xlabel(opts.custom_xlabel or var_label)
        ax.set_ylabel(opts.custom_ylabel or ("Percent (%)" if as_percent else "Count (频数)"))

        return render_figure_to_artifact(
            fig,
            chart_id=f"catbar_{col}",
            title=opts.custom_title or f"分类柱状图 - {var_label}",
            chart_type="categorical_bar",
            caption_apa=f"Frequency distribution bar chart of {var_label} (N = {total}).",
            note_apa="Percentages reflect valid cases excluding missing values.",
            spss_syntax=syntax_categorical_bar(col),
            dpi=opts.dpi,
        )


def plot_categorical_pie(
    df: pd.DataFrame,
    col: str,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 SPSS 经典多分类饼图（带百分比标注与值标签图例）。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    var_label = meta_obj.display_var(col)

    counts_s = df[col].dropna().value_counts()
    labels = [meta_obj.display_val(col, k) for k in counts_s.index.tolist()]
    counts = counts_s.values.astype(int)

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (6.8, 4.8))
        ax = fig.add_subplot(111)
        ax.set_facecolor(spec.outer_bg)

        colors = [spec.palette[i % len(spec.palette)] for i in range(len(labels))]
        wedges, _, autotexts = ax.pie(
            counts,
            labels=None,
            autopct="%1.1f%%",
            startangle=90,
            counterclock=False,
            colors=colors,
            wedgeprops=dict(edgecolor="#000000", linewidth=0.8),
            pctdistance=0.68,
        )
        for at in autotexts:
            at.set_fontsize(8.5)
            at.set_color("#111111")
            if spec.value_box:
                at.set_bbox(dict(boxstyle="square,pad=0.15", facecolor="#FFFFFF", edgecolor="#000000", linewidth=0.5))

        ax.legend(
            wedges,
            [f"{lbl} (n={cnt})" for lbl, cnt in zip(labels, counts)],
            title=var_label,
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            frameon=True,
            edgecolor="#CCCCCC",
        )
        ax.set_title(opts.custom_title or f"构成比饼图：{var_label}", pad=10)

        return render_figure_to_artifact(
            fig,
            chart_id=f"pie_{col}",
            title=opts.custom_title or f"饼图 - {var_label}",
            chart_type="pie",
            caption_apa=f"Proportional pie chart of {var_label} (N = {int(counts.sum())}).",
            note_apa="Values denote category percentages and sample counts.",
            spss_syntax=syntax_pie(col),
            dpi=opts.dpi,
        )


def plot_likert_stacked(
    df: pd.DataFrame,
    items: Sequence[str],
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 Likert 量表各题项 100% 水平堆叠分布图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    subset = df[list(items)].apply(pd.to_numeric, errors="coerce")
    unique_scores = sorted(pd.unique(subset.values.ravel()).tolist())
    levels = [int(round(v)) if float(v).is_integer() else v for v in unique_scores if not pd.isna(v)]
    if not levels:
        levels = [1, 2, 3, 4, 5]

    pct_matrix = np.zeros((len(items), len(levels)), dtype=float)
    for r_i, col in enumerate(items):
        valid = subset[col].dropna()
        tot = max(len(valid), 1)
        for c_i, lv in enumerate(levels):
            pct_matrix[r_i, c_i] = float((valid == lv).sum()) / tot * 100.0

    with theme_rc_context(theme_key) as spec:
        h = max(4.2, 1.8 + 0.45 * len(items))
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (8.2, h))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="x")

        y_pos = np.arange(len(items))
        left = np.zeros(len(items))
        # 从柔和冷色/暖色渐变或主题调色盘抽取
        likert_palette = (
            ["#D73027", "#FC8D59", "#FEE090", "#91BFDB", "#4575B4"]
            if len(levels) == 5 and theme_key in ("apa_color", "spss_modern")
            else ([spec.palette[i % len(spec.palette)] for i in range(len(levels))])
        )
        if theme_key == "apa_gray":
            grays = np.linspace(0.25, 0.88, len(levels))
            likert_palette = [f"{g:.2f}" for g in grays]

        for c_i, lv in enumerate(levels):
            widths = pct_matrix[:, c_i]
            bars = ax.barh(
                y_pos,
                widths,
                left=left,
                height=0.62,
                color=likert_palette[c_i],
                edgecolor="#000000",
                linewidth=0.6,
                label=f"Score {lv}",
                zorder=3,
            )
            for r_i, b in enumerate(bars):
                w = b.get_width()
                if w >= 8.0:
                    ax.text(
                        b.get_x() + w / 2.0,
                        b.get_y() + b.get_height() / 2.0,
                        f"{w:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        color="#111111" if theme_key != "apa_gray" or c_i > 1 else "#FFFFFF",
                        zorder=5,
                    )
            left += widths

        ax.set_yticks(y_pos)
        ax.set_yticklabels([meta_obj.display_var(c) for c in items])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(opts.custom_title or "Likert 量表题目作答分布图 (100% Stacked)", pad=10)
        ax.set_xlabel(opts.custom_xlabel or "Percentage (%)")
        ax.legend(ncol=min(len(levels), 7), loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True)

        return render_figure_to_artifact(
            fig,
            chart_id="likert_stacked",
            title=opts.custom_title or "Likert 量表题目分布图",
            chart_type="likert_stacked",
            caption_apa=f"Response percentage distribution across {len(items)} Likert items.",
            note_apa="Bars sum to 100% of valid responses per item.",
            spss_syntax=syntax_likert_stacked(items),
            dpi=opts.dpi,
        )
