"""心理测量学图表生成器（信度 CITC 与删项 Alpha 诊断图、SPSS 碎石图+平行分析、EFA 旋转因子载荷图与热力图、Harman CMB）。"""

from typing import List, Optional

import numpy as np
import pandas as pd

from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from visualization.models import ChartArtifact, ChartOptions, render_figure_to_artifact
from visualization.spss_syntax import syntax_efa_scree, syntax_reliability
from visualization.themes import (
    apply_spss_frame,
    create_themed_figure,
    draw_value_label,
    theme_rc_context,
)


def plot_reliability_diagnostics(
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制信度逐项诊断双联图（CITC 校正题总相关 + 删除该项后的 Cronbach's Alpha）。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    summary_df = result.get_table("summary")
    item_df = result.get_table("item_statistics")
    alpha_total = float(summary_df.loc[0, "Cronbach Alpha"])
    items = item_df["Item"].astype(str).tolist()
    labels = [meta_obj.display_var(c) for c in items]
    citc = pd.to_numeric(item_df["CITC"], errors="coerce").fillna(0.0).values
    alpha_del = pd.to_numeric(item_df["Alpha if Deleted"], errors="coerce").fillna(alpha_total).values

    with theme_rc_context(theme_key) as spec:
        h = max(4.2, 1.8 + 0.42 * len(items))
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (10.4, h))
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        apply_spss_frame(ax1, spec, grid_axis="x")
        apply_spss_frame(ax2, spec, grid_axis="x")

        y = np.arange(len(items))
        bar_colors = [
            "#DC2626" if (v < 0.30 and theme_key != "apa_gray") else spec.single_fill
            for v in citc
        ]
        bars1 = ax1.barh(y, citc, height=0.58, color=bar_colors, edgecolor=spec.single_edge, linewidth=0.75, zorder=3)
        ax1.axvline(0.30, color="#B91C1C" if theme_key != "apa_gray" else "#000000", linestyle="--", linewidth=1.2, label="CITC = 0.30")
        for b, val in zip(bars1, citc):
            ax1.text(max(val, 0) + 0.02, b.get_y() + b.get_height() / 2.0, f"{val:.3f}", va="center", ha="left", fontsize=8.0)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels)
        ax1.invert_yaxis()
        ax1.set_xlim(min(0.0, float(np.min(citc)) - 0.1), max(1.05, float(np.max(citc)) + 0.16))
        ax1.set_title("校正题总相关 (CITC)", pad=8)
        ax1.set_xlabel("Corrected Item-Total Correlation")
        ax1.legend(loc="lower right", frameon=True)

        del_colors = [
            "#D97706" if (v > alpha_total + 1e-4 and theme_key != "apa_gray") else spec.boxplot_fill
            for v in alpha_del
        ]
        bars2 = ax2.barh(y, alpha_del, height=0.58, color=del_colors, edgecolor="#000000", linewidth=0.75, zorder=3)
        ax2.axvline(alpha_total, color="#000000", linestyle="--", linewidth=1.3, label=f"Total α = {alpha_total:.3f}")
        for b, val in zip(bars2, alpha_del):
            ax2.text(val + 0.008, b.get_y() + b.get_height() / 2.0, f"{val:.3f}", va="center", ha="left", fontsize=8.0)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels)
        ax2.invert_yaxis()
        min_a = min(float(np.min(alpha_del)), alpha_total)
        ax2.set_xlim(max(0.0, min_a - 0.12), min(1.06, max(float(np.max(alpha_del)), alpha_total) + 0.08))
        ax2.set_title("删除该项后的 Cronbach's α", pad=8)
        ax2.set_xlabel("Cronbach's Alpha if Item Deleted")
        ax2.legend(loc="lower right", frameon=True)

        fig.suptitle(opts.custom_title or f"量表信度诊断图 (Total α = {alpha_total:.3f})", fontsize=12, fontweight="bold", y=1.01)
        fig.subplots_adjust(wspace=0.35)

        return render_figure_to_artifact(
            fig,
            chart_id="reliability_diag",
            title=opts.custom_title or "信度逐项诊断图 (CITC & 删项 Alpha)",
            chart_type="reliability_diagnostics",
            caption_apa=f"Item-total correlation (CITC) and alpha-if-deleted diagnostics (overall α = {alpha_total:.3f}).",
            note_apa="Dashed lines mark the 0.30 CITC criterion (left) and overall Cronbach's alpha (right).",
            spss_syntax=syntax_reliability(items),
            dpi=opts.dpi,
        )


def plot_spss_scree(
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 SPSS 1:1 复刻碎石图 (Scree Plot) 并叠加 Horn 平行分析 95% 随机特征值线。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    scree_df = result.get_table("scree_plot_data")
    items = result.to_dict()["metadata"].get("items", [])

    comp_nums = scree_df["Factor Number"].values.astype(int)
    eigs = scree_df["Eigenvalue"].values.astype(float)
    has_pa = "Random Eigenvalue (95%)" in scree_df.columns
    pa_eigs = scree_df["Random Eigenvalue (95%)"].values.astype(float) if has_pa else None

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.2, 4.6))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        line_c = "#000000" if theme_key == "spss_classic" else spec.line_primary
        marker_face = "#FFFFFF" if theme_key == "spss_classic" else line_c
        ax.plot(
            comp_nums,
            eigs,
            color=line_c,
            linewidth=1.5,
            marker="o",
            markersize=6.0,
            markerfacecolor=marker_face,
            markeredgecolor="#000000",
            label="Actual Eigenvalue (实际特征值)",
            zorder=4,
        )

        if has_pa and pa_eigs is not None:
            pa_c = "#B91C1C" if theme_key != "apa_gray" else "#555555"
            ax.plot(
                comp_nums,
                pa_eigs,
                color=pa_c,
                linewidth=1.3,
                linestyle="--",
                marker="^",
                markersize=5.0,
                label="Parallel Analysis 95% (平行分析阈值)",
                zorder=3,
            )

        ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.1, label="Kaiser Criterion (Eigenvalue = 1)")

        if opts.show_data_labels:
            for cx, cy in zip(comp_nums, eigs):
                draw_value_label(ax, float(cx), float(cy), f"{cy:.2f}", spec)

        ax.set_xticks(comp_nums)
        ax.set_ylim(0, max(float(np.max(eigs)), 1.5) * 1.15)
        ax.set_title(opts.custom_title or "Scree Plot (EFA 碎石图与平行分析)", pad=10)
        ax.set_xlabel(opts.custom_xlabel or "Component Number (因子序号)")
        ax.set_ylabel(opts.custom_ylabel or "Eigenvalue (特征值)")
        ax.legend(loc="upper right", frameon=True)

        return render_figure_to_artifact(
            fig,
            chart_id="efa_scree",
            title=opts.custom_title or "EFA 碎石图 (Scree Plot)",
            chart_type="scree_plot",
            caption_apa="Scree plot of eigenvalues with Kaiser (1.0) and Horn's parallel analysis thresholds.",
            note_apa="Factors above both the eigenvalue = 1.0 criterion and the 95th-percentile random eigenvalue curve are retained.",
            spss_syntax=syntax_efa_scree(items),
            dpi=opts.dpi,
        )


def plot_efa_loadings(
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成 EFA 旋转因子载荷热力图与二维因子空间投影图 (Component Plot in Rotated Space)。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    load_df = result.get_table("factor_loadings")
    items = load_df["Item"].astype(str).tolist()
    labels = [meta_obj.display_var(c) for c in items]
    factor_cols = [c for c in load_df.columns if str(c).startswith("Factor ")]
    mat = load_df[factor_cols].values.astype(float)
    md = result.to_dict()["metadata"]
    n_factors = int(md.get("n_factors_extracted", len(factor_cols)))
    rotated = bool(md.get("rotated", True))
    syntax = syntax_efa_scree(md.get("items", items), n_factors=n_factors, rotate=rotated)

    artifacts: List[ChartArtifact] = []

    # 1. 因子载荷热力图
    with theme_rc_context(theme_key) as spec:
        h = max(4.2, 1.8 + 0.42 * len(items))
        w = max(5.8, 3.2 + 1.15 * len(factor_cols))
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (w, h))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="none")

        cmap = "Greys" if theme_key == "apa_gray" else "RdBu_r"
        vmin, vmax = (-1.0, 1.0) if theme_key != "apa_gray" else (0.0, 1.0)
        disp_mat = np.abs(mat) if theme_key == "apa_gray" else mat
        im = ax.imshow(disp_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                strong = abs(val) >= 0.40
                txt_c = "#FFFFFF" if (abs(val) > 0.62) else "#111111"
                ax.text(
                    c_i,
                    r_i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold" if strong else "normal",
                    color=txt_c,
                )

        ax.set_xticks(np.arange(len(factor_cols)))
        ax.set_xticklabels(factor_cols)
        ax.set_yticks(np.arange(len(items)))
        ax.set_yticklabels(labels)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
        ax.set_title(opts.custom_title or "探索性因子载荷矩阵热力图 (Factor Loadings)", pad=10)

        artifacts.append(
            render_figure_to_artifact(
                fig,
                chart_id="efa_loadings_heatmap",
                title=opts.custom_title or "因子载荷矩阵热力图",
                chart_type="factor_loadings_heatmap",
                caption_apa="Rotated factor loading matrix heatmap across extracted factors.",
                note_apa="Bold entries denote primary factor loadings with |loading| >= .40.",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # 2. 若至少提取 2 个因子，生成 SPSS 原生 Component Plot in Rotated Space
    if len(factor_cols) >= 2:
        with theme_rc_context(theme_key) as spec:
            fig2, _ = create_themed_figure(theme_key, figsize=(6.2, 5.6))
            ax2 = fig2.add_subplot(111)
            apply_spss_frame(ax2, spec, grid_axis="both")

            ax2.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.9)
            ax2.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.9)

            x_vals = mat[:, 0]
            y_vals = mat[:, 1]
            c_pt = spec.single_fill if theme_key != "spss_classic" else "#282A73"
            for i, (xv, yv, lbl) in enumerate(zip(x_vals, y_vals, labels)):
                ax2.plot([0, xv], [0, yv], color="#94A3B8", linewidth=0.9, zorder=2)
                ax2.scatter(xv, yv, s=48, color=c_pt, edgecolor="#000000", linewidth=0.8, zorder=4)
                ax2.annotate(
                    lbl,
                    xy=(xv, yv),
                    xytext=(5, 4 if i % 2 == 0 else -8),
                    textcoords="offset points",
                    fontsize=8.2,
                    color="#111111",
                )

            ax2.set_xlim(-1.12, 1.12)
            ax2.set_ylim(-1.12, 1.12)
            ax2.set_aspect("equal", adjustable="box")
            title_rot = "Component Plot in Rotated Space" if rotated else "Component Plot (Unrotated)"
            ax2.set_title(title_rot, pad=10)
            ax2.set_xlabel(factor_cols[0])
            ax2.set_ylabel(factor_cols[1])

            artifacts.append(
                render_figure_to_artifact(
                    fig2,
                    chart_id="efa_component_space",
                    title="因子空间投影图 (Component Plot)",
                    chart_type="component_plot",
                    caption_apa="Two-dimensional component plot of item loadings in factor space.",
                    note_apa="Vectors project from origin (0, 0) to item coordinates on Factor 1 and Factor 2.",
                    spss_syntax=syntax,
                    dpi=opts.dpi,
                )
            )

    return artifacts


def plot_harman_cmb(
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 Harman 单因子共同方法偏差检验方差占比诊断图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    var_df = result.get_table("variance_explained")
    items = result.to_dict()["metadata"].get("items", [])

    comps = var_df["Component"].astype(str).tolist()[:12]
    pcts = var_df["Variance Explained (%)"].values.astype(float)[:12]

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.6, 4.5))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        x = np.arange(len(comps))
        colors = [
            ("#DC2626" if pcts[0] >= 40.0 else spec.single_fill) if i == 0 else "#CBD5E1"
            for i in range(len(comps))
        ]
        if theme_key == "apa_gray":
            colors = ["#333333" if i == 0 else "#BFBFBF" for i in range(len(comps))]

        bars = ax.bar(x, pcts, width=0.58, color=colors, edgecolor="#000000", linewidth=0.75, zorder=3)
        ax.axhline(40.0, color="#DC2626" if theme_key != "apa_gray" else "#000000", linestyle="--", linewidth=1.3, label="40% CMB Threshold")

        draw_value_label(ax, bars[0].get_x() + bars[0].get_width() / 2.0, bars[0].get_height(), f"{pcts[0]:.1f}%", spec)

        ax.set_xticks(x)
        ax.set_xticklabels(comps, rotation=25, ha="right")
        ax.set_ylim(0, max(48.0, float(np.max(pcts)) * 1.18))
        ax.set_title(opts.custom_title or f"Harman 单因子共同方法偏差检验 (Factor 1 = {pcts[0]:.2f}%)", pad=10)
        ax.set_ylabel("Variance Explained (%)")
        ax.legend(loc="upper right", frameon=True)

        return render_figure_to_artifact(
            fig,
            chart_id="harman_cmb",
            title=opts.custom_title or "Harman 共同方法偏差方差图",
            chart_type="harman_cmb",
            caption_apa=f"Harman single-factor common method bias check (first unrotated factor = {pcts[0]:.2f}%).",
            note_apa="Dashed horizontal line marks the 40% critical threshold for common method bias.",
            spss_syntax=syntax_efa_scree(items, rotate=False),
            dpi=opts.dpi,
        )
