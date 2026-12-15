"""相关、线性/Logistic回归、PROCESS中介/调节/Johnson-Neyman、与高级多元(PCA/聚类/SEM/Bootstrap)图表生成器。"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from scipy import stats

from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from visualization.models import ChartArtifact, ChartOptions, render_figure_to_artifact
from visualization.spss_syntax import (
    syntax_correlation,
    syntax_efa_scree,
    syntax_linear_regression,
    syntax_logistic_regression,
)
from visualization.themes import (
    apply_spss_frame,
    create_themed_figure,
    draw_spss_stats_panel,
    p_to_stars,
    theme_rc_context,
)


def plot_correlation_charts(
    df: pd.DataFrame,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成相关分析双图：下三角星号相关热力图 + SPSS 散点图矩阵 (SPLOM)。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    corr_df = result.get_table("correlation_matrix")
    p_df = result.get_table("p_values")
    md = result.to_dict()["metadata"]
    vars_list = [str(v) for v in md.get("variables", corr_df.columns.tolist())]
    method = str(md.get("method", "pearson"))
    labels = [meta_obj.display_var(v) for v in vars_list]
    syntax = syntax_correlation(vars_list, method=method)

    r_mat = corr_df.values.astype(float)
    p_mat = p_df.values.astype(float)
    p_cnt = len(vars_list)
    artifacts: List[ChartArtifact] = []

    # 1. 下三角星号相关矩阵热力图
    with theme_rc_context(theme_key) as spec:
        sz = max(5.6, 2.2 + 0.88 * p_cnt)
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (sz + 0.8, sz))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="none")

        mask = np.triu(np.ones_like(r_mat, dtype=bool), k=1)
        masked_r = np.ma.masked_where(mask, r_mat)
        cmap = "Greys" if theme_key == "apa_gray" else "RdBu_r"
        vmin, vmax = (0.0, 1.0) if theme_key == "apa_gray" else (-1.0, 1.0)
        disp = np.ma.masked_where(mask, np.abs(r_mat)) if theme_key == "apa_gray" else masked_r
        im = ax.imshow(disp, cmap=cmap, vmin=vmin, vmax=vmax)

        for i in range(p_cnt):
            for j in range(p_cnt):
                if j > i:
                    continue
                rv = r_mat[i, j]
                pv = p_mat[i, j]
                stars = "" if i == j else p_to_stars(pv)
                stars = "" if stars == "ns" else stars
                txt = "1.00" if i == j else f"{rv:.2f}{stars}"
                txt_c = "#FFFFFF" if (abs(rv) > 0.62 and (theme_key != "apa_gray" or abs(rv) > 0.55)) else "#111111"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold" if stars else "normal", color=txt_c)

        ax.set_xticks(np.arange(p_cnt))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticks(np.arange(p_cnt))
        ax.set_yticklabels(labels)
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.04)
        ax.set_title(opts.custom_title or f"{method.capitalize()} 相关系数矩阵 (* p<.05, ** p<.01, *** p<.001)", pad=10)

        artifacts.append(
            render_figure_to_artifact(
                fig,
                chart_id="corr_heatmap",
                title=opts.custom_title or "相关矩阵热力图",
                chart_type="correlation_heatmap",
                caption_apa=f"Lower-triangle {method.capitalize()} correlation heatmap across {p_cnt} variables.",
                note_apa="* p < .05, ** p < .01, *** p < .001 (two-tailed).",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # 2. SPSS 散点图矩阵 (最多前 6 个变量，保证排版清晰)
    splom_vars = vars_list[:6]
    if len(splom_vars) >= 2:
        clean_sub = df[splom_vars].apply(pd.to_numeric, errors="coerce").dropna()
        m_v = len(splom_vars)
        with theme_rc_context(theme_key) as spec:
            side = max(5.8, 1.45 * m_v)
            fig2, _ = create_themed_figure(theme_key, figsize=(side, side))
            axes = fig2.subplots(m_v, m_v)
            pt_c = spec.single_fill if not theme_key.startswith("spss_classic") else "#FFFFFF"
            pt_edge = "#000000" if theme_key.startswith("spss") else spec.single_fill

            for i in range(m_v):
                for j in range(m_v):
                    ax_c = axes[i, j]
                    apply_spss_frame(ax_c, spec, grid_axis="none")
                    v_i = clean_sub[splom_vars[i]].values.astype(float)
                    v_j = clean_sub[splom_vars[j]].values.astype(float)
                    if i == j:
                        ax_c.hist(v_i, bins=10, color=spec.single_fill, edgecolor="#000000", linewidth=0.5)
                    else:
                        ax_c.scatter(v_j, v_i, s=11, facecolor=pt_c, edgecolor=pt_edge, linewidth=0.55, alpha=0.8)
                        if len(v_j) >= 2 and np.std(v_j) > 1e-9:
                            sl, ic = np.polyfit(v_j, v_i, 1)
                            xs = np.linspace(float(np.min(v_j)), float(np.max(v_j)), 20)
                            ax_c.plot(xs, sl * xs + ic, color="#DC2626" if theme_key != "apa_gray" else "#000000", linewidth=1.0)
                    if i == m_v - 1:
                        ax_c.set_xlabel(meta_obj.display_var(splom_vars[j]), fontsize=7.8)
                    else:
                        ax_c.set_xticklabels([])
                    if j == 0:
                        ax_c.set_ylabel(meta_obj.display_var(splom_vars[i]), fontsize=7.8)
                    else:
                        ax_c.set_yticklabels([])
                    ax_c.tick_params(labelsize=6.5)

            fig2.suptitle("SPSS 散点图矩阵 (Scatterplot Matrix)", fontsize=11.5, fontweight="bold", y=0.99)
            fig2.subplots_adjust(wspace=0.14, hspace=0.14)
            artifacts.append(
                render_figure_to_artifact(
                    fig2,
                    chart_id="corr_splom",
                    title="SPSS 散点图矩阵 (SPLOM)",
                    chart_type="scatterplot_matrix",
                    caption_apa=f"Scatterplot matrix with diagonal histograms and linear trend lines ({len(clean_sub)} cases).",
                    note_apa="Diagonal panels display univariate distributions.",
                    spss_syntax=syntax,
                    dpi=opts.dpi,
                )
            )

    return artifacts


def plot_linear_regression_diagnostics(
    df: pd.DataFrame,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成 SPSS 线性回归标准三件套诊断图（ZRESID 直方图、正态 P-P 图、*ZRESID vs *ZPRED）与标准化 Beta 森林图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    dep = str(md.get("dependent_var", ""))
    indeps = [str(x) for x in md.get("independent_vars", [])]
    dep_lbl = meta_obj.display_var(dep)
    syntax = syntax_linear_regression(dep, indeps)

    sub = df[[dep] + indeps].apply(pd.to_numeric, errors="coerce").dropna()
    y = sub[dep].values.astype(float)
    X_mat = np.column_stack([np.ones(len(sub)), sub[indeps].values.astype(float)])
    beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
    y_pred = X_mat @ beta
    resid = y - y_pred
    zpred = (y_pred - np.mean(y_pred)) / max(float(np.std(y_pred, ddof=1)), 1e-9)
    zresid = (resid - np.mean(resid)) / max(float(np.std(resid, ddof=1)), 1e-9)
    n = len(sub)

    artifacts: List[ChartArtifact] = []

    # 1. Regression Standardized Residual Histogram
    with theme_rc_context(theme_key) as spec:
        fig1, _ = create_themed_figure(theme_key, figsize=(7.5, 4.5))
        gs = fig1.add_gridspec(1, 2, width_ratios=[4.3, 1.18], wspace=0.05)
        ax1 = fig1.add_subplot(gs[0, 0])
        ax1_s = fig1.add_subplot(gs[0, 1])
        apply_spss_frame(ax1, spec, grid_axis="y")

        counts, edges, _ = ax1.hist(zresid, bins=min(18, max(8, n // 10)), color=spec.single_fill, edgecolor="#000000", linewidth=0.75, zorder=3)
        bw = float(edges[1] - edges[0])
        xg = np.linspace(float(edges[0]), float(edges[-1]), 200)
        yg = stats.norm.pdf(xg, 0.0, 1.0) * n * bw
        ax1.plot(xg, yg, color="#000000" if theme_key.startswith("spss") else "#B91C1C", linewidth=1.6, zorder=4)
        ax1.set_title(f"Histogram - Dependent Variable: {dep_lbl}", pad=10)
        ax1.set_xlabel("Regression Standardized Residual")
        ax1.set_ylabel("Frequency")
        draw_spss_stats_panel(ax1_s, [f"Mean = {np.mean(zresid):.2f}", f"Std. Dev. = {np.std(zresid, ddof=1):.3f}", f"N = {n}"], spec)
        artifacts.append(
            render_figure_to_artifact(
                fig1,
                chart_id="reg_zresid_hist",
                title="回归标准化残差直方图",
                chart_type="regression_residual_histogram",
                caption_apa=f"Histogram of regression standardized residuals for {dep_lbl} (N = {n}).",
                note_apa="Solid curve denotes standard normal density.",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # 2. Normal P-P Plot of Regression Standardized Residual
    with theme_rc_context(theme_key) as spec:
        fig2, _ = create_themed_figure(theme_key, figsize=(6.2, 5.2))
        ax2 = fig2.add_subplot(111)
        apply_spss_frame(ax2, spec, grid_axis="both")
        sorted_zr = np.sort(zresid)
        obs_cum = stats.norm.cdf(sorted_zr)
        exp_cum = (np.arange(1, n + 1) - 0.5) / n
        ax2.plot([0, 1], [0, 1], color="#000000", linewidth=1.1, zorder=3)
        ax2.scatter(
            exp_cum,
            obs_cum,
            s=22,
            facecolor="#FFFFFF" if theme_key == "spss_classic" else spec.single_fill,
            edgecolor="#000000",
            linewidth=0.75,
            zorder=4,
        )
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_title(f"Normal P-P Plot of Regression Standardized Residual\nDependent Variable: {dep_lbl}", pad=8)
        ax2.set_xlabel("Expected Cum Prob")
        ax2.set_ylabel("Observed Cum Prob")
        artifacts.append(
            render_figure_to_artifact(
                fig2,
                chart_id="reg_pp_plot",
                title="回归标准化残差正态 P-P 图",
                chart_type="normal_pp_plot",
                caption_apa=f"Normal P-P plot of regression standardized residuals predicting {dep_lbl}.",
                note_apa="Points closely aligned to the diagonal indicate residual normality.",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # 3. Scatterplot: *ZRESID vs *ZPRED
    with theme_rc_context(theme_key) as spec:
        fig3, _ = create_themed_figure(theme_key, figsize=(6.8, 4.8))
        ax3 = fig3.add_subplot(111)
        apply_spss_frame(ax3, spec, grid_axis="both")
        ax3.axhline(0.0, color="#000000", linestyle="--", linewidth=1.0, zorder=2)
        ax3.axvline(0.0, color="#9CA3AF", linestyle=":", linewidth=0.9, zorder=2)
        ax3.scatter(
            zpred,
            zresid,
            s=26,
            facecolor="#FFFFFF" if theme_key == "spss_classic" else spec.single_fill,
            edgecolor="#000000",
            linewidth=0.75,
            zorder=4,
        )
        ax3.set_title(f"Scatterplot - Dependent Variable: {dep_lbl}", pad=10)
        ax3.set_xlabel("Regression Standardized Predicted Value (*ZPRED)")
        ax3.set_ylabel("Regression Standardized Residual (*ZRESID)")
        artifacts.append(
            render_figure_to_artifact(
                fig3,
                chart_id="reg_zresid_zpred",
                title="回归残差方差齐性散点图 (*ZRESID vs *ZPRED)",
                chart_type="residual_vs_predicted",
                caption_apa=f"Standardized residuals (*ZRESID) plotted against standardized predicted values (*ZPRED) for {dep_lbl}.",
                note_apa="Random scatter around zero supports homoscedasticity and linearity.",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # 4. 标准化回归系数 Beta 森林图
    coeff_df = result.get_table("coefficients")
    pred_df = coeff_df[coeff_df["Variable"] != "(Intercept)"].copy()
    if not pred_df.empty:
        with theme_rc_context(theme_key) as spec:
            fig4, _ = create_themed_figure(theme_key, figsize=(7.0, max(3.8, 1.8 + 0.55 * len(pred_df))))
            ax4 = fig4.add_subplot(111)
            apply_spss_frame(ax4, spec, grid_axis="x")
            ax4.axvline(0.0, color="#DC2626" if theme_key != "apa_gray" else "#000000", linestyle="--", linewidth=1.1)

            y_pos = np.arange(len(pred_df))
            b_vals = pred_df["Unstandardized B"].values.astype(float)
            lo_vals = pred_df["95% CI Lower"].values.astype(float)
            hi_vals = pred_df["95% CI Upper"].values.astype(float)
            p_vals = pred_df["p-value"].values.astype(float)
            v_labels = [meta_obj.display_var(v) for v in pred_df["Variable"].astype(str)]

            for idx, (yv, bv, lv, hv, pv) in enumerate(zip(y_pos, b_vals, lo_vals, hi_vals, p_vals)):
                sig_c = spec.single_fill if (pv < 0.05) else "#94A3B8"
                ax4.errorbar(
                    bv,
                    yv,
                    xerr=[[max(0.0, bv - lv)], [max(0.0, hv - bv)]],
                    fmt="o",
                    color=sig_c,
                    ecolor="#111111",
                    elinewidth=1.4,
                    capsize=5,
                    markersize=7.0,
                    markeredgecolor="#000000",
                    zorder=4,
                )
                ax4.text(hv + 0.02 * max(1.0, float(np.max(np.abs(hi_vals)))), yv, f"B={bv:.2f}{p_to_stars(pv) if pv < 0.05 else ''}", va="center", fontsize=8.3)

            ax4.set_yticks(y_pos)
            ax4.set_yticklabels(v_labels)
            ax4.invert_yaxis()
            ax4.set_title(f"回归预测系数及 95% 置信区间森林图 ({dep_lbl})", pad=10)
            ax4.set_xlabel("Unstandardized B (95% CI)")
            artifacts.append(
                render_figure_to_artifact(
                    fig4,
                    chart_id="reg_forest",
                    title="回归系数森林图 (95% CI)",
                    chart_type="coefficient_forest",
                    caption_apa=f"Forest plot of unstandardized regression coefficients predicting {dep_lbl} with 95% confidence intervals.",
                    note_apa="Vertical dashed line indicates null effect (B = 0).",
                    spss_syntax=syntax,
                    dpi=opts.dpi,
                )
            )

    return artifacts


def plot_logistic_charts(
    df: pd.DataFrame,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成二项 Logistic 回归 SPSS ROC 曲线图与优势比 (Odds Ratio) 森林图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    dep = str(md.get("dependent_var", ""))
    indeps = [str(x) for x in md.get("independent_vars", [])]
    coeff_df = result.get_table("coefficients")
    syntax = syntax_logistic_regression(dep, indeps)

    sub = df[[dep] + indeps].apply(pd.to_numeric, errors="coerce").dropna()
    y_raw = sub[dep].values.astype(float)
    uniq = np.unique(y_raw)
    y_bin = np.where(y_raw == uniq[0], 0.0, 1.0)
    betas = coeff_df["B"].values.astype(float)
    X_mat = np.column_stack([np.ones(len(sub)), sub[indeps].values.astype(float)])
    logits = np.clip(X_mat @ betas, -25.0, 25.0)
    probs = 1.0 / (1.0 + np.exp(-logits))

    # 计算 ROC 点集与 AUC (Mann-Whitney / 梯形法则)
    order = np.argsort(-probs)
    y_sorted = y_bin[order]
    n_pos = max(float(np.sum(y_bin == 1.0)), 1.0)
    n_neg = max(float(np.sum(y_bin == 0.0)), 1.0)
    tps = np.concatenate([[0.0], np.cumsum(y_sorted)]) / n_pos
    fps = np.concatenate([[0.0], np.cumsum(1.0 - y_sorted)]) / n_neg
    auc_val = float(np.trapezoid(tps, fps)) if hasattr(np, "trapezoid") else float(np.trapz(tps, fps))

    artifacts: List[ChartArtifact] = []
    with theme_rc_context(theme_key) as spec:
        fig1, _ = create_themed_figure(theme_key, figsize=(6.2, 5.4))
        ax1 = fig1.add_subplot(111)
        apply_spss_frame(ax1, spec, grid_axis="both")
        ax1.plot([0, 1], [0, 1], color="#6B7280", linestyle="--", linewidth=1.1, label="Reference Line")
        ax1.step(fps, tps, where="post", color=spec.line_primary if not theme_key.startswith("spss_classic") else "#282A73", linewidth=2.0, label=f"Predicted Probability (AUC = {auc_val:.3f})")
        ax1.set_xlim(0.0, 1.0)
        ax1.set_ylim(0.0, 1.02)
        ax1.set_title(f"ROC Curve - {meta_obj.display_var(dep)} (AUC = {auc_val:.3f})", pad=10)
        ax1.set_xlabel("1 - Specificity")
        ax1.set_ylabel("Sensitivity")
        ax1.legend(loc="lower right", frameon=True)
        artifacts.append(
            render_figure_to_artifact(
                fig1,
                chart_id="logistic_roc",
                title=f"Logistic 回归 ROC 曲线 (AUC = {auc_val:.3f})",
                chart_type="roc_curve",
                caption_apa=f"Receiver operating characteristic (ROC) curve for logistic model predicting {meta_obj.display_var(dep)} (AUC = {auc_val:.3f}).",
                note_apa="Diagonal dashed line represents random classification (AUC = .50).",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # Odds Ratio Forest Plot
    pred_df = coeff_df[coeff_df["Variable"] != "(Intercept)"].copy()
    if not pred_df.empty:
        with theme_rc_context(theme_key) as spec:
            fig2, _ = create_themed_figure(theme_key, figsize=(7.0, max(3.8, 1.8 + 0.55 * len(pred_df))))
            ax2 = fig2.add_subplot(111)
            apply_spss_frame(ax2, spec, grid_axis="x")
            ax2.axvline(1.0, color="#DC2626" if theme_key != "apa_gray" else "#000000", linestyle="--", linewidth=1.1)
            y_pos = np.arange(len(pred_df))
            ors = pred_df["Odds Ratio (OR)"].values.astype(float)
            lo = pred_df["OR 95% CI Lower"].values.astype(float)
            hi = pred_df["OR 95% CI Upper"].values.astype(float)
            p_vals = pred_df["p-value"].values.astype(float)
            ax2.errorbar(
                ors,
                y_pos,
                xerr=[np.maximum(0.0, ors - lo), np.maximum(0.0, hi - ors)],
                fmt="s",
                color=spec.single_fill,
                ecolor="#111111",
                elinewidth=1.4,
                capsize=5,
                markersize=6.5,
                markeredgecolor="#000000",
                zorder=4,
            )
            for idx, (yv, ov, hv, pv) in enumerate(zip(y_pos, ors, hi, p_vals)):
                ax2.text(hv * 1.05, yv, f"OR={ov:.2f}{p_to_stars(pv) if pv < 0.05 else ''}", va="center", fontsize=8.3)
            ax2.set_xscale("log")
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([meta_obj.display_var(v) for v in pred_df["Variable"].astype(str)])
            ax2.invert_yaxis()
            ax2.set_title("Logistic 回归优势比 (Odds Ratio, 95% CI) 森林图", pad=10)
            ax2.set_xlabel("Odds Ratio (Log Scale, 95% CI)")
            artifacts.append(
                render_figure_to_artifact(
                    fig2,
                    chart_id="logistic_or_forest",
                    title="Logistic Odds Ratio 森林图",
                    chart_type="or_forest",
                    caption_apa=f"Odds ratios with 95% confidence intervals predicting {meta_obj.display_var(dep)}.",
                    note_apa="Vertical dashed line at OR = 1.0 indicates no effect.",
                    spss_syntax=syntax,
                    dpi=opts.dpi,
                )
            )
    return artifacts


def _draw_path_box(ax: Any, cx: float, cy: float, w: float, h: float, text: str, bg: str) -> None:
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=bg,
        edgecolor="#111827",
        linewidth=1.5,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#111827", zorder=5)


def _draw_arrow(
    ax: Any,
    start: Tuple[float, float],
    end: Tuple[float, float],
    label: str,
    label_pos: Tuple[float, float],
    color: str = "#111827",
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=7,head_width=4.2",
        linewidth=1.7,
        linestyle=ls,
        color=color,
        zorder=3,
    )
    ax.add_patch(arr)
    ax.text(
        label_pos[0],
        label_pos[1],
        label,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.7),
        zorder=6,
    )


def plot_mediation_diagram(
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 Hayes PROCESS Model 4 中介效应学术路径图（含 a, b, c, c' 与 Bootstrap 95% CI）。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    iv, m_v, dv = str(md["iv"]), str(md["mediator"]), str(md["dv"])
    paths_df = result.get_table("path_coefficients")
    summary_df = result.get_table("summary")

    a_r = paths_df.iloc[0]
    b_r = paths_df.iloc[1]
    cp_r = paths_df.iloc[2]
    c_r = paths_df.iloc[3]
    ind_r = summary_df.iloc[2]

    def _fmt_path(name: str, row: pd.Series) -> str:
        bv, pv = float(row["B"]), float(row["p"])
        st_str = p_to_stars(pv) if pv < 0.05 else "(ns)"
        return f"{name} = {bv:.3f} {st_str}"

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (8.6, 5.1))
        ax = fig.add_subplot(111)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_axis_off()

        box_bg = "#F8FAFC" if theme_key == "apa_gray" else ("#EFF6FF" if theme_key in ("spss_modern", "apa_color") else "#FEFCE8")
        _draw_path_box(ax, 0.17, 0.28, 0.24, 0.14, f"{meta_obj.display_var(iv)}\n(X)", box_bg)
        _draw_path_box(ax, 0.50, 0.76, 0.26, 0.14, f"{meta_obj.display_var(m_v)}\n(M)", box_bg)
        _draw_path_box(ax, 0.83, 0.28, 0.24, 0.14, f"{meta_obj.display_var(dv)}\n(Y)", box_bg)

        _draw_arrow(ax, (0.24, 0.36), (0.43, 0.69), _fmt_path("a", a_r), (0.29, 0.56))
        _draw_arrow(ax, (0.57, 0.69), (0.76, 0.36), _fmt_path("b", b_r), (0.71, 0.56))
        cp_ls = "--" if float(cp_r["p"]) >= 0.05 else "-"
        cp_txt = _fmt_path("c'", cp_r)
        c_txt = _fmt_path("Total c", c_r)
        _draw_arrow(ax, (0.30, 0.28), (0.70, 0.28), f"{cp_txt}\n({c_txt})", (0.50, 0.28), ls=cp_ls)

        ab = float(ind_r["Coefficient"])
        ll = float(ind_r["95% LLCI"])
        ul = float(ind_r["95% ULCI"])
        ratio = float(ind_r["Ratio (%)"])
        sig_txt = "显著 (CI 不含 0)" if (ll > 0 or ul < 0) else "不显著 (CI 含 0)"
        ax.text(
            0.50,
            0.09,
            f"Indirect Effect (a × b) = {ab:.4f}, Boot 95% CI [{ll:.4f}, {ul:.4f}]  |  Mediation Ratio = {ratio:.1f}%  |  {sig_txt}",
            ha="center",
            va="center",
            fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#64748B", linewidth=0.9),
        )
        ax.set_title(opts.custom_title or "Hayes PROCESS Model 4 中介效应路径模型图", pad=6)

        return render_figure_to_artifact(
            fig,
            chart_id=f"process_m4_{iv}_{m_v}_{dv}",
            title=opts.custom_title or "PROCESS Model 4 中介路径图",
            chart_type="mediation_path",
            caption_apa=f"Mediation model path diagram (PROCESS Model 4) linking {meta_obj.display_var(iv)} to {meta_obj.display_var(dv)} through {meta_obj.display_var(m_v)}.",
            note_apa=f"Unstandardized path coefficients shown; * p < .05, ** p < .01, *** p < .001. Indirect ab = {ab:.4f}, 95% Bootstrap CI [{ll:.4f}, {ul:.4f}].",
            spss_syntax=f"* Hayes PROCESS Model 4 (SPSS PROCESS Macro 语法).\nPROCESS y={dv} /x={iv} /m={m_v} /model=4 /boot={md.get('n_boot', 5000)} /seed=42.",
            dpi=opts.dpi,
        )


def plot_moderation_charts(
    df: pd.DataFrame,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成 Hayes PROCESS Model 1 双图：简单斜率交互图 (-1 SD / Mean / +1 SD) 与 Johnson-Neyman 显著性区间图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    iv, dv, w_v = str(md["iv"]), str(md["dv"]), str(md["moderator"])
    iv_lbl, dv_lbl, w_lbl = meta_obj.display_var(iv), meta_obj.display_var(dv), meta_obj.display_var(w_v)
    x_mean = float(md.get("x_mean", df[iv].mean()))
    x_sd = float(md.get("x_sd", df[iv].std()))
    w_mean = float(md.get("w_mean", df[w_v].mean()))
    w_sd = float(md.get("w_sd", df[w_v].std()))
    b0 = float(md.get("b0", 0.0))
    b1 = float(md.get("b1", 0.0))
    b2 = float(md.get("b2", 0.0))
    b3 = float(md.get("interaction_b", 0.0))
    slopes_df = result.get_table("simple_slopes")
    proc_syn = f"* Hayes PROCESS Model 1 (SPSS PROCESS Macro 语法).\nPROCESS y={dv} /x={iv} /w={w_v} /model=1 /center=1 /jn=1 /plot=1."

    artifacts: List[ChartArtifact] = []

    # 1. Simple Slopes Plot
    with theme_rc_context(theme_key) as spec:
        fig1, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.2, 4.9))
        ax1 = fig1.add_subplot(111)
        apply_spss_frame(ax1, spec, grid_axis="y")

        x_grid = np.array([x_mean - x_sd, x_mean, x_mean + x_sd])
        xc_grid = x_grid - x_mean
        levels = [
            (f"Low {w_lbl} (-1 SD)", -w_sd, 0),
            (f"Mean {w_lbl} (M)", 0.0, 1),
            (f"High {w_lbl} (+1 SD)", w_sd, 2),
        ]
        for lbl, wc, idx_l in levels:
            y_line = b0 + b1 * xc_grid + b2 * wc + b3 * (xc_grid * wc)
            slope_val = float(slopes_df.iloc[idx_l]["Simple Slope (Effect of X)"])
            p_val = float(slopes_df.iloc[idx_l]["p-value"])
            c = spec.palette[idx_l % len(spec.palette)]
            ls = spec.dashes[idx_l % len(spec.dashes)]
            mk = spec.markers[idx_l % len(spec.markers)]
            ax1.plot(
                x_grid,
                y_line,
                color=c if theme_key != "apa_gray" else "#111111",
                linestyle=ls,
                linewidth=2.0,
                marker=mk,
                markersize=6.2,
                label=f"{lbl}: b={slope_val:.3f}{p_to_stars(p_val) if p_val < 0.05 else '(ns)'}",
                zorder=4,
            )

        ax1.set_xticks(x_grid)
        ax1.set_xticklabels([f"-1 SD\n({x_grid[0]:.2f})", f"Mean\n({x_grid[1]:.2f})", f"+1 SD\n({x_grid[2]:.2f})"])
        ax1.set_title(opts.custom_title or f"调节效应简单斜率图：{iv_lbl} × {w_lbl} → {dv_lbl}", pad=10)
        ax1.set_xlabel(iv_lbl)
        ax1.set_ylabel(f"Predicted {dv_lbl}")
        ax1.legend(loc="best", frameon=True)
        artifacts.append(
            render_figure_to_artifact(
                fig1,
                chart_id=f"process_m1_slopes_{iv}_{w_v}",
                title=opts.custom_title or "调节效应简单斜率图",
                chart_type="simple_slopes",
                caption_apa=f"Simple slopes of {iv_lbl} predicting {dv_lbl} at -1 SD, Mean, and +1 SD of moderator {w_lbl}.",
                note_apa=f"Interaction b = {b3:.4f}, p = {float(md.get('interaction_p', 1.0)):.4f}, ΔR² = {float(md.get('delta_r2', 0.0)):.4f}.",
                spss_syntax=proc_syn,
                dpi=opts.dpi,
            )
        )

    # 2. Johnson-Neyman Significance Region Plot
    if "jn_curve" in result._tables:
        jn_df = result.get_table("jn_curve")
        jn_roots = [float(r) for r in md.get("jn_roots", [])]
        with theme_rc_context(theme_key) as spec:
            fig2, _ = create_themed_figure(theme_key, figsize=(7.4, 4.8))
            ax2 = fig2.add_subplot(111)
            apply_spss_frame(ax2, spec, grid_axis="y")

            wg = jn_df["W"].values.astype(float)
            eff = jn_df["Effect"].values.astype(float)
            ll = jn_df["LLCI"].values.astype(float)
            ul = jn_df["ULCI"].values.astype(float)
            sig_mask = jn_df["Significant"].values.astype(bool)

            ax2.axhline(0.0, color="#111111", linestyle="--", linewidth=1.1, zorder=2)
            # 精确对齐 J-N 临界根的高亮显著区域
            in_bounds_roots = sorted([r for r in jn_roots if wg[0] < r < wg[-1]])
            pts = [float(wg[0])] + in_bounds_roots + [float(wg[-1])]
            first_sig_label = True
            for x_a, x_b in zip(pts[:-1], pts[1:]):
                mid_w = (x_a + x_b) / 2.0
                nearest_idx = int(np.argmin(np.abs(wg - mid_w)))
                if bool(sig_mask[nearest_idx]):
                    ax2.axvspan(
                        x_a,
                        x_b,
                        color="#10B981" if theme_key != "apa_gray" else "#D1D5DB",
                        alpha=0.14,
                        label="Significant Region (p < .05)" if first_sig_label else None,
                        zorder=1,
                    )
                    first_sig_label = False
            ax2.fill_between(wg, ll, ul, color=spec.single_fill if theme_key != "apa_gray" else "#BFBFBF", alpha=0.28, label="95% Confidence Band", zorder=3)
            ax2.plot(wg, eff, color="#111827", linewidth=2.0, label="Conditional Effect of X on Y", zorder=4)

            for root in in_bounds_roots:
                ax2.axvline(root, color="#DC2626" if theme_key != "apa_gray" else "#000000", linestyle=":", linewidth=1.5, zorder=5)
                ax2.text(root, float(np.max(ul)) * 0.92, f" J-N = {root:.2f}", color="#DC2626" if theme_key != "apa_gray" else "#000000", fontsize=8.6, fontweight="bold", zorder=6)

            ax2.set_title(f"Johnson-Neyman 调节效应显著区间图 (Moderator: {w_lbl})", pad=10)
            ax2.set_xlabel(f"Moderator: {w_lbl} (Raw Scale)")
            ax2.set_ylabel(f"Conditional Effect of {iv_lbl} on {dv_lbl}")
            ax2.legend(loc="best", frameon=True)
            artifacts.append(
                render_figure_to_artifact(
                    fig2,
                    chart_id=f"process_m1_jn_{iv}_{w_v}",
                    title="Johnson-Neyman 显著区间图",
                    chart_type="johnson_neyman",
                    caption_apa=f"Johnson-Neyman plot of conditional effect of {iv_lbl} on {dv_lbl} across values of {w_lbl}.",
                    note_apa="Shaded region denotes values of moderator where 95% CI excludes zero.",
                    spss_syntax=proc_syn,
                    dpi=opts.dpi,
                )
            )

    return artifacts


def plot_moderated_mediation_charts(
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成 Hayes PROCESS Model 7 / 14 有调节的中介路径图与条件间接效应曲线图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    m_num = int(md.get("model_number", 7))
    iv, m_v, w_v, dv = str(md["iv"]), str(md["mediator"]), str(md["moderator"]), str(md["dv"])
    paths_df = result.get_table("path_coefficients")
    imm = float(md.get("imm", 0.0))
    imm_ci = md.get("imm_ci", [0.0, 0.0])
    syn = f"* Hayes PROCESS Model {m_num}.\nPROCESS y={dv} /x={iv} /m={m_v} /w={w_v} /model={m_num} /boot={md.get('n_boot', 2000)}."

    artifacts: List[ChartArtifact] = []
    with theme_rc_context(theme_key) as spec:
        fig1, _ = create_themed_figure(theme_key, figsize=(8.8, 5.2))
        ax = fig1.add_subplot(111)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_axis_off()
        bg = "#F8FAFC" if theme_key == "apa_gray" else "#EFF6FF"

        _draw_path_box(ax, 0.16, 0.28, 0.22, 0.13, f"{meta_obj.display_var(iv)}\n(X)", bg)
        _draw_path_box(ax, 0.50, 0.78, 0.24, 0.13, f"{meta_obj.display_var(m_v)}\n(M)", bg)
        _draw_path_box(ax, 0.84, 0.28, 0.22, 0.13, f"{meta_obj.display_var(dv)}\n(Y)", bg)
        _draw_path_box(ax, 0.50 if m_num == 7 else 0.78, 0.52 if m_num == 7 else 0.78, 0.20, 0.11, f"{meta_obj.display_var(w_v)}\n(W)", "#FEF3C7" if theme_key != "apa_gray" else "#E5E7EB")

        if m_num == 7:
            a1, a3, b1, cp = paths_df.iloc[0], paths_df.iloc[2], paths_df.iloc[3], paths_df.iloc[4]
            _draw_arrow(ax, (0.23, 0.35), (0.42, 0.71), f"a1={a1['B']:.3f}", (0.27, 0.57))
            _draw_arrow(ax, (0.45, 0.53), (0.33, 0.54), f"a3(X*W)={a3['B']:.3f}{p_to_stars(a3['p']) if a3['p']<0.05 else ''}", (0.45, 0.61), color="#B91C1C")
            _draw_arrow(ax, (0.58, 0.71), (0.77, 0.35), f"b={b1['B']:.3f}{p_to_stars(b1['p']) if b1['p']<0.05 else ''}", (0.72, 0.56))
            _draw_arrow(ax, (0.28, 0.28), (0.72, 0.28), f"c′={cp['B']:.3f}", (0.50, 0.28), ls="--" if cp["p"] >= 0.05 else "-")
        else:
            a1, b1, b3, cp = paths_df.iloc[0], paths_df.iloc[1], paths_df.iloc[3], paths_df.iloc[4]
            _draw_arrow(ax, (0.23, 0.35), (0.42, 0.71), f"a={a1['B']:.3f}{p_to_stars(a1['p']) if a1['p']<0.05 else ''}", (0.28, 0.56))
            _draw_arrow(ax, (0.58, 0.71), (0.77, 0.35), f"b1={b1['B']:.3f}", (0.71, 0.54))
            _draw_arrow(ax, (0.74, 0.72), (0.68, 0.55), f"b3(M*W)={b3['B']:.3f}{p_to_stars(b3['p']) if b3['p']<0.05 else ''}", (0.81, 0.62), color="#B91C1C")
            _draw_arrow(ax, (0.28, 0.28), (0.72, 0.28), f"c′={cp['B']:.3f}", (0.50, 0.28), ls="--" if cp["p"] >= 0.05 else "-")

        ax.text(
            0.50,
            0.09,
            f"Index of Moderated Mediation (IMM) = {imm:.4f}, Boot 95% CI [{imm_ci[0]:.4f}, {imm_ci[1]:.4f}]",
            ha="center",
            va="center",
            fontsize=9.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#64748B"),
        )
        ax.set_title(opts.custom_title or f"Hayes PROCESS Model {m_num} 有调节的中介路径模型图", pad=6)
        artifacts.append(
            render_figure_to_artifact(
                fig1,
                chart_id=f"process_m{m_num}_path",
                title=f"PROCESS Model {m_num} 有调节的中介路径图",
                chart_type="moderated_mediation_path",
                caption_apa=f"Moderated mediation path diagram (Hayes PROCESS Model {m_num}).",
                note_apa=f"IMM = {imm:.4f}, 95% Bootstrap CI [{imm_ci[0]:.4f}, {imm_ci[1]:.4f}].",
                spss_syntax=syn,
                dpi=opts.dpi,
            )
        )

    if "conditional_indirect_curve" in result._tables:
        c_df = result.get_table("conditional_indirect_curve")
        with theme_rc_context(theme_key) as spec:
            fig2, _ = create_themed_figure(theme_key, figsize=(7.2, 4.6))
            ax2 = fig2.add_subplot(111)
            apply_spss_frame(ax2, spec, grid_axis="y")
            wg = c_df["W"].values.astype(float)
            eff = c_df["Indirect Effect"].values.astype(float)
            ll = c_df["LLCI"].values.astype(float)
            ul = c_df["ULCI"].values.astype(float)
            ax2.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
            ax2.fill_between(wg, ll, ul, color=spec.single_fill if theme_key != "apa_gray" else "#BFBFBF", alpha=0.28, label="95% CI Band")
            ax2.plot(wg, eff, color="#111827", linewidth=2.0, label="Conditional Indirect Effect")
            ax2.set_title(f"条件间接效应随调节变量 {meta_obj.display_var(w_v)} 变化曲线", pad=10)
            ax2.set_xlabel(meta_obj.display_var(w_v))
            ax2.set_ylabel("Conditional Indirect Effect")
            ax2.legend(loc="best", frameon=True)
            artifacts.append(
                render_figure_to_artifact(
                    fig2,
                    chart_id=f"process_m{m_num}_cond_curve",
                    title="条件间接效应变化曲线图",
                    chart_type="conditional_indirect_curve",
                    caption_apa=f"Conditional indirect effect of {meta_obj.display_var(iv)} on {meta_obj.display_var(dv)} via {meta_obj.display_var(m_v)} across {meta_obj.display_var(w_v)}.",
                    note_apa="Shaded band indicates 95% confidence region.",
                    spss_syntax=syn,
                    dpi=opts.dpi,
                )
            )
    return artifacts


def plot_advanced_charts(
    df: pd.DataFrame,
    result: AnalysisResult,
    cols: Sequence[str],
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """生成 PCA、K-Means 聚类、CFA/SEM 结构路径图与 Bootstrap 抽样分布图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    method = str(md.get("method", ""))
    artifacts: List[ChartArtifact] = []

    if method == "pca":
        var_df = result.get_table("variance_explained")
        load_df = result.get_table("component_loadings")
        comps = np.arange(1, len(var_df) + 1)
        eigs = var_df["Eigenvalue"].values.astype(float)
        with theme_rc_context(theme_key) as spec:
            fig, _ = create_themed_figure(theme_key, figsize=(7.0, 4.5))
            ax = fig.add_subplot(111)
            apply_spss_frame(ax, spec, grid_axis="y")
            ax.plot(comps, eigs, "-o", color="#000000" if theme_key == "spss_classic" else spec.single_fill, markersize=6, markerfacecolor="#FFFFFF" if theme_key == "spss_classic" else spec.single_fill, markeredgecolor="#000000")
            ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
            ax.set_xticks(comps)
            ax.set_title("PCA 主成分碎石图 (Scree Plot)", pad=10)
            ax.set_xlabel("Component Number")
            ax.set_ylabel("Eigenvalue")
            artifacts.append(
                render_figure_to_artifact(
                    fig,
                    chart_id="pca_scree",
                    title="PCA 碎石图",
                    chart_type="pca_scree",
                    caption_apa="Principal component analysis scree plot.",
                    note_apa="Dashed horizontal line marks eigenvalue = 1.0.",
                    spss_syntax=syntax_efa_scree(cols, n_factors=int(md.get("n_components", 2)), rotate=False),
                    dpi=opts.dpi,
                )
            )
        if "PC1" in load_df.columns and "PC2" in load_df.columns:
            with theme_rc_context(theme_key) as spec:
                fig2, _ = create_themed_figure(theme_key, figsize=(6.2, 5.4))
                ax2 = fig2.add_subplot(111)
                apply_spss_frame(ax2, spec, grid_axis="both")
                ax2.axhline(0, color="#9CA3AF", linestyle="--", linewidth=0.9)
                ax2.axvline(0, color="#9CA3AF", linestyle="--", linewidth=0.9)
                for _, row in load_df.iterrows():
                    xv, yv = float(row["PC1"]), float(row["PC2"])
                    ax2.arrow(0, 0, xv, yv, head_width=0.04, head_length=0.04, fc=spec.single_fill, ec="#000000", length_includes_head=True)
                    ax2.text(xv * 1.08, yv * 1.08, meta_obj.display_var(str(row["Variable"])), fontsize=8.5, ha="center")
                ax2.set_xlim(-1.15, 1.15)
                ax2.set_ylim(-1.15, 1.15)
                ax2.set_title("PCA 主成分载荷双标图 (Loading Biplot)", pad=10)
                ax2.set_xlabel("PC1")
                ax2.set_ylabel("PC2")
                artifacts.append(
                    render_figure_to_artifact(
                        fig2,
                        chart_id="pca_biplot",
                        title="PCA 主成分载荷投影图",
                        chart_type="pca_biplot",
                        caption_apa="Principal component loading plot on PC1 and PC2.",
                        note_apa="Vectors indicate variable loadings on first two components.",
                        spss_syntax=syntax_efa_scree(cols, n_factors=2, rotate=False),
                        dpi=opts.dpi,
                    )
                )

    elif method == "kmeans":
        centers_df = result.get_table("cluster_centers")
        var_cols = [c for c in centers_df.columns if c not in ("Cluster", "Size (N)")]
        with theme_rc_context(theme_key) as spec:
            fig, _ = create_themed_figure(theme_key, figsize=(7.6, 4.7))
            ax = fig.add_subplot(111)
            apply_spss_frame(ax, spec, grid_axis="y")
            x = np.arange(len(var_cols))
            for idx, row in centers_df.iterrows():
                vals = [float(row[c]) for c in var_cols]
                ax.plot(
                    x,
                    vals,
                    marker=spec.markers[idx % len(spec.markers)],
                    color=spec.palette[idx % len(spec.palette)],
                    linewidth=1.9,
                    markersize=6.5,
                    label=f"{row['Cluster']} (N={int(row['Size (N)'])})",
                )
            ax.set_xticks(x)
            ax.set_xticklabels([meta_obj.display_var(c) for c in var_cols], rotation=20, ha="right")
            ax.set_title("K-Means 聚类中心特征轮廓图 (Cluster Profile)", pad=10)
            ax.set_ylabel("Cluster Center Value")
            ax.legend(loc="best", frameon=True)
            artifacts.append(
                render_figure_to_artifact(
                    fig,
                    chart_id="kmeans_profile",
                    title="K-Means 聚类中心轮廓图",
                    chart_type="cluster_profile",
                    caption_apa="Cluster center profile plot across clustering variables.",
                    note_apa="Lines denote final cluster centroids.",
                    spss_syntax=f"QUICK CLUSTER {' '.join(cols)}\n  /CRITERIA=CLUSTER({int(md.get('n_clusters', 3))}) MXITER(50)\n  /PRINT CLUSTER.",
                    dpi=opts.dpi,
                )
            )

    elif method == "sem_fit":
        fit_df = result.get_table("fit_indices")
        cfi = float(fit_df.loc[0, "CFI"])
        tli = float(fit_df.loc[0, "TLI"])
        rmsea = float(fit_df.loc[0, "RMSEA"])
        chi2_df = float(fit_df.loc[0, "Chi2/df"])
        clean_df = df[list(cols)].apply(pd.to_numeric, errors="coerce").dropna()
        corr = clean_df.corr().values
        evals, evecs = np.linalg.eigh(corr)
        top_idx = int(np.argmax(evals))
        loadings = np.abs(evecs[:, top_idx] * np.sqrt(max(float(evals[top_idx]), 0.0)))

        with theme_rc_context(theme_key) as spec:
            h = max(4.8, 1.2 + 0.55 * len(cols))
            fig, _ = create_themed_figure(theme_key, figsize=(8.4, h))
            ax = fig.add_subplot(111)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_axis_off()

            ell = Ellipse((0.22, 0.52), 0.24, 0.18, facecolor="#EFF6FF" if theme_key != "apa_gray" else "#F3F4F6", edgecolor="#111827", linewidth=1.6, zorder=4)
            ax.add_patch(ell)
            ax.text(0.22, 0.52, "Latent\nFactor", ha="center", va="center", fontsize=10, fontweight="bold", zorder=5)

            ys = np.linspace(0.84, 0.20, len(cols))
            for idx_c, (col_n, y_c, ld) in enumerate(zip(cols, ys, loadings)):
                _draw_path_box(ax, 0.68, float(y_c), 0.22, 0.085, meta_obj.display_var(col_n), "#FFFFFF")
                _draw_arrow(ax, (0.33, 0.52), (0.57, float(y_c)), f"{ld:.2f}", (0.46, 0.52 * 0.4 + float(y_c) * 0.6))
                err_v = max(0.0, 1.0 - ld ** 2)
                ax.text(0.86, float(y_c), f"e{idx_c+1}={err_v:.2f}", va="center", fontsize=8.2, color="#475569")

            ax.text(
                0.50,
                0.06,
                f"Model Fit: χ²/df = {chi2_df:.2f}  |  CFI = {cfi:.3f}  |  TLI = {tli:.3f}  |  RMSEA = {rmsea:.3f}",
                ha="center",
                va="center",
                fontsize=9.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#64748B"),
            )
            ax.set_title("CFA / SEM 测量模型标准化路径图", pad=8)
            artifacts.append(
                render_figure_to_artifact(
                    fig,
                    chart_id="sem_measurement_path",
                    title="CFA/SEM 测量模型路径图",
                    chart_type="sem_path",
                    caption_apa="Measurement model path diagram with standardized factor loadings and fit indices.",
                    note_apa=f"χ²/df = {chi2_df:.2f}, CFI = {cfi:.3f}, TLI = {tli:.3f}, RMSEA = {rmsea:.3f}.",
                    spss_syntax="* Amos / SPSS CFA Measurement Specification.",
                    dpi=opts.dpi,
                )
            )

    elif method == "bootstrap":
        boot_df = result.get_table("bootstrap_estimates")
        first_v = str(boot_df.loc[0, "Variable"])
        vals = pd.to_numeric(df[first_v], errors="coerce").dropna().values.astype(float)
        n_iter = int(md.get("iterations", 1000))
        rng = np.random.default_rng(42)
        boot_means = np.array([np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n_iter)])
        ci_lo = float(boot_df.loc[0, "CI Lower"])
        ci_hi = float(boot_df.loc[0, "CI Upper"])
        with theme_rc_context(theme_key) as spec:
            fig, _ = create_themed_figure(theme_key, figsize=(7.2, 4.5))
            ax = fig.add_subplot(111)
            apply_spss_frame(ax, spec, grid_axis="y")
            ax.hist(boot_means, bins=24, color=spec.single_fill, edgecolor="#000000", linewidth=0.7, zorder=3)
            ax.axvline(ci_lo, color="#DC2626" if theme_key != "apa_gray" else "#000000", linestyle="--", linewidth=1.4, label=f"95% CI [{ci_lo:.2f}, {ci_hi:.2f}]")
            ax.axvline(ci_hi, color="#DC2626" if theme_key != "apa_gray" else "#000000", linestyle="--", linewidth=1.4)
            ax.axvline(float(np.mean(vals)), color="#111111", linewidth=1.6, label=f"Original Mean = {np.mean(vals):.2f}")
            ax.set_title(f"Bootstrap 自助抽样均值分布图 ({meta_obj.display_var(first_v)}, B={n_iter})", pad=10)
            ax.set_xlabel("Bootstrap Resampled Mean")
            ax.set_ylabel("Frequency")
            ax.legend(loc="best", frameon=True)
            artifacts.append(
                render_figure_to_artifact(
                    fig,
                    chart_id="bootstrap_dist",
                    title="Bootstrap 抽样分布图",
                    chart_type="bootstrap_histogram",
                    caption_apa=f"Bootstrap sampling distribution of the mean for {meta_obj.display_var(first_v)} ({n_iter} resamples).",
                    note_apa="Dashed lines indicate 95% percentile bootstrap confidence interval.",
                    spss_syntax=f"BOOTSTRAP /SAMPLING METHOD=SIMPLE /VARIABLES INPUT={first_v} /CRITERIA CILEVEL=95 NSAMPLES={n_iter}.",
                    dpi=opts.dpi,
                )
            )

    return artifacts
