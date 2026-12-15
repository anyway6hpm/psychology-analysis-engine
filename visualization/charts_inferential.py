"""推断统计与组间差异图表生成器（SPSS 误差棒图、均值图、云雨/箱线对比、双因素轮廓交互图、ANCOVA 协变量斜率图、交叉列联簇状柱图）。"""

from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from visualization.charts_descriptive import plot_spss_boxplot
from visualization.models import ChartArtifact, ChartOptions, render_figure_to_artifact
from visualization.spss_syntax import (
    syntax_ancova,
    syntax_anova_oneway,
    syntax_anova_twoway,
    syntax_crosstab,
    syntax_nonparametric,
    syntax_ttest_independent,
    syntax_ttest_paired,
)
from visualization.themes import (
    apply_spss_frame,
    create_themed_figure,
    draw_significance_brackets,
    draw_value_label,
    p_to_stars,
    theme_rc_context,
)


def _compute_error(vals: np.ndarray, error_bar: str) -> float:
    n = len(vals)
    if n <= 1 or error_bar == "none":
        return 0.0
    sd = float(np.std(vals, ddof=1))
    se = sd / np.sqrt(n)
    if error_bar == "sd1":
        return sd
    if error_bar == "se1":
        return se
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * se


def _error_label(error_bar: str) -> str:
    return {
        "ci95": "95% CI",
        "se1": "±1 SE",
        "sd1": "±1 SD",
        "none": "No Error Bars",
    }.get(error_bar, "95% CI")


def plot_group_comparison(
    df: pd.DataFrame,
    dv: str,
    group_var: str,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """为独立样本 t 检验、单因素 ANOVA 与非参数检验生成 SPSS 误差棒图、均值图及分组箱线图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    dv_label = meta_obj.display_var(dv)
    g_label = meta_obj.display_var(group_var)
    test_type = result.to_dict()["metadata"].get("test_type", "anova_oneway")

    sub = df[[dv, group_var]].copy()
    sub[dv] = pd.to_numeric(sub[dv], errors="coerce")
    sub = sub.dropna()

    try:
        raw_groups = sorted(sub[group_var].unique().tolist(), key=lambda x: float(x))
    except (TypeError, ValueError):
        raw_groups = sorted(sub[group_var].unique().tolist(), key=lambda x: str(x))

    g_names = [meta_obj.display_val(group_var, g) for g in raw_groups]
    samples = [sub[sub[group_var] == g][dv].values.astype(float) for g in raw_groups]
    means = [float(np.mean(s)) for s in samples]
    errs = [_compute_error(s, opts.error_bar) for s in samples]

    # 两两显著性（Welch t + Holm 校正近似展示括号）
    pair_p: List[Tuple[float, float, float]] = []
    if opts.show_sig_stars and len(samples) >= 2:
        raw_p = []
        idx_pairs = list(combinations(range(len(samples)), 2))
        for i, j in idx_pairs:
            if len(samples[i]) >= 2 and len(samples[j]) >= 2:
                _, pv = stats.ttest_ind(samples[i], samples[j], equal_var=False)
                raw_p.append(float(pv))
            else:
                raw_p.append(1.0)
        m_tests = max(len(raw_p), 1)
        for (i, j), pv in zip(idx_pairs, raw_p):
            adj_p = min(1.0, pv * m_tests) if len(samples) > 2 else pv
            pair_p.append((float(i), float(j), adj_p))

    if test_type == "ttest_independent":
        g1_c = raw_groups[0] if len(raw_groups) >= 1 else 1
        g2_c = raw_groups[1] if len(raw_groups) >= 2 else 2
        syntax = syntax_ttest_independent(dv, group_var, g1_c, g2_c)
    elif test_type == "nonparametric":
        syntax = syntax_nonparametric(dv, group_var=group_var)
    else:
        syntax = syntax_anova_oneway(dv, group_var)

    artifacts: List[ChartArtifact] = []

    # 1. SPSS 误差棒图 / APA 柱状误差棒+散点图
    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (max(6.4, 2.8 + 1.35 * len(g_names)), 4.8))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        x = np.arange(len(g_names), dtype=float)
        if theme_key.startswith("spss"):
            # SPSS 原生 Simple Error Bar 样式：空心圆点 + 黑色工字形误差线
            if opts.error_bar != "none":
                ax.errorbar(
                    x,
                    means,
                    yerr=errs,
                    fmt="o",
                    color="#000000",
                    ecolor="#000000",
                    elinewidth=1.25,
                    capsize=7,
                    capthick=1.15,
                    markersize=6.5,
                    markerfacecolor="#FFFFFF" if theme_key == "spss_classic" else spec.single_fill,
                    markeredgecolor="#000000",
                    markeredgewidth=1.1,
                    zorder=4,
                    label=f"Mean ({_error_label(opts.error_bar)})",
                )
            else:
                ax.plot(x, means, "o", markersize=7, markerfacecolor=spec.single_fill, markeredgecolor="#000000")
        else:
            # APA 7th 学术风：分组柱图/散点 + 误差棒
            colors = [spec.palette[i % len(spec.palette)] for i in range(len(g_names))]
            bars = ax.bar(
                x,
                means,
                width=0.50,
                color=colors,
                edgecolor="#000000",
                linewidth=0.85,
                alpha=0.88,
                zorder=3,
            )
            if opts.error_bar != "none":
                ax.errorbar(
                    x,
                    means,
                    yerr=errs,
                    fmt="none",
                    ecolor="#111111",
                    elinewidth=1.3,
                    capsize=6,
                    zorder=5,
                )
            rng = np.random.default_rng(42)
            for idx_g, s_arr in enumerate(samples):
                jit = rng.uniform(-0.12, 0.12, size=len(s_arr))
                ax.scatter(
                    np.full_like(s_arr, x[idx_g]) + jit,
                    s_arr,
                    s=16,
                    color="#1F2937",
                    alpha=0.35,
                    zorder=4,
                )

        if opts.show_data_labels:
            for xi, m_v, e_v in zip(x, means, errs):
                draw_value_label(ax, xi, m_v + e_v, f"M={m_v:.2f}", spec, dy_points=5.0)

        top_pts = [m + e for m, e in zip(means, errs)]
        if not theme_key.startswith("spss"):
            top_pts.extend([float(np.max(s)) for s in samples if len(s)])
        y_low_pts = [m - e for m, e in zip(means, errs)]
        if not theme_key.startswith("spss"):
            y_low_pts.extend([float(np.min(s)) for s in samples if len(s)])
        y_hi = max(top_pts + [1.0])
        y_lo = min(y_low_pts + ([0.0] if not theme_key.startswith("spss") else y_low_pts))
        y_span = max(y_hi - y_lo, 1.0)

        final_top = draw_significance_brackets(ax, pair_p, y_hi, y_span, show_ns=False)
        ax.set_xlim(-0.55, len(g_names) - 0.45)
        ax.set_ylim(y_lo - y_span * 0.12, final_top + y_span * 0.08)
        ax.set_xticks(x)
        ax.set_xticklabels(g_names)
        ax.set_title(opts.custom_title or f"组间均值与误差棒对比：{dv_label} × {g_label}", pad=10)
        ax.set_xlabel(opts.custom_xlabel or g_label)
        ax.set_ylabel(opts.custom_ylabel or f"{dv_label} ({_error_label(opts.error_bar)})")

        artifacts.append(
            render_figure_to_artifact(
                fig,
                chart_id=f"errorbar_{dv}_{group_var}",
                title=opts.custom_title or f"误差棒图 - {dv_label} by {g_label}",
                chart_type="errorbar",
                caption_apa=f"Group means and {_error_label(opts.error_bar)} for {dv_label} across {g_label}.",
                note_apa=f"Error bars represent {_error_label(opts.error_bar)}. * p < .05, ** p < .01, *** p < .001 (Bonferroni/Holm adjusted for >2 groups).",
                spss_syntax=syntax,
                dpi=opts.dpi,
            )
        )

    # 2. 若组数 >= 3（ANOVA）或常规组间对比，再附带 SPSS 均值折线图 / 分组箱线图
    if len(g_names) >= 3 and test_type == "anova_oneway":
        with theme_rc_context(theme_key) as spec:
            fig2, _ = create_themed_figure(theme_key, figsize=(6.8, 4.4))
            ax2 = fig2.add_subplot(111)
            apply_spss_frame(ax2, spec, grid_axis="y")
            x = np.arange(len(g_names), dtype=float)
            ax2.plot(
                x,
                means,
                color=spec.line_primary if not theme_key.startswith("spss_classic") else "#000000",
                linewidth=1.6,
                marker="o",
                markersize=6.5,
                markerfacecolor="#FFFFFF" if theme_key == "spss_classic" else spec.single_fill,
                markeredgecolor="#000000",
                zorder=4,
            )
            for xi, mv in zip(x, means):
                draw_value_label(ax2, xi, mv, f"{mv:.2f}", spec, dy_points=6.0)
            ax2.set_xticks(x)
            ax2.set_xticklabels(g_names)
            ax2.set_xlim(-0.4, len(g_names) - 0.6)
            span_m = max(max(means) - min(means), 0.5)
            ax2.set_ylim(min(means) - span_m * 0.35, max(means) + span_m * 0.35)
            ax2.set_title(f"Means Plot (均值折线图)：{dv_label} × {g_label}", pad=10)
            ax2.set_xlabel(g_label)
            ax2.set_ylabel(f"Mean of {dv_label}")
            artifacts.append(
                render_figure_to_artifact(
                    fig2,
                    chart_id=f"means_plot_{dv}_{group_var}",
                    title=f"SPSS 均值折线图 - {dv_label}",
                    chart_type="means_plot",
                    caption_apa=f"Means plot of {dv_label} across levels of {g_label}.",
                    note_apa="Values above markers show group arithmetic means.",
                    spss_syntax=syntax,
                    dpi=opts.dpi,
                )
            )
    else:
        artifacts.append(plot_spss_boxplot(df, dv, meta=meta_obj, options=opts, group_var=group_var))

    return artifacts


def plot_paired_comparison(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制配对样本前测-后测均值误差棒与被试个体连线轨迹图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    l1 = meta_obj.display_var(var1)
    l2 = meta_obj.display_var(var2)

    sub = df[[var1, var2]].apply(pd.to_numeric, errors="coerce").dropna()
    v1 = sub[var1].values.astype(float)
    v2 = sub[var2].values.astype(float)
    means = [float(np.mean(v1)), float(np.mean(v2))]
    errs = [_compute_error(v1, opts.error_bar), _compute_error(v2, opts.error_bar)]

    summary_df = result.get_table("summary")
    p_val = float(summary_df.loc[0, "p-value"]) if "p-value" in summary_df.columns else 1.0

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (6.4, 4.7))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        # 个体配对轨迹线（采样至多 80 条以保清晰）
        step_n = max(1, len(v1) // 80)
        for a_val, b_val in zip(v1[::step_n], v2[::step_n]):
            ax.plot([0, 1], [a_val, b_val], color="#94A3B8", alpha=0.28, linewidth=0.8, zorder=2)

        ax.errorbar(
            [0, 1],
            means,
            yerr=errs,
            fmt="-o",
            color="#000000" if theme_key == "spss_classic" else spec.single_fill,
            ecolor="#000000",
            elinewidth=1.4,
            capsize=7,
            linewidth=2.2,
            markersize=7.5,
            markerfacecolor=spec.single_fill,
            markeredgecolor="#000000",
            zorder=5,
        )
        draw_value_label(ax, 0, means[0] + errs[0], f"M={means[0]:.2f}", spec, dy_points=5)
        draw_value_label(ax, 1, means[1] + errs[1], f"M={means[1]:.2f}", spec, dy_points=5)

        y_hi = max(float(np.max(v1)), float(np.max(v2)), means[0] + errs[0], means[1] + errs[1])
        y_lo = min(float(np.min(v1)), float(np.min(v2)), means[0] - errs[0], means[1] - errs[1])
        span = max(y_hi - y_lo, 1.0)
        top = draw_significance_brackets(ax, [(0.0, 1.0, p_val)] if opts.show_sig_stars else [], y_hi, span, show_ns=True)

        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(y_lo - span * 0.1, top + span * 0.1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([l1, l2])
        ax.set_title(opts.custom_title or f"配对样本前后测对比：{l1} vs {l2}", pad=10)
        ax.set_ylabel(opts.custom_ylabel or "Score")

        return render_figure_to_artifact(
            fig,
            chart_id=f"paired_{var1}_{var2}",
            title=opts.custom_title or f"配对前后测轨迹图 - {l1} vs {l2}",
            chart_type="paired_plot",
            caption_apa=f"Paired comparison between {l1} and {l2} showing individual trajectories and group means ({_error_label(opts.error_bar)}).",
            note_apa=f"N = {len(sub)} pairs; significance = {p_to_stars(p_val)} (p = {p_val:.4f}).",
            spss_syntax=syntax_ttest_paired(var1, var2),
            dpi=opts.dpi,
        )


def plot_twoway_interaction(
    df: pd.DataFrame,
    dv: str,
    factor_a: str,
    factor_b: str,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 SPSS 双因素方差分析轮廓交互折线图 (UNIANOVA /PLOT=PROFILE)。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    dv_label = meta_obj.display_var(dv)
    fa_label = meta_obj.display_var(factor_a)
    fb_label = meta_obj.display_var(factor_b)

    sub = df[[dv, factor_a, factor_b]].copy()
    sub[dv] = pd.to_numeric(sub[dv], errors="coerce")
    sub = sub.dropna()

    def _sort_levels(vals: Sequence[object]) -> List[object]:
        try:
            return sorted(list(vals), key=lambda v: float(v))
        except (TypeError, ValueError):
            return sorted(list(vals), key=lambda v: str(v))

    levels_a = _sort_levels(sub[factor_a].unique())
    levels_b = _sort_levels(sub[factor_b].unique())
    x_labels = [meta_obj.display_val(factor_a, la) for la in levels_a]

    summary_df = result.get_table("summary")
    inter_row = summary_df[summary_df["Source"].astype(str).str.contains(r"\*", regex=True)]
    inter_p = float(inter_row.iloc[0]["p-value"]) if not inter_row.empty else float("nan")
    inter_f = float(inter_row.iloc[0]["Statistic (F)"]) if not inter_row.empty else float("nan")

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.4, 4.9))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        x_base = np.arange(len(levels_a), dtype=float)
        n_b = len(levels_b)
        dodge_step = 0.06
        all_tops, all_bots = [], []

        for b_i, lb in enumerate(levels_b):
            means_b, errs_b = [], []
            for la in levels_a:
                vals = sub[(sub[factor_a] == la) & (sub[factor_b] == lb)][dv].values.astype(float)
                m_v = float(np.mean(vals)) if len(vals) else float("nan")
                e_v = _compute_error(vals, opts.error_bar) if len(vals) > 1 else 0.0
                means_b.append(m_v)
                errs_b.append(e_v)
                if not np.isnan(m_v):
                    all_tops.append(m_v + e_v)
                    all_bots.append(m_v - e_v)

            offset = (b_i - (n_b - 1) / 2.0) * dodge_step
            x_cur = x_base + offset
            color = spec.palette[b_i % len(spec.palette)]
            if theme_key == "apa_gray":
                color = ["#111111", "#666666", "#999999"][b_i % 3]
            marker = spec.markers[b_i % len(spec.markers)]
            ls = spec.dashes[b_i % len(spec.dashes)] if theme_key == "apa_gray" else "-"

            ax.errorbar(
                x_cur,
                means_b,
                yerr=errs_b if opts.error_bar != "none" else None,
                label=meta_obj.display_val(factor_b, lb),
                color=color,
                linestyle=ls,
                linewidth=1.8,
                marker=marker,
                markersize=6.5,
                markeredgecolor="#000000",
                markerfacecolor=color,
                capsize=5,
                elinewidth=1.1,
                zorder=4,
            )
            if opts.show_data_labels:
                for xc, mc, ec in zip(x_cur, means_b, errs_b):
                    if not np.isnan(mc):
                        draw_value_label(ax, float(xc), mc + ec, f"{mc:.2f}", spec, dy_points=4)

        if all_tops and all_bots:
            span = max(max(all_tops) - min(all_bots), 0.5)
            ax.set_ylim(min(all_bots) - span * 0.16, max(all_tops) + span * 0.22)

        ax.set_xticks(x_base)
        ax.set_xticklabels(x_labels)
        ax.set_xlim(-0.45, len(levels_a) - 0.55)
        sub_p = f" (Interaction F = {inter_f:.2f}, p = {inter_p:.4f})" if not np.isnan(inter_p) else ""
        ax.set_title(opts.custom_title or f"双因素交互效应轮廓图：{dv_label}{sub_p}", pad=10)
        ax.set_xlabel(opts.custom_xlabel or fa_label)
        ax.set_ylabel(opts.custom_ylabel or f"Estimated Marginal Mean of {dv_label}")
        ax.legend(title=fb_label, loc="best", frameon=True)

        return render_figure_to_artifact(
            fig,
            chart_id=f"interaction_{dv}_{factor_a}_{factor_b}",
            title=opts.custom_title or f"交互轮廓折线图 - {factor_a} × {factor_b}",
            chart_type="interaction_profile",
            caption_apa=f"Estimated marginal means profile plot of {dv_label} by {fa_label} and {fb_label}.",
            note_apa=f"Error bars show {_error_label(opts.error_bar)}. Interaction F = {inter_f:.2f}, p = {inter_p:.4f}.",
            spss_syntax=syntax_anova_twoway(dv, factor_a, factor_b),
            dpi=opts.dpi,
        )


def plot_ancova_slopes(
    df: pd.DataFrame,
    dv: str,
    group_var: str,
    covariates: Sequence[str],
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 ANCOVA 协变量回归斜率分组散点图。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    cov = covariates[0]

    sub = df[[dv, group_var, cov]].copy()
    sub[dv] = pd.to_numeric(sub[dv], errors="coerce")
    sub[cov] = pd.to_numeric(sub[cov], errors="coerce")
    sub = sub.dropna()
    groups = sorted(sub[group_var].unique().tolist(), key=lambda x: str(x))

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.2, 4.8))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="both")

        for i, g in enumerate(groups):
            sub_g = sub[sub[group_var] == g]
            xg = sub_g[cov].values.astype(float)
            yg = sub_g[dv].values.astype(float)
            c = spec.palette[i % len(spec.palette)]
            mk = spec.markers[i % len(spec.markers)]
            g_lbl = meta_obj.display_val(group_var, g)
            ax.scatter(xg, yg, s=30, color=c, marker=mk, edgecolor="#000000", linewidth=0.5, alpha=0.78, label=g_lbl, zorder=3)
            if len(xg) >= 2 and np.std(xg) > 1e-9:
                slope, intercept = np.polyfit(xg, yg, 1)
                x_line = np.linspace(float(np.min(xg)), float(np.max(xg)), 40)
                ax.plot(x_line, slope * x_line + intercept, color=c, linewidth=1.8, zorder=4)

        ax.set_title(opts.custom_title or f"ANCOVA 协变量斜率分组图：{meta_obj.display_var(dv)} ~ {meta_obj.display_var(cov)}", pad=10)
        ax.set_xlabel(opts.custom_xlabel or meta_obj.display_var(cov))
        ax.set_ylabel(opts.custom_ylabel or meta_obj.display_var(dv))
        ax.legend(title=meta_obj.display_var(group_var), loc="best", frameon=True)

        return render_figure_to_artifact(
            fig,
            chart_id=f"ancova_{dv}_{group_var}",
            title=opts.custom_title or "ANCOVA 协变量回归斜率图",
            chart_type="ancova_slopes",
            caption_apa=f"Grouped scatterplot and regression lines of {meta_obj.display_var(dv)} on covariate {meta_obj.display_var(cov)} across {meta_obj.display_var(group_var)}.",
            note_apa="Parallel regression slopes support the ANCOVA homogeneity-of-regression assumption.",
            spss_syntax=syntax_ancova(dv, group_var, covariates),
            dpi=opts.dpi,
        )


def plot_crosstab_bars(
    df: pd.DataFrame,
    row_var: str,
    col_var: str,
    result: AnalysisResult,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """绘制 SPSS 交叉列联表簇状柱状图 (CROSSTABS /BARCHART)。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()

    sub = df[[row_var, col_var]].dropna()
    ct = pd.crosstab(sub[row_var], sub[col_var])
    row_keys = ct.index.tolist()
    col_keys = ct.columns.tolist()
    row_labels = [meta_obj.display_val(row_var, r) for r in row_keys]
    col_labels = [meta_obj.display_val(col_var, c) for c in col_keys]

    summary = result.get_table("summary")
    chi2_v = float(summary.loc[0, "Chi-Square"])
    p_v = float(summary.loc[0, "p-value"])
    v_v = float(summary.loc[0, "Cramer's V"])

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.4, 4.7))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        n_rows = len(row_keys)
        n_cols = len(col_keys)
        x = np.arange(n_rows, dtype=float)
        total_w = 0.72
        bar_w = total_w / max(n_cols, 1)

        for j, (ck, clbl) in enumerate(zip(col_keys, col_labels)):
            vals = ct[ck].values.astype(float)
            offset = (j - (n_cols - 1) / 2.0) * bar_w
            bars = ax.bar(
                x + offset,
                vals,
                width=bar_w * 0.92,
                label=clbl,
                color=spec.palette[j % len(spec.palette)],
                edgecolor="#000000",
                linewidth=0.75,
                hatch=spec.hatches[j % len(spec.hatches)],
                zorder=3,
            )
            if opts.show_data_labels or True:
                for b in bars:
                    h = b.get_height()
                    draw_value_label(ax, b.get_x() + b.get_width() / 2.0, h, f"{int(round(h))}", spec)

        ax.set_xticks(x)
        ax.set_xticklabels(row_labels)
        ax.set_ylim(0, float(ct.values.max()) * 1.22)
        ax.set_title(
            opts.custom_title or f"交叉列联簇状柱图：{meta_obj.display_var(row_var)} × {meta_obj.display_var(col_var)} (χ²={chi2_v:.2f}, p={p_v:.3f})",
            pad=10,
        )
        ax.set_xlabel(opts.custom_xlabel or meta_obj.display_var(row_var))
        ax.set_ylabel(opts.custom_ylabel or "Count (频数)")
        ax.legend(title=meta_obj.display_var(col_var), loc="best", frameon=True)

        return render_figure_to_artifact(
            fig,
            chart_id=f"crosstab_{row_var}_{col_var}",
            title=opts.custom_title or f"交叉列联簇状柱图 - {row_var} × {col_var}",
            chart_type="crosstab_bar",
            caption_apa=f"Clustered bar chart of {meta_obj.display_var(row_var)} by {meta_obj.display_var(col_var)}.",
            note_apa=f"Pearson chi-square = {chi2_v:.2f}, p = {p_v:.4f}, Cramer's V = {v_v:.3f}.",
            spss_syntax=syntax_crosstab(row_var, col_var),
            dpi=opts.dpi,
        )
