"""统一统计图表调度器、13 种模板 SPSS 图形构建器与多格式 ZIP 打包工具。"""

import io
import zipfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from visualization.charts_descriptive import (
    plot_categorical_bar,
    plot_categorical_pie,
    plot_likert_stacked,
    plot_spss_boxplot,
    plot_spss_histogram,
    plot_spss_qq,
)
from visualization.charts_inferential import (
    plot_ancova_slopes,
    plot_crosstab_bars,
    plot_group_comparison,
    plot_paired_comparison,
    plot_twoway_interaction,
)
from visualization.charts_psychometrics import (
    plot_efa_loadings,
    plot_harman_cmb,
    plot_reliability_diagnostics,
    plot_spss_scree,
)
from visualization.charts_regression_process import (
    plot_advanced_charts,
    plot_correlation_charts,
    plot_linear_regression_diagnostics,
    plot_logistic_charts,
    plot_mediation_diagram,
    plot_moderated_mediation_charts,
    plot_moderation_charts,
)
from visualization.models import ChartArtifact, ChartOptions, render_figure_to_artifact
from visualization.spss_syntax import syntax_custom_chart
from visualization.themes import (
    apply_spss_frame,
    create_themed_figure,
    draw_value_label,
    theme_rc_context,
)


CHART_BUILDER_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "bar_simple": {"label": "简单条形图 (Simple Bar)", "needs_y": False, "needs_cluster": False},
    "bar_clustered": {"label": "簇状条形图 (Clustered Bar)", "needs_y": False, "needs_cluster": True},
    "bar_stacked": {"label": "堆叠条形图 (Stacked Bar)", "needs_y": False, "needs_cluster": True},
    "line_simple": {"label": "简单折线图 (Simple Line)", "needs_y": True, "needs_cluster": False},
    "line_multiple": {"label": "多线交互折线图 (Multiple Line)", "needs_y": True, "needs_cluster": True},
    "area": {"label": "面积图 (Simple Area)", "needs_y": True, "needs_cluster": False},
    "pie": {"label": "构成比饼图 (Pie Chart)", "needs_y": False, "needs_cluster": False},
    "scatter_simple": {"label": "简单散点图 + 拟合线 (Simple Scatter)", "needs_y": True, "needs_cluster": False},
    "scatter_grouped": {"label": "分组散点图 + 分组拟合线 (Grouped Scatter)", "needs_y": True, "needs_cluster": True},
    "splom": {"label": "散点图矩阵 (Scatterplot Matrix)", "needs_y": True, "needs_cluster": False},
    "histogram": {"label": "直方图 + 正态曲线 (Histogram)", "needs_y": False, "needs_cluster": False},
    "boxplot": {"label": "Tukey 箱线图含异常值编号 (Boxplot)", "needs_y": False, "needs_cluster": False},
    "errorbar": {"label": "均值误差棒图 (Error Bar)", "needs_y": True, "needs_cluster": False},
}


def generate_charts_for_result(
    result: AnalysisResult,
    df: pd.DataFrame,
    meta: Optional[DatasetMetadata] = None,
    options: Optional[ChartOptions] = None,
) -> List[ChartArtifact]:
    """根据 AnalysisResult 类型自动调度生成全套配套 SPSS 原生与 APA 期刊图表。"""
    opts = options or ChartOptions()
    meta_obj = meta or DatasetMetadata()
    md = result.to_dict()["metadata"]
    atype = result.analysis_type
    charts: List[ChartArtifact] = []

    if atype == "continuous_descriptive":
        vars_list = [str(v) for v in md.get("variables", [])][:4]
        for v in vars_list:
            if v in df.columns:
                charts.append(plot_spss_histogram(df, v, meta=meta_obj, options=opts))
                charts.append(plot_spss_boxplot(df, v, meta=meta_obj, options=opts))
        if vars_list and vars_list[0] in df.columns:
            charts.append(plot_spss_qq(df, vars_list[0], meta=meta_obj, options=opts))

    elif atype == "categorical_descriptive":
        vars_list = [str(v) for v in md.get("variables", [])][:4]
        for v in vars_list:
            if v in df.columns:
                charts.append(plot_categorical_bar(df, v, meta=meta_obj, options=opts))
                charts.append(plot_categorical_pie(df, v, meta=meta_obj, options=opts))

    elif atype == "likert_descriptive":
        items = [str(v) for v in md.get("items", result.get_table("summary")["Variable"].tolist()) if v in df.columns and v != "Total Score"]
        if items:
            charts.append(plot_likert_stacked(df, items, meta=meta_obj, options=opts))

    elif atype == "reliability":
        charts.append(plot_reliability_diagnostics(result, meta=meta_obj, options=opts))

    elif atype == "validity":
        if md.get("method") == "harman_cmb":
            charts.append(plot_harman_cmb(result, meta=meta_obj, options=opts))
        else:
            charts.append(plot_spss_scree(result, meta=meta_obj, options=opts))
            charts.extend(plot_efa_loadings(result, meta=meta_obj, options=opts))

    elif atype == "statistics":
        tt = str(md.get("test_type", ""))
        if tt in ("ttest_independent", "anova_oneway"):
            charts.extend(plot_group_comparison(df, str(md["dependent_var"]), str(md["group_var"]), result, meta=meta_obj, options=opts))
        elif tt == "ttest_paired":
            charts.append(plot_paired_comparison(df, str(md["var1"]), str(md["var2"]), result, meta=meta_obj, options=opts))
        elif tt == "anova_twoway":
            charts.append(plot_twoway_interaction(df, str(md["dependent_var"]), str(md["factor_a"]), str(md["factor_b"]), result, meta=meta_obj, options=opts))
        elif tt == "ancova":
            charts.append(plot_ancova_slopes(df, str(md["dependent_var"]), str(md["group_var"]), md.get("covariates", []), result, meta=meta_obj, options=opts))
        elif tt == "nonparametric":
            if md.get("paired_var"):
                charts.append(plot_paired_comparison(df, str(md["dependent_var"]), str(md["paired_var"]), result, meta=meta_obj, options=opts))
            elif md.get("group_var"):
                charts.extend(plot_group_comparison(df, str(md["dependent_var"]), str(md["group_var"]), result, meta=meta_obj, options=opts))
        elif tt == "chisquare":
            charts.append(plot_crosstab_bars(df, str(md["row_var"]), str(md["col_var"]), result, meta=meta_obj, options=opts))

    elif atype == "correlation":
        charts.extend(plot_correlation_charts(df, result, meta=meta_obj, options=opts))

    elif atype == "regression":
        rtype = str(md.get("regression_type", ""))
        if rtype == "linear":
            charts.extend(plot_linear_regression_diagnostics(df, result, meta=meta_obj, options=opts))
        elif rtype == "logistic":
            charts.extend(plot_logistic_charts(df, result, meta=meta_obj, options=opts))
        elif rtype == "mediation":
            from pipeline.process_engine import run_process_mediation
            p_res = run_process_mediation(df, iv=str(md["x"]), dv=str(md["y"]), mediator=str(md["m"]), n_boot=500)
            charts.append(plot_mediation_diagram(p_res, meta=meta_obj, options=opts))
        elif rtype == "moderation":
            from pipeline.process_engine import run_process_moderation
            p_res = run_process_moderation(df, iv=str(md["x"]), dv=str(md["y"]), moderator=str(md["moderator"]))
            charts.extend(plot_moderation_charts(df, p_res, meta=meta_obj, options=opts))

    elif atype == "process_mediation":
        charts.append(plot_mediation_diagram(result, meta=meta_obj, options=opts))

    elif atype == "process_moderation":
        charts.extend(plot_moderation_charts(df, result, meta=meta_obj, options=opts))

    elif atype == "process_moderated_mediation":
        charts.extend(plot_moderated_mediation_charts(result, meta=meta_obj, options=opts))

    elif atype == "advanced":
        method = str(md.get("method", ""))
        # 从 df 数值列推断涉及列名作为 fallback
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if method == "pca":
            cols = result.get_table("component_loadings")["Variable"].astype(str).tolist()
        elif method == "kmeans":
            cc = result.get_table("cluster_centers")
            cols = [c for c in cc.columns if c not in ("Cluster", "Size (N)")]
        elif method == "bootstrap":
            cols = result.get_table("bootstrap_estimates")["Variable"].astype(str).tolist()
        else:
            p_cnt = int(result.get_table("fit_indices").loc[0, "Items"])
            cols = num_cols[:p_cnt]
        charts.extend(plot_advanced_charts(df, result, cols, meta=meta_obj, options=opts))

    return charts


def _sort_cat_keys(vals: Sequence[Any]) -> List[Any]:
    try:
        return sorted(list(vals), key=lambda v: float(v))
    except (TypeError, ValueError):
        return sorted(list(vals), key=lambda v: str(v))


def _agg_error(vals: np.ndarray, error_bar: str) -> float:
    n = len(vals)
    if n <= 1 or error_bar == "none":
        return 0.0
    sd = float(np.std(vals, ddof=1))
    if error_bar == "sd1":
        return sd
    se = sd / np.sqrt(n)
    if error_bar == "se1":
        return se
    return float(stats.t.ppf(0.975, df=n - 1)) * se


def build_custom_chart(
    chart_kind: str,
    df: pd.DataFrame,
    meta: Optional[DatasetMetadata] = None,
    x_var: str = "",
    y_var: Optional[str] = None,
    cluster_var: Optional[str] = None,
    agg_func: str = "mean",
    fit_method: str = "linear",
    options: Optional[ChartOptions] = None,
) -> ChartArtifact:
    """独立 SPSS 图形构建器：按所选模板与变量自由绘制 13 类统计图表。"""
    opts = options or ChartOptions()
    theme_key = opts.normalized_theme()
    meta_obj = meta or DatasetMetadata()
    if not x_var or x_var not in df.columns:
        raise ValueError(f"无效的 X 轴变量：{x_var}")

    syn = syntax_custom_chart(chart_kind, x_var, y_var=y_var, cluster_var=cluster_var, agg_func=agg_func, error_bar=opts.error_bar)

    if chart_kind == "histogram":
        return plot_spss_histogram(df, x_var, meta=meta_obj, options=opts)
    if chart_kind == "boxplot":
        target = y_var if (y_var and y_var in df.columns) else x_var
        grp = x_var if (y_var and y_var in df.columns and y_var != x_var) else cluster_var
        return plot_spss_boxplot(df, target, meta=meta_obj, options=opts, group_var=grp)
    if chart_kind == "pie":
        return plot_categorical_pie(df, x_var, meta=meta_obj, options=opts)
    if chart_kind == "splom":
        cols = [c for c in [x_var, y_var, cluster_var] if c and c in df.columns]
        # 若不足 3 列自动补数值列便于展示矩阵
        if len(cols) < 3:
            for nc in df.select_dtypes(include=["number"]).columns:
                if nc not in cols:
                    cols.append(nc)
                if len(cols) >= 4:
                    break
        from regression import analyze_correlation
        c_res = analyze_correlation(df, cols[:5], method="pearson")
        charts = plot_correlation_charts(df, c_res, meta=meta_obj, options=opts)
        return charts[-1]

    x_lbl = meta_obj.display_var(x_var)
    y_lbl = meta_obj.display_var(y_var) if y_var else "Count"
    cl_lbl = meta_obj.display_var(cluster_var) if cluster_var else ""

    # 散点图系列
    if chart_kind in ("scatter_simple", "scatter_grouped"):
        yv = y_var if (y_var and y_var in df.columns) else x_var
        cols = [x_var, yv] + ([cluster_var] if (chart_kind == "scatter_grouped" and cluster_var and cluster_var in df.columns) else [])
        sub = df[cols].copy()
        sub[x_var] = pd.to_numeric(sub[x_var], errors="coerce")
        sub[yv] = pd.to_numeric(sub[yv], errors="coerce")
        sub = sub.dropna()

        with theme_rc_context(theme_key) as spec:
            fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (7.2, 4.9))
            ax = fig.add_subplot(111)
            apply_spss_frame(ax, spec, grid_axis="both")

            if chart_kind == "scatter_grouped" and cluster_var and cluster_var in sub.columns:
                c_levels = _sort_cat_keys(sub[cluster_var].unique())
                for i, cl in enumerate(c_levels):
                    sg = sub[sub[cluster_var] == cl]
                    xv, yarr = sg[x_var].values.astype(float), sg[yv].values.astype(float)
                    c = spec.palette[i % len(spec.palette)]
                    mk = spec.markers[i % len(spec.markers)]
                    lbl = meta_obj.display_val(cluster_var, cl)
                    ax.scatter(xv, yarr, s=30, color=c, marker=mk, edgecolor="#000000", linewidth=0.5, alpha=0.8, label=lbl, zorder=3)
                    if fit_method in ("linear", "quadratic") and len(xv) >= 3 and np.std(xv) > 1e-9:
                        deg = 2 if fit_method == "quadratic" else 1
                        coef = np.polyfit(xv, yarr, deg)
                        xg = np.linspace(float(np.min(xv)), float(np.max(xv)), 80)
                        ax.plot(xg, np.polyval(coef, xg), color=c, linewidth=1.8, zorder=4)
                ax.legend(title=cl_lbl, loc="best", frameon=True)
            else:
                xv, yarr = sub[x_var].values.astype(float), sub[yv].values.astype(float)
                pt_c = "#FFFFFF" if theme_key == "spss_classic" else spec.single_fill
                ax.scatter(xv, yarr, s=30, facecolor=pt_c, edgecolor="#000000", linewidth=0.7, alpha=0.85, zorder=3)
                if fit_method in ("linear", "quadratic") and len(xv) >= 3 and np.std(xv) > 1e-9:
                    deg = 2 if fit_method == "quadratic" else 1
                    coef = np.polyfit(xv, yarr, deg)
                    xg = np.linspace(float(np.min(xv)), float(np.max(xv)), 100)
                    yg = np.polyval(coef, xg)
                    r_val, p_val = stats.pearsonr(xv, yarr)
                    ax.plot(xg, yg, color="#DC2626" if theme_key != "apa_gray" else "#000000", linewidth=1.9, label=f"Fit (r = {r_val:.3f}, p = {p_val:.4f})", zorder=4)
                    ax.legend(loc="best", frameon=True)

            ax.set_title(opts.custom_title or f"散点图：{meta_obj.display_var(yv)} vs {x_lbl}", pad=10)
            ax.set_xlabel(opts.custom_xlabel or x_lbl)
            ax.set_ylabel(opts.custom_ylabel or meta_obj.display_var(yv))
            return render_figure_to_artifact(
                fig,
                chart_id=f"custom_{chart_kind}_{x_var}_{yv}",
                title=opts.custom_title or f"自定义散点图 - {x_lbl} vs {meta_obj.display_var(yv)}",
                chart_type=chart_kind,
                caption_apa=f"Scatterplot of {meta_obj.display_var(yv)} against {x_lbl}.",
                note_apa=f"Fit method: {fit_method}.",
                spss_syntax=syn,
                dpi=opts.dpi,
            )

    # 聚合类（柱图、折线、面积、误差棒）
    has_y = bool(y_var and y_var in df.columns)
    has_cl = bool(cluster_var and cluster_var in df.columns and cluster_var != x_var)
    use_cols = [x_var] + ([y_var] if has_y else []) + ([cluster_var] if has_cl else [])
    sub = df[use_cols].copy()
    if has_y:
        sub[y_var] = pd.to_numeric(sub[y_var], errors="coerce")
    sub = sub.dropna()
    x_levels = _sort_cat_keys(sub[x_var].unique())
    x_names = [meta_obj.display_val(x_var, lv) for lv in x_levels]
    x_pos = np.arange(len(x_levels), dtype=float)

    def _agg_val(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return 0.0
        if agg_func == "median":
            return float(np.median(arr))
        if agg_func == "count":
            return float(len(arr))
        return float(np.mean(arr))

    with theme_rc_context(theme_key) as spec:
        fig, _ = create_themed_figure(theme_key, figsize=opts.figsize or (max(6.8, 2.8 + 1.15 * len(x_levels)), 4.8))
        ax = fig.add_subplot(111)
        apply_spss_frame(ax, spec, grid_axis="y")

        if has_cl and chart_kind in ("bar_clustered", "bar_stacked", "line_multiple"):
            cl_levels = _sort_cat_keys(sub[cluster_var].unique())
            n_cl = len(cl_levels)
            if chart_kind == "bar_stacked":
                bottom = np.zeros(len(x_levels))
                for j, cl in enumerate(cl_levels):
                    heights = np.array([
                        _agg_val(sub[(sub[x_var] == xl) & (sub[cluster_var] == cl)][y_var].values)
                        if has_y else float(len(sub[(sub[x_var] == xl) & (sub[cluster_var] == cl)]))
                        for xl in x_levels
                    ])
                    ax.bar(x_pos, heights, bottom=bottom, width=0.56, label=meta_obj.display_val(cluster_var, cl), color=spec.palette[j % len(spec.palette)], edgecolor="#000000", linewidth=0.75, hatch=spec.hatches[j % len(spec.hatches)], zorder=3)
                    bottom += heights
                ax.set_ylim(0, max(float(np.max(bottom)), 1.0) * 1.16)
            elif chart_kind == "bar_clustered":
                bar_w = 0.72 / max(n_cl, 1)
                max_h = 1.0
                for j, cl in enumerate(cl_levels):
                    heights, errs = [], []
                    for xl in x_levels:
                        sg = sub[(sub[x_var] == xl) & (sub[cluster_var] == cl)]
                        if has_y:
                            arr = sg[y_var].values.astype(float)
                            heights.append(_agg_val(arr))
                            errs.append(_agg_error(arr, opts.error_bar) if agg_func == "mean" else 0.0)
                        else:
                            heights.append(float(len(sg)))
                            errs.append(0.0)
                    off = (j - (n_cl - 1) / 2.0) * bar_w
                    bars = ax.bar(x_pos + off, heights, width=bar_w * 0.92, yerr=errs if (has_y and opts.error_bar != "none" and agg_func == "mean") else None, capsize=4, label=meta_obj.display_val(cluster_var, cl), color=spec.palette[j % len(spec.palette)], edgecolor="#000000", linewidth=0.75, hatch=spec.hatches[j % len(spec.hatches)], zorder=3)
                    max_h = max(max_h, max([h + e for h, e in zip(heights, errs)] + [1.0]))
                    if opts.show_data_labels:
                        for b in bars:
                            draw_value_label(ax, b.get_x() + b.get_width() / 2.0, b.get_height(), f"{b.get_height():.2f}", spec)
                ax.set_ylim(0, max_h * 1.18)
            else:
                # line_multiple
                for j, cl in enumerate(cl_levels):
                    vals_l, errs_l = [], []
                    for xl in x_levels:
                        sg = sub[(sub[x_var] == xl) & (sub[cluster_var] == cl)]
                        arr = sg[y_var].values.astype(float) if has_y else np.array([float(len(sg))])
                        vals_l.append(_agg_val(arr))
                        errs_l.append(_agg_error(arr, opts.error_bar) if (has_y and agg_func == "mean") else 0.0)
                    ax.errorbar(x_pos + (j - (n_cl - 1) / 2.0) * 0.05, vals_l, yerr=errs_l if (has_y and opts.error_bar != "none" and agg_func == "mean") else None, fmt="-" + spec.markers[j % len(spec.markers)], color=spec.palette[j % len(spec.palette)], linewidth=1.8, capsize=4, label=meta_obj.display_val(cluster_var, cl), zorder=4)
            ax.legend(title=cl_lbl, loc="best", frameon=True)
        else:
            vals_s, errs_s = [], []
            for xl in x_levels:
                sg = sub[sub[x_var] == xl]
                if has_y:
                    arr = sg[y_var].values.astype(float)
                    vals_s.append(_agg_val(arr))
                    errs_s.append(_agg_error(arr, opts.error_bar) if agg_func == "mean" else 0.0)
                else:
                    vals_s.append(float(len(sg)))
                    errs_s.append(0.0)

            if chart_kind == "errorbar":
                ax.errorbar(x_pos, vals_s, yerr=errs_s, fmt="o", color="#000000", ecolor="#000000", elinewidth=1.3, capsize=7, markersize=6.5, markerfacecolor=spec.single_fill, markeredgecolor="#000000", zorder=4)
            elif chart_kind in ("line_simple", "line_multiple"):
                ax.plot(x_pos, vals_s, "-o", color=spec.line_primary, linewidth=1.9, markersize=6.5, markerfacecolor=spec.single_fill, markeredgecolor="#000000", zorder=4)
            elif chart_kind == "area":
                ax.fill_between(x_pos, 0, vals_s, color=spec.single_fill, alpha=0.55, zorder=2)
                ax.plot(x_pos, vals_s, "-o", color="#000000", linewidth=1.6, zorder=4)
            else:
                bars = ax.bar(x_pos, vals_s, width=0.56, yerr=errs_s if (has_y and opts.error_bar != "none" and agg_func == "mean") else None, capsize=5, color=spec.single_fill, edgecolor="#000000", linewidth=0.8, zorder=3)
                if opts.show_data_labels:
                    for b in bars:
                        draw_value_label(ax, b.get_x() + b.get_width() / 2.0, b.get_height(), f"{b.get_height():.2f}", spec)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_names)
        t_name = CHART_BUILDER_TEMPLATES.get(chart_kind, {}).get("label", chart_kind)
        ax.set_title(opts.custom_title or f"{t_name}：{y_lbl} by {x_lbl}", pad=10)
        ax.set_xlabel(opts.custom_xlabel or x_lbl)
        ax.set_ylabel(opts.custom_ylabel or (f"{agg_func.upper()} of {y_lbl}" if has_y else "Count"))

        return render_figure_to_artifact(
            fig,
            chart_id=f"custom_{chart_kind}_{x_var}",
            title=opts.custom_title or f"{t_name} - {x_lbl}",
            chart_type=chart_kind,
            caption_apa=f"Custom {t_name} of {y_lbl} across {x_lbl}.",
            note_apa="Generated via SPSS Chart Builder.",
            spss_syntax=syn,
            dpi=opts.dpi,
        )


def package_charts_to_zip(charts: Sequence[ChartArtifact]) -> bytes:
    """将一组 ChartArtifact 的 PNG、矢量 PDF/SVG、SPSS 语法与真原生 SPV/PNG 打包为 ZIP 字节流。"""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, ch in enumerate(charts, start=1):
            stem = f"{idx:02d}_{ch.chart_id}".replace(" ", "_").replace("/", "_")
            zf.writestr(f"figures_png/{stem}.png", ch.png_bytes)
            zf.writestr(f"figures_pdf/{stem}.pdf", ch.pdf_bytes)
            zf.writestr(f"figures_svg/{stem}.svg", ch.svg_bytes)
            zf.writestr(f"spss_syntax/{stem}.sps", ch.spss_syntax)
            if ch.native_spss_png_bytes:
                zf.writestr(f"spss_native/{stem}_spss27.png", ch.native_spss_png_bytes)
            if ch.native_spv_bytes:
                zf.writestr(f"spss_native/{stem}_output.spv", ch.native_spv_bytes)
    return bio.getvalue()
