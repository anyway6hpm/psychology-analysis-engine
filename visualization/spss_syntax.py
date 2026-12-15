"""为所有统计分析与自定义图表生成标准可运行的 IBM SPSS Statistics 27 (.sps) 语法。"""

from typing import Optional, Sequence


def _sps_name(name: str) -> str:
    """将 DataFrame 列名规范为与 write_sav_with_metadata 一致的 SPSS 变量名。"""
    base = str(name).strip().replace(" ", "_").replace("-", "_").replace(".", "_")
    if not base or base[0].isdigit():
        base = f"v_{base or 'var'}"
    return base


def _sps_list(cols: Sequence[str]) -> str:
    return " ".join(_sps_name(c) for c in cols)


def syntax_histogram(var: str, show_normal: bool = True) -> str:
    v = _sps_name(var)
    norm_kw = " NORMAL" if show_normal else ""
    return f"FREQUENCIES VARIABLES={v}\n  /FORMAT=NOTABLE\n  /HISTOGRAM{norm_kw}\n  /ORDER=ANALYSIS."


def syntax_boxplot(var: str, group_var: Optional[str] = None) -> str:
    v = _sps_name(var)
    if group_var:
        g = _sps_name(group_var)
        return f"EXAMINE VARIABLES={v} BY {g}\n  /PLOT=BOXPLOT\n  /STATISTICS=DESCRIPTIVES\n  /NOTOTAL."
    return f"EXAMINE VARIABLES={v}\n  /PLOT=BOXPLOT\n  /STATISTICS=DESCRIPTIVES\n  /NOTOTAL."


def syntax_qq_plot(var: str) -> str:
    v = _sps_name(var)
    return f"EXAMINE VARIABLES={v}\n  /PLOT=NPPLOT\n  /STATISTICS=NONE\n  /NOTOTAL."


def syntax_categorical_bar(var: str) -> str:
    v = _sps_name(var)
    return f"FREQUENCIES VARIABLES={v}\n  /BARCHART PERCENT\n  /ORDER=ANALYSIS."


def syntax_pie(var: str) -> str:
    v = _sps_name(var)
    return f"GRAPH\n  /PIE=PCT BY {v}."


def syntax_likert_stacked(items: Sequence[str]) -> str:
    cols = _sps_list(items)
    return (
        f"* Likert 题目频数分布（SPSS 27 原生对比语法）.\n"
        f"FREQUENCIES VARIABLES={cols}\n  /BARCHART PERCENT\n  /ORDER=ANALYSIS."
    )


def syntax_reliability(items: Sequence[str]) -> str:
    cols = _sps_list(items)
    return (
        f"RELIABILITY\n"
        f"  /VARIABLES={cols}\n"
        f"  /SCALE('ALL VARIABLES') ALL\n"
        f"  /MODEL=ALPHA\n"
        f"  /STATISTICS=DESCRIPTIVE SCALE CORR\n"
        f"  /SUMMARY=TOTAL."
    )


def syntax_efa_scree(
    items: Sequence[str],
    n_factors: Optional[int] = None,
    rotate: bool = True,
) -> str:
    cols = _sps_list(items)
    crit = f"FACTORS({int(n_factors)})" if n_factors else "MINEIGEN(1)"
    rot = "VARIMAX" if rotate else "NOROTATE"
    return (
        f"FACTOR\n"
        f"  /VARIABLES {cols}\n"
        f"  /MISSING LISTWISE\n"
        f"  /ANALYSIS {cols}\n"
        f"  /PRINT INITIAL KMO EXTRACTION ROTATION\n"
        f"  /PLOT EIGEN ROTATION\n"
        f"  /CRITERIA {crit} ITERATE(25)\n"
        f"  /EXTRACTION PC\n"
        f"  /CRITERIA ITERATE(25)\n"
        f"  /ROTATION {rot}."
    )


def syntax_ttest_independent(dv: str, group_var: str, g1: object = 1, g2: object = 2) -> str:
    v = _sps_name(dv)
    g = _sps_name(group_var)
    return (
        f"GRAPH\n  /ERRORBAR(CI 95)={v} BY {g}.\n"
        f"T-TEST GROUPS={g}({g1} {g2})\n"
        f"  /VARIABLES={v}\n"
        f"  /CRITERIA=CI(.95)."
    )


def syntax_ttest_paired(var1: str, var2: str) -> str:
    v1, v2 = _sps_name(var1), _sps_name(var2)
    return (
        f"T-TEST PAIRS={v1} WITH {v2} (PAIRED)\n"
        f"  /CRITERIA=CI(.95).\n"
        f"GRAPH\n  /ERRORBAR(CI 95)=({v1} {v2})."
    )


def syntax_anova_oneway(dv: str, group_var: str) -> str:
    v = _sps_name(dv)
    g = _sps_name(group_var)
    return (
        f"ONEWAY {v} BY {g}\n"
        f"  /STATISTICS DESCRIPTIVES HOMOGENEITY\n"
        f"  /PLOT MEANS\n"
        f"  /POSTHOC=TUKEY ALPHA(0.05).\n"
        f"GRAPH\n  /ERRORBAR(CI 95)={v} BY {g}."
    )


def syntax_anova_twoway(dv: str, factor_a: str, factor_b: str) -> str:
    v = _sps_name(dv)
    a = _sps_name(factor_a)
    b = _sps_name(factor_b)
    return (
        f"UNIANOVA {v} BY {a} {b}\n"
        f"  /METHOD=SSTYPE(3)\n"
        f"  /INTERCEPT=INCLUDE\n"
        f"  /PLOT=PROFILE({a}*{b}) TYPE=LINE ERRORBAR=CI MEANREFERENCE=NO\n"
        f"  /PRINT ETASQ HOMOGENEITY DESCRIPTIVE\n"
        f"  /CRITERIA=ALPHA(.05)\n"
        f"  /DESIGN={a} {b} {a}*{b}."
    )


def syntax_ancova(dv: str, group_var: str, covariates: Sequence[str]) -> str:
    v = _sps_name(dv)
    g = _sps_name(group_var)
    covs = _sps_list(covariates)
    first_cov = _sps_name(covariates[0]) if covariates else ""
    scatter_cmd = f"\nGRAPH\n  /SCATTERPLOT(BIVAR)={first_cov} WITH {v} BY {g}." if first_cov else ""
    return (
        f"UNIANOVA {v} BY {g} WITH {covs}\n"
        f"  /METHOD=SSTYPE(3)\n"
        f"  /EMMEANS=TABLES({g}) WITH({covs}=MEAN)\n"
        f"  /PRINT ETASQ DESCRIPTIVE\n"
        f"  /DESIGN={covs} {g}.{scatter_cmd}"
    )


def syntax_nonparametric(dv: str, group_var: Optional[str] = None, paired_var: Optional[str] = None) -> str:
    v = _sps_name(dv)
    if paired_var:
        p = _sps_name(paired_var)
        return f"NPAR TESTS\n  /WILCOXON={v} WITH {p} (PAIRED).\nEXAMINE VARIABLES={v} {p}\n  /PLOT=BOXPLOT."
    if group_var:
        g = _sps_name(group_var)
        return f"EXAMINE VARIABLES={v} BY {g}\n  /PLOT=BOXPLOT\n  /NOTOTAL."
    return f"EXAMINE VARIABLES={v}\n  /PLOT=BOXPLOT."


def syntax_crosstab(row_var: str, col_var: str) -> str:
    r = _sps_name(row_var)
    c = _sps_name(col_var)
    return (
        f"CROSSTABS\n"
        f"  /TABLES={r} BY {c}\n"
        f"  /STATISTICS=CHISQ PHI\n"
        f"  /CELLS=COUNT EXPECTED ROW\n"
        f"  /BARCHART."
    )


def syntax_correlation(cols: Sequence[str], method: str = "pearson") -> str:
    c_str = _sps_list(cols)
    cmd = "CORRELATIONS" if method == "pearson" else "NONPAR CORR"
    extra = f"\n  /PRINT={'SPEARMAN' if method == 'spearman' else 'KENDALL'} TWOTAIL" if method != "pearson" else ""
    return (
        f"{cmd}\n"
        f"  /VARIABLES={c_str}{extra}.\n"
        f"GRAPH\n  /SCATTERPLOT(MATRIX)={c_str}."
    )


def syntax_linear_regression(dv: str, ivs: Sequence[str]) -> str:
    y = _sps_name(dv)
    xs = _sps_list(ivs)
    return (
        f"REGRESSION\n"
        f"  /STATISTICS COEFF OUTS CI(95) R ANOVA COLLIN TOL\n"
        f"  /DEPENDENT {y}\n"
        f"  /METHOD=ENTER {xs}\n"
        f"  /SCATTERPLOT=(*ZRESID ,*ZPRED)\n"
        f"  /RESIDUALS HISTOGRAM(ZRESID) NORMPROB(ZRESID)."
    )


def syntax_logistic_regression(dv: str, ivs: Sequence[str]) -> str:
    y = _sps_name(dv)
    xs = _sps_list(ivs)
    return (
        f"LOGISTIC REGRESSION VARIABLES {y}\n"
        f"  /METHOD=ENTER {xs}\n"
        f"  /SAVE=PRED\n"
        f"  /PRINT=CI(95)\n"
        f"  /CRITERIA=PIN(0.05) POUT(0.10) ITERATE(20) CUT(0.5).\n"
        f"ROC PRE_1 BY {y} (1)\n"
        f"  /PLOT=CURVE(REFERENCE)\n"
        f"  /PRINT=SE."
    )


def syntax_custom_chart(
    chart_kind: str,
    x_var: str,
    y_var: Optional[str] = None,
    cluster_var: Optional[str] = None,
    agg_func: str = "mean",
    error_bar: str = "ci95",
) -> str:
    """为独立 SPSS 图形构建器生成对应 GRAPH / EXAMINE / FREQUENCIES 原生语法。"""
    x = _sps_name(x_var)
    y = _sps_name(y_var) if y_var else ""
    cl = _sps_name(cluster_var) if cluster_var else ""
    agg = "MEAN" if agg_func == "mean" else ("MEDIAN" if agg_func == "median" else "COUNT")
    eb_kw = "CI 95" if error_bar == "ci95" else ("SE 1" if error_bar == "se1" else "SD 1")

    if chart_kind == "histogram":
        return syntax_histogram(x_var, show_normal=True)
    if chart_kind == "boxplot":
        return syntax_boxplot(y_var or x_var, group_var=x_var if y_var else None)
    if chart_kind == "errorbar":
        if cl and y:
            return f"GRAPH\n  /ERRORBAR({eb_kw})={y} BY {x} BY {cl}."
        return f"GRAPH\n  /ERRORBAR({eb_kw})={y or x} BY {x}."
    if chart_kind == "bar_simple":
        if y:
            return f"GRAPH\n  /BAR(SIMPLE)={agg}({y}) BY {x}."
        return f"GRAPH\n  /BAR(SIMPLE)=COUNT BY {x}."
    if chart_kind in ("bar_clustered", "bar_stacked"):
        mode = "GROUP" if chart_kind == "bar_clustered" else "STACK"
        if y and cl:
            return f"GRAPH\n  /BAR({mode})={agg}({y}) BY {x} BY {cl}."
        if cl:
            return f"GRAPH\n  /BAR({mode})=COUNT BY {x} BY {cl}."
        return f"GRAPH\n  /BAR(SIMPLE)=COUNT BY {x}."
    if chart_kind == "line_simple":
        if y:
            return f"GRAPH\n  /LINE(SIMPLE)={agg}({y}) BY {x}."
        return f"GRAPH\n  /LINE(SIMPLE)=COUNT BY {x}."
    if chart_kind == "line_multiple":
        if y and cl:
            return f"GRAPH\n  /LINE(MULTIPLE)={agg}({y}) BY {x} BY {cl}."
        return f"GRAPH\n  /LINE(SIMPLE)={agg}({y or x}) BY {x}."
    if chart_kind == "area":
        if y:
            return f"GRAPH\n  /AREA(SIMPLE)={agg}({y}) BY {x}."
        return f"GRAPH\n  /AREA(SIMPLE)=COUNT BY {x}."
    if chart_kind == "pie":
        return syntax_pie(x_var)
    if chart_kind == "scatter_simple":
        return f"GRAPH\n  /SCATTERPLOT(BIVAR)={x} WITH {y or x}."
    if chart_kind == "scatter_grouped":
        if cl:
            return f"GRAPH\n  /SCATTERPLOT(BIVAR)={x} WITH {y or x} BY {cl}."
        return f"GRAPH\n  /SCATTERPLOT(BIVAR)={x} WITH {y or x}."
    if chart_kind == "splom":
        return f"GRAPH\n  /SCATTERPLOT(MATRIX)={x} {y}."
    return syntax_histogram(x_var)
