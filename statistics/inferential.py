"""心理学推断统计分析模块（t检验、ANOVA、ANCOVA、MANOVA、非参数检验等）。"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from analysis.result import AnalysisResult, AnalysisResultError


class StatisticsError(Exception):
    """推断统计模块在参数校验、计算或数据格式异常时抛出的错误。"""


def _validate_series(
    data: pd.DataFrame, col_name: str
) -> pd.Series:
    """确认列存在并转换为数值类型 Series。"""
    if not isinstance(data, pd.DataFrame):
        raise StatisticsError("data 必须是 pandas.DataFrame 对象。")
    if not col_name or col_name not in data.columns:
        raise StatisticsError("数据表中不存在列：{0}".format(col_name))
    return pd.to_numeric(data[col_name], errors="coerce")


def ttest_independent(
    data: pd.DataFrame,
    dependent_var: str,
    group_var: str,
    equal_var: bool = True,
) -> AnalysisResult:
    """独立样本 t 检验（支持 Student's t 与 Welch's t）。"""
    s_dep = _validate_series(data, dependent_var)
    if group_var not in data.columns:
        raise StatisticsError("数据表中不存在分组变量：{0}".format(group_var))

    df_clean = pd.DataFrame(
        {"dep": s_dep, "group": data[group_var]}
    ).dropna()
    groups = df_clean["group"].unique()

    if len(groups) != 2:
        raise StatisticsError(
            "独立样本 t 检验的分组变量必须刚好包含 2 个类别，当前包含 {0} 个类别。".format(
                len(groups)
            )
        )

    g1_val, g2_val = groups[0], groups[1]
    g1 = df_clean[df_clean["group"] == g1_val]["dep"].values
    g2 = df_clean[df_clean["group"] == g2_val]["dep"].values

    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        raise StatisticsError("每个分组的有效样本量至少需要 2 个。")

    m1, m2 = float(np.mean(g1)), float(np.mean(g2))
    v1, v2 = float(np.var(g1, ddof=1)), float(np.var(g2, ddof=1))
    sd1, sd2 = math.sqrt(v1), math.sqrt(v2)

    # Levene 方差齐性检验
    levene_stat, levene_p = stats.levene(g1, g2)

    if equal_var:
        # Student's t-test
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        sp = math.sqrt(sp2) if sp2 > 0 else 1e-9
        t_stat = (m1 - m2) / (sp * math.sqrt(1.0 / n1 + 1.0 / n2))
        df_deg = float(n1 + n2 - 2)
        cohen_d = (m1 - m2) / sp if sp > 0 else 0.0
        test_label = "Independent t-test (Equal Variances)"
    else:
        # Welch's t-test
        se_diff = math.sqrt(v1 / n1 + v2 / n2)
        t_stat = (m1 - m2) / se_diff if se_diff > 0 else 0.0
        numerator = (v1 / n1 + v2 / n2) ** 2
        denominator = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
        df_deg = numerator / denominator if denominator > 0 else 1.0
        cohen_d = (m1 - m2) / math.sqrt((v1 + v2) / 2.0)
        test_label = "Welch's t-test (Unequal Variances)"

    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_deg))

    summary_df = pd.DataFrame(
        [
            {
                "Test": test_label,
                "Dependent": dependent_var,
                "Group Variable": group_var,
                "Statistic (t)": float(t_stat),
                "df": float(df_deg),
                "p-value": float(p_val),
                "Effect Size (Cohen's d)": float(cohen_d),
                "Levene p-value": float(levene_p),
            }
        ]
    )

    group_stats_df = pd.DataFrame(
        [
            {
                "Group": str(g1_val),
                "N": n1,
                "Mean": m1,
                "SD": sd1,
                "SE": sd1 / math.sqrt(n1),
            },
            {
                "Group": str(g2_val),
                "N": n2,
                "Mean": m2,
                "SD": sd2,
                "SE": sd2 / math.sqrt(n2),
            },
        ]
    )

    return AnalysisResult(
        analysis_type="statistics",
        tables={
            "summary": summary_df,
            "group_statistics": group_stats_df,
        },
        metadata={
            "test_type": "ttest_independent",
            "dependent_var": dependent_var,
            "group_var": group_var,
            "equal_var": equal_var,
        },
    )


def ttest_paired(
    data: pd.DataFrame,
    var1: str,
    var2: str,
) -> AnalysisResult:
    """配对样本 t 检验。"""
    s1 = _validate_series(data, var1)
    s2 = _validate_series(data, var2)

    df_clean = pd.DataFrame({"v1": s1, "v2": s2}).dropna()
    n = len(df_clean)
    if n < 2:
        raise StatisticsError("配对样本量的有效对数至少需要 2 对。")

    diff = df_clean["v1"] - df_clean["v2"]
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n) if n > 0 else 1e-9

    t_stat = mean_d / se_d if se_d > 0 else 0.0
    df_deg = n - 1
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_deg))
    cohen_d = mean_d / sd_d if sd_d > 0 else 0.0

    summary_df = pd.DataFrame(
        [
            {
                "Test": "Paired Samples t-test",
                "Variable 1": var1,
                "Variable 2": var2,
                "Statistic (t)": float(t_stat),
                "df": float(df_deg),
                "p-value": float(p_val),
                "Effect Size (Cohen's d)": float(cohen_d),
            }
        ]
    )

    group_stats_df = pd.DataFrame(
        [
            {
                "Variable": var1,
                "N": n,
                "Mean": float(np.mean(df_clean["v1"])),
                "SD": float(np.std(df_clean["v1"], ddof=1)),
            },
            {
                "Variable": var2,
                "N": n,
                "Mean": float(np.mean(df_clean["v2"])),
                "SD": float(np.std(df_clean["v2"], ddof=1)),
            },
            {
                "Difference (V1 - V2)": "Difference",
                "N": n,
                "Mean": mean_d,
                "SD": sd_d,
            },
        ]
    )

    return AnalysisResult(
        analysis_type="statistics",
        tables={
            "summary": summary_df,
            "group_statistics": group_stats_df,
        },
        metadata={
            "test_type": "ttest_paired",
            "var1": var1,
            "var2": var2,
        },
    )


def anova_oneway(
    data: pd.DataFrame,
    dependent_var: str,
    group_var: str,
) -> AnalysisResult:
    """单因素方差分析 (One-way ANOVA)。"""
    s_dep = _validate_series(data, dependent_var)
    if group_var not in data.columns:
        raise StatisticsError("数据表中不存在分组变量：{0}".format(group_var))

    df_clean = pd.DataFrame(
        {"dep": s_dep, "group": data[group_var]}
    ).dropna()
    groups = df_clean["group"].unique()
    k = len(groups)

    if k < 2:
        raise StatisticsError("单因素方差分析需要至少 2 个分组。")

    group_samples = [
        df_clean[df_clean["group"] == g]["dep"].values for g in groups
    ]

    total_n = len(df_clean)
    grand_mean = float(np.mean(df_clean["dep"]))

    # Levene 检验
    levene_stat, levene_p = stats.levene(*group_samples)

    # SS_between, SS_within, SS_total
    ss_between = sum(
        len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_samples
    )
    ss_within = sum(np.sum((g - np.mean(g)) ** 2) for g in group_samples)
    ss_total = ss_between + ss_within

    df_between = k - 1
    df_within = total_n - k

    ms_between = ss_between / df_between if df_between > 0 else 0.0
    ms_within = ss_within / df_within if df_within > 0 else 1e-9

    f_stat = ms_between / ms_within if ms_within > 0 else 0.0
    p_val = float(stats.f.sf(f_stat, df_between, df_within))

    eta_squared = ss_between / ss_total if ss_total > 0 else 0.0

    summary_df = pd.DataFrame(
        [
            {
                "Test": "One-way ANOVA",
                "Dependent": dependent_var,
                "Group Variable": group_var,
                "Statistic (F)": float(f_stat),
                "df Between": float(df_between),
                "df Within": float(df_within),
                "p-value": float(p_val),
                "Effect Size (Eta Sq)": float(eta_squared),
                "Levene p-value": float(levene_p),
            }
        ]
    )

    group_rows = []
    for g, g_vals in zip(groups, group_samples):
        n_g = len(g_vals)
        m_g = float(np.mean(g_vals))
        sd_g = float(np.std(g_vals, ddof=1)) if n_g > 1 else 0.0
        group_rows.append(
            {
                "Group": str(g),
                "N": n_g,
                "Mean": m_g,
                "SD": sd_g,
                "SE": sd_g / math.sqrt(n_g) if n_g > 0 else 0.0,
            }
        )

    return AnalysisResult(
        analysis_type="statistics",
        tables={
            "summary": summary_df,
            "group_statistics": pd.DataFrame(group_rows),
        },
        metadata={
            "test_type": "anova_oneway",
            "dependent_var": dependent_var,
            "group_var": group_var,
        },
    )


def ancova(
    data: pd.DataFrame,
    dependent_var: str,
    group_var: str,
    covariates: Sequence[str],
) -> AnalysisResult:
    """协方差分析 (ANCOVA)。"""
    s_dep = _validate_series(data, dependent_var)
    if group_var not in data.columns:
        raise StatisticsError("数据表中不存在分组变量：{0}".format(group_var))

    cov_list = [str(c).strip() for c in covariates if str(c).strip()]
    if not cov_list:
        raise StatisticsError("协方差分析必须指定至少 1 个协变量 (covariates)。")

    cols = ["dep", "group"] + cov_list
    temp_df = data[[dependent_var, group_var] + cov_list].copy()
    temp_df.columns = cols
    df_clean = temp_df.dropna()

    groups = df_clean["group"].unique()
    k = len(groups)
    n = len(df_clean)

    if k < 2 or n <= (k + len(cov_list)):
        raise StatisticsError("样本量不足以执行协方差分析。")

    # 使用 OLS 模型: Y ~ Covariates + C(group)
    # 为简单稳定起见，构建设计矩阵 X
    dummy_df = pd.get_dummies(df_clean["group"], drop_first=True, dtype=float)
    x_cov = df_clean[cov_list].values.astype(float)
    x_mat = np.column_stack([np.ones(n), x_cov, dummy_df.values])

    y_vec = df_clean["dep"].values.astype(float)

    # 完整模型 OLS
    beta, residuals, rank, s = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    ss_res_full = float(np.sum((y_vec - np.dot(x_mat, beta)) ** 2))

    # 简化模型 (剔除分组因子)
    x_reduced = np.column_stack([np.ones(n), x_cov])
    beta_red, _, _, _ = np.linalg.lstsq(x_reduced, y_vec, rcond=None)
    ss_res_red = float(np.sum((y_vec - np.dot(x_reduced, beta_red)) ** 2))

    ss_group = max(0.0, ss_res_red - ss_res_full)
    df_group = k - 1
    df_error = n - (1 + len(cov_list) + (k - 1))

    ms_group = ss_group / df_group if df_group > 0 else 0.0
    ms_error = ss_res_full / df_error if df_error > 0 else 1e-9

    f_stat = ms_group / ms_error if ms_error > 0 else 0.0
    p_val = float(stats.f.sf(f_stat, df_group, df_error))
    partial_eta_sq = ss_group / (ss_group + ss_res_full) if (ss_group + ss_res_full) > 0 else 0.0

    summary_df = pd.DataFrame(
        [
            {
                "Test": "ANCOVA",
                "Dependent": dependent_var,
                "Group Variable": group_var,
                "Covariates": ", ".join(cov_list),
                "Statistic (F)": float(f_stat),
                "df Group": float(df_group),
                "df Error": float(df_error),
                "p-value": float(p_val),
                "Partial Eta Sq": float(partial_eta_sq),
            }
        ]
    )

    return AnalysisResult(
        analysis_type="statistics",
        tables={"summary": summary_df},
        metadata={
            "test_type": "ancova",
            "dependent_var": dependent_var,
            "group_var": group_var,
            "covariates": cov_list,
        },
    )


def nonparametric_test(
    data: pd.DataFrame,
    dependent_var: str,
    group_var: Optional[str] = None,
    paired_var: Optional[str] = None,
) -> AnalysisResult:
    """非参数检验 (Mann-Whitney U, Wilcoxon, Kruskal-Wallis)。"""
    s_dep = _validate_series(data, dependent_var)

    if paired_var:
        # Wilcoxon Signed-Rank Test (配对非参数检验)
        s_paired = _validate_series(data, paired_var)
        df_clean = pd.DataFrame({"v1": s_dep, "v2": s_paired}).dropna()
        stat, p_val = stats.wilcoxon(df_clean["v1"], df_clean["v2"])
        test_name = "Wilcoxon Signed-Rank Test"
        summary_df = pd.DataFrame(
            [
                {
                    "Test": test_name,
                    "Variable 1": dependent_var,
                    "Variable 2": paired_var,
                    "N": len(df_clean),
                    "Statistic (W)": float(stat),
                    "p-value": float(p_val),
                }
            ]
        )
    elif group_var:
        if group_var not in data.columns:
            raise StatisticsError("数据表中不存在分组变量：{0}".format(group_var))
        df_clean = pd.DataFrame(
            {"dep": s_dep, "group": data[group_var]}
        ).dropna()
        groups = df_clean["group"].unique()
        group_samples = [
            df_clean[df_clean["group"] == g]["dep"].values for g in groups
        ]

        if len(groups) == 2:
            # Mann-Whitney U Test
            stat, p_val = stats.mannwhitneyu(
                group_samples[0], group_samples[1], alternative="two-sided"
            )
            test_name = "Mann-Whitney U Test"
            summary_df = pd.DataFrame(
                [
                    {
                        "Test": test_name,
                        "Dependent": dependent_var,
                        "Group Variable": group_var,
                        "N": len(df_clean),
                        "Statistic (U)": float(stat),
                        "p-value": float(p_val),
                    }
                ]
            )
        else:
            # Kruskal-Wallis H Test
            stat, p_val = stats.kruskal(*group_samples)
            test_name = "Kruskal-Wallis H Test"
            summary_df = pd.DataFrame(
                [
                    {
                        "Test": test_name,
                        "Dependent": dependent_var,
                        "Group Variable": group_var,
                        "N": len(df_clean),
                        "Statistic (H)": float(stat),
                        "df": float(len(groups) - 1),
                        "p-value": float(p_val),
                    }
                ]
            )
    else:
        raise StatisticsError("非参数检验必须指定 group_var 或 paired_var。")

    return AnalysisResult(
        analysis_type="statistics",
        tables={"summary": summary_df},
        metadata={
            "test_type": "nonparametric",
            "dependent_var": dependent_var,
            "group_var": group_var,
            "paired_var": paired_var,
        },
    )


def _effect_coding(series: pd.Series, levels: List[Any]) -> np.ndarray:
    """生成零和效应编码矩阵 (Sum-to-zero effect coding) 以计算 Type III 平方和。"""
    n = len(series)
    k = len(levels)
    mat = np.zeros((n, k - 1), dtype=float)
    last_level = levels[-1]
    vals = series.tolist()
    for i, val in enumerate(vals):
        if val == last_level:
            mat[i, :] = -1.0
        else:
            for j in range(k - 1):
                if val == levels[j]:
                    mat[i, j] = 1.0
                    break
    return mat


def anova_twoway(
    data: pd.DataFrame,
    dependent_var: str,
    factor_a: str,
    factor_b: str,
) -> AnalysisResult:
    """双因素方差分析 (Two-Way Factorial ANOVA, Type III SS + 简单效应)。"""
    s_dep = _validate_series(data, dependent_var)
    if factor_a not in data.columns:
        raise StatisticsError("数据表中不存在因子 A：{0}".format(factor_a))
    if factor_b not in data.columns:
        raise StatisticsError("数据表中不存在因子 B：{0}".format(factor_b))
    if factor_a == factor_b:
        raise StatisticsError("因子 A 与因子 B 不能是同一个变量。")

    df_clean = pd.DataFrame(
        {
            "dep": s_dep,
            "a": data[factor_a],
            "b": data[factor_b],
        }
    ).dropna()

    levels_a = sorted(df_clean["a"].unique().tolist(), key=lambda x: str(x))
    levels_b = sorted(df_clean["b"].unique().tolist(), key=lambda x: str(x))

    if len(levels_a) < 2 or len(levels_b) < 2:
        raise StatisticsError("双因素方差分析要求两个因子均至少包含 2 个水平。")

    n = len(df_clean)
    n_cells = len(levels_a) * len(levels_b)
    if n <= n_cells:
        raise StatisticsError("有效样本量不足以估计所有交互单元格。")

    y = df_clean["dep"].values.astype(float)
    X_a = _effect_coding(df_clean["a"], levels_a)
    X_b = _effect_coding(df_clean["b"], levels_b)
    inter_cols = []
    for i in range(X_a.shape[1]):
        for j in range(X_b.shape[1]):
            inter_cols.append(X_a[:, i] * X_b[:, j])
    X_ab = np.column_stack(inter_cols) if inter_cols else np.empty((n, 0))

    X_full = np.column_stack([np.ones(n), X_a, X_b, X_ab])
    beta_full, _, rank_full, _ = np.linalg.lstsq(X_full, y, rcond=None)
    ss_error = float(np.sum((y - X_full @ beta_full) ** 2))
    df_error = max(1, n - int(rank_full))
    ms_error = ss_error / df_error

    def _type3_ss(X_reduced: np.ndarray, nominal_df: int) -> Tuple[float, int]:
        beta_red, _, rank_red, _ = np.linalg.lstsq(X_reduced, y, rcond=None)
        ss_red = float(np.sum((y - X_reduced @ beta_red) ** 2))
        ss_eff = max(0.0, ss_red - ss_error)
        eff_df = max(1, min(nominal_df, int(rank_full - rank_red) or nominal_df))
        return ss_eff, eff_df

    X_no_a = np.column_stack([np.ones(n), X_b, X_ab])
    X_no_b = np.column_stack([np.ones(n), X_a, X_ab])
    X_no_ab = np.column_stack([np.ones(n), X_a, X_b])

    ss_a, df_a = _type3_ss(X_no_a, len(levels_a) - 1)
    ss_b, df_b = _type3_ss(X_no_b, len(levels_b) - 1)
    ss_ab, df_ab = _type3_ss(X_no_ab, (len(levels_a) - 1) * (len(levels_b) - 1))

    # Levene 方差齐性检验（按交互组合分组）
    cell_groups = [
        df_clean[(df_clean["a"] == la) & (df_clean["b"] == lb)]["dep"].values
        for la in levels_a
        for lb in levels_b
    ]
    cell_groups_valid = [g for g in cell_groups if len(g) >= 2]
    levene_p = (
        float(stats.levene(*cell_groups_valid)[1])
        if len(cell_groups_valid) >= 2
        else float("nan")
    )

    summary_rows = []
    for src_name, ss_val, df_val in [
        (str(factor_a), ss_a, df_a),
        (str(factor_b), ss_b, df_b),
        (f"{factor_a} * {factor_b}", ss_ab, df_ab),
    ]:
        ms_val = ss_val / df_val if df_val > 0 else 0.0
        f_val = ms_val / ms_error if ms_error > 0 else 0.0
        p_val = float(stats.f.sf(f_val, df_val, df_error))
        p_eta = ss_val / (ss_val + ss_error) if (ss_val + ss_error) > 0 else 0.0
        summary_rows.append(
            {
                "Source": src_name,
                "Test": "Two-Way ANOVA (Type III)",
                "SS": float(ss_val),
                "df": float(df_val),
                "MS": float(ms_val),
                "Statistic (F)": float(f_val),
                "p-value": float(p_val),
                "Partial Eta Sq": float(p_eta),
            }
        )

    summary_rows.append(
        {
            "Source": "Error (Within)",
            "Test": "Two-Way ANOVA (Type III)",
            "SS": float(ss_error),
            "df": float(df_error),
            "MS": float(ms_error),
            "Statistic (F)": float("nan"),
            "p-value": float("nan"),
            "Partial Eta Sq": float("nan"),
        }
    )
    summary_df = pd.DataFrame(summary_rows)

    # 各单元格均值与 95% CI
    cell_rows = []
    for la in levels_a:
        for lb in levels_b:
            vals = df_clean[(df_clean["a"] == la) & (df_clean["b"] == lb)]["dep"].values
            cnt = len(vals)
            if cnt == 0:
                continue
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if cnt > 1 else 0.0
            se_v = sd_v / math.sqrt(cnt)
            t_crit = float(stats.t.ppf(0.975, df=max(1, cnt - 1))) if cnt > 1 else 1.96
            cell_rows.append(
                {
                    "Factor A": str(la),
                    "Factor B": str(lb),
                    "N": cnt,
                    "Mean": mean_v,
                    "SD": sd_v,
                    "SE": se_v,
                    "CI Lower": mean_v - t_crit * se_v,
                    "CI Upper": mean_v + t_crit * se_v,
                }
            )
    cell_means_df = pd.DataFrame(cell_rows)

    # 简单效应检验（固定 B 检验 A；固定 A 检验 B）
    simple_rows = []
    for lb in levels_b:
        sub_b = df_clean[df_clean["b"] == lb]
        groups_a = [sub_b[sub_b["a"] == la]["dep"].values for la in levels_a]
        groups_a = [g for g in groups_a if len(g) > 0]
        if len(groups_a) >= 2:
            grand = float(sub_b["dep"].mean())
            ss_sa = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups_a)
            df_sa = len(groups_a) - 1
            f_sa = (ss_sa / df_sa) / ms_error if ms_error > 0 else 0.0
            p_sa = float(stats.f.sf(f_sa, df_sa, df_error))
            simple_rows.append(
                {
                    "Condition": f"{factor_b} = {lb}",
                    "Tested Factor": factor_a,
                    "df1": df_sa,
                    "df2": df_error,
                    "F": float(f_sa),
                    "p-value": p_sa,
                }
            )
    for la in levels_a:
        sub_a = df_clean[df_clean["a"] == la]
        groups_b = [sub_a[sub_a["b"] == lb]["dep"].values for lb in levels_b]
        groups_b = [g for g in groups_b if len(g) > 0]
        if len(groups_b) >= 2:
            grand = float(sub_a["dep"].mean())
            ss_sb = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups_b)
            df_sb = len(groups_b) - 1
            f_sb = (ss_sb / df_sb) / ms_error if ms_error > 0 else 0.0
            p_sb = float(stats.f.sf(f_sb, df_sb, df_error))
            simple_rows.append(
                {
                    "Condition": f"{factor_a} = {la}",
                    "Tested Factor": factor_b,
                    "df1": df_sb,
                    "df2": df_error,
                    "F": float(f_sb),
                    "p-value": p_sb,
                }
            )
    simple_effects_df = pd.DataFrame(simple_rows)

    return AnalysisResult(
        analysis_type="statistics",
        tables={
            "summary": summary_df,
            "cell_means": cell_means_df,
            "simple_effects": simple_effects_df,
        },
        metadata={
            "test_type": "anova_twoway",
            "dependent_var": dependent_var,
            "factor_a": factor_a,
            "factor_b": factor_b,
            "levene_p": levene_p,
            "sample_n": n,
        },
    )


def crosstab_chisquare(
    data: pd.DataFrame,
    row_var: str,
    col_var: str,
) -> AnalysisResult:
    """列联表交叉卡方检验 (Pearson Chi-Square, Cramer's V, Fisher Exact)。"""
    if not isinstance(data, pd.DataFrame):
        raise StatisticsError("data 必须是 pandas.DataFrame 对象。")
    if row_var not in data.columns:
        raise StatisticsError("数据表中不存在行变量：{0}".format(row_var))
    if col_var not in data.columns:
        raise StatisticsError("数据表中不存在列变量：{0}".format(col_var))
    if row_var == col_var:
        raise StatisticsError("行变量与列变量不能相同。")

    df_clean = data[[row_var, col_var]].dropna()
    if len(df_clean) < 2:
        raise StatisticsError("有效样本量不足，无法计算卡方检验。")

    ct = pd.crosstab(df_clean[row_var], df_clean[col_var])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise StatisticsError("交叉卡方检验要求行列变量均至少包含 2 个有效类别。")

    chi2_val, p_val, dof, expected = stats.chi2_contingency(ct.values, correction=False)
    n = int(ct.values.sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramer_v = math.sqrt(chi2_val / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0

    fisher_p = float("nan")
    if ct.shape == (2, 2):
        try:
            _, fisher_p = stats.fisher_exact(ct.values)
        except Exception:
            pass

    low_expected_pct = float(np.mean(expected < 5.0) * 100.0)

    summary_df = pd.DataFrame(
        [
            {
                "Test": "Pearson Chi-Square",
                "Row Variable": row_var,
                "Col Variable": col_var,
                "N": n,
                "Chi-Square": float(chi2_val),
                "df": float(dof),
                "p-value": float(p_val),
                "Cramer's V": float(cramer_v),
                "Fisher Exact p": float(fisher_p),
                "Cells Expected < 5 (%)": low_expected_pct,
            }
        ]
    )

    long_rows = []
    row_totals = ct.sum(axis=1)
    for r_idx, r_val in enumerate(ct.index):
        for c_idx, c_val in enumerate(ct.columns):
            obs = int(ct.iloc[r_idx, c_idx])
            exp = float(expected[r_idx, c_idx])
            row_pct = (obs / float(row_totals.iloc[r_idx]) * 100.0) if row_totals.iloc[r_idx] > 0 else 0.0
            long_rows.append(
                {
                    "Row": str(r_val),
                    "Column": str(c_val),
                    "Observed Count": obs,
                    "Expected Count": round(exp, 2),
                    "Row (%)": round(row_pct, 2),
                }
            )
    ct_long_df = pd.DataFrame(long_rows)
    ct_matrix_df = ct.reset_index()

    return AnalysisResult(
        analysis_type="statistics",
        tables={
            "summary": summary_df,
            "contingency_table": ct_long_df,
            "crosstab_matrix": ct_matrix_df,
        },
        metadata={
            "test_type": "chisquare",
            "row_var": row_var,
            "col_var": col_var,
            "sample_n": n,
            "cramer_v": float(cramer_v),
        },
    )
