"""心理学相关与回归分析模块（Pearson/Spearman/Kendall相关、线性回归、逻辑回归、中介与调节效应）。"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from analysis.result import AnalysisResult, AnalysisResultError


class RegressionError(Exception):
    """相关与回归模块在参数校验、计算或数据格式异常时抛出的错误。"""


def _validate_columns(
    data: pd.DataFrame, cols: Sequence[str], min_count: int = 1
) -> List[str]:
    """校验分析列名参数合法性。"""
    if not isinstance(data, pd.DataFrame):
        raise RegressionError("data 必须是 pandas.DataFrame 对象。")
    if cols is None or isinstance(cols, (str, bytes)):
        raise RegressionError("cols 必须是列名列表。")
    try:
        col_list = [str(c).strip() for c in cols if str(c).strip()]
    except TypeError as exc:
        raise RegressionError("cols 必须是可以遍历的列名列表。") from exc

    if len(col_list) < min_count:
        raise RegressionError(
            "分析需要至少 {0} 个列名。".format(min_count)
        )
    missing = [c for c in col_list if c not in data.columns]
    if missing:
        raise RegressionError(
            "数据表中不存在以下列：{0}".format(", ".join(missing))
        )
    return col_list


def analyze_correlation(
    data: pd.DataFrame,
    variables: Sequence[str],
    method: str = "pearson",
) -> AnalysisResult:
    """计算 Pearson、Spearman 或 Kendall 相关系数矩阵与显著性检验。"""
    valid_vars = _validate_columns(data, variables, min_count=2)
    method_clean = str(method).lower().strip()
    if method_clean not in ("pearson", "spearman", "kendall"):
        raise RegressionError(
            "不支持的相关类型：{0}。必须为 pearson, spearman 或 kendall。".format(method)
        )

    subset = data[valid_vars].copy()
    for col in valid_vars:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)
    if n < 3:
        raise RegressionError("有效样本量不足 (N < 3)，无法计算相关系数。")

    p = len(valid_vars)
    matrix_r = np.ones((p, p))
    matrix_p = np.zeros((p, p))

    pair_rows = []

    for i in range(p):
        for j in range(i + 1, p):
            v1, v2 = valid_vars[i], valid_vars[j]
            x, y = clean_df[v1].values, clean_df[v2].values

            if method_clean == "pearson":
                r_val, p_val = stats.pearsonr(x, y)
                # 95% CI via Fisher z transform
                z = np.arctanh(r_val)
                se_z = 1.0 / math.sqrt(n - 3) if n > 3 else 0.0
                ci_lo = float(np.tanh(z - 1.96 * se_z))
                ci_hi = float(np.tanh(z + 1.96 * se_z))
            elif method_clean == "spearman":
                r_val, p_val = stats.spearmanr(x, y)
                ci_lo, ci_hi = float("nan"), float("nan")
            else:
                r_val, p_val = stats.kendalltau(x, y)
                ci_lo, ci_hi = float("nan"), float("nan")

            r_val = float(r_val)
            p_val = float(p_val)

            matrix_r[i, j] = matrix_r[j, i] = r_val
            matrix_p[i, j] = matrix_p[j, i] = p_val

            pair_rows.append(
                {
                    "Variable 1": v1,
                    "Variable 2": v2,
                    "N": n,
                    "Correlation (r)": r_val,
                    "p-value": p_val,
                    "CI Lower": ci_lo,
                    "CI Upper": ci_hi,
                }
            )

    corr_df = pd.DataFrame(matrix_r, index=valid_vars, columns=valid_vars)
    p_df = pd.DataFrame(matrix_p, index=valid_vars, columns=valid_vars)
    details_df = pd.DataFrame(pair_rows)

    return AnalysisResult(
        analysis_type="correlation",
        tables={
            "summary": corr_df,
            "correlation_matrix": corr_df,
            "p_values": p_df,
            "correlation_details": details_df,
        },
        metadata={"method": method_clean, "sample_n": n, "variables": valid_vars},
    )


def analyze_linear_regression(
    data: pd.DataFrame,
    dependent_var: str,
    independent_vars: Sequence[str],
) -> AnalysisResult:
    """多元线性回归分析 (OLS Linear Regression)。"""
    dep = _validate_columns(data, [dependent_var], min_count=1)[0]
    indeps = _validate_columns(data, independent_vars, min_count=1)

    if dep in indeps:
        raise RegressionError("因变量不能同时出现在自变量列表中。")

    cols = [dep] + indeps
    subset = data[cols].copy()
    for col in cols:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)
    k = len(indeps)

    if n <= (k + 1):
        raise RegressionError(
            "有效样本量 (N={0}) 必须大于回归参数个数 (k+1={1})。".format(
                n, k + 1
            )
        )

    y = clean_df[dep].values.astype(float)
    x_mat = clean_df[indeps].values.astype(float)
    x_design = np.column_stack([np.ones(n), x_mat])

    try:
        beta, residuals, rank, s = np.linalg.lstsq(x_design, y, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise RegressionError("线性回归求解失败，自变量可能存在严重共线性。") from exc

    y_pred = np.dot(x_design, beta)
    e = y - y_pred

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum(e**2))
    ss_reg = max(0.0, ss_tot - ss_res)

    r_sq = ss_reg / ss_tot if ss_tot > 0 else 0.0
    r_val = math.sqrt(r_sq) if r_sq >= 0 else 0.0
    adj_r_sq = 1.0 - (1.0 - r_sq) * (n - 1.0) / (n - k - 1.0)

    mse = ss_res / (n - k - 1) if (n - k - 1) > 0 else 1e-9
    rmse = math.sqrt(mse)

    ms_reg = ss_reg / k if k > 0 else 0.0
    f_stat = ms_reg / mse if mse > 0 else 0.0
    p_val_f = float(stats.f.sf(f_stat, k, n - k - 1))

    # 标准误差与 t 检验
    try:
        cov_beta = mse * np.linalg.inv(np.dot(x_design.T, x_design))
        se_beta = np.sqrt(np.diagonal(cov_beta))
    except Exception:
        se_beta = np.zeros(k + 1)

    t_stats = beta / np.where(se_beta > 0, se_beta, 1e-9)
    p_vals_t = [float(2.0 * stats.t.sf(abs(t), df=n - k - 1)) for t in t_stats]

    # 标准化 Beta
    sy = float(np.std(y, ddof=1))
    std_beta = [float("nan")]  # 截距无标准 Beta
    for j in range(k):
        sx = float(np.std(x_mat[:, j], ddof=1))
        b_std = beta[j + 1] * (sx / sy) if sy > 0 else 0.0
        std_beta.append(b_std)

    # VIF 方差膨胀因子
    vifs = [float("nan")]  # 截距
    if k > 1:
        for j in range(k):
            x_other = np.delete(x_mat, j, axis=1)
            x_other_design = np.column_stack([np.ones(n), x_other])
            b_vif, _, _, _ = np.linalg.lstsq(x_other_design, x_mat[:, j], rcond=None)
            pred_vif = np.dot(x_other_design, b_vif)
            ss_tot_vif = np.sum((x_mat[:, j] - np.mean(x_mat[:, j])) ** 2)
            ss_res_vif = np.sum((x_mat[:, j] - pred_vif) ** 2)
            r2_vif = 1.0 - (ss_res_vif / ss_tot_vif) if ss_tot_vif > 0 else 0.0
            vif_val = 1.0 / (1.0 - r2_vif) if (1.0 - r2_vif) > 1e-9 else float("inf")
            vifs.append(vif_val)
    else:
        vifs.append(1.0)

    # 构建汇总与系数表
    summary_df = pd.DataFrame(
        [
            {
                "Model": "OLS Regression",
                "Dependent": dep,
                "Independent Count": k,
                "Sample N": n,
                "R": r_val,
                "R Square": r_sq,
                "Adjusted R Square": adj_r_sq,
                "Std Error of Est": rmse,
                "F Statistic": f_stat,
                "df1": k,
                "df2": n - k - 1,
                "p-value": p_val_f,
            }
        ]
    )

    coeff_names = ["(Intercept)"] + indeps
    t_crit = float(stats.t.ppf(0.975, df=n - k - 1))

    coeff_rows = []
    for idx, name in enumerate(coeff_names):
        b = float(beta[idx])
        se = float(se_beta[idx])
        t_v = float(t_stats[idx])
        p_v = float(p_vals_t[idx])
        s_beta = std_beta[idx]
        vif_v = vifs[idx]

        ci_lo = b - t_crit * se
        ci_hi = b + t_crit * se

        coeff_rows.append(
            {
                "Variable": name,
                "Unstandardized B": b,
                "Std Error": se,
                "Standardized Beta": s_beta,
                "t Statistic": t_v,
                "p-value": p_v,
                "95% CI Lower": ci_lo,
                "95% CI Upper": ci_hi,
                "VIF": vif_v,
            }
        )

    coeff_df = pd.DataFrame(coeff_rows)

    return AnalysisResult(
        analysis_type="regression",
        tables={
            "summary": summary_df,
            "model_summary": summary_df,
            "coefficients": coeff_df,
        },
        metadata={
            "regression_type": "linear",
            "dependent_var": dep,
            "independent_vars": indeps,
            "sample_n": n,
        },
    )


def analyze_logistic_regression(
    data: pd.DataFrame,
    dependent_var: str,
    independent_vars: Sequence[str],
) -> AnalysisResult:
    """二项 Logistic 回归分析。"""
    dep = _validate_columns(data, [dependent_var], min_count=1)[0]
    indeps = _validate_columns(data, independent_vars, min_count=1)

    cols = [dep] + indeps
    subset = data[cols].copy()
    for col in cols:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    y = clean_df[dep].values.astype(float)
    unique_y = np.unique(y)

    if len(unique_y) != 2:
        raise RegressionError("Logistic 回归的因变量必须刚好包含 2 个二元值 (0 与 1)。")

    # 规范二元编码为 0 和 1
    y_binary = np.where(y == unique_y[0], 0.0, 1.0)
    n = len(clean_df)
    k = len(indeps)

    x_mat = clean_df[indeps].values.astype(float)
    x_design = np.column_stack([np.ones(n), x_mat])

    # Iteratively Reweighted Least Squares (IRLS) 求解 Logistic 回归
    beta = np.zeros(k + 1)
    max_iter = 30
    for _ in range(max_iter):
        p_prob = 1.0 / (1.0 + np.exp(-np.dot(x_design, beta)))
        p_prob = np.clip(p_prob, 1e-9, 1.0 - 1e-9)
        w = p_prob * (1.0 - p_prob)
        w_mat = np.diag(w)

        z_vec = np.dot(x_design, beta) + (y_binary - p_prob) / w
        try:
            x_w = np.dot(x_design.T, w_mat)
            new_beta = np.linalg.solve(np.dot(x_w, x_design), np.dot(x_w, z_vec))
        except np.linalg.LinAlgError:
            break

        if np.max(np.abs(new_beta - beta)) < 1e-6:
            beta = new_beta
            break
        beta = new_beta

    p_final = 1.0 / (1.0 + np.exp(-np.dot(x_design, beta)))
    p_final = np.clip(p_final, 1e-9, 1.0 - 1e-9)

    # 似然值与伪 R 平方
    log_likelihood = float(np.sum(y_binary * np.log(p_final) + (1.0 - y_binary) * np.log(1.0 - p_final)))
    y_bar = float(np.mean(y_binary))
    null_log_likelihood = float(n * (y_bar * np.log(y_bar) + (1.0 - y_bar) * np.log(1.0 - y_bar)))

    cox_snell_r2 = float(1.0 - np.exp(-2.0 / n * (log_likelihood - null_log_likelihood)))
    max_r2 = 1.0 - np.exp(2.0 * null_log_likelihood / n)
    nagelkerke_r2 = float(cox_snell_r2 / max_r2) if max_r2 > 0 else 0.0

    # 准确率
    y_pred_class = (p_final >= 0.5).astype(float)
    accuracy = float(np.mean(y_pred_class == y_binary) * 100.0)

    # 协方差与 Wald 检验
    w_final = np.diag(p_final * (1.0 - p_final))
    try:
        cov_beta = np.linalg.inv(np.dot(np.dot(x_design.T, w_final), x_design))
        se_beta = np.sqrt(np.diagonal(cov_beta))
    except Exception:
        se_beta = np.ones(k + 1)

    wald_z = beta / np.where(se_beta > 0, se_beta, 1e-9)
    p_vals = [float(2.0 * stats.norm.sf(abs(z))) for z in wald_z]

    summary_df = pd.DataFrame(
        [
            {
                "Model": "Logistic Regression",
                "Dependent": dep,
                "Sample N": n,
                "Log-Likelihood": log_likelihood,
                "Null Log-Likelihood": null_log_likelihood,
                "Cox & Snell R2": cox_snell_r2,
                "Nagelkerke R2": nagelkerke_r2,
                "Accuracy (%)": accuracy,
            }
        ]
    )

    coeff_names = ["(Intercept)"] + indeps
    coeff_rows = []

    for idx, name in enumerate(coeff_names):
        b = float(beta[idx])
        se = float(se_beta[idx])
        z_v = float(wald_z[idx])
        p_v = float(p_vals[idx])
        or_val = math.exp(b)
        or_lo = math.exp(b - 1.96 * se)
        or_hi = math.exp(b + 1.96 * se)

        coeff_rows.append(
            {
                "Variable": name,
                "B": b,
                "Std Error": se,
                "Wald z": z_v,
                "p-value": p_v,
                "Odds Ratio (OR)": or_val,
                "OR 95% CI Lower": or_lo,
                "OR 95% CI Upper": or_hi,
            }
        )

    coeff_df = pd.DataFrame(coeff_rows)

    return AnalysisResult(
        analysis_type="regression",
        tables={
            "summary": summary_df,
            "model_summary": summary_df,
            "coefficients": coeff_df,
        },
        metadata={
            "regression_type": "logistic",
            "dependent_var": dep,
            "independent_vars": indeps,
        },
    )


def analyze_mediation(
    data: pd.DataFrame,
    x_var: str,
    mediator_var: str,
    y_var: str,
    covariates: Optional[Sequence[str]] = None,
) -> AnalysisResult:
    """中介效应分析 (Mediation Analysis & Sobel Test)。"""
    x = _validate_columns(data, [x_var], min_count=1)[0]
    m = _validate_columns(data, [mediator_var], min_count=1)[0]
    y = _validate_columns(data, [y_var], min_count=1)[0]
    covs = _validate_columns(data, covariates, min_count=0) if covariates else []

    cols = list(dict.fromkeys([x, m, y] + covs))
    subset = data[cols].copy()
    for col in cols:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)

    if n < 5:
        raise RegressionError("中介分析有效样本量不足 (N < 5)。")

    # Path a: M ~ X (+ covs)
    res_a = analyze_linear_regression(clean_df, dependent_var=m, independent_vars=[x] + covs)
    coeff_a_table = res_a.get_table("coefficients")
    a_row = coeff_a_table[coeff_a_table["Variable"] == x].iloc[0]
    a_val = float(a_row["Unstandardized B"])
    se_a = float(a_row["Std Error"])

    # Path b & c': Y ~ M + X (+ covs)
    res_b = analyze_linear_regression(clean_df, dependent_var=y, independent_vars=[m, x] + covs)
    coeff_b_table = res_b.get_table("coefficients")
    b_row = coeff_b_table[coeff_b_table["Variable"] == m].iloc[0]
    c_prime_row = coeff_b_table[coeff_b_table["Variable"] == x].iloc[0]

    b_val = float(b_row["Unstandardized B"])
    se_b = float(b_row["Std Error"])
    c_prime_val = float(c_prime_row["Unstandardized B"])

    # Path c (Total Effect): Y ~ X (+ covs)
    res_c = analyze_linear_regression(clean_df, dependent_var=y, independent_vars=[x] + covs)
    coeff_c_table = res_c.get_table("coefficients")
    c_row = coeff_c_table[coeff_c_table["Variable"] == x].iloc[0]
    c_val = float(c_row["Unstandardized B"])

    # Indirect Effect: ab = a * b
    ab_val = a_val * b_val
    # Sobel SE = sqrt(b^2 * se_a^2 + a^2 * se_b^2)
    se_ab = math.sqrt((b_val**2) * (se_a**2) + (a_val**2) * (se_b**2))
    sobel_z = ab_val / se_ab if se_ab > 0 else 0.0
    p_sobel = float(2.0 * stats.norm.sf(abs(sobel_z)))

    ab_ci_lo = ab_val - 1.96 * se_ab
    ab_ci_hi = ab_val + 1.96 * se_ab

    summary_df = pd.DataFrame(
        [
            {
                "Model": "Mediation Analysis",
                "X": x,
                "Mediator (M)": m,
                "Y": y,
                "Total Effect (c)": c_val,
                "Direct Effect (c')": c_prime_val,
                "Indirect Effect (a*b)": ab_val,
                "Indirect SE": se_ab,
                "Sobel z": sobel_z,
                "p-value": p_sobel,
                "Indirect 95% CI Lower": ab_ci_lo,
                "Indirect 95% CI Upper": ab_ci_hi,
            }
        ]
    )

    paths_df = pd.DataFrame(
        [
            {"Path": "a (X -> M)", "B": a_val, "SE": se_a, "p-value": float(a_row["p-value"])},
            {"Path": "b (M -> Y)", "B": b_val, "SE": se_b, "p-value": float(b_row["p-value"])},
            {"Path": "c (X -> Y Total)", "B": c_val, "SE": float(c_row["Std Error"]), "p-value": float(c_row["p-value"])},
            {"Path": "c' (X -> Y Direct)", "B": c_prime_val, "SE": float(c_prime_row["Std Error"]), "p-value": float(c_prime_row["p-value"])},
        ]
    )

    return AnalysisResult(
        analysis_type="regression",
        tables={
            "summary": summary_df,
            "mediation_paths": paths_df,
        },
        metadata={
            "regression_type": "mediation",
            "x": x,
            "m": m,
            "y": y,
        },
    )


def analyze_moderation(
    data: pd.DataFrame,
    x_var: str,
    moderator_var: str,
    y_var: str,
) -> AnalysisResult:
    """调节效应分析 (Moderation Analysis with Interaction Term)。"""
    x = _validate_columns(data, [x_var], min_count=1)[0]
    z = _validate_columns(data, [moderator_var], min_count=1)[0]
    y = _validate_columns(data, [y_var], min_count=1)[0]

    cols = [x, z, y]
    subset = data[cols].copy()
    for col in cols:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna().copy()
    n = len(clean_df)

    if n < 5:
        raise RegressionError("调节分析有效样本量不足 (N < 5)。")

    # 中心化处理
    clean_df["X_cent"] = clean_df[x] - clean_df[x].mean()
    clean_df["Z_cent"] = clean_df[z] - clean_df[z].mean()
    clean_df["Interaction"] = clean_df["X_cent"] * clean_df["Z_cent"]

    # 模型 1: 无交互项 Y ~ X_cent + Z_cent
    res_m1 = analyze_linear_regression(clean_df, dependent_var=y, independent_vars=["X_cent", "Z_cent"])
    r2_m1 = float(res_m1.get_table("summary").loc[0, "R Square"])

    # 模型 2: 包含交互项 Y ~ X_cent + Z_cent + Interaction
    res_m2 = analyze_linear_regression(clean_df, dependent_var=y, independent_vars=["X_cent", "Z_cent", "Interaction"])
    r2_m2 = float(res_m2.get_table("summary").loc[0, "R Square"])

    delta_r2 = max(0.0, r2_m2 - r2_m1)
    df_interaction = 1
    df_residual = n - 4

    f_change = (delta_r2 * df_residual) / (1.0 - r2_m2) if (1.0 - r2_m2) > 1e-9 else 0.0
    p_change = float(stats.f.sf(f_change, df_interaction, df_residual))

    coeff_table = res_m2.get_table("coefficients")
    inter_row = coeff_table[coeff_table["Variable"] == "Interaction"].iloc[0]

    summary_df = pd.DataFrame(
        [
            {
                "Model": "Moderation Analysis",
                "X": x,
                "Moderator (Z)": z,
                "Y": y,
                "Model 1 R2": r2_m1,
                "Model 2 R2": r2_m2,
                "Delta R2": delta_r2,
                "F Change": f_change,
                "Interaction p-value": p_change,
            }
        ]
    )

    return AnalysisResult(
        analysis_type="regression",
        tables={
            "summary": summary_df,
            "coefficients": coeff_table,
        },
        metadata={
            "regression_type": "moderation",
            "x": x,
            "moderator": z,
            "y": y,
        },
    )
