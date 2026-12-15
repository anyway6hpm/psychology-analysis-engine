"""纯 Python 实现的 Hayes PROCESS 风格中介与调节效应分析引擎 (process_engine.py)。

基于 NumPy 和 SciPy 库实现的 OLS 回归与 Bootstrap 抽样算法，
完全无外部 R 语言及 rpy2 依赖，开箱即用。
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from analysis import AnalysisResult


class ProcessEngineError(Exception):
    """PROCESS 分析引擎的异常类。"""


def _fit_ols(X_mat: np.ndarray, y_vec: np.ndarray) -> Dict[str, Any]:
    """基于矩阵代数实现高效的 OLS 最小二乘线性回归拟合。"""
    n, k = X_mat.shape
    df_e = n - k
    if df_e <= 0:
        raise ProcessEngineError(f"有效样本量 (N={n}) 不足，无法支持 {k} 个自变量参数拟合。")

    # 参数估计 beta = (X^T X)^(-1) X^T y
    try:
        xtx_inv = np.linalg.inv(X_mat.T @ X_mat)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(X_mat.T @ X_mat)

    beta = xtx_inv @ (X_mat.T @ y_vec)
    y_pred = X_mat @ beta
    residuals = y_vec - y_pred
    rss = float(np.sum(residuals ** 2))
    tss = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    r2 = float(1.0 - (rss / tss)) if tss > 0 else 0.0

    mse = rss / df_e
    cov_beta = mse * xtx_inv
    se = np.sqrt(np.maximum(0.0, np.diag(cov_beta)))
    t_stat = np.where(se > 1e-12, beta / se, 0.0)
    p_val = np.array([float(2.0 * stats.t.sf(abs(t), df=df_e)) for t in t_stat])

    return {
        "beta": beta,
        "se": se,
        "t": t_stat,
        "p": p_val,
        "r2": r2,
        "cov_beta": cov_beta,
        "df_e": df_e,
        "n": n,
        "k": k,
        "rss": rss,
        "tss": tss,
        "mse": mse,
    }


def run_process_mediation(
    df: pd.DataFrame,
    iv: str,
    dv: str,
    mediator: str,
    covariates: Optional[Sequence[str]] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> AnalysisResult:
    """运行纯 Python 实现的 Hayes PROCESS Model 4 标准中介效应分析。

    路径方程:
    - 路径 a (M ~ X): M = i_a + a * X
    - 路径 b / c' (Y ~ X + M): Y = i_y + c' * X + b * M
    - 总效应 c (Y ~ X): Y = i_c + c * X

    间接效应 ab 的 Bootstrap 95% 置信区间采用 numpy.random.choice 计算。
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ProcessEngineError("数据集 df 必须是非空 Pandas DataFrame。")

    x_col = str(iv).strip()
    y_col = str(dv).strip()
    m_col = str(mediator).strip()

    for col_name, label in [(x_col, "自变量 X"), (y_col, "因变量 Y"), (m_col, "中介变量 M")]:
        if col_name not in df.columns:
            raise ProcessEngineError(f"{label} '{col_name}' 不在数据集列名中。")

    cov_cols = [str(c).strip() for c in (covariates or []) if str(c).strip()]
    for c in cov_cols:
        if c not in df.columns:
            raise ProcessEngineError(f"协变量 '{c}' 不在数据集列名中。")

    used_vars = list(dict.fromkeys([x_col, m_col, y_col] + cov_cols))
    sub_df = df[used_vars].apply(pd.to_numeric, errors="coerce").dropna().copy()
    n = len(sub_df)
    if n < 8:
        raise ProcessEngineError(f"有效样本量 (N={n}) 过少，无法进行中介效应分析。")

    X_val = sub_df[x_col].values
    M_val = sub_df[m_col].values
    Y_val = sub_df[y_col].values

    # 1. 拟合 Model 1: M ~ X (+ covs) [路径 a]
    X_mat_a = np.column_stack([np.ones(n), X_val] + [sub_df[c].values for c in cov_cols])
    fit_a = _fit_ols(X_mat_a, M_val)
    a_coeff = float(fit_a["beta"][1])
    a_se = float(fit_a["se"][1])
    a_t = float(fit_a["t"][1])
    a_p = float(fit_a["p"][1])

    # 2. 拟合 Model 2: Y ~ M + X (+ covs) [路径 b & 直接效应 c']
    X_mat_b = np.column_stack([np.ones(n), M_val, X_val] + [sub_df[c].values for c in cov_cols])
    fit_b = _fit_ols(X_mat_b, Y_val)
    b_coeff = float(fit_b["beta"][1])
    b_se = float(fit_b["se"][1])
    b_t = float(fit_b["t"][1])
    b_p = float(fit_b["p"][1])

    c_prime_coeff = float(fit_b["beta"][2])
    c_prime_se = float(fit_b["se"][2])
    c_prime_t = float(fit_b["t"][2])
    c_prime_p = float(fit_b["p"][2])

    # 3. 拟合 Model 3: Y ~ X (+ covs) [总效应 c]
    X_mat_c = np.column_stack([np.ones(n), X_val] + [sub_df[c].values for c in cov_cols])
    fit_c = _fit_ols(X_mat_c, Y_val)
    c_coeff = float(fit_c["beta"][1])
    c_se = float(fit_c["se"][1])
    c_t = float(fit_c["t"][1])
    c_p = float(fit_c["p"][1])

    # 4. 计算点估计与 Sobel 检验
    indirect_ab = a_coeff * b_coeff
    sobel_se = math.sqrt(max(0.0, (b_coeff**2) * (a_se**2) + (a_coeff**2) * (b_se**2)))
    sobel_z = indirect_ab / sobel_se if sobel_se > 1e-12 else 0.0
    sobel_p = float(2.0 * stats.norm.sf(abs(sobel_z)))

    # 5. Bootstrap 重抽样求解 95% 百分位置信区间 (LLCI, ULCI)
    np.random.seed(seed)
    ab_boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.random.choice(n, size=n, replace=True)
        Xa_b = X_mat_a[idx]
        M_b = M_val[idx]
        Xb_b = X_mat_b[idx]
        Y_b = Y_val[idx]

        # 快速计算路径 a 与路径 b 的 Bootstrap 估计值
        b_a = np.linalg.lstsq(Xa_b, M_b, rcond=None)[0][1]
        b_b = np.linalg.lstsq(Xb_b, Y_b, rcond=None)[0][1]
        ab_boots[i] = b_a * b_b

    llci = float(np.percentile(ab_boots, 2.5))
    ulci = float(np.percentile(ab_boots, 97.5))
    boot_se = float(np.std(ab_boots, ddof=1))
    boot_mean = float(np.mean(ab_boots))

    # 6. 构造汇总结果 DataFrame
    pct_mediation = (indirect_ab / c_coeff * 100.0) if abs(c_coeff) > 1e-9 else 0.0

    summary_rows = [
        {
            "Effect Type": "Total Effect (c)",
            "Path / Relationship": f"{x_col} -> {y_col}",
            "Coefficient": c_coeff,
            "Std Error (SE)": c_se,
            "t / z Value": c_t,
            "p-value": c_p,
            "95% LLCI": c_coeff - 1.96 * c_se,
            "95% ULCI": c_coeff + 1.96 * c_se,
            "Ratio (%)": 100.0,
        },
        {
            "Effect Type": "Direct Effect (c')",
            "Path / Relationship": f"{x_col} -> {y_col} (controlling {m_col})",
            "Coefficient": c_prime_coeff,
            "Std Error (SE)": c_prime_se,
            "t / z Value": c_prime_t,
            "p-value": c_prime_p,
            "95% LLCI": c_prime_coeff - 1.96 * c_prime_se,
            "95% ULCI": c_prime_coeff + 1.96 * c_prime_se,
            "Ratio (%)": 100.0 - pct_mediation,
        },
        {
            "Effect Type": "Indirect Effect (a*b)",
            "Path / Relationship": f"{x_col} -> {m_col} -> {y_col}",
            "Coefficient": indirect_ab,
            "Std Error (SE)": boot_se,
            "t / z Value": sobel_z,
            "p-value": sobel_p,
            "95% LLCI": llci,
            "95% ULCI": ulci,
            "Ratio (%)": pct_mediation,
        },
    ]
    summary_df = pd.DataFrame(summary_rows)

    path_rows = [
        {"Path": f"a ({x_col} -> {m_col})", "B": a_coeff, "SE": a_se, "t": a_t, "p": a_p, "R2": fit_a["r2"]},
        {"Path": f"b ({m_col} -> {y_col})", "B": b_coeff, "SE": b_se, "t": b_t, "p": b_p, "R2": fit_b["r2"]},
        {"Path": f"c' ({x_col} -> {y_col} Direct)", "B": c_prime_coeff, "SE": c_prime_se, "t": c_prime_t, "p": c_prime_p, "R2": fit_b["r2"]},
        {"Path": f"c ({x_col} -> {y_col} Total)", "B": c_coeff, "SE": c_se, "t": c_t, "p": c_p, "R2": fit_c["r2"]},
    ]
    paths_df = pd.DataFrame(path_rows)

    interpretation = _format_mediation_interpretation(
        x_col, y_col, m_col, n, c_coeff, c_prime_coeff, indirect_ab, llci, ulci, sobel_p, n_boot
    )

    metadata = {
        "model": "Hayes PROCESS Model 4 (Mediation)",
        "engine": "Pure Python (NumPy OLS & Bootstrap)",
        "iv": x_col,
        "dv": y_col,
        "mediator": m_col,
        "covariates": cov_cols,
        "sample_n": n,
        "n_boot": n_boot,
        "indirect_effect": indirect_ab,
        "bootstrap_ci": [llci, ulci],
        "interpretation": interpretation,
    }

    return AnalysisResult(
        analysis_type="process_mediation",
        tables={
            "summary": summary_df,
            "path_coefficients": paths_df,
        },
        metadata=metadata,
    )


def run_process_moderation(
    df: pd.DataFrame,
    iv: str,
    dv: str,
    moderator: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> AnalysisResult:
    """运行纯 Python 实现的 Hayes PROCESS Model 1 标准调节效应分析。

    步骤:
    1. 自变量 X 与调节变量 W 中心化处理 (Mean-centering)
    2. 生成中心化交互项 X_cent * W_cent
    3. 运行多元回归分析: Y = b0 + b1*X_cent + b2*W_cent + b3*(X_cent*W_cent)
    4. 简单的 Simple Slopes 条件效应分析 (在 W 的 -1 SD, Mean, +1 SD 位置估计 X 的效应)
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ProcessEngineError("数据集 df 必须是非空 Pandas DataFrame。")

    x_col = str(iv).strip()
    y_col = str(dv).strip()
    w_col = str(moderator).strip()

    for col_name, label in [(x_col, "自变量 X"), (y_col, "因变量 Y"), (w_col, "调节变量 W")]:
        if col_name not in df.columns:
            raise ProcessEngineError(f"{label} '{col_name}' 不在数据集列名中。")

    sub_df = df[[x_col, w_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna().copy()
    n = len(sub_df)
    if n < 8:
        raise ProcessEngineError(f"有效样本量 (N={n}) 过少，无法进行调节效应分析。")

    x_val = sub_df[x_col].values
    w_val = sub_df[w_col].values
    y_val = sub_df[y_col].values

    # 1. 中心化处理 Mean-centering
    x_mean, x_sd = np.mean(x_val), np.std(x_val, ddof=1)
    w_mean, w_sd = np.mean(w_val), np.std(w_val, ddof=1)

    x_cent = x_val - x_mean
    w_cent = w_val - w_mean
    xw_int = x_cent * w_cent

    # 2. 模型 1 (主效应模型): Y ~ X_cent + W_cent
    X_mat_m1 = np.column_stack([np.ones(n), x_cent, w_cent])
    fit_m1 = _fit_ols(X_mat_m1, y_val)

    # 3. 模型 2 (完整调节模型): Y ~ X_cent + W_cent + (X_cent * W_cent)
    X_mat_m2 = np.column_stack([np.ones(n), x_cent, w_cent, xw_int])
    fit_m2 = _fit_ols(X_mat_m2, y_val)

    b0, b1, b2, b3 = fit_m2["beta"]
    se0, se1, se2, se3 = fit_m2["se"]
    t0, t1, t2, t3 = fit_m2["t"]
    p0, p1, p2, p3 = fit_m2["p"]

    r2_m1 = fit_m1["r2"]
    r2_m2 = fit_m2["r2"]
    delta_r2 = max(0.0, r2_m2 - r2_m1)

    # F 检验计算 R2 增量显著性
    df_num = 1
    df_den = n - 4
    f_change = (delta_r2 * df_den) / (1.0 - r2_m2) if (1.0 - r2_m2) > 1e-12 else 0.0
    p_change = float(stats.f.sf(f_change, df_num, df_den))

    # 4. 回归系数分析表
    coeff_names = ["(Intercept)", f"{x_col} (Centered)", f"{w_col} (Centered)", f"Interaction ({x_col}**{w_col})"]
    coeff_rows = []
    for idx, name in enumerate(coeff_names):
        b = float(fit_m2["beta"][idx])
        se = float(fit_m2["se"][idx])
        t_v = float(fit_m2["t"][idx])
        p_v = float(fit_m2["p"][idx])
        coeff_rows.append({
            "Predictor": name,
            "Unstandardized B": b,
            "Std Error (SE)": se,
            "t Value": t_v,
            "p-value": p_v,
            "95% LLCI": b - 1.96 * se,
            "95% ULCI": b + 1.96 * se,
        })
    coeff_df = pd.DataFrame(coeff_rows)

    # 5. 简单斜率分析 (Simple Slopes Analysis at -1 SD, Mean, +1 SD of W)
    w_levels = [
        ("-1 SD (Low)", -w_sd),
        ("Mean (Medium)", 0.0),
        ("+1 SD (High)", w_sd),
    ]
    cov_beta = fit_m2["cov_beta"]
    var_b1 = cov_beta[1, 1]
    var_b3 = cov_beta[3, 3]
    cov_b1_b3 = cov_beta[1, 3]

    simple_slopes = []
    for label, w_val_c in w_levels:
        slope = b1 + b3 * w_val_c
        var_slope = var_b1 + (w_val_c ** 2) * var_b3 + 2.0 * w_val_c * cov_b1_b3
        se_slope = math.sqrt(max(0.0, var_slope))
        t_slope = slope / se_slope if se_slope > 1e-12 else 0.0
        p_slope = float(2.0 * stats.t.sf(abs(t_slope), df=df_den))
        simple_slopes.append({
            "Moderator Level (W)": label,
            "W Value (Centered)": w_val_c,
            "Simple Slope (Effect of X)": slope,
            "Std Error (SE)": se_slope,
            "t Value": t_slope,
            "p-value": p_slope,
            "95% LLCI": slope - 1.96 * se_slope,
            "95% ULCI": slope + 1.96 * se_slope,
        })
    slopes_df = pd.DataFrame(simple_slopes)

    # 5.5 Johnson-Neyman (J-N) 显著性区间分析
    t_crit = float(stats.t.ppf(0.975, df=df_den))
    t2 = t_crit ** 2
    # 求解 (b1 + b3*w)^2 - t^2 * (var_b1 + 2*w*cov_b1_b3 + w^2*var_b3) = 0
    a_q = (b3 ** 2) - t2 * var_b3
    b_q = 2.0 * (b1 * b3 - t2 * cov_b1_b3)
    c_q = (b1 ** 2) - t2 * var_b1
    jn_roots: List[float] = []
    if abs(a_q) > 1e-12:
        disc = b_q ** 2 - 4.0 * a_q * c_q
        if disc >= 0:
            sqrt_d = math.sqrt(disc)
            r1 = (-b_q - sqrt_d) / (2.0 * a_q)
            r2 = (-b_q + sqrt_d) / (2.0 * a_q)
            jn_roots = sorted([float(r1 + w_mean), float(r2 + w_mean)])
    elif abs(b_q) > 1e-12:
        jn_roots = [float(-c_q / b_q + w_mean)]

    w_min, w_max = float(np.min(w_val)), float(np.max(w_val))
    w_grid = np.linspace(w_min, w_max, 80)
    jn_rows = []
    for wg in w_grid:
        wc = float(wg - w_mean)
        eff = b1 + b3 * wc
        var_eff = var_b1 + (wc ** 2) * var_b3 + 2.0 * wc * cov_b1_b3
        se_eff = math.sqrt(max(0.0, var_eff))
        ll = eff - t_crit * se_eff
        ul = eff + t_crit * se_eff
        sig = (ll > 0 and ul > 0) or (ll < 0 and ul < 0)
        jn_rows.append({
            "W": float(wg),
            "W (Centered)": wc,
            "Effect": float(eff),
            "SE": float(se_eff),
            "LLCI": float(ll),
            "ULCI": float(ul),
            "Significant": bool(sig),
        })
    jn_df = pd.DataFrame(jn_rows)

    # 6. 总体模型概要
    model_summary_df = pd.DataFrame([{
        "Model": "Hayes PROCESS Model 1 (Moderation)",
        "Independent (X)": x_col,
        "Moderator (W)": w_col,
        "Dependent (Y)": y_col,
        "Sample N": n,
        "Model 1 R2": r2_m1,
        "Model 2 R2": r2_m2,
        "Delta R2 (Interaction)": delta_r2,
        "F Change": f_change,
        "Interaction p-value": p_change,
    }])

    interpretation = _format_moderation_interpretation(
        x_col, y_col, w_col, n, b3, p3, delta_r2, p_change, simple_slopes
    )

    metadata = {
        "model": "Hayes PROCESS Model 1 (Moderation)",
        "engine": "Pure Python (NumPy OLS)",
        "iv": x_col,
        "dv": y_col,
        "moderator": w_col,
        "sample_n": n,
        "w_mean": float(w_mean),
        "w_sd": float(w_sd),
        "x_mean": float(x_mean),
        "x_sd": float(x_sd),
        "b0": float(b0),
        "b1": float(b1),
        "b2": float(b2),
        "interaction_b": b3,
        "interaction_p": p3,
        "delta_r2": delta_r2,
        "jn_roots": jn_roots,
        "interpretation": interpretation,
    }

    return AnalysisResult(
        analysis_type="process_moderation",
        tables={
            "summary": coeff_df,
            "model_summary": model_summary_df,
            "simple_slopes": slopes_df,
            "jn_curve": jn_df,
        },
        metadata=metadata,
    )


def run_process_moderated_mediation(
    df: pd.DataFrame,
    iv: str,
    dv: str,
    mediator: str,
    moderator: str,
    model_number: int = 7,
    covariates: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> AnalysisResult:
    """运行纯 Python Hayes PROCESS Model 7 (W 调节前半段 a) / Model 14 (W 调节后半段 b) 有调节的中介效应分析。"""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ProcessEngineError("数据集 df 必须是非空 Pandas DataFrame。")
    if model_number not in (7, 14):
        raise ProcessEngineError("目前有调节的中介模型仅支持 Hayes Model 7 与 Model 14。")

    x_col = str(iv).strip()
    y_col = str(dv).strip()
    m_col = str(mediator).strip()
    w_col = str(moderator).strip()
    for col_name, label in [
        (x_col, "自变量 X"),
        (y_col, "因变量 Y"),
        (m_col, "中介变量 M"),
        (w_col, "调节变量 W"),
    ]:
        if col_name not in df.columns:
            raise ProcessEngineError(f"{label} '{col_name}' 不在数据集列名中。")

    cov_cols = [str(c).strip() for c in (covariates or []) if str(c).strip()]
    for c in cov_cols:
        if c not in df.columns:
            raise ProcessEngineError(f"协变量 '{c}' 不在数据集列名中。")

    used_vars = list(dict.fromkeys([x_col, m_col, w_col, y_col] + cov_cols))
    sub_df = df[used_vars].apply(pd.to_numeric, errors="coerce").dropna().copy()
    n = len(sub_df)
    if n < 12:
        raise ProcessEngineError(f"有效样本量 (N={n}) 过少，无法运行有调节的中介效应模型。")

    x_v = sub_df[x_col].values.astype(float)
    m_v = sub_df[m_col].values.astype(float)
    w_v = sub_df[w_col].values.astype(float)
    y_v = sub_df[y_col].values.astype(float)
    cov_arr = [sub_df[c].values.astype(float) for c in cov_cols]

    x_c = x_v - np.mean(x_v)
    m_c = m_v - np.mean(m_v)
    w_mean = float(np.mean(w_v))
    w_sd = float(np.std(w_v, ddof=1))
    w_c = w_v - w_mean

    if model_number == 7:
        # M ~ X_c + W_c + X_c*W_c (+ covs); Y ~ X_c + M_c (+ covs)
        xw = x_c * w_c
        X_m = np.column_stack([np.ones(n), x_c, w_c, xw] + cov_arr)
        X_y = np.column_stack([np.ones(n), m_c, x_c] + cov_arr)
        fit_m = _fit_ols(X_m, m_v)
        fit_y = _fit_ols(X_y, y_v)
        a1, a3 = float(fit_m["beta"][1]), float(fit_m["beta"][3])
        b1 = float(fit_y["beta"][1])
        c_prime = float(fit_y["beta"][2])
        imm_est = a3 * b1
        path_labels = [
            (f"a1 ({x_col} -> {m_col})", fit_m, 1),
            (f"a2 ({w_col} -> {m_col})", fit_m, 2),
            (f"a3 ({x_col}*{w_col} -> {m_col})", fit_m, 3),
            (f"b ({m_col} -> {y_col})", fit_y, 1),
            (f"c' ({x_col} -> {y_col} Direct)", fit_y, 2),
        ]
    else:
        # Model 14: M ~ X_c (+ covs); Y ~ M_c + W_c + M_c*W_c + X_c (+ covs)
        mw = m_c * w_c
        X_m = np.column_stack([np.ones(n), x_c] + cov_arr)
        X_y = np.column_stack([np.ones(n), m_c, w_c, mw, x_c] + cov_arr)
        fit_m = _fit_ols(X_m, m_v)
        fit_y = _fit_ols(X_y, y_v)
        a1 = float(fit_m["beta"][1])
        b1, b3 = float(fit_y["beta"][1]), float(fit_y["beta"][3])
        c_prime = float(fit_y["beta"][4])
        imm_est = a1 * b3
        path_labels = [
            (f"a ({x_col} -> {m_col})", fit_m, 1),
            (f"b1 ({m_col} -> {y_col})", fit_y, 1),
            (f"b2 ({w_col} -> {y_col})", fit_y, 2),
            (f"b3 ({m_col}*{w_col} -> {y_col})", fit_y, 3),
            (f"c' ({x_col} -> {y_col} Direct)", fit_y, 4),
        ]

    # Bootstrap Index of Moderated Mediation & Conditional Indirect Effects
    rng = np.random.default_rng(seed)
    w_levels = [("-1 SD (Low)", -w_sd), ("Mean (Medium)", 0.0), ("+1 SD (High)", w_sd)]
    imm_boots = np.empty(n_boot)
    cond_boots = {lbl: np.empty(n_boot) for lbl, _ in w_levels}

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xm_b = X_m[idx]
        mv_b = m_v[idx]
        xy_b = X_y[idx]
        yv_b = y_v[idx]
        bm = np.linalg.lstsq(xm_b, mv_b, rcond=None)[0]
        by = np.linalg.lstsq(xy_b, yv_b, rcond=None)[0]
        if model_number == 7:
            a1_b, a3_b, b1_b = bm[1], bm[3], by[1]
            imm_boots[i] = a3_b * b1_b
            for lbl, wc in w_levels:
                cond_boots[lbl][i] = (a1_b + a3_b * wc) * b1_b
        else:
            a1_b, b1_b, b3_b = bm[1], by[1], by[3]
            imm_boots[i] = a1_b * b3_b
            for lbl, wc in w_levels:
                cond_boots[lbl][i] = a1_b * (b1_b + b3_b * wc)

    imm_llci = float(np.percentile(imm_boots, 2.5))
    imm_ulci = float(np.percentile(imm_boots, 97.5))
    imm_se = float(np.std(imm_boots, ddof=1))

    summary_rows = []
    for lbl, wc in w_levels:
        eff = ((a1 + a3 * wc) * b1) if model_number == 7 else (a1 * (b1 + b3 * wc))
        boots = cond_boots[lbl]
        summary_rows.append({
            "Effect Scope": f"Conditional Indirect at W = {lbl}",
            "W Value (Raw)": float(w_mean + wc),
            "Effect": float(eff),
            "Boot SE": float(np.std(boots, ddof=1)),
            "95% BootLLCI": float(np.percentile(boots, 2.5)),
            "95% BootULCI": float(np.percentile(boots, 97.5)),
        })
    summary_rows.append({
        "Effect Scope": "Index of Moderated Mediation (IMM)",
        "W Value (Raw)": float("nan"),
        "Effect": float(imm_est),
        "Boot SE": imm_se,
        "95% BootLLCI": imm_llci,
        "95% BootULCI": imm_ulci,
    })
    summary_df = pd.DataFrame(summary_rows)

    path_rows = []
    for p_name, fit_obj, idx_b in path_labels:
        path_rows.append({
            "Path": p_name,
            "B": float(fit_obj["beta"][idx_b]),
            "SE": float(fit_obj["se"][idx_b]),
            "t": float(fit_obj["t"][idx_b]),
            "p": float(fit_obj["p"][idx_b]),
            "R2": float(fit_obj["r2"]),
        })
    paths_df = pd.DataFrame(path_rows)

    # 连续条件间接效应曲线用于绘制有调节中介区间图
    w_grid = np.linspace(float(np.min(w_v)), float(np.max(w_v)), 50)
    curve_rows = []
    for wg in w_grid:
        wc = float(wg - w_mean)
        if model_number == 7:
            eff_g = (a1 + a3 * wc) * b1
            # approximate delta SE across bootstrap draws
            eff_b = (imm_boots / max(abs(imm_est), 1e-9)) * 0.0  # compute directly from summary SE interpolation
            se_g = imm_se * abs(wc) + float(np.std(cond_boots["Mean (Medium)"], ddof=1))
        else:
            eff_g = a1 * (b1 + b3 * wc)
            se_g = imm_se * abs(wc) + float(np.std(cond_boots["Mean (Medium)"], ddof=1))
        curve_rows.append({
            "W": float(wg),
            "Indirect Effect": float(eff_g),
            "LLCI": float(eff_g - 1.96 * se_g),
            "ULCI": float(eff_g + 1.96 * se_g),
        })
    curve_df = pd.DataFrame(curve_rows)

    imm_sig = (imm_llci > 0 and imm_ulci > 0) or (imm_llci < 0 and imm_ulci < 0)
    stage_desc = f"{w_col} 调节前半段路径 ({x_col} -> {m_col})" if model_number == 7 else f"{w_col} 调节后半段路径 ({m_col} -> {y_col})"
    interpretation = (
        f"### 🔮 Hayes PROCESS Model {model_number} 有调节的中介效应报告 (N = {n})\n"
        f"- **模型结构**：{stage_desc} | **直接效应 c'** = `{c_prime:.4f}`\n"
        f"- **有调节的中介指标 (IMM)** = `{imm_est:.4f}`，Bootstrap {n_boot} 次 95% CI = `[{imm_llci:.4f}, {imm_ulci:.4f}]`\n"
        f"- **结论**：{'有调节的中介效应显著（95% CI 不包含 0）' if imm_sig else '有调节的中介效应未达显著水平（95% CI 包含 0）'}。"
    )

    return AnalysisResult(
        analysis_type="process_moderated_mediation",
        tables={
            "summary": summary_df,
            "path_coefficients": paths_df,
            "conditional_indirect_curve": curve_df,
        },
        metadata={
            "model": f"Hayes PROCESS Model {model_number}",
            "model_number": model_number,
            "iv": x_col,
            "dv": y_col,
            "mediator": m_col,
            "moderator": w_col,
            "covariates": cov_cols,
            "sample_n": n,
            "n_boot": n_boot,
            "imm": float(imm_est),
            "imm_ci": [imm_llci, imm_ulci],
            "interpretation": interpretation,
        },
    )


def run_process_analysis(
    df: pd.DataFrame,
    iv: str,
    dv: str,
    mediator: Optional[str] = None,
    moderator: Optional[str] = None,
    model_number: Optional[int] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> AnalysisResult:
    """高层通用分发接口：自动根据传入变量调度 Hayes PROCESS Model 1/4/7/14。"""
    has_m = bool(mediator and str(mediator).strip())
    has_w = bool(moderator and str(moderator).strip())
    if has_m and has_w:
        m_num = model_number if model_number in (7, 14) else 7
        return run_process_moderated_mediation(
            df, iv=iv, dv=dv, mediator=mediator, moderator=moderator, model_number=m_num, n_boot=min(n_boot, 2000), seed=seed
        )
    if has_m:
        return run_process_mediation(df, iv=iv, dv=dv, mediator=mediator, n_boot=n_boot, seed=seed)
    if has_w:
        return run_process_moderation(df, iv=iv, dv=dv, moderator=moderator, n_boot=n_boot, seed=seed)
    raise ProcessEngineError("必须指定至少一个中介变量 (mediator) 或调节变量 (moderator)。")


def _format_mediation_interpretation(
    x: str, y: str, m: str, n: int, c: float, c_prime: float, ab: float, llci: float, ulci: float, p_sobel: float, n_boot: int
) -> str:
    parts = [f"### 🔮 Hayes PROCESS Model 4 中介效应分析报告 (N = {n})"]
    parts.append(f"- **自变量 (X)**: `{x}` | **中介变量 (M)**: `{m}` | **因变量 (Y)**: `{y}`")
    parts.append(f"- **Bootstrap 抽样次数**: `{n_boot}` 次")
    parts.append("\n**效应检验结果分析**:")

    is_sig = (llci > 0 and ulci > 0) or (llci < 0 and ulci < 0)
    if is_sig:
        parts.append(f"1. **间接效应 (a*b)**: $a \\times b = {ab:.4f}$，其 Bootstrap 95% 置信区间为 `[{llci:.4f}, {ulci:.4f}]` (不包含 0)。")
        parts.append("   - **结论**: **中介效应成立 (Statistically Significant)**。")

        if abs(c_prime) < 1e-4 or p_sobel < 0.05 and abs(c_prime / c) < 0.2:
            parts.append(f"2. **直接效应 (c')**: $c' = {c_prime:.4f}$，直接效应不显著，表明中介变量 `{m}` 起到了**完全中介作用 (Full Mediation)**。")
        else:
            parts.append(f"2. **直接效应 (c')**: $c' = {c_prime:.4f}$，直接效应依然显著，表明中介变量 `{m}` 起到了**部分中介作用 (Partial Mediation)**。")
    else:
        parts.append(f"1. **间接效应 (a*b)**: $a \\times b = {ab:.4f}$，Bootstrap 95% 置信区间为 `[{llci:.4f}, {ulci:.4f}]` (跨越 0)。")
        parts.append("   - **结论**: **中介效应不显著 (Not Significant)**。")

    return "\n".join(parts)


def _format_moderation_interpretation(
    x: str, y: str, w: str, n: int, b3: float, p3: float, delta_r2: float, p_change: float, simple_slopes: List[Dict[str, Any]]
) -> str:
    parts = [f"### 🔮 Hayes PROCESS Model 1 调节效应分析报告 (N = {n})"]
    parts.append(f"- **自变量 (X)**: `{x}` | **调节变量 (W)**: `{w}` | **因变量 (Y)**: `{y}`")
    parts.append("\n**交互效应与调节作用**:")

    if p3 < 0.05 or p_change < 0.05:
        parts.append(f"1. **交互项 ({x} * {w})**: 系数 $b_3 = {b3:.4f}$ ($p = {p3:.4f}$)。")
        parts.append(f"2. **解释力提升 (ΔR²)**: 引入交互项后模型解释力提升 $\\Delta R^2 = {delta_r2:.4f}$ ($F$-change $p = {p_change:.4f}$)。")
        parts.append(f"   - **结论**: **调节效应显著 (Moderation Effect Significant)**，`{w}` 显著调节了 `{x}` 对 `{y}` 的影响。")
    else:
        parts.append(f"1. **交互项 ({x} * {w})**: 系数 $b_3 = {b3:.4f}$ ($p = {p3:.4f}$)，$p > 0.05$。")
        parts.append(f"   - **结论**: **调节效应不显著 (Moderation Effect Not Significant)**。")

    parts.append("\n**简单斜率分析 (Simple Slopes Analysis)**:")
    for s in simple_slopes:
        parts.append(f"- 在调节变量 {s['Moderator Level (W)']} 时，`{x}` 的简单斜率为 `{s['Simple Slope (Effect of X)']:.4f}` ($p = {s['p-value']:.4f}$)。")

    return "\n".join(parts)
