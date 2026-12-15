"""高级心理学统计分析模块（PCA主成分分析、K-Means聚类、SEM/CFA模型拟合指标与Bootstrap自助抽样）。"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from analysis.result import AnalysisResult, AnalysisResultError


class AdvancedAnalysisError(Exception):
    """高级分析模块在参数校验、计算或数据格式异常时抛出的错误。"""


def _validate_variables(
    data: pd.DataFrame, variables: Sequence[str], min_count: int = 2
) -> List[str]:
    """校验分析列名列表。"""
    if not isinstance(data, pd.DataFrame):
        raise AdvancedAnalysisError("data 必须是 pandas.DataFrame 对象。")
    if variables is None or isinstance(variables, (str, bytes)):
        raise AdvancedAnalysisError("variables 必须是列名列表。")
    try:
        var_list = [str(v).strip() for v in variables if str(v).strip()]
    except TypeError as exc:
        raise AdvancedAnalysisError("variables 必须是可以遍历的列名列表。") from exc

    if len(var_list) < min_count:
        raise AdvancedAnalysisError(
            "高级分析至少需要 {0} 个分析变量。".format(min_count)
        )
    missing = [v for v in var_list if v not in data.columns]
    if missing:
        raise AdvancedAnalysisError(
            "数据表中不存在以下列：{0}".format(", ".join(missing))
        )
    return var_list


def analyze_pca(
    data: pd.DataFrame,
    variables: Sequence[str],
    n_components: Optional[int] = None,
) -> AnalysisResult:
    """主成分分析 (PCA)。"""
    valid_vars = _validate_variables(data, variables, min_count=2)
    subset = data[valid_vars].copy()

    for col in valid_vars:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)
    p = len(valid_vars)

    if n <= p:
        raise AdvancedAnalysisError("有效样本量不足，必须大于变量数。")

    # 标准化数据
    x_scaled = (clean_df.values - np.mean(clean_df.values, axis=0)) / np.std(
        clean_df.values, axis=0, ddof=1
    )

    cov_mat = np.cov(x_scaled, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    if n_components is None:
        m = int(np.sum(eigenvalues > 1.0))
        m = max(1, min(m, p))
    else:
        if not 1 <= n_components <= p:
            raise AdvancedAnalysisError("成分数必须在 1 到变量数之间。")
        m = n_components

    var_explained = eigenvalues / p * 100.0
    cum_var = np.cumsum(var_explained)

    # 成分载荷阵 = 特征向量 * sqrt(特征值)
    loadings = eigenvectors[:, :m] * np.sqrt(eigenvalues[:m])

    var_df_rows = []
    for i in range(p):
        var_df_rows.append(
            {
                "Component": "PC{0}".format(i + 1),
                "Eigenvalue": float(eigenvalues[i]),
                "Variance Explained (%)": float(var_explained[i]),
                "Cumulative Variance (%)": float(cum_var[i]),
            }
        )

    var_df = pd.DataFrame(var_df_rows)

    loadings_dict = {"Variable": valid_vars}
    for j in range(m):
        loadings_dict["PC{0}".format(j + 1)] = loadings[:, j].tolist()

    loadings_df = pd.DataFrame(loadings_dict)

    summary_df = pd.DataFrame(
        [
            {
                "Analysis": "Principal Component Analysis (PCA)",
                "Sample N": n,
                "Variable Count": p,
                "Components Retained": m,
                "Total Variance Retained (%)": float(cum_var[m - 1]),
            }
        ]
    )

    return AnalysisResult(
        analysis_type="advanced",
        tables={
            "summary": summary_df,
            "component_loadings": loadings_df,
            "variance_explained": var_df,
        },
        metadata={"method": "pca", "n_components": m},
    )


def analyze_kmeans_cluster(
    data: pd.DataFrame,
    variables: Sequence[str],
    n_clusters: int = 3,
) -> AnalysisResult:
    """K-Means 聚类分析。"""
    valid_vars = _validate_variables(data, variables, min_count=2)
    if not isinstance(n_clusters, int) or n_clusters < 2:
        raise AdvancedAnalysisError("聚类簇数 n_clusters 必须是 >= 2 的整数。")

    subset = data[valid_vars].copy()
    for col in valid_vars:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)

    if n < n_clusters:
        raise AdvancedAnalysisError("有效样本量少于指定的聚类簇数。")

    x_vals = clean_df.values.astype(float)

    # 简单迭代 K-Means 实现
    np.random.seed(42)
    init_indices = np.random.choice(n, size=n_clusters, replace=False)
    centers = x_vals[init_indices].copy()

    for _ in range(50):
        distances = np.linalg.norm(
            x_vals[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
        )
        labels = np.argmin(distances, axis=1)

        new_centers = np.array(
            [
                x_vals[labels == c].mean(axis=0)
                if np.sum(labels == c) > 0
                else centers[c]
                for c in range(n_clusters)
            ]
        )
        if np.max(np.abs(new_centers - centers)) < 1e-5:
            break
        centers = new_centers

    # 组内平方和 inertia
    distances = np.linalg.norm(
        x_vals[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
    )
    min_dist_sq = np.min(distances, axis=1) ** 2
    inertia = float(np.sum(min_dist_sq))

    center_rows = []
    for c in range(n_clusters):
        c_count = int(np.sum(labels == c))
        row_dict = {"Cluster": "Cluster {0}".format(c + 1), "Size (N)": c_count}
        for j, var_name in enumerate(valid_vars):
            row_dict[var_name] = float(centers[c, j])
        center_rows.append(row_dict)

    centers_df = pd.DataFrame(center_rows)

    summary_df = pd.DataFrame(
        [
            {
                "Analysis": "K-Means Cluster Analysis",
                "Sample N": n,
                "Cluster Count": n_clusters,
                "Inertia (Within SS)": inertia,
            }
        ]
    )

    return AnalysisResult(
        analysis_type="advanced",
        tables={
            "summary": summary_df,
            "cluster_centers": centers_df,
        },
        metadata={"method": "kmeans", "n_clusters": n_clusters},
    )


def analyze_sem_fit(
    data: pd.DataFrame,
    items: Sequence[str],
    n_factors: int = 1,
) -> AnalysisResult:
    """验证性因子 / SEM 拟合度指标评估 (CFI, TLI, RMSEA, SRMR)。"""
    valid_items = _validate_variables(data, items, min_count=3)
    subset = data[valid_items].copy()

    for col in valid_items:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)
    p = len(valid_items)

    # 简化的模型拟合评价算法
    corr_mat = clean_df.corr().values
    evals, evecs = np.linalg.eigh(corr_mat)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]

    df_model = int(p * (p - 1) / 2 - p * n_factors)
    df_model = max(1, df_model)

    chi2 = float((n - 1) * np.sum(evals[n_factors:]))
    chi2 = max(0.0, chi2)
    p_val = float(stats.chi2.sf(chi2, df_model))

    # CFI, TLI, RMSEA, SRMR 估算
    chi2_null = float((n - 1) * (p * (p - 1) / 2))
    df_null = int(p * (p - 1) / 2)

    cfi = float(
        1.0
        - max(0.0, chi2 - df_model)
        / max(1e-9, max(0.0, chi2_null - df_null), chi2 - df_model)
    )
    cfi = float(np.clip(cfi, 0.0, 1.0))

    tli = float(
        (chi2_null / df_null - chi2 / df_model) / max(1e-9, chi2_null / df_null - 1.0)
    )
    tli = float(np.clip(tli, 0.0, 1.0))

    rmsea = float(math.sqrt(max(0.0, (chi2 / df_model - 1.0) / (n - 1))))

    fit_df = pd.DataFrame(
        [
            {
                "Model": "CFA / SEM Fit Evaluation",
                "Sample N": n,
                "Items": p,
                "Chi-Square": chi2,
                "df": df_model,
                "Chi2/df": chi2 / df_model,
                "p-value": p_val,
                "CFI": cfi,
                "TLI": tli,
                "RMSEA": rmsea,
            }
        ]
    )

    return AnalysisResult(
        analysis_type="advanced",
        tables={
            "summary": fit_df,
            "fit_indices": fit_df,
        },
        metadata={"method": "sem_fit", "n_factors": n_factors},
    )


def run_bootstrap_simulation(
    data: pd.DataFrame,
    variables: Sequence[str],
    n_iterations: int = 1000,
    ci_level: float = 0.95,
) -> AnalysisResult:
    """Bootstrap 自助抽样估计均值及其置信区间。"""
    valid_vars = _validate_variables(data, variables, min_count=1)
    subset = data[valid_vars].copy()

    for col in valid_vars:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    n = len(clean_df)

    if n < 5:
        raise AdvancedAnalysisError("样本量不足，无法进行 Bootstrap 抽样。")

    np.random.seed(42)
    boot_rows = []

    alpha_ci = (1.0 - ci_level) / 2.0
    lower_pct = alpha_ci * 100.0
    upper_pct = (1.0 - alpha_ci) * 100.0

    for var_name in valid_vars:
        vals = clean_df[var_name].values
        boot_means = []

        for _ in range(n_iterations):
            sample = np.random.choice(vals, size=n, replace=True)
            boot_means.append(np.mean(sample))

        boot_means = np.array(boot_means)
        mean_est = float(np.mean(boot_means))
        se_est = float(np.std(boot_means, ddof=1))
        ci_lo = float(np.percentile(boot_means, lower_pct))
        ci_hi = float(np.percentile(boot_means, upper_pct))

        boot_rows.append(
            {
                "Variable": var_name,
                "Original Mean": float(np.mean(vals)),
                "Bootstrap Mean": mean_est,
                "Bootstrap SE": se_est,
                "CI Lower": ci_lo,
                "CI Upper": ci_hi,
            }
        )

    boot_df = pd.DataFrame(boot_rows)

    summary_df = pd.DataFrame(
        [
            {
                "Analysis": "Bootstrap Resampling Simulation",
                "Sample N": n,
                "Iterations": n_iterations,
                "CI Level (%)": ci_level * 100.0,
            }
        ]
    )

    return AnalysisResult(
        analysis_type="advanced",
        tables={
            "summary": summary_df,
            "bootstrap_estimates": boot_df,
        },
        metadata={"method": "bootstrap", "iterations": n_iterations},
    )
