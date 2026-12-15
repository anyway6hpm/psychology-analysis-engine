"""心理学效度分析模块（KMO、Bartlett 球形检验、探索性因子分析 EFA、公因子方差与碎石图）。"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from analysis.result import AnalysisResult, AnalysisResultError


class ValidityError(Exception):
    """效度分析模块在参数校验、计算或数据格式异常时抛出的错误。"""


def _validate_items(
    data: pd.DataFrame, items: Sequence[str]
) -> List[str]:
    """校验分析列参数合法性并确认列存在于数据表中。"""
    if not isinstance(data, pd.DataFrame):
        raise ValidityError("data 必须是 pandas.DataFrame 对象。")
    if items is None or isinstance(items, (str, bytes)):
        raise ValidityError("items 必须是包含至少三个列名的可遍历列表。")
    try:
        item_list = [str(item).strip() for item in items if str(item).strip()]
    except TypeError as exc:
        raise ValidityError("items 必须是可以遍历的列名列表。") from exc

    if len(item_list) < 3:
        raise ValidityError("效度/因子分析至少需要 3 个分析题目（items）。")

    missing = [item for item in item_list if item not in data.columns]
    if missing:
        raise ValidityError(
            "数据表中不存在以下分析题目：{0}".format(", ".join(missing))
        )
    return item_list


def _calculate_kmo(df: pd.DataFrame) -> Tuple[float, pd.Series]:
    """计算整体 KMO 检验值及各变量的取样适当性度量 MSA。"""
    corr_matrix = df.corr().values
    p = corr_matrix.shape[0]

    try:
        inv_corr = np.linalg.inv(corr_matrix)
    except np.linalg.LinAlgError as exc:
        raise ValidityError("相关系数矩阵奇异（不可逆），无法计算 KMO。") from exc

    # 反影像相关矩阵 partial correlation matrix
    diag_inv = np.diag(1.0 / np.sqrt(np.diag(inv_corr)))
    anti_image_corr = -diag_inv.dot(inv_corr).dot(diag_inv)
    np.fill_diagonal(anti_image_corr, 0.0)

    r_sq = corr_matrix**2
    a_sq = anti_image_corr**2
    np.fill_diagonal(r_sq, 0.0)

    # 整体 KMO
    kmo_num = np.sum(r_sq)
    kmo_denom = kmo_num + np.sum(a_sq)
    kmo_overall = float(kmo_num / kmo_denom) if kmo_denom > 0 else 0.0

    # 各变量 MSA
    msa_num = np.sum(r_sq, axis=1)
    msa_denom = msa_num + np.sum(a_sq, axis=1)
    msa_per_item = np.where(msa_denom > 0, msa_num / msa_denom, 0.0)

    return float(kmo_overall), pd.Series(msa_per_item, index=df.columns)


def _calculate_bartlett(
    df: pd.DataFrame, n_samples: int
) -> Tuple[float, int, float]:
    """计算 Bartlett 球形检验卡方值、自由度与 p 值。"""
    p = df.shape[1]
    corr_matrix = df.corr().values
    det_corr = float(np.linalg.det(corr_matrix))

    if det_corr <= 0:
        # 当行列式接近零或小于零时，判定为非正定极高相关
        det_corr = 1e-15

    df_degrees = int(p * (p - 1) / 2)
    # Bartlett 公式: chi2 = - (n - 1 - (2p + 5)/6) * ln(|R|)
    stat = -((n_samples - 1.0 - (2.0 * p + 5.0) / 6.0) * math.log(det_corr))
    stat = max(0.0, float(stat))
    p_value = float(stats.chi2.sf(stat, df_degrees))

    return stat, df_degrees, p_value


def _varimax_rotation(
    loadings: np.ndarray, max_iter: int = 100, tol: 1e-6 = 1e-6
) -> np.ndarray:
    """实施方差最大正交旋转 (Varimax Rotation)。"""
    n_rows, n_cols = loadings.shape
    if n_cols <= 1:
        return loadings.copy()

    rotation_matrix = np.eye(n_cols)
    var = loadings.copy()

    for _ in range(max_iter):
        d_var = np.dot(
            loadings, np.dot(rotation_matrix, np.eye(n_cols))
        )  # Current rotated loadings
        u, s, vh = np.linalg.svd(
            np.dot(
                loadings.T,
                d_var**3
                - (1.0 / n_rows)
                * np.dot(d_var, np.ones((n_cols, 1)))
                * np.sum(d_var**2, axis=0),
            )
        )
        new_rotation = np.dot(u, vh)
        if np.max(np.abs(new_rotation - rotation_matrix)) < tol:
            break
        rotation_matrix = new_rotation

    return np.dot(loadings, rotation_matrix)


def analyze_validity(
    data: pd.DataFrame,
    items: Sequence[str],
    n_factors: Optional[int] = None,
    rotate: bool = True,
) -> AnalysisResult:
    """对给定题目进行结构效度分析（KMO、Bartlett 检验、EFA 及碎石图数据）。

    Args:
        data: 包含数据的 DataFrame。
        items: 用于效度分析的列名列表（至少 3 项）。
        n_factors: 因子提取数量。若为 None，按 Kaiser 标准（特征值 > 1）自动选择。
        rotate: 是否进行 Varimax 正交旋转。

    Returns:
        包含 kmo_bartlett、factor_loadings、variance_explained 和 scree_plot_data 的 AnalysisResult。
    """
    valid_items = _validate_items(data, items)
    subset = data[valid_items].copy()

    for col in valid_items:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    valid_n = len(clean_df)
    p = len(valid_items)

    if valid_n <= p:
        raise ValidityError(
            "有效样本量 (N={0}) 必须大于分析变量数 (p={1})。".format(
                valid_n, p
            )
        )

    # 1. KMO 与 Bartlett 检验
    kmo_overall, msa_series = _calculate_kmo(clean_df)
    chi2_stat, df_degrees, p_val = _calculate_bartlett(clean_df, valid_n)

    kmo_bartlett_df = pd.DataFrame(
        [
            {
                "Valid N": valid_n,
                "Item Count": p,
                "KMO Overall": kmo_overall,
                "Bartlett Chi-Square": chi2_stat,
                "Bartlett df": df_degrees,
                "Bartlett p-value": p_val,
            }
        ]
    )

    # 2. 因子提取与特征值计算
    corr_matrix = clean_df.corr().values
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)

    # 按特征值从大到小降序排列
    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors = eigenvectors[:, sorted_idx]

    # 特征值可能出现极微小负数（由于浮点精度），截断为非负
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    # 确定因子提取个数
    if n_factors is None:
        extracted_m = int(np.sum(eigenvalues > 1.0))
        extracted_m = max(1, min(extracted_m, p))
    else:
        if not isinstance(n_factors, int) or isinstance(n_factors, bool):
            raise ValidityError("n_factors 必须是正整数。")
        if not 1 <= n_factors <= p:
            raise ValidityError(
                "提取因子数必须在 1 到变量数 ({0}) 之间。".format(p)
            )
        extracted_m = n_factors

    # 方差贡献率
    var_explained = eigenvalues / p * 100.0
    cum_var_explained = np.cumsum(var_explained)

    var_explained_rows = []
    for i in range(p):
        var_explained_rows.append(
            {
                "Component": "Factor {0}".format(i + 1),
                "Eigenvalue": float(eigenvalues[i]),
                "Variance Explained (%)": float(var_explained[i]),
                "Cumulative Variance (%)": float(cum_var_explained[i]),
            }
        )
    variance_explained_df = pd.DataFrame(var_explained_rows)

    # 碎石图数据 (Scree Plot Data) + Horn's 平行分析 95% 随机特征值阈值
    rng_pa = np.random.default_rng(42)
    pa_eigs = np.zeros((30, p), dtype=float)
    for b_idx in range(30):
        rand_mat = rng_pa.normal(0.0, 1.0, size=(valid_n, p))
        rand_corr = np.corrcoef(rand_mat, rowvar=False)
        r_evals = np.linalg.eigvalsh(rand_corr)
        pa_eigs[b_idx, :] = np.sort(np.clip(r_evals, 0.0, None))[::-1]
    pa_95 = np.percentile(pa_eigs, 95, axis=0)

    scree_rows = [
        {
            "Factor Number": i + 1,
            "Eigenvalue": float(eigenvalues[i]),
            "Random Eigenvalue (95%)": float(pa_95[i]),
        }
        for i in range(p)
    ]
    scree_df = pd.DataFrame(scree_rows)

    # 未旋转因子载荷矩阵: L = V_m * diag(sqrt(lambda_m))
    top_eigenvalues = eigenvalues[:extracted_m]
    top_eigenvectors = eigenvectors[:, :extracted_m]
    raw_loadings = top_eigenvectors * np.sqrt(top_eigenvalues)

    # 正交旋转 (Varimax)
    if rotate and extracted_m > 1:
        final_loadings = _varimax_rotation(raw_loadings)
    else:
        final_loadings = raw_loadings

    # 调整符号使每列最大的载荷值为正数，利于解释
    for j in range(extracted_m):
        max_idx = np.argmax(np.abs(final_loadings[:, j]))
        if final_loadings[max_idx, j] < 0:
            final_loadings[:, j] = -final_loadings[:, j]

    # 公因子方差 h^2 与 唯一性 u^2
    communality = np.sum(final_loadings**2, axis=1)
    uniqueness = 1.0 - communality

    # 构建 Factor Loadings 表格
    loadings_dict = {"Item": valid_items}
    for j in range(extracted_m):
        loadings_dict["Factor {0}".format(j + 1)] = final_loadings[:, j].tolist()

    loadings_dict["Communality (h^2)"] = communality.tolist()
    loadings_dict["Uniqueness (u^2)"] = uniqueness.tolist()
    loadings_dict["MSA"] = msa_series.tolist()

    loadings_df = pd.DataFrame(loadings_dict)

    metadata = {
        "items": valid_items,
        "n_factors_requested": n_factors,
        "n_factors_extracted": extracted_m,
        "rotated": rotate and extracted_m > 1,
        "total_sample_n": len(subset),
        "valid_sample_n": valid_n,
    }

    return AnalysisResult(
        analysis_type="validity",
        tables={
            "summary": kmo_bartlett_df,
            "kmo_bartlett": kmo_bartlett_df,
            "factor_loadings": loadings_df,
            "variance_explained": variance_explained_df,
            "scree_plot_data": scree_df,
        },
        metadata=metadata,
    )


def run_harman_cmb(
    data: pd.DataFrame,
    items: Sequence[str],
) -> AnalysisResult:
    """Harman 单因子共同方法偏差检验 (Common Method Bias Test, 未旋转第一因子方差占比 < 40%)。"""
    valid_items = _validate_items(data, items)
    subset = data[valid_items].copy()
    for col in valid_items:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    clean_df = subset.dropna()
    valid_n = len(clean_df)
    p = len(valid_items)
    if valid_n <= p:
        raise ValidityError(
            "有效样本量 (N={0}) 必须大于分析变量数 (p={1})。".format(valid_n, p)
        )

    corr_matrix = clean_df.corr().values
    eigenvalues, _ = np.linalg.eigh(corr_matrix)
    eigenvalues = np.clip(np.sort(eigenvalues)[::-1], 0.0, None)
    var_pct = eigenvalues / p * 100.0
    cum_pct = np.cumsum(var_pct)
    first_pct = float(var_pct[0])
    n_gt1 = int(np.sum(eigenvalues > 1.0))
    passed = first_pct < 40.0

    summary_df = pd.DataFrame(
        [
            {
                "Test": "Harman Single-Factor CMB",
                "Valid N": valid_n,
                "Item Count": p,
                "Factors (Eigenvalue > 1)": n_gt1,
                "First Factor Eigenvalue": float(eigenvalues[0]),
                "First Factor Variance (%)": first_pct,
                "Threshold (%)": 40.0,
                "CMB Status": "Passed (< 40%)" if passed else "Warning (>= 40%)",
            }
        ]
    )

    var_df = pd.DataFrame(
        [
            {
                "Component": f"Factor {i + 1}",
                "Eigenvalue": float(eigenvalues[i]),
                "Variance Explained (%)": float(var_pct[i]),
                "Cumulative Variance (%)": float(cum_pct[i]),
            }
            for i in range(p)
        ]
    )

    return AnalysisResult(
        analysis_type="validity",
        tables={
            "summary": summary_df,
            "variance_explained": var_df,
        },
        metadata={
            "method": "harman_cmb",
            "items": valid_items,
            "valid_sample_n": valid_n,
            "first_factor_pct": first_pct,
            "cmb_passed": passed,
            "interpretation": (
                f"Harman 单因子检验共提取 {n_gt1} 个特征值大于 1 的因子，"
                f"未旋转第一公因子方差解释率为 {first_pct:.2f}% "
                f"（{'低于 40% 临界标准，不存在严重共同方法偏差' if passed else '高于或等于 40% 临界标准，存在潜在共同方法偏差风险'}）。"
            ),
        },
    )
