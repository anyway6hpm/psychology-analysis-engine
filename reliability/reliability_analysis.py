"""心理学信度分析模块（Cronbach's Alpha, McDonald's Omega, CITC, 反向计分等）。"""

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from analysis.result import AnalysisResult, AnalysisResultError


class ReliabilityError(Exception):
    """信度分析模块在参数校验、计算或数据格式异常时抛出的错误。"""


def _validate_items(
    data: pd.DataFrame, items: Sequence[str]
) -> List[str]:
    """校验分析列参数合法性并确认列存在于数据表中。"""
    if not isinstance(data, pd.DataFrame):
        raise ReliabilityError("data 必须是 pandas.DataFrame 对象。")
    if items is None or isinstance(items, (str, bytes)):
        raise ReliabilityError("items 必须是包含至少两个列名的可遍历列表。")
    try:
        item_list = [str(item).strip() for item in items if str(item).strip()]
    except TypeError as exc:
        raise ReliabilityError("items 必须是可以遍历的列名列表。") from exc

    if len(item_list) < 2:
        raise ReliabilityError("信度分析需要至少两个分析题目（items）。")

    missing = [item for item in item_list if item not in data.columns]
    if missing:
        raise ReliabilityError(
            "数据表中不存在以下分析题目：{0}".format(", ".join(missing))
        )
    return item_list


def _validate_reverse_items(
    items: List[str], reverse_items: Optional[Sequence[str]]
) -> List[str]:
    """校验反向计分题目列表，确保包含在分析题目中。"""
    if not reverse_items:
        return []
    if isinstance(reverse_items, (str, bytes)):
        raise ReliabilityError("reverse_items 必须是列名列表。")
    try:
        reverse_list = [
            str(item).strip() for item in reverse_items if str(item).strip()
        ]
    except TypeError as exc:
        raise ReliabilityError("reverse_items 必须是可以遍历的列名列表。") from exc

    invalid = [item for item in reverse_list if item not in items]
    if invalid:
        raise ReliabilityError(
            "反向计分题目必须属于分析题目，不存在或非分析题目：{0}".format(
                ", ".join(invalid)
            )
        )
    return list(dict.fromkeys(reverse_list))


def _reverse_code_item(
    series: pd.Series,
    scale_min: Optional[float] = None,
    scale_max: Optional[float] = None,
) -> pd.Series:
    """对单列数值实施反向计分：reversed = (min + max) - value。"""
    valid_values = series.dropna()
    if valid_values.empty:
        return series.copy()

    s_min = scale_min if scale_min is not None else float(valid_values.min())
    s_max = scale_max if scale_max is not None else float(valid_values.max())

    if s_min >= s_max:
        raise ReliabilityError(
            "量表最小值 ({0}) 必须小于最大值 ({1})。".format(s_min, s_max)
        )

    return (s_min + s_max) - series


def _calculate_cronbach_alpha(df: pd.DataFrame) -> float:
    """计算 DataFrame 各列构成的 Cronbach's Alpha 系数。"""
    k = df.shape[1]
    if k < 2:
        return float("nan")

    item_vars = df.var(axis=0, ddof=1)
    total_scores = df.sum(axis=1)
    total_var = total_scores.var(ddof=1)

    if total_var <= 0 or math.isnan(total_var) or item_vars.sum() <= 0:
        return float("nan")

    alpha = (k / (k - 1)) * (1.0 - (item_vars.sum() / total_var))
    return float(alpha)


def _calculate_mcdonald_omega(df: pd.DataFrame) -> float:
    """基于一因子模型/主成分加载量计算 McDonald's Omega (ω) 系数。"""
    k = df.shape[1]
    if k < 2:
        return float("nan")

    cov_matrix = df.cov().values
    total_var = cov_matrix.sum()
    if total_var <= 0 or np.isnan(total_var):
        return float("nan")

    try:
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        idx = np.argsort(eigenvalues)[::-1]
        top_eigenvalue = eigenvalues[idx[0]]
        top_eigenvector = eigenvectors[:, idx[0]]

        if top_eigenvalue <= 0:
            return float("nan")

        loadings = top_eigenvector * np.sqrt(top_eigenvalue)
        if np.sum(loadings) < 0:
            loadings = -loadings

        sum_loadings = np.sum(loadings)
        omega = (sum_loadings**2) / total_var
        return float(np.clip(omega, 0.0, 1.0))
    except Exception:
        return float("nan")


def analyze_reliability(
    data: pd.DataFrame,
    items: Sequence[str],
    reverse_items: Optional[Sequence[str]] = None,
    scale_min: Optional[float] = None,
    scale_max: Optional[float] = None,
) -> AnalysisResult:
    """进行心理学量表信度分析，包含 Alpha、Omega、CITC 及项删除分析。

    Args:
        data: 包含分析数据的 DataFrame。
        items: 用于信度分析的题目列名列表（至少 2 个）。
        reverse_items: 需要反向计分的题目列名列表。
        scale_min: 量表可能的最小值（可选，用于反向计分）。
        scale_max: 量表可能的最大值（可选，用于反向计分）。

    Returns:
        包含 scale_summary 和 item_statistics 表的 AnalysisResult。
    """
    valid_items = _validate_items(data, items)
    valid_reverse = _validate_reverse_items(valid_items, reverse_items)

    subset = data[valid_items].copy()
    total_rows = len(subset)

    for col in valid_items:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    processed_df = subset.copy()
    for col in valid_reverse:
        processed_df[col] = _reverse_code_item(
            processed_df[col], scale_min=scale_min, scale_max=scale_max
        )

    clean_df = processed_df.dropna()
    valid_n = len(clean_df)

    if valid_n < 2:
        raise ReliabilityError("有效样本量不足 (N < 2)，无法计算信度指标。")

    alpha_total = _calculate_cronbach_alpha(clean_df)
    omega_total = _calculate_mcdonald_omega(clean_df)

    item_rows = []
    total_scores = clean_df.sum(axis=1)

    for item in valid_items:
        raw_col = subset[item]
        proc_col = clean_df[item]
        missing_count = int(raw_col.isna().sum())
        missing_rate = (
            round((missing_count / total_rows) * 100.0, 2)
            if total_rows > 0
            else 0.0
        )
        is_reversed = item in valid_reverse

        other_sum = total_scores - proc_col
        if proc_col.std(ddof=1) > 0 and other_sum.std(ddof=1) > 0:
            citc = float(proc_col.corr(other_sum))
        else:
            citc = float("nan")

        remaining_cols = [c for c in valid_items if c != item]
        if len(remaining_cols) >= 2:
            alpha_if_deleted = _calculate_cronbach_alpha(
                clean_df[remaining_cols]
            )
        else:
            alpha_if_deleted = float("nan")

        item_rows.append(
            {
                "Item": item,
                "Is Reversed": "Yes" if is_reversed else "No",
                "Mean": float(proc_col.mean()),
                "SD": float(proc_col.std(ddof=1)),
                "Missing Rate (%)": missing_rate,
                "CITC": citc,
                "Alpha if Deleted": alpha_if_deleted,
            }
        )

    item_stats_df = pd.DataFrame(item_rows)

    summary_df = pd.DataFrame(
        [
            {
                "Scale": "Total Scale",
                "N": valid_n,
                "Item Count": len(valid_items),
                "Cronbach Alpha": alpha_total,
                "McDonald Omega": omega_total,
            }
        ]
    )

    metadata = {
        "items": valid_items,
        "reverse_items": valid_reverse,
        "scale_min": scale_min,
        "scale_max": scale_max,
        "total_sample_n": total_rows,
        "valid_sample_n": valid_n,
    }

    return AnalysisResult(
        analysis_type="reliability",
        tables={
            "summary": summary_df,
            "item_statistics": item_stats_df,
        },
        metadata=metadata,
    )
