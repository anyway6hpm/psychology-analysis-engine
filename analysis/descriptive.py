"""连续变量、分类变量和 Likert 量表的描述统计模块。"""

import math
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from scipy import stats

from analysis.result import AnalysisResult


class DescriptiveStatisticsError(Exception):
    """描述统计输入验证或计算失败时抛出的异常。"""


def _validate_dataframe(data: pd.DataFrame) -> None:
    """确认输入对象是 pandas DataFrame。"""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data 必须是 pandas.DataFrame 数据表。")


def _normalize_columns(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]],
    numeric_only: bool,
) -> List[str]:
    """验证列名，并在未指定时自动选择适用变量。"""
    _validate_dataframe(data)
    if columns is None:
        if numeric_only:
            selected = [
                str(column)
                for column in data.select_dtypes(include="number").columns
                if not pd.api.types.is_bool_dtype(data[column].dtype)
            ]
        else:
            selected = [str(column) for column in data.columns]
    else:
        if isinstance(columns, (str, bytes)):
            raise DescriptiveStatisticsError(
                "columns 必须是列名列表，不能是单个字符串。"
            )
        try:
            selected = list(columns)
        except TypeError as exc:
            raise DescriptiveStatisticsError(
                "columns 必须是可以遍历的列名列表。"
            ) from exc
    if not selected:
        raise DescriptiveStatisticsError("没有可用于分析的变量。")
    missing_columns = [column for column in selected if column not in data]
    if missing_columns:
        raise DescriptiveStatisticsError(
            "以下变量不存在：{0}".format(", ".join(missing_columns))
        )
    if numeric_only:
        invalid_columns = [
            column
            for column in selected
            if not pd.api.types.is_numeric_dtype(data[column].dtype)
            or pd.api.types.is_bool_dtype(data[column].dtype)
        ]
        if invalid_columns:
            raise DescriptiveStatisticsError(
                "以下变量不是可分析的数值变量：{0}".format(
                    ", ".join(invalid_columns)
                )
            )
    return selected


def _continuous_row(
    variable_name: str,
    series: pd.Series,
    confidence_level: float,
) -> Dict[str, Any]:
    """计算单个连续变量的完整描述统计指标。"""
    valid = series.dropna().astype(float)
    sample_size = int(valid.shape[0])
    if sample_size == 0:
        return {
            "Variable": variable_name,
            "N": 0,
            "Mean": float("nan"),
            "SD": float("nan"),
            "Variance": float("nan"),
            "Median": float("nan"),
            "Min": float("nan"),
            "Max": float("nan"),
            "Range": float("nan"),
            "Q1": float("nan"),
            "Q3": float("nan"),
            "IQR": float("nan"),
            "Skewness": float("nan"),
            "Kurtosis": float("nan"),
            "Standard Error": float("nan"),
            "CI Lower": float("nan"),
            "CI Upper": float("nan"),
        }

    mean = float(valid.mean())
    standard_deviation = (
        float(valid.std(ddof=1)) if sample_size >= 2 else float("nan")
    )
    variance = (
        float(valid.var(ddof=1)) if sample_size >= 2 else float("nan")
    )
    standard_error = (
        standard_deviation / math.sqrt(sample_size)
        if sample_size >= 2
        else float("nan")
    )
    if sample_size >= 2:
        alpha = 1.0 - confidence_level
        critical_value = float(
            stats.t.ppf(1.0 - alpha / 2.0, df=sample_size - 1)
        )
        margin = critical_value * standard_error
        ci_lower = mean - margin
        ci_upper = mean + margin
    else:
        ci_lower = float("nan")
        ci_upper = float("nan")
    minimum = float(valid.min())
    maximum = float(valid.max())
    first_quartile = float(valid.quantile(0.25))
    third_quartile = float(valid.quantile(0.75))
    return {
        "Variable": variable_name,
        "N": sample_size,
        "Mean": mean,
        "SD": standard_deviation,
        "Variance": variance,
        "Median": float(valid.median()),
        "Min": minimum,
        "Max": maximum,
        "Range": maximum - minimum,
        "Q1": first_quartile,
        "Q3": third_quartile,
        "IQR": third_quartile - first_quartile,
        "Skewness": (
            float(valid.skew()) if sample_size >= 3 else float("nan")
        ),
        "Kurtosis": (
            float(valid.kurt()) if sample_size >= 4 else float("nan")
        ),
        "Standard Error": standard_error,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
    }


def describe_continuous(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    confidence_level: float = 0.95,
) -> AnalysisResult:
    """计算连续变量的集中趋势、离散程度、形态和均值置信区间。"""
    if (
        not isinstance(confidence_level, (int, float))
        or isinstance(confidence_level, bool)
        or not 0.0 < float(confidence_level) < 1.0
    ):
        raise DescriptiveStatisticsError(
            "confidence_level 必须是 0 到 1 之间的数值。"
        )
    selected = _normalize_columns(data, columns, numeric_only=True)
    try:
        records = [
            _continuous_row(column, data[column], float(confidence_level))
            for column in selected
        ]
        summary = pd.DataFrame(
            records,
            columns=[
                "Variable",
                "N",
                "Mean",
                "SD",
                "Variance",
                "Median",
                "Min",
                "Max",
                "Range",
                "Q1",
                "Q3",
                "IQR",
                "Skewness",
                "Kurtosis",
                "Standard Error",
                "CI Lower",
                "CI Upper",
            ],
        )
        return AnalysisResult(
            analysis_type="continuous_descriptive",
            tables={"summary": summary},
            metadata={
                "variables": selected,
                "confidence_level": float(confidence_level),
                "sd_ddof": 1,
                "variance_ddof": 1,
                "kurtosis_definition": "Fisher excess kurtosis",
                "ci_method": "Student t",
            },
        )
    except DescriptiveStatisticsError:
        raise
    except Exception as exc:
        raise DescriptiveStatisticsError("连续变量描述统计计算失败。") from exc


def _categorical_rows(
    variable_name: str,
    series: pd.Series,
    include_missing: bool,
) -> List[Dict[str, Any]]:
    """计算单个分类变量各水平的频数和累计百分比。"""
    working = series.copy()
    if include_missing:
        working = working.astype(object).where(working.notna(), "<缺失>")
    else:
        working = working.dropna()
    categories = pd.unique(working)
    denominator = int(working.shape[0])
    rows = []  # type: List[Dict[str, Any]]
    cumulative = 0.0
    for category in categories:
        count = int((working == category).sum())
        percentage = (
            float(count) / denominator * 100.0 if denominator else 0.0
        )
        cumulative += percentage
        rows.append(
            {
                "Variable": variable_name,
                "Category": category,
                "Count": int(count),
                "Percentage": round(percentage, 2),
                "Cumulative Percentage": round(cumulative, 2),
            }
        )
    if rows:
        rows[-1]["Cumulative Percentage"] = 100.0
    return rows


def describe_categorical(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    include_missing: bool = True,
) -> AnalysisResult:
    """计算分类变量的频数、百分比和累计百分比。"""
    if not isinstance(include_missing, bool):
        raise DescriptiveStatisticsError("include_missing 必须是布尔值。")
    selected = _normalize_columns(data, columns, numeric_only=False)
    try:
        records = []  # type: List[Dict[str, Any]]
        for column in selected:
            records.extend(
                _categorical_rows(column, data[column], include_missing)
            )
        summary = pd.DataFrame(
            records,
            columns=[
                "Variable",
                "Category",
                "Count",
                "Percentage",
                "Cumulative Percentage",
            ],
        )
        return AnalysisResult(
            analysis_type="categorical_descriptive",
            tables={"summary": summary},
            metadata={
                "variables": selected,
                "include_missing": include_missing,
                "percentage_denominator": (
                    "all rows" if include_missing else "valid rows"
                ),
            },
        )
    except DescriptiveStatisticsError:
        raise
    except Exception as exc:
        raise DescriptiveStatisticsError("分类变量描述统计计算失败。") from exc


def describe_likert(
    data: pd.DataFrame,
    item_columns: Sequence[str],
) -> AnalysisResult:
    """计算 Likert 每题统计和完整作答者的量表总分统计。"""
    selected = _normalize_columns(data, item_columns, numeric_only=True)
    try:
        records = []  # type: List[Dict[str, Any]]
        sample_size = int(data.shape[0])
        for column in selected:
            valid = data[column].dropna().astype(float)
            records.append(
                {
                    "Scope": "Item",
                    "Variable": column,
                    "N": int(valid.shape[0]),
                    "Mean": (
                        float(valid.mean())
                        if not valid.empty
                        else float("nan")
                    ),
                    "SD": (
                        float(valid.std(ddof=1))
                        if valid.shape[0] >= 2
                        else float("nan")
                    ),
                    "Missing": int(data[column].isna().sum()),
                }
            )
        complete_items = data[selected].dropna(axis=0, how="any")
        total_scores = complete_items.sum(axis=1)
        valid_total_count = int(total_scores.shape[0])
        records.append(
            {
                "Scope": "Scale",
                "Variable": "Total Score",
                "N": valid_total_count,
                "Mean": (
                    float(total_scores.mean())
                    if valid_total_count > 0
                    else float("nan")
                ),
                "SD": (
                    float(total_scores.std(ddof=1))
                    if valid_total_count >= 2
                    else float("nan")
                ),
                "Missing": sample_size - valid_total_count,
            }
        )
        summary = pd.DataFrame(
            records,
            columns=["Scope", "Variable", "N", "Mean", "SD", "Missing"],
        )
        return AnalysisResult(
            analysis_type="likert_descriptive",
            tables={"summary": summary},
            metadata={
                "items": selected,
                "total_score_method": "sum",
                "missing_score_rule": "complete cases only",
                "sd_ddof": 1,
            },
        )
    except DescriptiveStatisticsError:
        raise
    except Exception as exc:
        raise DescriptiveStatisticsError("Likert 量表描述统计计算失败。") from exc
