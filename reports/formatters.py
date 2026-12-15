"""AnalysisResult 到 APA 表格与叙述的格式适配器。"""

import math
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from analysis.result import AnalysisResult
from reports.exceptions import ReportConfigurationError, ReportDataError
from reports.models import APAReportConfig, APATable


def _is_missing(value: Any) -> bool:
    """判断值是否为 None、NaN 或无穷数。"""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        return False
    try:
        return isinstance(value, (int, float)) and not math.isfinite(value)
    except TypeError:
        return False


def _validate_decimals(decimals: int) -> None:
    """确认格式化函数收到合法的小数位。"""
    if (
        not isinstance(decimals, int)
        or isinstance(decimals, bool)
        or not 0 <= decimals <= 6
    ):
        raise ReportConfigurationError("decimals 必须是 0 至 6 之间的整数。")


def format_number(
    value: Any, decimals: int = 2, missing_marker: str = "—"
) -> str:
    """按固定小数位格式化数值，并统一处理缺失值和负零。"""
    _validate_decimals(decimals)
    if _is_missing(value):
        return missing_marker
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReportDataError("无法把值格式化为数值：{0}".format(value)) from exc
    rounded = round(number, decimals)
    if rounded == 0:
        rounded = 0.0
    return ("{0:.%df}" % decimals).format(rounded)


def format_ci(
    lower: Any,
    upper: Any,
    decimals: int = 2,
    missing_marker: str = "—",
) -> str:
    """将置信区间格式化为 APA 的 [LL, UL] 形式。"""
    if _is_missing(lower) or _is_missing(upper):
        return missing_marker
    return "[{0}, {1}]".format(
        format_number(lower, decimals, missing_marker),
        format_number(upper, decimals, missing_marker),
    )


def format_percentage(
    value: Any, decimals: int = 1, missing_marker: str = "—"
) -> str:
    """格式化百分比数值但不重复添加百分号。"""
    formatted = format_number(value, decimals, missing_marker)
    return formatted if formatted == missing_marker else formatted + "%"


def _require_columns(table: pd.DataFrame, required: Sequence[str]) -> None:
    """验证分析表是否包含 APA 适配器需要的字段。"""
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ReportDataError(
            "分析结果缺少报告字段：{0}".format(", ".join(missing))
        )


def _category_code(value: Any) -> str:
    """把整数型浮点类别规范为不带 .0 的编码文本。"""
    integer_float = (
        isinstance(value, float)
        and math.isfinite(value)
        and value.is_integer()
    )
    if integer_float:
        return str(int(value))
    return str(value)


def format_continuous_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把连续变量结果转换为 APA 表和中文结果叙述。"""
    table = result.get_table("summary")
    required = [
        "Variable",
        "N",
        "Mean",
        "SD",
        "CI Lower",
        "CI Upper",
        "Min",
        "Max",
    ]
    _require_columns(table, required)
    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]
    for _, row in table.iterrows():
        variable = str(row["Variable"])
        n_text = format_number(row["N"], 0, config.missing_marker)
        mean = format_number(
            row["Mean"], config.decimals, config.missing_marker
        )
        sd = format_number(row["SD"], config.decimals, config.missing_marker)
        ci = format_ci(
            row["CI Lower"],
            row["CI Upper"],
            config.ci_decimals,
            config.missing_marker,
        )
        minimum = format_number(
            row["Min"], config.decimals, config.missing_marker
        )
        maximum = format_number(
            row["Max"], config.decimals, config.missing_marker
        )
        rows.append([variable, n_text, mean, sd, ci, minimum, maximum])
        narrative.append(
            "{0}：[[N]] = {1}，[[M]] = {2}，[[SD]] = {3}，"
            "95% CI {4}，范围为 {5}–{6}。".format(
                variable, n_text, mean, sd, ci, minimum, maximum
            )
        )
    note = (
        "[[M]] = mean; [[SD]] = standard deviation; "
        "CI = confidence interval. 标准差为样本标准差。"
    )
    return (
        APATable(
            table_number,
            title,
            ["Variable", "[[N]]", "[[M]]", "[[SD]]", "95% CI", "Min", "Max"],
            rows,
            note,
        ),
        narrative,
    )


def format_categorical_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把分类变量结果转换为 APA 频数表和中文结果叙述。"""
    table = result.get_table("summary")
    required = ["Variable", "Category", "Count", "Percentage"]
    _require_columns(table, required)
    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]
    label_notes = []  # type: List[str]
    rounding_note_required = False
    for variable, group in table.groupby("Variable", sort=False):
        ordered_group = _order_categorical_group(group)
        labels = config.category_labels.get(str(variable), {})
        _require_coded_binary_labels(variable, ordered_group, labels)
        first_row = True
        for _, row in ordered_group.iterrows():
            variable_text = str(variable) if first_row else ""
            first_row = False
            category_code = _category_code(row["Category"])
            category = labels.get(category_code, category_code)
            count = format_number(row["Count"], 0, config.missing_marker)
            percentage = format_number(
                row["Percentage"],
                config.percentage_decimals,
                config.missing_marker,
            )
            rows.append([variable_text, category, count, percentage])
        total_count = ordered_group["Count"].astype(float).sum()
        displayed_total = sum(
            round(float(value), config.percentage_decimals)
            for value in ordered_group["Percentage"]
        )
        if abs(displayed_total - 100.0) > 1e-9:
            rounding_note_required = True
        rows.append(
            [
                "",
                "Total",
                format_number(total_count, 0, config.missing_marker),
                format_number(100.0, config.percentage_decimals),
            ]
        )
        highest = group.loc[group["Count"].astype(float).idxmax()]
        highest_code = _category_code(highest["Category"])
        highest_label = labels.get(highest_code, highest_code)
        narrative.append(
            "{0} 中频数最高的类别为 {1}（[[N]] = {2}，{3}）。".format(
                variable,
                highest_label,
                format_number(highest["Count"], 0, config.missing_marker),
                format_percentage(
                    highest["Percentage"],
                    config.percentage_decimals,
                    config.missing_marker,
                ),
            )
        )
        if labels:
            definitions = [
                "{0} = {1}".format(code, label)
                for code, label in labels.items()
            ]
            label_notes.append(
                "{0}: {1}".format(variable, ", ".join(definitions))
            )
    note = "[[N]] = frequency."
    if label_notes:
        if len(label_notes) == 1:
            mapping_note = label_notes[0].split(": ", 1)[1]
        else:
            mapping_note = "; ".join(label_notes)
        note += " " + mapping_note + "."
    if rounding_note_required:
        note += " Percentages may not sum to 100 due to rounding."
    return (
        APATable(
            table_number,
            title,
            ["Variable", "Category", "[[N]]", "%"],
            rows,
            note,
        ),
        narrative,
    )


def _order_categorical_group(group: pd.DataFrame) -> pd.DataFrame:
    """数值类别按升序排列，文字类别保持原始出现顺序。"""
    working = group.copy(deep=True)
    category_text = working["Category"].astype(str)
    missing_mask = category_text == "<缺失>"
    non_missing = working.loc[~missing_mask].copy(deep=True)
    missing = working.loc[missing_mask].copy(deep=True)
    try:
        numeric = pd.to_numeric(non_missing["Category"], errors="raise")
    except (TypeError, ValueError):
        return pd.concat([non_missing, missing], ignore_index=True)
    non_missing["_numeric_order"] = numeric.astype(float)
    non_missing = non_missing.sort_values(
        "_numeric_order", kind="mergesort"
    ).drop(columns=["_numeric_order"])
    return pd.concat([non_missing, missing], ignore_index=True)


def _require_coded_binary_labels(
    variable: Any,
    group: pd.DataFrame,
    labels: Dict[str, str],
) -> None:
    """拒绝没有完整值标签的二元数字编码分类变量。"""
    values = [
        value
        for value in group["Category"].tolist()
        if str(value) != "<缺失>"
    ]
    if len(values) != 2:
        return
    try:
        pd.to_numeric(pd.Series(values), errors="raise")
    except (TypeError, ValueError):
        return
    codes = {_category_code(value) for value in values}
    missing_labels = sorted(code for code in codes if code not in labels)
    if missing_labels:
        raise ReportDataError(
            "二元数字编码变量 {0} 缺少类别标签：{1}。".format(
                variable, ", ".join(missing_labels)
            )
        )


def format_likert_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把 Likert 结果转换为题目及总分 APA 表和结果叙述。"""
    table = result.get_table("summary")
    required = ["Scope", "Variable", "N", "Mean", "SD", "Missing"]
    _require_columns(table, required)
    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]
    for _, row in table.iterrows():
        scope = "Item" if str(row["Scope"]) == "Item" else "Scale"
        values = [
            scope,
            str(row["Variable"]),
            format_number(row["N"], 0, config.missing_marker),
            format_number(row["Mean"], config.decimals, config.missing_marker),
            format_number(row["SD"], config.decimals, config.missing_marker),
            format_number(row["Missing"], 0, config.missing_marker),
        ]
        rows.append(values)
        if scope == "Scale":
            narrative.append(
                "量表总分：[[N]] = {0}，[[M]] = {1}，[[SD]] = {2}。".format(
                    values[2], values[3], values[4]
                )
            )
    note = (
        "[[M]] = mean; [[SD]] = standard deviation; Missing = missing count. "
        "总分缺失规则见 AnalysisResult 元数据。"
    )
    return (
        APATable(
            table_number,
            title,
            ["Scope", "Item", "[[N]]", "[[M]]", "[[SD]]", "Missing"],
            rows,
            note,
        ),
        narrative,
    )


def format_reliability_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把信度分析结果转换为 APA 表和结果叙述。"""
    summary_table = result.get_table("summary")
    required = ["Scale", "N", "Item Count", "Cronbach Alpha", "McDonald Omega"]
    _require_columns(summary_table, required)

    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]

    for _, row in summary_table.iterrows():
        scale = str(row["Scale"])
        n_text = format_number(row["N"], 0, config.missing_marker)
        items_cnt = format_number(row["Item Count"], 0, config.missing_marker)
        alpha = format_number(
            row["Cronbach Alpha"], config.decimals, config.missing_marker
        )
        omega = format_number(
            row["McDonald Omega"], config.decimals, config.missing_marker
        )
        rows.append([scale, n_text, items_cnt, alpha, omega])
        narrative.append(
            "信度分析结果显示：{0} 包含 {1} 个题目，有效样本 [[N]] = {2}。"
            "Cronbach's α = {3}，McDonald's ω = {4}。".format(
                scale, items_cnt, n_text, alpha, omega
            )
        )

    note = (
        "[[N]] = sample size; α = Cronbach's alpha coefficient; "
        "ω = McDonald's omega coefficient."
    )
    return (
        APATable(
            table_number,
            title,
            ["Scale", "[[N]]", "Items", "Cronbach's α", "McDonald's ω"],
            rows,
            note,
        ),
        narrative,
    )


def format_validity_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把效度分析 (KMO 与 Bartlett) 结果转换为 APA 表和结果叙述。"""
    summary_table = result.get_table("summary")
    required = [
        "Valid N",
        "Item Count",
        "KMO Overall",
        "Bartlett Chi-Square",
        "Bartlett df",
        "Bartlett p-value",
    ]
    _require_columns(summary_table, required)

    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]

    for _, row in summary_table.iterrows():
        n_text = format_number(row["Valid N"], 0, config.missing_marker)
        items_cnt = format_number(row["Item Count"], 0, config.missing_marker)
        kmo = format_number(
            row["KMO Overall"], config.decimals, config.missing_marker
        )
        chi2 = format_number(
            row["Bartlett Chi-Square"], config.decimals, config.missing_marker
        )
        df_text = format_number(row["Bartlett df"], 0, config.missing_marker)
        p_val = float(row["Bartlett p-value"])
        p_text = "< .001" if p_val < 0.001 else ("= " + format_number(p_val, 3))

        rows.append([n_text, items_cnt, kmo, chi2, df_text, p_text])
        narrative.append(
            "结构效度分析显示：取样适当性 KMO 值为 {0}；"
            "Bartlett 球形检验卡方值 [[χ²]]({1}) = {2}，[[p]] {3}。".format(
                kmo, df_text, chi2, p_text
            )
        )

    note = (
        "[[N]] = sample size; KMO = Kaiser-Meyer-Olkin Measure of Sampling Adequacy; "
        "[[χ²]] = Bartlett's test of sphericity chi-square value; df = degrees of freedom."
    )
    return (
        APATable(
            table_number,
            title,
            ["[[N]]", "Items", "KMO", "Bartlett [[χ²]]", "df", "[[p]]"],
            rows,
            note,
        ),
        narrative,
    )


def format_statistics_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把推断统计 (t 检验 / ANOVA 等) 结果转换为 APA 表和结果叙述。"""
    summary_table = result.get_table("summary")
    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]

    headers = [str(col) for col in summary_table.columns]
    formatted_headers = []
    for h in headers:
        if h == "p-value":
            formatted_headers.append("[[p]]")
        elif h == "Statistic (t)":
            formatted_headers.append("[[t]]")
        elif h == "Statistic (F)":
            formatted_headers.append("[[F]]")
        else:
            formatted_headers.append(h)

    for _, row in summary_table.iterrows():
        row_cells = []
        test_name = str(row.get("Test", "Inferential Test"))
        p_val = row.get("p-value", None)
        p_text = "—"
        if not _is_missing(p_val):
            p_float = float(p_val)
            p_text = "< .001" if p_float < 0.001 else ("= " + format_number(p_float, 3))

        for col in summary_table.columns:
            val = row[col]
            if col == "p-value":
                row_cells.append(p_text)
            elif isinstance(val, (int, float)):
                if col.startswith("df") or col in ("N", "df"):
                    row_cells.append(format_number(val, 0, config.missing_marker))
                else:
                    row_cells.append(format_number(val, config.decimals, config.missing_marker))
            else:
                row_cells.append(str(val))

        rows.append(row_cells)
        narrative.append(
            "{0} 分析结果完成，具体统计量与显著性 [[p]] 见上表。".format(test_name)
        )

    note = "[[p]] = significance level."
    return (
        APATable(
            table_number,
            title,
            formatted_headers,
            rows,
            note,
        ),
        narrative,
    )


def format_regression_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把相关与回归分析结果转换为 APA 表和结果叙述。"""
    summary_table = result.get_table("summary")
    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]

    headers = [str(col) for col in summary_table.columns]
    formatted_headers = [
        "[[p]]" if h == "p-value" else ("[[R²]]" if h == "R Square" else h)
        for h in headers
    ]

    for _, row in summary_table.iterrows():
        row_cells = []
        p_val = row.get("p-value", None)
        p_text = "—"
        if not _is_missing(p_val):
            p_float = float(p_val)
            p_text = "< .001" if p_float < 0.001 else ("= " + format_number(p_float, 3))

        for col in summary_table.columns:
            val = row[col]
            if col == "p-value":
                row_cells.append(p_text)
            elif isinstance(val, (int, float)):
                if col.startswith("df") or col in ("Sample N", "df1", "df2", "Independent Count"):
                    row_cells.append(format_number(val, 0, config.missing_marker))
                else:
                    row_cells.append(format_number(val, config.decimals, config.missing_marker))
            else:
                row_cells.append(str(val))
        rows.append(row_cells)
        narrative.append("相关/回归模型分析已完成，详细参数与显著性见上表。")

    note = "[[p]] = significance level; [[R²]] = coefficient of determination."
    return (
        APATable(
            table_number,
            title,
            formatted_headers,
            rows,
            note,
        ),
        narrative,
    )


def format_advanced_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把高级统计分析 (PCA / Cluster / SEM Fit / Bootstrap) 结果转换为 APA 表和结果叙述。"""
    summary_table = result.get_table("summary")
    rows = []  # type: List[List[str]]
    narrative = []  # type: List[str]

    headers = [str(col) for col in summary_table.columns]
    formatted_headers = ["[[p]]" if h == "p-value" else h for h in headers]

    for _, row in summary_table.iterrows():
        row_cells = []
        for col in summary_table.columns:
            val = row[col]
            if col == "p-value" and not _is_missing(val):
                p_float = float(val)
                p_text = "< .001" if p_float < 0.001 else ("= " + format_number(p_float, 3))
                row_cells.append(p_text)
            elif isinstance(val, (int, float)):
                if col.startswith("df") or col in ("Sample N", "Iterations", "Cluster Count", "Components Retained"):
                    row_cells.append(format_number(val, 0, config.missing_marker))
                else:
                    row_cells.append(format_number(val, config.decimals, config.missing_marker))
            else:
                row_cells.append(str(val))
        rows.append(row_cells)
        narrative.append("高级统计分析已完成，各拟合/评价指标详见上表。")

    note = "Advanced Analysis summary."
    return (
        APATable(
            table_number,
            title,
            formatted_headers,
            rows,
            note,
        ),
        narrative,
    )


def format_process_table(
    result: AnalysisResult,
    config: APAReportConfig,
    table_number: int,
    title: str,
) -> Tuple[APATable, List[str]]:
    """把 Hayes PROCESS 中介 / 调节 / 有调节中介结果转换为 APA 表格与结果叙述。"""
    summary_table = result.get_table("summary")
    rows: List[List[str]] = []
    narrative: List[str] = []

    headers = [str(col) for col in summary_table.columns]
    formatted_headers = [
        "[[p]]" if h == "p-value" else ("[[t]]" if h in ("t Value", "t / z Value") else h)
        for h in headers
    ]

    for _, row in summary_table.iterrows():
        row_cells: List[str] = []
        for col in summary_table.columns:
            val = row[col]
            if col == "p-value" and not _is_missing(val):
                p_float = float(val)
                row_cells.append("< .001" if p_float < 0.001 else ("= " + format_number(p_float, 3)))
            elif isinstance(val, (int, float)):
                row_cells.append(format_number(val, config.decimals, config.missing_marker))
            else:
                row_cells.append(str(val))
        rows.append(row_cells)

    interp = result.interpretation
    if interp:
        narrative.append(interp.replace("\n", " "))
    else:
        narrative.append("Hayes PROCESS 模型检验已完成，效应量与置信区间详见上表。")

    note = "Bootstrap 95% confidence intervals (LLCI, ULCI) reported where applicable."
    return (
        APATable(
            table_number,
            title,
            formatted_headers,
            rows,
            note,
        ),
        narrative,
    )




