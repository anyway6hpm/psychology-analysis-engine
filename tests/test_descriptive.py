"""描述统计模块的数值正确性、异常和输出格式测试。"""

import json
import math
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest
from scipy import stats

import analysis.descriptive as descriptive_module
from analysis import (
    AnalysisResult,
    AnalysisResultError,
    DescriptiveStatisticsError,
    describe_categorical,
    describe_continuous,
    describe_likert,
)


@pytest.fixture
def continuous_data() -> pd.DataFrame:
    """创建包含缺失值的连续变量测试数据。"""
    return pd.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, 4.0, 5.0, None],
            "age": [18, 19, 20, 21, 22, 23],
            "group": ["A", "A", "B", "B", "B", None],
            "consent": [True, False, True, True, False, True],
        }
    )


@pytest.fixture
def likert_data() -> pd.DataFrame:
    """创建包含部分缺失的三题 Likert 测试数据。"""
    return pd.DataFrame(
        {
            "q1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "q2": [2.0, 3.0, 4.0, 5.0, 1.0],
            "q3": [3.0, 4.0, None, 1.0, 2.0],
        }
    )


def test_continuous_complete_statistics(
    continuous_data: pd.DataFrame,
) -> None:
    """验证连续变量全部描述统计指标采用正确公式。"""
    result = describe_continuous(continuous_data, ["score"])
    row = result.to_dataframe().iloc[0]
    expected_se = math.sqrt(2.5) / math.sqrt(5)
    critical = stats.t.ppf(0.975, df=4)

    assert row["N"] == 5
    assert row["Mean"] == pytest.approx(3.0)
    assert row["SD"] == pytest.approx(math.sqrt(2.5))
    assert row["Variance"] == pytest.approx(2.5)
    assert row["Median"] == pytest.approx(3.0)
    assert row["Min"] == pytest.approx(1.0)
    assert row["Max"] == pytest.approx(5.0)
    assert row["Range"] == pytest.approx(4.0)
    assert row["Q1"] == pytest.approx(2.0)
    assert row["Q3"] == pytest.approx(4.0)
    assert row["IQR"] == pytest.approx(2.0)
    assert row["Skewness"] == pytest.approx(0.0)
    assert row["Kurtosis"] == pytest.approx(-1.2)
    assert row["Standard Error"] == pytest.approx(expected_se)
    assert row["CI Lower"] == pytest.approx(3.0 - critical * expected_se)
    assert row["CI Upper"] == pytest.approx(3.0 + critical * expected_se)
    assert result.to_dataframe().columns.tolist() == [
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
    ]


def test_continuous_auto_selects_numeric_not_bool(
    continuous_data: pd.DataFrame,
) -> None:
    """验证自动选择数值列时不会把布尔变量当作连续变量。"""
    table = describe_continuous(continuous_data).to_dataframe()

    assert table["Variable"].tolist() == ["score", "age"]


def test_continuous_single_and_empty_values() -> None:
    """验证样本量不足时未定义统计量使用缺失值而不伪造数值。"""
    data = pd.DataFrame(
        {
            "one": pd.Series([1.0, None], dtype=float),
            "empty": pd.Series([None, None], dtype=float),
        }
    )
    table = describe_continuous(data).to_dataframe().set_index("Variable")

    assert table.loc["one", "N"] == 1
    assert math.isnan(table.loc["one", "SD"])
    assert math.isnan(table.loc["one", "CI Lower"])
    assert table.loc["empty", "N"] == 0
    assert math.isnan(table.loc["empty", "Mean"])


@pytest.mark.parametrize("confidence", [0, 1, -0.1, True, "0.95"])
def test_invalid_confidence_level_is_rejected(
    continuous_data: pd.DataFrame, confidence: object
) -> None:
    """验证非法置信水平会被清晰拒绝。"""
    with pytest.raises(DescriptiveStatisticsError):
        describe_continuous(
            continuous_data, ["score"], confidence_level=confidence
        )


def test_invalid_continuous_columns_are_rejected(
    continuous_data: pd.DataFrame,
) -> None:
    """验证文字列、未知列和字符串列参数均会被拒绝。"""
    with pytest.raises(DescriptiveStatisticsError):
        describe_continuous(continuous_data, ["group"])
    with pytest.raises(DescriptiveStatisticsError):
        describe_continuous(continuous_data, ["unknown"])
    with pytest.raises(DescriptiveStatisticsError):
        describe_continuous(continuous_data, "score")


def test_categorical_with_missing(continuous_data: pd.DataFrame) -> None:
    """验证缺失作为独立类别时百分比以全部样本为分母。"""
    table = describe_categorical(
        continuous_data, ["group"]
    ).to_dataframe()

    assert table["Category"].tolist() == ["A", "B", "<缺失>"]
    assert table["Count"].tolist() == [2, 3, 1]
    assert table["Percentage"].tolist() == [33.33, 50.0, 16.67]
    assert table.iloc[-1]["Cumulative Percentage"] == 100.0


def test_categorical_without_missing(continuous_data: pd.DataFrame) -> None:
    """验证排除缺失时百分比以有效样本为分母。"""
    result = describe_categorical(
        continuous_data, ["group"], include_missing=False
    )
    table = result.to_dataframe()

    assert table["Count"].sum() == 5
    assert table.iloc[-1]["Cumulative Percentage"] == 100.0
    metadata = result.to_dict()["metadata"]
    assert metadata["percentage_denominator"] == "valid rows"


def test_invalid_categorical_option(continuous_data: pd.DataFrame) -> None:
    """验证分类统计的缺失值选项必须为布尔值。"""
    with pytest.raises(DescriptiveStatisticsError):
        describe_categorical(
            continuous_data, ["group"], include_missing="yes"
        )


def test_categorical_auto_selects_all_columns(
    continuous_data: pd.DataFrame,
) -> None:
    """验证未指定分类列时会按原始顺序处理全部变量。"""
    table = describe_categorical(continuous_data).to_dataframe()

    assert table["Variable"].drop_duplicates().tolist() == [
        "score",
        "age",
        "group",
        "consent",
    ]


def test_non_iterable_columns_are_rejected(
    continuous_data: pd.DataFrame,
) -> None:
    """验证不可遍历的 columns 参数会转换为清晰的业务异常。"""
    with pytest.raises(DescriptiveStatisticsError):
        describe_categorical(continuous_data, columns=123)


def test_likert_item_and_total_statistics(likert_data: pd.DataFrame) -> None:
    """验证每题统计和完整作答者总分统计均正确。"""
    result = describe_likert(likert_data, ["q1", "q2", "q3"])
    table = result.to_dataframe()
    q1 = table[table["Variable"] == "q1"].iloc[0]
    total = table[table["Variable"] == "Total Score"].iloc[0]
    expected_scores = pd.Series([6.0, 9.0, 10.0, 8.0])

    assert q1["Mean"] == pytest.approx(3.0)
    assert q1["SD"] == pytest.approx(math.sqrt(2.5))
    assert q1["Missing"] == 0
    assert total["N"] == 4
    assert total["Mean"] == pytest.approx(expected_scores.mean())
    assert total["SD"] == pytest.approx(expected_scores.std(ddof=1))
    assert total["Missing"] == 1
    assert result.to_dict()["metadata"]["total_score_method"] == "sum"


def test_likert_rejects_non_numeric_and_empty_columns(
    continuous_data: pd.DataFrame,
) -> None:
    """验证 Likert 统计拒绝文字变量和空题目列表。"""
    with pytest.raises(DescriptiveStatisticsError):
        describe_likert(continuous_data, ["group"])
    with pytest.raises(DescriptiveStatisticsError):
        describe_likert(continuous_data, [])


def test_likert_all_incomplete_has_undefined_total() -> None:
    """验证没有完整作答者时总分统计保持缺失而不是错误填零。"""
    data = pd.DataFrame({"q1": [1.0, None], "q2": [None, 2.0]})
    total = describe_likert(data, ["q1", "q2"]).to_dataframe().iloc[-1]

    assert total["N"] == 0
    assert math.isnan(total["Mean"])
    assert total["Missing"] == 2


def test_analysis_result_returns_defensive_copy() -> None:
    """验证调用者修改返回表时不会破坏内部分析结果。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [1]})}, {"n": 1}
    )
    table = result.to_dataframe()
    table.loc[0, "value"] = 99

    assert result.to_dataframe().loc[0, "value"] == 1


def test_json_is_standard_and_ai_ready() -> None:
    """验证 JSON 包含版本、元数据和表，并将 NaN 转为 null。"""
    result = AnalysisResult(
        "test",
        {"summary": pd.DataFrame({"value": [float("nan")]})},
        {"note": "心理学"},
    )
    content = result.to_json()
    parsed = json.loads(content)

    assert parsed["schema_version"] == "1.0"
    assert parsed["metadata"]["note"] == "心理学"
    assert parsed["tables"]["summary"][0]["value"] is None
    assert "NaN" not in content


def test_json_handles_datetime_infinity_and_none() -> None:
    """验证日期、无穷值和 None 均转换为标准 JSON 值。"""
    result = AnalysisResult(
        "test",
        {
            "summary": pd.DataFrame(
                {"infinity": [float("inf")], "missing": [None]}
            )
        },
        {"created_at": pd.Timestamp("2026-07-24")},
    )
    parsed = json.loads(result.to_json())

    assert parsed["metadata"]["created_at"].startswith("2026-07-24")
    assert parsed["tables"]["summary"][0]["infinity"] is None
    assert parsed["tables"]["summary"][0]["missing"] is None


def test_markdown_table_escapes_special_characters() -> None:
    """验证 Markdown 输出具有表头并转义单元格中的竖线。"""
    result = AnalysisResult(
        "test",
        {"summary": pd.DataFrame({"label": ["A|B"], "value": [1.25]})},
        {},
    )
    markdown = result.to_markdown()

    assert "| label | value |" in markdown
    assert "A\\|B" in markdown


def test_markdown_renders_missing_as_empty_cell() -> None:
    """验证 Markdown 不会把缺失值显示为误导性的 nan 文本。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [None]})}, {}
    )

    assert "|  |" in result.to_markdown()


@pytest.mark.parametrize("suffix", ["csv", "xlsx", "json", "md"])
def test_all_export_formats(tmp_path: Path, suffix: str) -> None:
    """验证 CSV、Excel、JSON 和 Markdown 均可成功导出。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [1, 2]})}, {"n": 2}
    )
    output_path = tmp_path / ("result." + suffix)

    returned_path = result.export(output_path)

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_analysis_result_validation_and_errors(tmp_path: Path) -> None:
    """验证统一结果结构拒绝无效输入、表名和输出路径。"""
    with pytest.raises(AnalysisResultError):
        AnalysisResult("", {"summary": pd.DataFrame()}, {})
    with pytest.raises(AnalysisResultError):
        AnalysisResult("test", {}, {})
    with pytest.raises(AnalysisResultError):
        AnalysisResult("test", {"summary": [1]}, {})
    with pytest.raises(AnalysisResultError):
        AnalysisResult("test", {"summary": pd.DataFrame()}, [])
    result = AnalysisResult("test", {"summary": pd.DataFrame()}, {})
    with pytest.raises(AnalysisResultError):
        result.get_table("unknown")
    with pytest.raises(AnalysisResultError):
        result.get_table(1)
    with pytest.raises(AnalysisResultError):
        result.to_json(indent=-1)
    with pytest.raises(AnalysisResultError):
        result.export(tmp_path / "result.txt")
    with pytest.raises(AnalysisResultError):
        result.export(tmp_path / "missing" / "result.csv")
    with pytest.raises(AnalysisResultError):
        result.export(object())


def test_export_propagates_table_and_file_errors(tmp_path: Path) -> None:
    """验证导出时的未知表名和文件系统错误会被统一处理。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [1]})}, {}
    )
    with pytest.raises(AnalysisResultError):
        result.export(tmp_path / "result.csv", table_name="unknown")
    directory_path = tmp_path / "directory.csv"
    directory_path.mkdir()
    with pytest.raises(AnalysisResultError):
        result.export(directory_path)


def test_input_must_be_dataframe() -> None:
    """验证描述统计入口拒绝非 DataFrame 输入。"""
    with pytest.raises(TypeError):
        describe_continuous([1, 2, 3])


def test_json_unexpected_serialization_error(monkeypatch: Any) -> None:
    """验证 JSON 序列化器遇到非法对象时返回统一异常。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [1]})}, {}
    )

    def invalid_dictionary() -> Dict[str, object]:
        """返回无法被标准 JSON 编码的测试对象。"""
        return {"invalid": object()}

    monkeypatch.setattr(result, "to_dict", invalid_dictionary)
    with pytest.raises(AnalysisResultError):
        result.to_json()


def test_dictionary_conversion_error(monkeypatch: Any) -> None:
    """验证 DataFrame 转字典失败时不会泄漏底层异常。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [1]})}, {}
    )

    def fail_to_dict(
        frame: pd.DataFrame, orient: str = "dict"
    ) -> Dict[str, object]:
        """模拟 pandas 内部转换失败。"""
        raise RuntimeError("simulated conversion failure")

    monkeypatch.setattr(pd.DataFrame, "to_dict", fail_to_dict)
    with pytest.raises(AnalysisResultError):
        result.to_dict()


def test_continuous_unexpected_calculation_error(
    monkeypatch: Any, continuous_data: pd.DataFrame
) -> None:
    """验证计算内核意外失败时转换为描述统计业务异常。"""

    def fail_continuous_row(
        variable_name: str,
        series: pd.Series,
        confidence_level: float,
    ) -> Dict[str, object]:
        """模拟连续变量计算内核发生未知错误。"""
        raise RuntimeError("simulated calculation failure")

    monkeypatch.setattr(
        descriptive_module, "_continuous_row", fail_continuous_row
    )
    with pytest.raises(DescriptiveStatisticsError):
        describe_continuous(continuous_data, ["score"])
