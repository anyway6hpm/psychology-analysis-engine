"""变量识别模块全部公开功能的自动化测试。"""

import pandas as pd
import pytest

from variable_analyzer import VariableAnalyzer, VariableNotFoundError


@pytest.fixture
def variable_data() -> pd.DataFrame:
    """创建覆盖全部基础类型和变量角色的测试数据。"""
    return pd.DataFrame(
        {
            "participant_id": list(range(1, 11)),
            "age": [18, 19, 20, 21, 22, 23, 24, 25, 26, 27],
            "score": [
                1.5,
                2.1,
                3.2,
                4.8,
                5.6,
                6.4,
                7.9,
                8.1,
                9.0,
                None,
            ],
            "group": ["A", "B"] * 5,
            "consent": [True, False] * 5,
            "q1": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
            "q2_reverse": [5, 4, 3, 2, 1, 5, 4, 3, 2, 1],
            "category_code": [1] * 5 + [2] * 5,
            "visit_date": pd.date_range("2026-01-01", periods=10),
            "comment": ["good", "bad"] * 5,
        }
    )


def test_get_variable_names(variable_data: pd.DataFrame) -> None:
    """验证变量名称保持数据集中的原始顺序。"""
    analyzer = VariableAnalyzer(variable_data)

    result = analyzer.get_variable_names()

    assert result[0] == "participant_id"
    assert result[-1] == "comment"
    assert len(result) == 10


def test_detect_all_supported_data_types(
    variable_data: pd.DataFrame,
) -> None:
    """验证 int、float、string、bool 和 datetime 均可识别。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_data_type("age") == "int"
    assert analyzer.detect_data_type("score") == "float"
    assert analyzer.detect_data_type("group") == "string"
    assert analyzer.detect_data_type("consent") == "bool"
    assert analyzer.detect_data_type("visit_date") == "datetime"


def test_detect_id_role(variable_data: pd.DataFrame) -> None:
    """验证高唯一率且名称明确的编号变量识别为 ID。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_role("participant_id") == "ID变量"


def test_detect_group_role(variable_data: pd.DataFrame) -> None:
    """验证命名明确的实验分组变量识别为分组变量。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_role("group") == "分组变量"
    assert analyzer.detect_role("consent") == "分组变量"


def test_detect_continuous_role(variable_data: pd.DataFrame) -> None:
    """验证年龄和非整数分数识别为连续变量。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_role("age") == "连续变量"
    assert analyzer.detect_role("score") == "连续变量"


def test_detect_categorical_role(variable_data: pd.DataFrame) -> None:
    """验证普通文字变量识别为分类变量。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_role("comment") == "分类变量"


def test_detect_likert_role(variable_data: pd.DataFrame) -> None:
    """验证一至五分的离散题目识别为 Likert 变量。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_role("q1") == "Likert量表变量"


def test_detect_date_role(variable_data: pd.DataFrame) -> None:
    """验证 pandas 日期时间列识别为日期变量。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.detect_role("visit_date") == "日期变量"


def test_unique_missing_and_duplicates(
    variable_data: pd.DataFrame,
) -> None:
    """验证唯一值、缺失率和重复值统计正确。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.get_unique_count("score") == 9
    assert analyzer.get_missing_rate("score") == 10.0
    assert analyzer.has_duplicate_values("group") is True
    assert analyzer.has_duplicate_values("participant_id") is False


def test_scale_item_suitability(variable_data: pd.DataFrame) -> None:
    """验证 Likert 项适合作为量表题目而连续变量不适合。"""
    analyzer = VariableAnalyzer(variable_data)

    assert analyzer.is_scale_item("q1") is True
    assert analyzer.is_scale_item("score") is False


def test_reverse_scoring_is_hint_only(variable_data: pd.DataFrame) -> None:
    """验证反向变量仅被提示，且原始数据完全不变。"""
    original = variable_data.copy(deep=True)
    analyzer = VariableAnalyzer(variable_data)

    candidate, reason = analyzer.get_reverse_scoring_hint("q2_reverse")

    assert candidate is True
    assert "计分手册" in reason
    pd.testing.assert_frame_equal(variable_data, original)


def test_unmarked_item_is_not_reverse_candidate(
    variable_data: pd.DataFrame,
) -> None:
    """验证没有明确命名标记的量表题目不会被猜测为反向题。"""
    analyzer = VariableAnalyzer(variable_data)

    candidate, reason = analyzer.get_reverse_scoring_hint("q1")

    assert candidate is False
    assert "未发现" in reason


def test_generate_variable_information_table(
    variable_data: pd.DataFrame,
) -> None:
    """验证变量信息表包含全部变量和约定字段。"""
    analyzer = VariableAnalyzer(variable_data)

    result = analyzer.generate_variable_info()

    assert result.shape[0] == 10
    assert result.columns.tolist() == [
        "变量名称",
        "数据类型",
        "变量角色",
        "唯一值数量",
        "缺失率(%)",
        "存在重复值",
        "适合作为量表题目",
        "可能需要反向计分",
        "反向计分提示",
    ]


def test_dataset_overview(variable_data: pd.DataFrame) -> None:
    """验证数据集概览中的样本量和各角色数量正确。"""
    analyzer = VariableAnalyzer(variable_data)

    result = analyzer.get_dataset_overview()

    assert result["样本量"] == 10
    assert result["变量数"] == 10
    assert result["连续变量数量"] == 2
    assert result["分类变量数量"] == 1
    assert result["Likert变量数量"] == 2
    assert result["分组变量数量"] == 3
    assert result["ID变量数量"] == 1
    assert result["日期变量数量"] == 1


def test_three_level_numeric_without_item_hint_is_not_likert() -> None:
    """验证三水平数字编码不会在缺少题目线索时误判为 Likert。"""
    data = pd.DataFrame({"status_code": [1, 2, 3] * 20})
    analyzer = VariableAnalyzer(data)

    assert analyzer.detect_role("status_code") == "分类变量"


def test_high_missing_likert_is_not_suitable_scale_item() -> None:
    """验证缺失率超过一半的 Likert 变量不标记为合适题目。"""
    data = pd.DataFrame({"q1": [1, 2, 3, 4, None, None, None, None, None]})
    analyzer = VariableAnalyzer(data)

    assert analyzer.detect_role("q1") == "Likert量表变量"
    assert analyzer.is_scale_item("q1") is False


def test_empty_dataset_overview() -> None:
    """验证空数据集仍能安全生成概览。"""
    analyzer = VariableAnalyzer(pd.DataFrame())

    result = analyzer.get_dataset_overview()

    assert result["样本量"] == 0
    assert result["变量数"] == 0


def test_unknown_variable_has_clear_error(
    variable_data: pd.DataFrame,
) -> None:
    """验证请求不存在变量时抛出清晰的自定义异常。"""
    analyzer = VariableAnalyzer(variable_data)

    with pytest.raises(VariableNotFoundError):
        analyzer.analyze_variable("unknown")


def test_input_must_be_dataframe() -> None:
    """验证初始化时拒绝非 DataFrame 输入。"""
    with pytest.raises(TypeError):
        VariableAnalyzer([1, 2, 3])
