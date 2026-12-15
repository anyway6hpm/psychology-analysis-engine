"""数据清洗模块全部公开功能的自动化测试。"""

from pathlib import Path

import pandas as pd
import pytest

from cleaning.data_cleaner import (
    CleaningOperationError,
    DataCleaner,
    InvalidCleaningOptionError,
    InvalidColumnError,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """创建同时包含缺失值和重复值的心理学示例数据。"""
    return pd.DataFrame(
        {
            "participant_id": [1, 2, 2, 3, 4],
            "score": [10.0, 20.0, 20.0, None, 40.0],
            "age": [18.0, 20.0, 20.0, 22.0, None],
            "group": ["A", "B", "B", None, "A"],
            "all_missing": [None, None, None, None, None],
        }
    )


def test_missing_summary(sample_data: pd.DataFrame) -> None:
    """验证每列缺失数量和缺失率计算正确。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.get_missing_summary()

    score_row = result[result["列名"] == "score"].iloc[0]
    assert score_row["缺失值数量"] == 1
    assert score_row["缺失率(%)"] == 20.0


def test_drop_missing_rows(sample_data: pd.DataFrame) -> None:
    """验证可以按照指定列删除含缺失值的行。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.drop_missing_rows(columns=["score", "group"])

    assert result.shape[0] == 4
    assert result[["score", "group"]].isna().sum().sum() == 0


def test_drop_missing_columns(sample_data: pd.DataFrame) -> None:
    """验证可以删除所有包含缺失值的列。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.drop_missing_columns()

    assert result.columns.tolist() == ["participant_id"]


def test_fill_missing_with_mean(sample_data: pd.DataFrame) -> None:
    """验证均值填补使用该列非缺失值的算术平均数。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.fill_missing_with_mean(columns=["score"])

    assert result.loc[3, "score"] == 22.5


def test_fill_missing_with_median(sample_data: pd.DataFrame) -> None:
    """验证中位数填补使用该列非缺失值的中位数。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.fill_missing_with_median(columns=["age"])

    assert result.loc[4, "age"] == 20.0


def test_fill_missing_with_mode(sample_data: pd.DataFrame) -> None:
    """验证众数填补能够处理分类变量。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.fill_missing_with_mode(columns=["group"])

    assert result.loc[3, "group"] == "A"


def test_drop_full_row_duplicates(sample_data: pd.DataFrame) -> None:
    """验证完全相同的重复行只保留第一条。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.drop_duplicates()

    assert result.shape[0] == 4


def test_drop_duplicates_by_columns(sample_data: pd.DataFrame) -> None:
    """验证可以按照参与者编号删除重复记录。"""
    cleaner = DataCleaner(sample_data)

    result = cleaner.drop_duplicates_by_columns(["participant_id"])

    assert result["participant_id"].tolist() == [1, 2, 3, 4]


def test_dimension_change(sample_data: pd.DataFrame) -> None:
    """验证维度变化始终相对于清洗前的初始数据计算。"""
    cleaner = DataCleaner(sample_data)
    cleaner.drop_duplicates()
    cleaner.drop_missing_columns(how="all")

    result = cleaner.get_dimension_change()

    assert result["原始行数"] == 5
    assert result["当前行数"] == 4
    assert result["减少行数"] == 1
    assert result["减少列数"] == 1


def test_cleaning_log_and_export(
    tmp_path: Path, sample_data: pd.DataFrame
) -> None:
    """验证每次成功操作均被记录，并可导出 CSV 日志。"""
    cleaner = DataCleaner(sample_data)
    cleaner.fill_missing_with_mean(columns=["score"])
    cleaner.drop_duplicates_by_columns(["participant_id"])
    output_path = tmp_path / "cleaning_log.csv"

    exported_path = cleaner.export_cleaning_log(output_path)
    log = cleaner.get_cleaning_log()

    assert exported_path == output_path
    assert output_path.exists()
    assert log.shape[0] == 2
    assert log["操作"].tolist() == [
        "按均值填补缺失值",
        "按指定列删除重复数据",
    ]


def test_input_data_is_not_modified(sample_data: pd.DataFrame) -> None:
    """验证清洗器不会修改调用者传入的原始数据。"""
    original = sample_data.copy(deep=True)
    cleaner = DataCleaner(sample_data)

    cleaner.drop_duplicates()

    pd.testing.assert_frame_equal(sample_data, original)


def test_invalid_column_does_not_change_data(
    sample_data: pd.DataFrame,
) -> None:
    """验证列名错误时数据和日志均保持原样。"""
    cleaner = DataCleaner(sample_data)

    with pytest.raises(InvalidColumnError):
        cleaner.fill_missing_with_mean(columns=["unknown"])

    pd.testing.assert_frame_equal(cleaner.get_data(), sample_data)
    assert cleaner.get_cleaning_log().empty


def test_mean_rejects_non_numeric_column(sample_data: pd.DataFrame) -> None:
    """验证均值填补不会错误处理文字分类变量。"""
    cleaner = DataCleaner(sample_data)

    with pytest.raises(InvalidColumnError):
        cleaner.fill_missing_with_mean(columns=["group"])


def test_all_missing_column_cannot_be_imputed(
    sample_data: pd.DataFrame,
) -> None:
    """验证全缺失列无法计算填补值时给出明确异常。"""
    cleaner = DataCleaner(sample_data)

    with pytest.raises(CleaningOperationError):
        cleaner.fill_missing_with_mode(columns=["all_missing"])


def test_invalid_options_are_rejected(sample_data: pd.DataFrame) -> None:
    """验证非法删除规则和重复值保留规则会被拒绝。"""
    cleaner = DataCleaner(sample_data)

    with pytest.raises(InvalidCleaningOptionError):
        cleaner.drop_missing_rows(how="invalid")
    with pytest.raises(InvalidCleaningOptionError):
        cleaner.drop_duplicates(keep="invalid")
