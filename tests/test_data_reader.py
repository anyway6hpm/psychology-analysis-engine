"""数据读取与基础检查模块的自动化测试。"""

from pathlib import Path

import pandas as pd
import pytest

from app.data_reader import (
    DataFileNotFoundError,
    UnsupportedFileError,
    count_missing_values,
    get_basic_info,
    get_column_names,
    get_data_types,
    get_first_rows,
    inspect_data,
    read_csv,
    read_data_file,
    read_excel,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """创建包含缺失值和重复行的测试数据。"""
    return pd.DataFrame(
        {
            "participant_id": [1, 2, 2],
            "score": [80.0, None, None],
            "group": ["control", "experiment", "experiment"],
        }
    )


def test_read_csv(tmp_path: Path, sample_data: pd.DataFrame) -> None:
    """验证 CSV 文件可以被完整读取。"""
    file_path = tmp_path / "sample.csv"
    sample_data.to_csv(file_path, index=False, encoding="utf-8-sig")

    result = read_csv(file_path)

    pd.testing.assert_frame_equal(result, sample_data)


def test_read_excel(tmp_path: Path, sample_data: pd.DataFrame) -> None:
    """验证 Excel 文件可以被完整读取。"""
    file_path = tmp_path / "sample.xlsx"
    sample_data.to_excel(file_path, index=False)

    result = read_excel(file_path)

    pd.testing.assert_frame_equal(result, sample_data)


def test_read_data_file_selects_reader(
    tmp_path: Path, sample_data: pd.DataFrame
) -> None:
    """验证自动读取函数能够识别 CSV 扩展名。"""
    file_path = tmp_path / "sample.csv"
    sample_data.to_csv(file_path, index=False, encoding="utf-8-sig")

    result = read_data_file(file_path)

    pd.testing.assert_frame_equal(result, sample_data)


def test_get_first_rows_returns_ten_rows() -> None:
    """验证预览函数默认只返回前十行。"""
    data = pd.DataFrame({"score": range(15)})

    result = get_first_rows(data)

    assert len(result.index) == 10


def test_inspection_functions(sample_data: pd.DataFrame) -> None:
    """验证列名、类型、缺失值和基本信息计算正确。"""
    assert get_column_names(sample_data) == [
        "participant_id",
        "score",
        "group",
    ]
    assert get_data_types(sample_data).shape == (3, 2)
    assert count_missing_values(sample_data).loc[1, "缺失值数量"] == 2

    basic_info = get_basic_info(sample_data)
    assert basic_info["行数"] == 3
    assert basic_info["列数"] == 3
    assert basic_info["缺失值总数"] == 2
    assert basic_info["重复行数"] == 1


def test_inspect_data_returns_all_sections(sample_data: pd.DataFrame) -> None:
    """验证汇总函数返回五个约定的数据检查区域。"""
    result = inspect_data(sample_data)

    assert list(result.keys()) == [
        "前十行",
        "列名",
        "数据类型",
        "缺失值统计",
        "基本信息",
    ]


def test_missing_file_has_clear_error() -> None:
    """验证文件不存在时返回容易理解的自定义异常。"""
    with pytest.raises(DataFileNotFoundError):
        read_csv("not_found.csv")


def test_unsupported_file_has_clear_error(tmp_path: Path) -> None:
    """验证不支持的文件格式会被明确拒绝。"""
    file_path = tmp_path / "sample.txt"
    file_path.write_text("score\n10", encoding="utf-8")

    with pytest.raises(UnsupportedFileError):
        read_data_file(file_path)
