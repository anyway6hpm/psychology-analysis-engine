"""Application Layer 流程编排和命令行入口测试。"""

from pathlib import Path
from typing import Callable, List

import pandas as pd
import pytest

from analysis import AnalysisResult
from main import _parse_category_labels, _parse_columns, run_cli
from pipeline import AnalysisPipeline, PipelineError


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """创建覆盖清洗、识别和描述统计的小型数据。"""
    return pd.DataFrame(
        {
            "participant_id": [1, 2, 2, 3, 4],
            "age": [18.0, 19.0, 19.0, 21.0, None],
            "group": ["A", "A", "A", "B", "B"],
            "q1": [1, 2, 2, 4, 5],
            "q2": [2, 3, 3, 5, 1],
            "q3": [3, 4, 4, 1, 2],
        }
    )


@pytest.fixture
def csv_path(tmp_path: Path, sample_data: pd.DataFrame) -> Path:
    """创建供应用层读取的临时 CSV 文件。"""
    path = tmp_path / "sample.csv"
    sample_data.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _scripted_input(values: List[str]) -> Callable[[str], str]:
    """创建按照给定顺序返回菜单输入的测试函数。"""
    iterator = iter(values)

    def prompt(message: str) -> str:
        """忽略提示文字并返回下一条预设输入。"""
        return next(iterator)

    return prompt


def test_pipeline_loads_csv(
    tmp_path: Path, csv_path: Path, sample_data: pd.DataFrame
) -> None:
    """验证流程可以读取 CSV 并返回防御性副本。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    loaded = pipeline.load_data(csv_path)
    loaded.loc[0, "age"] = 999

    assert pipeline.get_current_data().loc[0, "age"] == 18.0
    assert pipeline.get_current_data().shape == sample_data.shape


def test_pipeline_loads_xlsx(
    tmp_path: Path, sample_data: pd.DataFrame
) -> None:
    """验证流程可以读取 XLSX 文件。"""
    file_path = tmp_path / "sample.xlsx"
    sample_data.to_excel(file_path, index=False)
    pipeline = AnalysisPipeline(tmp_path / "output")

    loaded = pipeline.load_data(file_path)

    assert loaded.shape == sample_data.shape


def test_pipeline_requires_loaded_data(tmp_path: Path) -> None:
    """验证未载入文件时不能直接运行分析。"""
    pipeline = AnalysisPipeline(tmp_path / "output")

    with pytest.raises(PipelineError):
        pipeline.run_variable_analysis()


def test_cleaning_updates_current_data(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证清洗操作调用既有模块并更新流程当前数据。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    pipeline.load_data(csv_path)

    result = pipeline.run_cleaning("fill_mean", ["age"])

    assert isinstance(result, AnalysisResult)
    assert pipeline.get_current_data()["age"].isna().sum() == 0
    assert "cleaning_log" in result.to_dict()["tables"]


def test_cleaning_summary_does_not_change_data(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证查看缺失值只输出结果而不会修改数据。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    original = pipeline.load_data(csv_path)

    result = pipeline.run_cleaning("missing_summary")

    pd.testing.assert_frame_equal(pipeline.get_current_data(), original)
    assert "缺失值数量" in result.to_dataframe().columns


def test_cleaning_rejects_unknown_action(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证未知清洗动作不会被静默执行。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    pipeline.load_data(csv_path)

    with pytest.raises(PipelineError):
        pipeline.run_cleaning("unknown")


def test_variable_analysis_returns_analysis_result(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证变量识别被包装为统一 AnalysisResult。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    pipeline.load_data(csv_path)

    result = pipeline.run_variable_analysis()

    assert result.analysis_type == "variable_analysis"
    assert result.to_dataframe().shape[0] == 6
    assert "dataset_overview" in result.to_dict()["metadata"]


@pytest.mark.parametrize(
    "analysis_type,columns",
    [
        ("continuous", ["age"]),
        ("categorical", ["group"]),
        ("likert", ["q1", "q2", "q3"]),
    ],
)
def test_all_descriptive_routes(
    tmp_path: Path,
    csv_path: Path,
    analysis_type: str,
    columns: List[str],
) -> None:
    """验证三个描述统计菜单均调用既有描述统计入口。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    pipeline.load_data(csv_path)

    result = pipeline.run_descriptive(analysis_type, columns)

    assert isinstance(result, AnalysisResult)
    assert not result.to_dataframe().empty


def test_pipeline_saves_outputs(tmp_path: Path, csv_path: Path) -> None:
    """验证 JSON、CSV 和当前清洗数据均保存到 output。"""
    output_dir = tmp_path / "output"
    pipeline = AnalysisPipeline(output_dir)
    pipeline.load_data(csv_path)
    result = pipeline.run_variable_analysis()

    paths = pipeline.save_standard_outputs(result, "variables")
    data_path = pipeline.save_current_data("current.xlsx")

    assert paths["json"].parent == output_dir
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert data_path.exists()


def test_pipeline_saves_apa_reports(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证流程层可直接保存 APA Markdown 和 HTML 三线表。"""
    output_dir = tmp_path / "output"
    pipeline = AnalysisPipeline(output_dir)
    pipeline.load_data(csv_path)
    result = pipeline.run_descriptive("continuous", ["age"])

    paths = pipeline.save_apa_reports(result, "continuous_descriptive")

    assert paths["html"].exists()
    assert paths["markdown"].exists()
    assert "apa-table" in paths["html"].read_text(encoding="utf-8")


def test_pipeline_rejects_invalid_apa_report_name(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证 APA 报告文件名不能逃离 output 文件夹。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    pipeline.load_data(csv_path)
    result = pipeline.run_descriptive("continuous", ["age"])

    with pytest.raises(PipelineError):
        pipeline.save_apa_reports(result, "../report")


def test_pipeline_blocks_path_traversal(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证输出文件名不能逃离配置的 output 文件夹。"""
    pipeline = AnalysisPipeline(tmp_path / "output")
    pipeline.load_data(csv_path)
    result = pipeline.run_variable_analysis()

    with pytest.raises(PipelineError):
        pipeline.save_result(result, "../outside.json")


def test_cli_variable_analysis_flow(tmp_path: Path, csv_path: Path) -> None:
    """验证唯一入口可以完成载入、变量识别、保存和退出。"""
    messages = []  # type: List[str]
    exit_code = run_cli(
        input_func=_scripted_input([str(csv_path), "2", "0"]),
        output_func=messages.append,
        output_dir=tmp_path / "output",
    )

    assert exit_code == 0
    assert (tmp_path / "output" / "variable_analysis.json").exists()
    assert (tmp_path / "output" / "variable_analysis.csv").exists()
    assert any("数据载入成功" in message for message in messages)


def test_cli_cleaning_flow(tmp_path: Path, csv_path: Path) -> None:
    """验证清洗子菜单能够执行操作并返回主菜单。"""
    messages = []  # type: List[str]
    exit_code = run_cli(
        input_func=_scripted_input(
            [str(csv_path), "1", "4", "age", "0", "0"]
        ),
        output_func=messages.append,
        output_dir=tmp_path / "output",
    )

    assert exit_code == 0
    assert (tmp_path / "output" / "cleaned_data.csv").exists()
    assert any("清洗后数据已保存" in message for message in messages)


def test_cli_descriptive_generates_apa_report(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证描述统计菜单自动生成可直接打开的 APA 三线表。"""
    messages = []  # type: List[str]

    exit_code = run_cli(
        input_func=_scripted_input(
            [str(csv_path), "3", "1", "age", "0", "0"]
        ),
        output_func=messages.append,
        output_dir=tmp_path / "output",
    )

    report = tmp_path / "output" / "continuous_descriptive_report.html"
    assert exit_code == 0
    assert report.exists()
    assert any("APA 三线表已保存" in message for message in messages)


def test_cli_categorical_uses_value_labels(
    tmp_path: Path, csv_path: Path
) -> None:
    """验证菜单提供的类别标签进入最终 APA 报告。"""
    exit_code = run_cli(
        input_func=_scripted_input(
            [
                str(csv_path),
                "3",
                "2",
                "group",
                "group:A=Control,B=Treatment",
                "0",
                "0",
            ]
        ),
        output_func=lambda message: None,
        output_dir=tmp_path / "output",
    )

    report = tmp_path / "output" / "categorical_descriptive_report.html"
    content = report.read_text(encoding="utf-8")
    assert exit_code == 0
    assert "Control" in content
    assert "A = Control, B = Treatment" in content


def test_cli_invalid_file_returns_failure(tmp_path: Path) -> None:
    """验证入口遇到不存在文件时返回失败退出码。"""
    messages = []  # type: List[str]

    exit_code = run_cli(
        input_func=_scripted_input(["missing.csv"]),
        output_func=messages.append,
        output_dir=tmp_path / "output",
    )

    assert exit_code == 1
    assert any("启动失败" in message for message in messages)


def test_parse_columns() -> None:
    """验证菜单列名解析会去除空白和空项目。"""
    assert _parse_columns(" age, score, ,group ") == [
        "age",
        "score",
        "group",
    ]
    assert _parse_columns("") is None


def test_parse_category_labels() -> None:
    """验证类别标签输入解析及错误提示。"""
    assert _parse_category_labels(
        "gender:1=Male,2=Female;group:1=Control,2=Treatment"
    ) == {
        "gender": {"1": "Male", "2": "Female"},
        "group": {"1": "Control", "2": "Treatment"},
    }
    assert _parse_category_labels("") == {}
    assert _parse_category_labels(
        "1=Male,2=Female", default_variable="gender"
    ) == {"gender": {"1": "Male", "2": "Female"}}
    with pytest.raises(ValueError):
        _parse_category_labels("1=Male")
