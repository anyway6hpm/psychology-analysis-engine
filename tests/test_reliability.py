"""信度分析模块、流程编排、CLI 与 APA 报告的单元测试。"""

import os
from pathlib import Path

import pandas as pd
import pytest

from analysis import AnalysisResult
from main import run_cli
from pipeline import AnalysisPipeline, PipelineError
from reliability import ReliabilityError, analyze_reliability
from reports import generate_apa_report


@pytest.fixture
def sample_likert_data() -> pd.DataFrame:
    """提供标准的 5 点 Likert 量表测试数据（10 个样本，4 个题目）。"""
    return pd.DataFrame(
        {
            "Q1": [5, 4, 5, 3, 4, 5, 4, 3, 5, 4],
            "Q2": [4, 5, 4, 4, 3, 5, 4, 4, 4, 5],
            "Q3": [5, 5, 4, 3, 4, 4, 5, 3, 5, 4],
            "Q4_R": [1, 2, 1, 3, 2, 1, 2, 3, 1, 2],  # 反向计分项
        }
    )


@pytest.fixture
def sample_csv_file(tmp_path: Path, sample_likert_data: pd.DataFrame) -> Path:
    """把测试数据保存为临时 CSV 文件。"""
    file_path = tmp_path / "reliability_test_data.csv"
    sample_likert_data.to_csv(file_path, index=False)
    return file_path


def test_analyze_reliability_basic(sample_likert_data: pd.DataFrame) -> None:
    """验证基础信度计算（Cronbach Alpha & McDonald Omega）。"""
    result = analyze_reliability(sample_likert_data, items=["Q1", "Q2", "Q3"])
    assert isinstance(result, AnalysisResult)
    assert result.analysis_type == "reliability"

    summary = result.to_dataframe("summary")
    assert "Cronbach Alpha" in summary.columns
    assert "McDonald Omega" in summary.columns
    assert summary.loc[0, "N"] == 10
    assert summary.loc[0, "Item Count"] == 3
    assert 0.0 <= summary.loc[0, "Cronbach Alpha"] <= 1.0
    assert 0.0 <= summary.loc[0, "McDonald Omega"] <= 1.0

    item_stats = result.to_dataframe("item_statistics")
    assert len(item_stats) == 3
    assert list(item_stats["Item"]) == ["Q1", "Q2", "Q3"]
    assert "CITC" in item_stats.columns
    assert "Alpha if Deleted" in item_stats.columns


def test_analyze_reliability_reverse_coding(
    sample_likert_data: pd.DataFrame,
) -> None:
    """验证包含反向计分题目的信度分析。"""
    result = analyze_reliability(
        sample_likert_data,
        items=["Q1", "Q2", "Q3", "Q4_R"],
        reverse_items=["Q4_R"],
        scale_min=1,
        scale_max=5,
    )
    item_stats = result.to_dataframe("item_statistics")
    q4_row = item_stats[item_stats["Item"] == "Q4_R"].iloc[0]
    assert q4_row["Is Reversed"] == "Yes"
    # Q4_R 在 1-5 翻转后均值应接近正向题目
    assert q4_row["Mean"] > 3.0


def test_analyze_reliability_validation_errors(
    sample_likert_data: pd.DataFrame,
) -> None:
    """验证各种非法输入抛出 ReliabilityError。"""
    # 题目少于 2 项
    with pytest.raises(ReliabilityError, match="至少两个分析题目"):
        analyze_reliability(sample_likert_data, items=["Q1"])

    # 不存在的列名
    with pytest.raises(ReliabilityError, match="不存在以下分析题目"):
        analyze_reliability(sample_likert_data, items=["Q1", "NonExistent"])

    # 反向计分题目不在分析列表中
    with pytest.raises(ReliabilityError, match="反向计分题目必须属于分析题目"):
        analyze_reliability(
            sample_likert_data, items=["Q1", "Q2"], reverse_items=["Q4_R"]
        )

    # 量表最小值大于等于最大值
    with pytest.raises(ReliabilityError, match="最小值 .* 必须小于最大值"):
        analyze_reliability(
            sample_likert_data,
            items=["Q1", "Q2"],
            reverse_items=["Q1"],
            scale_min=5,
            scale_max=1,
        )


def test_analyze_reliability_missing_values() -> None:
    """验证包含缺失值时能正确实施 Listwise Deletion。"""
    df = pd.DataFrame(
        {
            "A": [1, 2, 3, None, 5],
            "B": [1, 2, None, 4, 5],
            "C": [1, 2, 3, 4, 5],
        }
    )
    result = analyze_reliability(df, items=["A", "B", "C"])
    summary = result.to_dataframe("summary")
    # 有效全样本仅剩 3 行 (index 0, 1, 4)
    assert summary.loc[0, "N"] == 3


def test_pipeline_run_reliability(sample_csv_file: Path, tmp_path: Path) -> None:
    """验证 AnalysisPipeline 流程编排对信度分析的处理。"""
    pipeline = AnalysisPipeline(output_dir=tmp_path)
    pipeline.load_data(sample_csv_file)

    result = pipeline.run_reliability(
        columns=["Q1", "Q2", "Q3", "Q4_R"], reverse_items=["Q4_R"]
    )
    assert isinstance(result, AnalysisResult)
    assert result.analysis_type == "reliability"

    # 保存分析结果与 APA 报告
    saved = pipeline.save_apa_reports(result, "test_reliability")
    assert saved["markdown"].exists()
    assert saved["html"].exists()


def test_reliability_apa_report(sample_likert_data: pd.DataFrame) -> None:
    """验证信度分析结果能正确生成 APA Markdown 及 HTML 报告。"""
    result = analyze_reliability(sample_likert_data, items=["Q1", "Q2", "Q3"])
    report = generate_apa_report(result)
    assert "Reliability Analysis" in report.title
    md_content = report.to_markdown()
    assert "Cronbach's α" in md_content
    assert "McDonald's ω" in md_content

    html_content = report.to_html()
    assert '<table class="apa-table">' in html_content


def test_cli_reliability_menu(
    sample_csv_file: Path, tmp_path: Path
) -> None:
    """模拟用户通过 CLI 菜单 4 执行信度分析。"""
    inputs = [
        str(sample_csv_file),  # 载入数据
        "4",  # 选择 4 信度分析
        "Q1, Q2, Q3, Q4_R",  # 题目
        "Q4_R",  # 反向计分
        "1",  # 最小值
        "5",  # 最大值
        "0",  # 退出
    ]
    outputs = []

    def mock_input(prompt_text: str = "") -> str:
        return inputs.pop(0)

    def mock_output(text: str = "") -> None:
        outputs.append(text)

    exit_code = run_cli(
        input_func=mock_input, output_func=mock_output, output_dir=tmp_path
    )
    assert exit_code == 0
    full_output = "\n".join(outputs)
    assert "信度分析 (Cronbach's Alpha & McDonald's Omega)" in full_output
    assert "APA 三线表已保存" in full_output

