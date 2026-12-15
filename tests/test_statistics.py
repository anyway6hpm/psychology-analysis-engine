"""推断统计模块、流程编排、CLI 与 APA 报告的单元测试。"""

import os
from pathlib import Path

import pandas as pd
import pytest

from analysis import AnalysisResult
from main import run_cli
from pipeline import AnalysisPipeline, PipelineError
from reports import generate_apa_report
from statistics import (
    StatisticsError,
    ancova,
    anova_oneway,
    nonparametric_test,
    ttest_independent,
    ttest_paired,
)


@pytest.fixture
def sample_inferential_data() -> pd.DataFrame:
    """提供标准的推断统计测试数据（包含连续得分、分组及协变量）。"""
    return pd.DataFrame(
        {
            "score1": [85, 88, 90, 78, 82, 70, 65, 72, 68, 75],
            "score2": [80, 85, 88, 75, 80, 68, 62, 70, 65, 70],
            "group2": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
            "group3": ["A", "A", "A", "B", "B", "B", "C", "C", "C", "C"],
            "age": [20, 22, 21, 23, 22, 25, 24, 26, 27, 25],
        }
    )


@pytest.fixture
def sample_csv_file(tmp_path: Path, sample_inferential_data: pd.DataFrame) -> Path:
    """把推断统计测试数据保存为临时 CSV 文件。"""
    file_path = tmp_path / "inferential_test_data.csv"
    sample_inferential_data.to_csv(file_path, index=False)
    return file_path


def test_ttest_independent(sample_inferential_data: pd.DataFrame) -> None:
    """验证独立样本 t 检验（Student's t 与 Welch's t）。"""
    res_student = ttest_independent(
        sample_inferential_data, dependent_var="score1", group_var="group2", equal_var=True
    )
    assert isinstance(res_student, AnalysisResult)
    assert res_student.analysis_type == "statistics"
    summary = res_student.to_dataframe("summary")
    assert "Independent t-test" in summary.loc[0, "Test"]
    assert summary.loc[0, "df"] == 8.0
    assert "Effect Size (Cohen's d)" in summary.columns

    res_welch = ttest_independent(
        sample_inferential_data, dependent_var="score1", group_var="group2", equal_var=False
    )
    summary_welch = res_welch.to_dataframe("summary")
    assert "Welch's t-test" in summary_welch.loc[0, "Test"]


def test_ttest_paired(sample_inferential_data: pd.DataFrame) -> None:
    """验证配对样本 t 检验。"""
    result = ttest_paired(
        sample_inferential_data, var1="score1", var2="score2"
    )
    summary = result.to_dataframe("summary")
    assert "Paired Samples t-test" in summary.loc[0, "Test"]
    assert summary.loc[0, "df"] == 9.0
    assert summary.loc[0, "Statistic (t)"] > 0


def test_anova_oneway(sample_inferential_data: pd.DataFrame) -> None:
    """验证单因素方差分析 (One-way ANOVA)。"""
    result = anova_oneway(
        sample_inferential_data, dependent_var="score1", group_var="group3"
    )
    summary = result.to_dataframe("summary")
    assert "One-way ANOVA" in summary.loc[0, "Test"]
    assert summary.loc[0, "df Between"] == 2.0
    assert summary.loc[0, "df Within"] == 7.0
    assert "Effect Size (Eta Sq)" in summary.columns


def test_ancova(sample_inferential_data: pd.DataFrame) -> None:
    """验证协方差分析 (ANCOVA)。"""
    result = ancova(
        sample_inferential_data,
        dependent_var="score1",
        group_var="group2",
        covariates=["age"],
    )
    summary = result.to_dataframe("summary")
    assert "ANCOVA" in summary.loc[0, "Test"]
    assert "Partial Eta Sq" in summary.columns


def test_nonparametric_test(sample_inferential_data: pd.DataFrame) -> None:
    """验证非参数检验 (Mann-Whitney U & Kruskal-Wallis & Wilcoxon)。"""
    res_mw = nonparametric_test(
        sample_inferential_data, dependent_var="score1", group_var="group2"
    )
    assert "Mann-Whitney U Test" in res_mw.to_dataframe("summary").loc[0, "Test"]

    res_kw = nonparametric_test(
        sample_inferential_data, dependent_var="score1", group_var="group3"
    )
    assert "Kruskal-Wallis H Test" in res_kw.to_dataframe("summary").loc[0, "Test"]

    res_wil = nonparametric_test(
        sample_inferential_data, dependent_var="score1", paired_var="score2"
    )
    assert "Wilcoxon Signed-Rank Test" in res_wil.to_dataframe("summary").loc[0, "Test"]


def test_statistics_validation_errors(sample_inferential_data: pd.DataFrame) -> None:
    """验证非法输入引发 StatisticsError。"""
    # 类别数不等于 2 进行独立 t 检验
    with pytest.raises(StatisticsError, match="必须刚好包含 2 个类别"):
        ttest_independent(
            sample_inferential_data, dependent_var="score1", group_var="group3"
        )

    # 包含不存在的列
    with pytest.raises(StatisticsError, match="数据表中不存在列"):
        ttest_paired(sample_inferential_data, var1="score1", var2="NonExistent")


def test_pipeline_run_inferential_statistics(
    sample_csv_file: Path, tmp_path: Path
) -> None:
    """验证 AnalysisPipeline 对推断统计的编排调度。"""
    pipeline = AnalysisPipeline(output_dir=tmp_path)
    pipeline.load_data(sample_csv_file)

    result = pipeline.run_inferential_statistics(
        test_type="anova_oneway", dependent_var="score1", group_var="group3"
    )
    assert isinstance(result, AnalysisResult)
    assert result.analysis_type == "statistics"

    saved = pipeline.save_apa_reports(result, "test_anova")
    assert saved["markdown"].exists()
    assert saved["html"].exists()


def test_statistics_apa_report(sample_inferential_data: pd.DataFrame) -> None:
    """验证推断统计生成 APA 报告。"""
    result = anova_oneway(
        sample_inferential_data, dependent_var="score1", group_var="group3"
    )
    report = generate_apa_report(result)
    assert "Inferential Statistical Test Results" in report.title
    md_content = report.to_markdown()
    assert "One-way ANOVA" in md_content

    html_content = report.to_html()
    assert '<table class="apa-table">' in html_content


def test_cli_statistics_menu(sample_csv_file: Path, tmp_path: Path) -> None:
    """模拟用户在 CLI 中运行 6 推断统计子菜单（独立 t 检验）。"""
    inputs = [
        str(sample_csv_file),  # 载入数据
        "6",  # 选择 6 推断统计
        "1",  # 选择 1 独立样本 t 检验
        "score1",  # 因变量
        "group2",  # 分组变量
        "y",  # 方差齐性
        "0",  # 返回上级菜单
        "0",  # 退出程序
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
    assert "推断统计：" in full_output
    assert "APA 三线表已保存" in full_output
