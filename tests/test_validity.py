"""效度分析模块、流程编排、CLI 与 APA 报告的单元测试。"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import AnalysisResult
from main import run_cli
from pipeline import AnalysisPipeline, PipelineError
from reports import generate_apa_report
from validity import ValidityError, analyze_validity


@pytest.fixture
def sample_validity_data() -> pd.DataFrame:
    """创建具有典型 2 因子结构的合成问卷数据（20 样本，6 题目）。"""
    np.random.seed(42)
    # Factor 1: F1
    f1 = np.random.normal(0, 1, 20)
    # Factor 2: F2
    f2 = np.random.normal(0, 1, 20)

    # 题目 1-3 主要载荷在 F1，题目 4-6 主要载荷在 F2
    x1 = 0.8 * f1 + np.random.normal(0, 0.4, 20)
    x2 = 0.7 * f1 + np.random.normal(0, 0.4, 20)
    x3 = 0.85 * f1 + np.random.normal(0, 0.4, 20)
    x4 = 0.75 * f2 + np.random.normal(0, 0.4, 20)
    x5 = 0.8 * f2 + np.random.normal(0, 0.4, 20)
    x6 = 0.7 * f2 + np.random.normal(0, 0.4, 20)

    return pd.DataFrame({"V1": x1, "V2": x2, "V3": x3, "V4": x4, "V5": x5, "V6": x6})


@pytest.fixture
def sample_csv_file(tmp_path: Path, sample_validity_data: pd.DataFrame) -> Path:
    """把效度测试数据保存为临时 CSV 文件。"""
    file_path = tmp_path / "validity_test_data.csv"
    sample_validity_data.to_csv(file_path, index=False)
    return file_path


def test_analyze_validity_basic(sample_validity_data: pd.DataFrame) -> None:
    """验证基础效度与因子分析计算（KMO、Bartlett、EFA 与碎石图）。"""
    items = ["V1", "V2", "V3", "V4", "V5", "V6"]
    result = analyze_validity(sample_validity_data, items=items)

    assert isinstance(result, AnalysisResult)
    assert result.analysis_type == "validity"

    # 检查 KMO 与 Bartlett 表
    kmo_df = result.to_dataframe("kmo_bartlett")
    assert "KMO Overall" in kmo_df.columns
    assert "Bartlett Chi-Square" in kmo_df.columns
    assert 0.0 <= kmo_df.loc[0, "KMO Overall"] <= 1.0
    assert kmo_df.loc[0, "Bartlett Chi-Square"] > 0
    assert kmo_df.loc[0, "Bartlett df"] == 15
    assert 0.0 <= kmo_df.loc[0, "Bartlett p-value"] <= 1.0

    # 检查 Factor Loadings 表
    loadings_df = result.to_dataframe("factor_loadings")
    assert len(loadings_df) == 6
    assert "Communality (h^2)" in loadings_df.columns
    assert "Uniqueness (u^2)" in loadings_df.columns
    assert "MSA" in loadings_df.columns

    # 检查 方差解释表 与 碎石图数据
    var_df = result.to_dataframe("variance_explained")
    assert len(var_df) == 6
    assert "Eigenvalue" in var_df.columns

    scree_df = result.to_dataframe("scree_plot_data")
    assert len(scree_df) == 6


def test_analyze_validity_custom_factors_and_rotation(
    sample_validity_data: pd.DataFrame,
) -> None:
    """验证指定提取因子数与是否旋转选项。"""
    items = ["V1", "V2", "V3", "V4", "V5", "V6"]
    # 提取 2 个因子，无旋转
    result_unrotated = analyze_validity(
        sample_validity_data, items=items, n_factors=2, rotate=False
    )
    loadings_unrotated = result_unrotated.to_dataframe("factor_loadings")
    assert "Factor 1" in loadings_unrotated.columns
    assert "Factor 2" in loadings_unrotated.columns

    # 提取 2 个因子，进行 Varimax 旋转
    result_rotated = analyze_validity(
        sample_validity_data, items=items, n_factors=2, rotate=True
    )
    loadings_rotated = result_rotated.to_dataframe("factor_loadings")
    assert "Factor 1" in loadings_rotated.columns
    assert "Factor 2" in loadings_rotated.columns


def test_analyze_validity_validation_errors(
    sample_validity_data: pd.DataFrame,
) -> None:
    """验证非法参数引发 ValidityError。"""
    # 题目小于 3 项
    with pytest.raises(ValidityError, match="至少需要 3 个分析题目"):
        analyze_validity(sample_validity_data, items=["V1", "V2"])

    # 列名不存在
    with pytest.raises(ValidityError, match="不存在以下分析题目"):
        analyze_validity(sample_validity_data, items=["V1", "V2", "NonExistent"])

    # 提取因子数越界
    with pytest.raises(ValidityError, match="提取因子数必须在 1 到变量数"):
        analyze_validity(
            sample_validity_data,
            items=["V1", "V2", "V3"],
            n_factors=10,
        )

    # 样本数 <= 变量数
    small_df = sample_validity_data.iloc[:3, :5]
    with pytest.raises(ValidityError, match="有效样本量 .* 必须大于分析变量数"):
        analyze_validity(small_df, items=["V1", "V2", "V3", "V4"])


def test_pipeline_run_validity(sample_csv_file: Path, tmp_path: Path) -> None:
    """验证 AnalysisPipeline 对效度分析的编排。"""
    pipeline = AnalysisPipeline(output_dir=tmp_path)
    pipeline.load_data(sample_csv_file)

    result = pipeline.run_validity(
        columns=["V1", "V2", "V3", "V4", "V5", "V6"], n_factors=2
    )
    assert isinstance(result, AnalysisResult)
    assert result.analysis_type == "validity"

    # 保存 APA 报告
    saved = pipeline.save_apa_reports(result, "test_validity")
    assert saved["markdown"].exists()
    assert saved["html"].exists()


def test_validity_apa_report(sample_validity_data: pd.DataFrame) -> None:
    """验证效度分析结果生成 APA 报告。"""
    result = analyze_validity(
        sample_validity_data, items=["V1", "V2", "V3", "V4", "V5", "V6"]
    )
    report = generate_apa_report(result)
    assert "Exploratory Factor Analysis" in report.title
    md_content = report.to_markdown()
    assert "KMO" in md_content
    assert "Bartlett" in md_content

    html_content = report.to_html()
    assert '<table class="apa-table">' in html_content


def test_cli_validity_menu(sample_csv_file: Path, tmp_path: Path) -> None:
    """模拟用户在 CLI 中运行 5 效度分析菜单。"""
    inputs = [
        str(sample_csv_file),  # 载入数据
        "5",  # 选择 5 效度分析
        "V1, V2, V3, V4, V5, V6",  # 题目
        "2",  # 提取 2 因子
        "y",  # Varimax 旋转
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
    assert "效度分析 (KMO, Bartlett 球形检验 & 探索性因子分析 EFA)" in full_output
    assert "APA 三线表已保存" in full_output
