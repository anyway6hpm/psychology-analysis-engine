"""相关与回归分析模块、流程编排、CLI 与 APA 报告的单元测试。"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import AnalysisResult
from main import run_cli
from pipeline import AnalysisPipeline, PipelineError
from regression import (
    RegressionError,
    analyze_correlation,
    analyze_linear_regression,
    analyze_logistic_regression,
    analyze_mediation,
    analyze_moderation,
)
from reports import generate_apa_report


@pytest.fixture
def sample_regression_data() -> pd.DataFrame:
    """提供线性、Logistic、中介与调节分析的合成测试数据（30 样本）。"""
    np.random.seed(42)
    x = np.random.normal(50, 10, 30)
    z = np.random.normal(10, 2, 30)
    m = 0.5 * x + np.random.normal(0, 3, 30)
    y = 0.4 * x + 0.6 * m + 0.3 * (x * z) + np.random.normal(0, 4, 30)
    binary_y = np.where(y > np.median(y), 1, 0)

    return pd.DataFrame({"X": x, "Z": z, "M": m, "Y": y, "BinY": binary_y})


@pytest.fixture
def sample_csv_file(tmp_path: Path, sample_regression_data: pd.DataFrame) -> Path:
    """保存测试数据为 CSV 文件。"""
    file_path = tmp_path / "regression_test_data.csv"
    sample_regression_data.to_csv(file_path, index=False)
    return file_path


def test_analyze_correlation(sample_regression_data: pd.DataFrame) -> None:
    """验证相关分析（Pearson、Spearman、Kendall）。"""
    res_pearson = analyze_correlation(sample_regression_data, variables=["X", "M", "Y"], method="pearson")
    assert isinstance(res_pearson, AnalysisResult)
    summary = res_pearson.to_dataframe("summary")
    assert summary.shape == (3, 3)

    res_spearman = analyze_correlation(sample_regression_data, variables=["X", "M", "Y"], method="spearman")
    assert res_spearman.analysis_type == "correlation"


def test_analyze_linear_regression(sample_regression_data: pd.DataFrame) -> None:
    """验证多元线性回归 (OLS Linear Regression)。"""
    res = analyze_linear_regression(sample_regression_data, dependent_var="Y", independent_vars=["X", "M"])
    assert res.analysis_type == "regression"

    summary = res.to_dataframe("summary")
    assert "R Square" in summary.columns
    assert summary.loc[0, "R Square"] > 0

    coeffs = res.to_dataframe("coefficients")
    assert len(coeffs) == 3  # (Intercept), X, M
    assert "Standardized Beta" in coeffs.columns
    assert "VIF" in coeffs.columns


def test_analyze_logistic_regression(sample_regression_data: pd.DataFrame) -> None:
    """验证二项 Logistic 回归。"""
    res = analyze_logistic_regression(sample_regression_data, dependent_var="BinY", independent_vars=["X", "M"])
    summary = res.to_dataframe("summary")
    assert "Nagelkerke R2" in summary.columns

    coeffs = res.to_dataframe("coefficients")
    assert "Odds Ratio (OR)" in coeffs.columns


def test_analyze_mediation(sample_regression_data: pd.DataFrame) -> None:
    """验证中介效应分析 (Mediation Analysis & Sobel test)。"""
    res = analyze_mediation(sample_regression_data, x_var="X", mediator_var="M", y_var="Y")
    summary = res.to_dataframe("summary")
    assert "Indirect Effect (a*b)" in summary.columns
    assert "Sobel z" in summary.columns


def test_analyze_moderation(sample_regression_data: pd.DataFrame) -> None:
    """验证调节效应分析 (Moderation Analysis)。"""
    res = analyze_moderation(sample_regression_data, x_var="X", moderator_var="Z", y_var="Y")
    summary = res.to_dataframe("summary")
    assert "Delta R2" in summary.columns


def test_pipeline_regression(sample_csv_file: Path, tmp_path: Path) -> None:
    """验证 AnalysisPipeline 对回归与相关分析的调度。"""
    pipeline = AnalysisPipeline(output_dir=tmp_path)
    pipeline.load_data(sample_csv_file)

    res_corr = pipeline.run_correlation(columns=["X", "M", "Y"])
    assert res_corr.analysis_type == "correlation"

    res_reg = pipeline.run_linear_regression(dependent_var="Y", independent_vars=["X", "M"])
    assert res_reg.analysis_type == "regression"

    saved = pipeline.save_apa_reports(res_reg, "test_regression")
    assert saved["markdown"].exists()


def test_cli_regression_menu(sample_csv_file: Path, tmp_path: Path) -> None:
    """模拟用户在 CLI 中运行 7 相关与回归子菜单。"""
    inputs = [
        str(sample_csv_file),  # 载入数据
        "7",  # 7 相关与回归
        "2",  # 2 多元线性回归
        "Y",  # 因变量
        "X, M",  # 自变量
        "0",  # 返回上级菜单
        "0",  # 退出
    ]
    outputs = []

    def mock_input(prompt_text: str = "") -> str:
        return inputs.pop(0)

    def mock_output(text: str = "") -> None:
        outputs.append(text)

    exit_code = run_cli(input_func=mock_input, output_func=mock_output, output_dir=tmp_path)
    assert exit_code == 0
    full_output = "\n".join(outputs)
    assert "相关与回归：" in full_output
    assert "APA 三线表已保存" in full_output
