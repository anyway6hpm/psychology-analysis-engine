"""高级分析模块 (PCA, K-Means, SEM Fit, Bootstrap)、流程编排、CLI 与 APA 报告的单元测试。"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advanced import (
    AdvancedAnalysisError,
    analyze_kmeans_cluster,
    analyze_pca,
    analyze_sem_fit,
    run_bootstrap_simulation,
)
from analysis import AnalysisResult
from main import run_cli
from pipeline import AnalysisPipeline, PipelineError
from reports import generate_apa_report


@pytest.fixture
def sample_advanced_data() -> pd.DataFrame:
    """提供高级分析的合成测试数据（25 样本，5 变量）。"""
    np.random.seed(42)
    v1 = np.random.normal(50, 10, 25)
    v2 = v1 + np.random.normal(0, 3, 25)
    v3 = v1 * 0.8 + np.random.normal(0, 4, 25)
    v4 = np.random.normal(100, 15, 25)
    v5 = v4 + np.random.normal(0, 5, 25)

    return pd.DataFrame({"V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5})


@pytest.fixture
def sample_csv_file(tmp_path: Path, sample_advanced_data: pd.DataFrame) -> Path:
    """保存测试数据为 CSV 文件。"""
    file_path = tmp_path / "advanced_test_data.csv"
    sample_advanced_data.to_csv(file_path, index=False)
    return file_path


def test_analyze_pca(sample_advanced_data: pd.DataFrame) -> None:
    """验证主成分分析 (PCA)。"""
    res = analyze_pca(sample_advanced_data, variables=["V1", "V2", "V3", "V4", "V5"])
    assert isinstance(res, AnalysisResult)
    assert res.analysis_type == "advanced"

    summary = res.to_dataframe("summary")
    assert "Components Retained" in summary.columns

    loadings = res.to_dataframe("component_loadings")
    assert len(loadings) == 5


def test_analyze_kmeans_cluster(sample_advanced_data: pd.DataFrame) -> None:
    """验证 K-Means 聚类分析。"""
    res = analyze_kmeans_cluster(sample_advanced_data, variables=["V1", "V2", "V3", "V4", "V5"], n_clusters=2)
    summary = res.to_dataframe("summary")
    assert summary.loc[0, "Cluster Count"] == 2

    centers = res.to_dataframe("cluster_centers")
    assert len(centers) == 2


def test_analyze_sem_fit(sample_advanced_data: pd.DataFrame) -> None:
    """验证 CFA / SEM 拟合度指标评估。"""
    res = analyze_sem_fit(sample_advanced_data, items=["V1", "V2", "V3", "V4", "V5"])
    summary = res.to_dataframe("summary")
    assert "CFI" in summary.columns
    assert "RMSEA" in summary.columns


def test_run_bootstrap_simulation(sample_advanced_data: pd.DataFrame) -> None:
    """验证 Bootstrap 自助抽样。"""
    res = run_bootstrap_simulation(sample_advanced_data, variables=["V1", "V2"], n_iterations=100)
    estimates = res.to_dataframe("bootstrap_estimates")
    assert len(estimates) == 2
    assert "Bootstrap Mean" in estimates.columns


def test_pipeline_advanced(sample_csv_file: Path, tmp_path: Path) -> None:
    """验证 AnalysisPipeline 对高级分析的调度。"""
    pipeline = AnalysisPipeline(output_dir=tmp_path)
    pipeline.load_data(sample_csv_file)

    res_pca = pipeline.run_pca(columns=["V1", "V2", "V3", "V4", "V5"])
    assert res_pca.analysis_type == "advanced"

    saved = pipeline.save_apa_reports(res_pca, "test_pca")
    assert saved["markdown"].exists()


def test_cli_advanced_menu(sample_csv_file: Path, tmp_path: Path) -> None:
    """模拟用户在 CLI 中运行 8 高级分析子菜单。"""
    inputs = [
        str(sample_csv_file),  # 载入数据
        "8",  # 8 高级分析
        "1",  # 1 主成分分析 PCA
        "V1, V2, V3, V4, V5",  # 变量
        "",  # 默认成分数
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
    assert "高级分析：" in full_output
    assert "APA 三线表已保存" in full_output
