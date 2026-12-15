"""pipeline/process_engine.py 纯 Python PROCESS 核心分析引擎单元测试。"""

import numpy as np
import pandas as pd
import pytest

from pipeline import AnalysisPipeline, PipelineError
from pipeline.process_engine import (
    ProcessEngineError,
    run_process_analysis,
    run_process_mediation,
    run_process_moderation,
)


@pytest.fixture
def sample_mediation_data():
    """生成具有已知中介效应的模拟数据集。"""
    np.random.seed(42)
    n = 100
    x = np.random.normal(10, 2, n)
    # M = 0.5 * X + e_m
    m = 0.5 * x + np.random.normal(0, 1, n)
    # Y = 0.4 * M + 0.2 * X + e_y
    y = 0.4 * m + 0.2 * x + np.random.normal(0, 1, n)
    return pd.DataFrame({"X": x, "M": m, "Y": y})


@pytest.fixture
def sample_moderation_data():
    """生成具有已知调节效应的模拟数据集。"""
    np.random.seed(42)
    n = 100
    x = np.random.normal(5, 1, n)
    w = np.random.normal(3, 1, n)
    x_c = x - np.mean(x)
    w_c = w - np.mean(w)
    # Y = 10 + 0.5*X_c + 0.3*W_c + 0.4*(X_c*W_c) + e
    y = 10 + 0.5 * x_c + 0.3 * w_c + 0.4 * (x_c * w_c) + np.random.normal(0, 1, n)
    return pd.DataFrame({"X": x, "W": w, "Y": y})


def test_process_mediation_model4(sample_mediation_data):
    """测试 Hayes Model 4 中介效应分析与 Bootstrap 抽样。"""
    res = run_process_mediation(sample_mediation_data, iv="X", dv="Y", mediator="M", n_boot=1000, seed=42)

    assert res.analysis_type == "process_mediation"
    assert "summary" in res._tables
    assert "path_coefficients" in res._tables

    summary_df = res.summary_table
    assert len(summary_df) == 3  # Total, Direct, Indirect

    indirect_row = summary_df[summary_df["Effect Type"] == "Indirect Effect (a*b)"].iloc[0]
    assert indirect_row["Coefficient"] > 0
    assert "95% LLCI" in indirect_row
    assert "95% ULCI" in indirect_row
    assert indirect_row["95% LLCI"] < indirect_row["95% ULCI"]
    assert indirect_row["95% LLCI"] > 0  # Bootstrap CI should exclude 0 for this data


def test_process_moderation_model1(sample_moderation_data):
    """测试 Hayes Model 1 调节效应分析与 Simple Slopes。"""
    res = run_process_moderation(sample_moderation_data, iv="X", dv="Y", moderator="W")

    assert res.analysis_type == "process_moderation"
    assert "summary" in res._tables
    assert "simple_slopes" in res._tables

    coeff_df = res.summary_table
    interaction_row = coeff_df[coeff_df["Predictor"].str.contains("Interaction")].iloc[0]
    assert interaction_row["p-value"] < 0.05

    slopes_df = res._tables["simple_slopes"]
    assert len(slopes_df) == 3  # -1 SD, Mean, +1 SD


def test_process_engine_validation_errors(sample_mediation_data):
    """测试参数错误与边界情况处理。"""
    with pytest.raises(ProcessEngineError, match="数据集"):
        run_process_mediation(pd.DataFrame(), iv="X", dv="Y", mediator="M")

    with pytest.raises(ProcessEngineError, match="不在数据集列名中"):
        run_process_mediation(sample_mediation_data, iv="NonExistent", dv="Y", mediator="M")

    with pytest.raises(ProcessEngineError, match="必须指定至少一个中介变量"):
        run_process_analysis(sample_mediation_data, iv="X", dv="Y")


def test_pipeline_process_integration(tmp_path, sample_mediation_data):
    """测试 AnalysisPipeline 对 ProcessEngine 的无缝调度。"""
    pipeline = AnalysisPipeline(output_dir=str(tmp_path))
    pipeline._data = sample_mediation_data

    res_m = pipeline.run_analysis("process_mediation", iv="X", dv="Y", mediator="M", n_boot=500)
    assert res_m.analysis_type == "process_mediation"

    res_generic = pipeline.run_analysis("process", iv="X", dv="Y", mediator="M", n_boot=500)
    assert res_generic.analysis_type == "process_mediation"
