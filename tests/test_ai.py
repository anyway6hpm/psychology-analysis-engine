"""AI 结果学术解读模块、LLM Prompt 生成、出版级报告与 CLI 的单元测试。"""

import os
from pathlib import Path

import pandas as pd
import pytest

from ai import AIInterpreter, AIInterpreterError
from analysis import AnalysisResult
from main import run_cli
from pipeline import AnalysisPipeline, PipelineError
from reliability import analyze_reliability


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """提供 AI 解读测试用的数据表。"""
    return pd.DataFrame(
        {
            "Q1": [5, 4, 5, 3, 4, 5, 4, 3, 5, 4],
            "Q2": [4, 5, 4, 4, 3, 5, 4, 4, 4, 5],
            "Q3": [5, 5, 4, 3, 4, 4, 5, 3, 5, 4],
        }
    )


@pytest.fixture
def sample_csv_file(tmp_path: Path, sample_data: pd.DataFrame) -> Path:
    """保存测试数据为 CSV 文件。"""
    file_path = tmp_path / "ai_test_data.csv"
    sample_data.to_csv(file_path, index=False)
    return file_path


def test_ai_interpreter_reliability(sample_data: pd.DataFrame) -> None:
    """验证 AI 对信度分析结果的学术解读。"""
    res = analyze_reliability(sample_data, items=["Q1", "Q2", "Q3"])
    interpretation = AIInterpreter.interpret(res)
    assert "量表信度 - AI 学术解读" in interpretation
    assert "Cronbach's" in interpretation


def test_ai_prompt_generation(sample_data: pd.DataFrame) -> None:
    """验证 LLM 提示词 (Prompt) 生成。"""
    res = analyze_reliability(sample_data, items=["Q1", "Q2", "Q3"])
    prompt = AIInterpreter.generate_llm_prompt(res)
    assert "System: You are an expert psychological statistician." in prompt
    assert "Analysis Type: reliability" in prompt


def test_pipeline_publication_report(sample_csv_file: Path, tmp_path: Path) -> None:
    """验证 AnalysisPipeline 对出版级报告 (APA + AI解读) 的生成。"""
    pipeline = AnalysisPipeline(output_dir=tmp_path)
    pipeline.load_data(sample_csv_file)

    res = pipeline.run_reliability(columns=["Q1", "Q2", "Q3"])
    pub_paths = pipeline.save_publication_report(res, "test_pub")

    assert pub_paths["markdown"].exists()
    content = pub_paths["markdown"].read_text(encoding="utf-8")
    assert "出版级心理学研究报告" in content
    assert "AI 学术解读" in content
    assert "LLM Prompt" in content


def test_cli_ai_menu(sample_csv_file: Path, tmp_path: Path) -> None:
    """模拟用户在 CLI 中运行 9 AI 结果学术解读与出版级报告菜单。"""
    inputs = [
        str(sample_csv_file),  # 载入数据
        "9",  # 9 AI 解读
        "Q1, Q2, Q3",  # 变量列名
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
    assert "AI 智能学术解读与出版级报告引擎" in full_output
    assert "出版级报告" in full_output
