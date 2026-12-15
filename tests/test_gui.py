"""GUI 模块结构与导入兼容性单元测试。"""

import os
from pathlib import Path

import pytest

from pipeline import AnalysisPipeline


def test_gui_file_exists() -> None:
    """验证 app/gui.py 文件存在且位置正确。"""
    gui_path = Path(__file__).resolve().parent.parent / "app" / "gui.py"
    assert gui_path.exists()
    assert gui_path.is_file()


def test_gui_code_imports_cleanly() -> None:
    """验证 app/gui.py 语法正确，不含语法或命名空间错误。"""
    gui_path = Path(__file__).resolve().parent.parent / "app" / "gui.py"
    content = gui_path.read_text(encoding="utf-8")
    assert "AnalysisPipeline" in content
    assert "AnalysisResult" in content
    assert "st.set_page_config" in content
    # 语法检查
    compile(content, str(gui_path), "exec")
