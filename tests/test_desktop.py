"""桌面应用原生窗口加载器与 PyInstaller 构建脚本的单元测试。"""

from pathlib import Path

from app.desktop import find_free_port


def test_desktop_files_exist() -> None:
    """验证 app/desktop.py、build_desktop.py 与 build.bat 文件存在。"""
    root = Path(__file__).resolve().parent.parent
    assert (root / "app" / "desktop.py").exists()
    assert (root / "build_desktop.py").exists()
    assert (root / "build.bat").exists()


def test_find_free_port() -> None:
    """验证空闲端口寻找逻辑正确返回可用端口号。"""
    port = find_free_port()
    assert isinstance(port, int)
    assert 1024 <= port <= 65535


def test_desktop_code_compiles() -> None:
    """验证 app/desktop.py 与 build_desktop.py 语法正确且可执行。"""
    root = Path(__file__).resolve().parent.parent
    desktop_file = root / "app" / "desktop.py"
    build_file = root / "build_desktop.py"

    compile(desktop_file.read_text(encoding="utf-8"), str(desktop_file), "exec")
    compile(build_file.read_text(encoding="utf-8"), str(build_file), "exec")
