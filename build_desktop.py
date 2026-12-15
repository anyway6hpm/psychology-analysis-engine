"""Psychology Analysis Engine 桌面应用打包构建脚本 (PyInstaller 6 Build Script)。"""

import sys
from pathlib import Path

import PyInstaller.__main__

PROJECT_ROOT = Path(__file__).resolve().parent


def build_executable() -> int:
    """构建可独立运行的桌面端 EXE 应用。"""
    print("==========================================")
    print("开始构建 Psychology Analysis Engine 桌面应用...")
    print("==========================================")

    spec_file = PROJECT_ROOT / "PsychologyAnalysisEngine.spec"
    if not spec_file.exists():
        print("错误：未找到 PsychologyAnalysisEngine.spec 文件。")
        return 1

    try:
        print("正在通过 Spec 配置文件进行 PyInstaller 编译...")
        PyInstaller.__main__.run(
            [
                str(spec_file),
                "--noconfirm",
                "--clean",
            ]
        )

        dist_dir = PROJECT_ROOT / "dist" / "PsychologyAnalysisEngine"
        exe_path = dist_dir / "PsychologyAnalysisEngine.exe"

        if exe_path.exists():
            print("\n✅ 桌面应用打包成功！")
            print("可执行文件路径：{0}".format(exe_path))
            return 0
        print("\n❌ 构建完成但未找到目标 EXE 可执行文件。")
        return 1
    except Exception as exc:
        print("\n❌ 打包构建过程发生异常：{0}".format(exc))
        return 1


if __name__ == "__main__":
    sys.exit(build_executable())
