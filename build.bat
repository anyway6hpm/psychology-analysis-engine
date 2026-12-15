@echo off
chcp 65001 >nul
echo ========================================================
echo Psychology Analysis Engine 桌面应用一键构建脚本
echo ========================================================

python -m pip install -r requirements.txt
python build_desktop.py

echo.
echo 构建流程结束。请在 dist/PsychologyAnalysisEngine 查看生成的桌面可执行应用。
pause
