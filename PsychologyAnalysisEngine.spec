# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

block_cipher = None

datas = [
    ("app/apple_ui", "app/apple_ui"),
    ("app", "app"),
    ("pipeline", "pipeline"),
    ("main.py", "."),
    ("analysis", "analysis"),
    ("cleaning", "cleaning"),
    ("reports", "reports"),
    ("reliability", "reliability"),
    ("validity", "validity"),
    ("statistics", "statistics"),
    ("regression", "regression"),
    ("advanced", "advanced"),
    ("ai", "ai"),
    ("variable_analyzer", "variable_analyzer"),
    ("visualization", "visualization"),
]

for pkg in (
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "python-docx",
    "pyreadstat",
    "pywebview",
    "packaging",
    "openpyxl",
    "xlrd",
):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

for pkg in ("matplotlib", "docx", "webview", "pyreadstat"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

hiddenimports = [
    "pipeline",
    "pipeline.process_engine",
    "pipeline.auto_pilot",
    "main",
    "app",
    "app.web_server",
    "app.data_reader",
    "app.desktop",
    "analysis",
    "analysis.dataset_meta",
    "cleaning",
    "cleaning.smart_importer",
    "reports",
    "reports.docx_renderer",
    "reliability",
    "validity",
    "statistics",
    "regression",
    "advanced",
    "ai",
    "variable_analyzer",
    "visualization",
    "visualization.models",
    "visualization.themes",
    "visualization.spss_syntax",
    "visualization.spss_bridge",
    "visualization.charts_descriptive",
    "visualization.charts_psychometrics",
    "visualization.charts_inferential",
    "visualization.charts_regression_process",
    "visualization.chart_builder",
    "webview",
    "bottle",
    "proxy_tools",
    "pandas",
    "numpy",
    "scipy",
    "openpyxl",
    "xlrd",
    "matplotlib",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "PIL",
    "pyreadstat",
    "docx",
    "docx.shared",
    "docx.enum.text",
    "docx.enum.table",
    "docx.oxml",
    "docx.opc",
]

try:
    hiddenimports += collect_submodules("pyreadstat")
except Exception:
    pass

a = Analysis(
    ["app/desktop.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "streamlit",
        "altair",
        "pydeck",
        "tornado",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "tkinter",
        "IPython",
        "notebook",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PsychologyAnalysisEngine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PsychologyAnalysisEngine",
)
