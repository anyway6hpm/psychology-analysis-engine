"""本机 IBM SPSS Statistics 27 静默双引擎桥接器（自动发现路径、调用 SpssClient 导出真原生 PNG 与 .spv）。"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from analysis.dataset_meta import DatasetMetadata
from app.data_reader import write_sav_with_metadata


THEME_TO_SGT = {
    "spss_classic": "LegacyDefault.sgt",
    "spss_modern": "chart_style.sgt",
    "apa_color": "APA_Styles.sgt",
    "apa_gray": "APA_Styles.sgt",
}


def _resolve_windows_shortcut(lnk_path: Path) -> Optional[Path]:
    """通过 Windows WScript.Shell 解析 .lnk 快捷方式指向的真实目标路径。"""
    if os.name != "nt" or not lnk_path.exists():
        return None
    try:
        ps_cmd = (
            f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{str(lnk_path)}');"
            "Write-Output $s.TargetPath"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        target = proc.stdout.strip()
        if target and Path(target).exists():
            return Path(target)
    except Exception:
        pass
    return None


def _inspect_spss_root(candidate_root: Path) -> Optional[Dict[str, Path]]:
    """检查给定 SPSS 安装目录是否同时具备 stats.exe 与 Python3/python.exe。"""
    if not candidate_root.exists():
        return None
    py3 = candidate_root / "Python3" / "python.exe"
    stats_exe = candidate_root / "stats.exe"
    looks_dir = candidate_root / "Looks"
    if py3.exists() and stats_exe.exists():
        return {
            "spss_dir": candidate_root,
            "stats_exe": stats_exe,
            "python_exe": py3,
            "looks_dir": looks_dir,
        }
    return None


def detect_local_spss(custom_path: Optional[str] = None) -> Optional[Dict[str, Path]]:
    """动态探测本机是否安装了带 Python 集成插件的 IBM SPSS Statistics（不含任何硬编码个人路径）。"""
    candidates: List[Path] = []

    if custom_path and str(custom_path).strip():
        cp = Path(str(custom_path).strip()).expanduser()
        candidates.append(cp.parent.parent if cp.name.lower() == "python.exe" and cp.parent.name.lower() == "python3" else (cp.parent if cp.is_file() else cp))

    env_py = os.environ.get("SPSS_PYTHON_EXE", "").strip()
    if env_py:
        ep = Path(env_py).expanduser()
        candidates.append(ep.parent.parent if ep.name.lower() == "python.exe" else ep)

    if os.name == "nt":
        # 1. 从 Windows 开始菜单快捷方式动态发现（兼容非默认盘符安装）
        start_menu_bases = [
            Path(os.environ.get("ProgramData", "C:/ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for base in start_menu_bases:
            if not base.exists():
                continue
            for lnk in base.rglob("*SPSS Statistics*.lnk"):
                if "许可证" in lnk.name or "License" in lnk.name or "Python" in lnk.name:
                    continue
                target = _resolve_windows_shortcut(lnk)
                if target and target.name.lower() == "stats.exe":
                    candidates.append(target.parent)

        # 2. 标准 Program Files 安装路径
        for pf_env in ("ProgramFiles", "ProgramFiles(x86)"):
            pf = os.environ.get(pf_env)
            if not pf:
                continue
            ibm_spss = Path(pf) / "IBM" / "SPSS" / "Statistics"
            if ibm_spss.exists():
                for ver_dir in sorted(ibm_spss.iterdir(), reverse=True):
                    if ver_dir.is_dir():
                        candidates.append(ver_dir)

    seen = set()
    for cand in candidates:
        resolved = str(cand.resolve()) if cand.exists() else str(cand)
        if resolved in seen:
            continue
        seen.add(resolved)
        info = _inspect_spss_root(cand)
        if info is not None:
            return info
    return None


def run_real_spss_charts(
    df: pd.DataFrame,
    meta: Optional[DatasetMetadata],
    spss_chart_commands: str,
    theme: str = "spss_classic",
    custom_spss_path: Optional[str] = None,
    timeout: int = 90,
) -> Dict[str, Any]:
    """在后台静默调起本机真 IBM SPSS Statistics 内核，运行语法并导出真原生 PNG + .spv 文件。"""
    spss_info = detect_local_spss(custom_spss_path)
    if spss_info is None:
        return {
            "success": False,
            "error": "未检测到本机 IBM SPSS Statistics（含 Python3 集成组件）。请在侧边栏配置路径或使用纯 Python 1:1 复刻引擎。",
            "png_bytes_list": [],
            "spv_bytes": None,
            "full_syntax": spss_chart_commands,
        }

    tmp_dir = Path(tempfile.mkdtemp(prefix="spss_native_"))
    try:
        sav_path = tmp_dir / "input_data.sav"
        write_sav_with_metadata(df, sav_path, meta)

        spv_path = tmp_dir / "spss_output.spv"
        png_root = tmp_dir / "spss_fig.png"
        driver_py = tmp_dir / "run_spss_driver.py"

        sav_posix = sav_path.as_posix()
        spv_posix = spv_path.as_posix()
        png_posix = png_root.as_posix()

        ctemplate_cmd = ""
        sgt_name = THEME_TO_SGT.get(theme, "LegacyDefault.sgt")
        sgt_path = spss_info["looks_dir"] / sgt_name
        if sgt_path.exists():
            ctemplate_cmd = f"SET CTEMPLATE='{sgt_path.as_posix()}'.\n"

        full_syntax = (
            f"SET UNICODE=ON.\n"
            f"{ctemplate_cmd}"
            f"GET FILE='{sav_posix}'.\n"
            f"DATASET NAME DataSet1 WINDOW=FRONT.\n"
            f"{spss_chart_commands.strip()}\n"
            f"OUTPUT SAVE OUTFILE='{spv_posix}'.\n"
            f"OUTPUT EXPORT /CONTENTS EXPORT=VISIBLE /PNG IMAGEROOT='{png_posix}' PERCENTSIZE=200.\n"
        )

        syntax_file = tmp_dir / "commands.sps"
        syntax_file.write_text(full_syntax, encoding="utf-8")

        driver_code = (
            "import sys\n"
            "from pathlib import Path\n"
            "import SpssClient\n"
            "syn = Path(sys.argv[1]).read_text(encoding='utf-8')\n"
            "SpssClient.StartClient()\n"
            "try:\n"
            "    SpssClient.RunSyntax(syn)\n"
            "finally:\n"
            "    try:\n"
            "        SpssClient.StopClient()\n"
            "    except Exception:\n"
            "        pass\n"
        )
        driver_py.write_text(driver_code, encoding="utf-8")

        proc = subprocess.run(
            [str(spss_info["python_exe"]), str(driver_py), str(syntax_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        # 收集导出的全部 PNG 图片（spss_fig.png, spss_fig1.png, ...）
        def _fig_sort_key(p: Path) -> tuple:
            stem = p.stem
            suffix_num = stem.replace("spss_fig", "")
            return (0 if suffix_num == "" else 1, int(suffix_num) if suffix_num.isdigit() else 999, p.name)

        png_files = sorted(tmp_dir.glob("spss_fig*.png"), key=_fig_sort_key)
        png_bytes_list = [p.read_bytes() for p in png_files if p.stat().st_size > 0]
        spv_bytes = spv_path.read_bytes() if spv_path.exists() and spv_path.stat().st_size > 0 else None

        if not png_bytes_list:
            err_detail = (proc.stderr or proc.stdout or "").strip()
            return {
                "success": False,
                "error": f"SPSS 27 未导出任何图表 PNG（可能当前语法仅生成统计表或存在语法错误）。详情: {err_detail[:400]}",
                "png_bytes_list": [],
                "spv_bytes": spv_bytes,
                "full_syntax": full_syntax,
            }

        return {
            "success": True,
            "error": "",
            "png_bytes_list": png_bytes_list,
            "spv_bytes": spv_bytes,
            "full_syntax": full_syntax,
            "spss_dir": str(spss_info["spss_dir"]),
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": f"本机 SPSS 27 内核执行超时（超过 {timeout} 秒）。",
            "png_bytes_list": [],
            "spv_bytes": None,
            "full_syntax": spss_chart_commands,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"调用本机 SPSS 27 内核时发生异常：{exc}",
            "png_bytes_list": [],
            "spv_bytes": None,
            "full_syntax": spss_chart_commands,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
