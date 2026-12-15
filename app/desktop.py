"""Psychology Analysis Engine 桌面端原生窗口加载器 (Apple 风格极速原生桌面端)。

内置轻量化多线程本地 HTTP API 服务 (app.web_server) + PyWebView 原生桌面窗口：
- 毫秒级冷启动（无需拉起沉重的 Streamlit 子进程，零闪烁、零延迟）
- 支持 PyInstaller windowed (console=False) 安全日志重定向
- 支持 --headless-check 自动化打包后健康自检
"""

import json
import logging
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import traceback
import urllib.request


# =========================================================================
# 1. PyInstaller windowed (console=False) 下 sys.stdout/sys.stderr 保护补丁
# =========================================================================
class DummyStream(object):
    def __init__(self, log_path=None):
        self.log_path = log_path
        self._file = None

    def write(self, data):
        if not data:
            return
        if self.log_path:
            try:
                if self._file is None:
                    self._file = open(str(self.log_path), "a", encoding="utf-8", errors="ignore")
                self._file.write(str(data))
                self._file.flush()
            except Exception:
                pass

    def flush(self):
        if self._file:
            try:
                self._file.flush()
            except Exception:
                pass

    def isatty(self):
        return False


log_dir = Path(os.environ.get("TEMP") or tempfile.gettempdir())
out_log = log_dir / "psych_app_stdout.log"
err_log = log_dir / "psych_app_stderr.log"

if sys.stdout is None or not hasattr(sys.stdout, "write"):
    sys.stdout = DummyStream(out_log)
if sys.stderr is None or not hasattr(sys.stderr, "write"):
    sys.stderr = DummyStream(err_log)

LOG_FILE = log_dir / "psych_app_debug.log"
try:
    logging.basicConfig(
        filename=str(LOG_FILE),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] (%(process)d) %(message)s",
        filemode="w",
    )
except Exception:
    pass


def log(msg: str) -> None:
    logging.info(msg)
    try:
        sys.stdout.write(f"{msg}\n")
        sys.stdout.flush()
    except Exception:
        pass


def log_error(msg: str, exc: Exception = None) -> None:
    logging.error(msg)
    if exc:
        logging.error(traceback.format_exc())
    try:
        sys.stderr.write(f"{msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass and os.path.exists(meipass):
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_exe_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = get_base_dir()
EXE_DIR = get_exe_dir()

for p in (PROJECT_ROOT, EXE_DIR):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)


def get_random_free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


find_free_port = get_random_free_port


def wait_for_server(url: str, timeout: float = 10.0) -> bool:
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.1)
    return False


def locate_apple_ui_dir() -> Path:
    candidates = [
        PROJECT_ROOT / "app" / "apple_ui",
        EXE_DIR / "app" / "apple_ui",
        EXE_DIR / "_internal" / "app" / "apple_ui",
        Path(__file__).resolve().parent / "apple_ui",
    ]
    for cand in candidates:
        if cand.exists() and (cand / "index.html").exists():
            return cand.resolve()
    return (PROJECT_ROOT / "app" / "apple_ui").resolve()


class DesktopJsApi:
    """暴露给前端的轻量原生桌面桥接（用于系统文件夹选择框）。"""

    def __init__(self) -> None:
        self._window = None

    def attach_window(self, window) -> None:
        self._window = window

    def choose_export_folder(self) -> str:
        if self._window is None:
            return ""
        try:
            import webview

            res = self._window.create_file_dialog(webview.FOLDER_DIALOG)
            if res and len(res) > 0:
                return str(res[0])
        except Exception as exc:
            log_error(f"打开目录选择框失败：{exc}", exc)
        return ""


def run_headless_check() -> int:
    """打包后无头端到端自检：启动内置 HTTP 服务并验证首页、示例数据、一键体检与 Word 导出。"""
    from app.web_server import start_server_in_thread

    ui_dir = locate_apple_ui_dir()
    server, _, port, _ = start_server_in_thread(host="127.0.0.1", port=0, ui_dir=ui_dir)
    base_url = f"http://127.0.0.1:{port}"
    try:
        assert wait_for_server(f"{base_url}/api/health", timeout=8.0), "健康检查接口未就绪"
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as r:
            html_txt = r.read().decode("utf-8")
            assert r.status == 200 and "心理学分析引擎" in html_txt

        req_demo = urllib.request.Request(
            f"{base_url}/api/load_demo",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_demo, timeout=15.0) as r:
            demo_data = json.loads(r.read().decode("utf-8"))
            assert demo_data.get("ok") is True and demo_data.get("has_data") is True

        req_auto = urllib.request.Request(
            f"{base_url}/api/autopilot",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_auto, timeout=45.0) as r:
            auto_data = json.loads(r.read().decode("utf-8"))
            assert auto_data.get("ok") is True and len(auto_data.get("cards", [])) >= 4

        with urllib.request.urlopen(f"{base_url}/api/export/download/docx", timeout=20.0) as r:
            docx_bytes = r.read()
            assert r.status == 200 and docx_bytes[:2] == b"PK" and len(docx_bytes) > 5000

        log("✅ Headless self-check PASSED (index + demo + autopilot + Word .docx)")
        return 0
    except Exception as exc:
        log_error(f"❌ Headless self-check FAILED: {exc}", exc)
        return 1
    finally:
        server.shutdown()
        server.server_close()


def launch_desktop() -> int:
    if multiprocessing.current_process().name != "MainProcess":
        return 0

    log("==========================================")
    log(f"启动 Psychology Analysis Engine Apple 桌面端 (PROJECT_ROOT={PROJECT_ROOT})")
    log("==========================================")

    from app.web_server import start_server_in_thread

    ui_dir = locate_apple_ui_dir()
    if not (ui_dir / "index.html").exists():
        log_error(f"未找到 Apple 前端资源目录：{ui_dir}")
        return 1

    server, _, port, _ = start_server_in_thread(host="127.0.0.1", port=0, ui_dir=ui_dir)
    server_url = f"http://127.0.0.1:{port}"
    log(f"内置本地服务已就绪：{server_url}")

    try:
        wait_for_server(f"{server_url}/api/health", timeout=8.0)

        import webview

        js_api = DesktopJsApi()
        window = webview.create_window(
            title="心理学分析引擎 — SPSS 原生出图与智能分析",
            url=server_url,
            width=1360,
            height=860,
            resizable=True,
            min_size=(940, 620),
            js_api=js_api,
            background_color="#F2F2F7",
        )
        js_api.attach_window(window)
        webview.start()
    except Exception as exc:
        log_error(f"拉起桌面窗口出现异常：{exc}", exc)
        return 1
    finally:
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--headless-check" in sys.argv:
        sys.exit(run_headless_check())
    sys.exit(launch_desktop())
