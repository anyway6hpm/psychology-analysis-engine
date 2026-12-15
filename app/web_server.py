"""面向 Apple 风格桌面端的高速本地 HTTP REST API 与静态资源服务 (stdlib ThreadingHTTPServer)。

特点：
- 零外部 Web 框架依赖，启动耗时 < 0.2s；
- 全部异常统一转为友好中文 JSON，不向普通用户暴露英文堆栈；
- 原生支持 SPSS 经典/现代/APA 4 主题图表直出、本机真 IBM SPSS 27 静默双引擎对比、
  APA 第 7 版真三线表 Word (.docx) 导出与一键保存成果到电脑文件夹并自动打开资源管理器。
"""

import base64
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

import pandas as pd

from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from app.data_reader import read_data_with_metadata, write_sav_with_metadata
from cleaning.smart_importer import (
    SmartDatasetProfile,
    compute_detected_scale_scores,
    smart_preprocess_dataframe,
)
from pipeline import AnalysisPipeline
from pipeline.auto_pilot import (
    InsightCard,
    _df_to_table_payload,
    run_one_click_checkup,
    run_smart_compare,
    run_smart_mechanism,
    run_smart_relationship,
    run_smart_scale_check,
)
from reports import (
    build_publication_docx,
    build_publication_html,
    build_publication_markdown,
)
from visualization import (
    CHART_BUILDER_TEMPLATES,
    ChartArtifact,
    ChartOptions,
    THEME_LABELS,
    build_custom_chart,
    detect_local_spss,
    generate_charts_for_result,
    package_charts_to_zip,
    run_real_spss_charts,
)


CHART_TEMPLATE_DESCRIPTIONS: Dict[str, Dict[str, Any]] = {
    "histogram": {"name_zh": "直方图 + 正态曲线", "desc_zh": "看单一指标的分数分布与钟形曲线（SPSS 经典右侧摘要框）", "needs_y": False, "needs_cluster": False, "cat": "分布"},
    "boxplot": {"name_zh": "Tukey 箱线图", "desc_zh": "查看中位数、离散度并自动标出异常被试编号（o / *）", "needs_y": False, "needs_cluster": False, "cat": "分布"},
    "bar_simple": {"name_zh": "简单条形图", "desc_zh": "按组对比人数或指标均值，简洁直观", "needs_y": False, "needs_cluster": False, "cat": "对比"},
    "bar_clustered": {"name_zh": "簇状分组条形图", "desc_zh": "按两个分类维度并排对比均值（含误差棒）", "needs_y": False, "needs_cluster": True, "cat": "对比"},
    "bar_stacked": {"name_zh": "堆叠条形图", "desc_zh": "呈现不同群体内部结构的比例叠加", "needs_y": False, "needs_cluster": True, "cat": "对比"},
    "errorbar": {"name_zh": "均值误差棒图", "desc_zh": "心理学论文标配 95% 置信区间 / 标准误对比图", "needs_y": True, "needs_cluster": False, "cat": "对比"},
    "line_simple": {"name_zh": "简单折线图", "desc_zh": "观察指标随组别或时间点的变化趋势", "needs_y": True, "needs_cluster": False, "cat": "趋势"},
    "line_multiple": {"name_zh": "双因素交互折线图", "desc_zh": "直观发现两条折线是否交叉（交互作用神器）", "needs_y": True, "needs_cluster": True, "cat": "趋势"},
    "area": {"name_zh": "面积趋势图", "desc_zh": "强调连续类别或趋势下的总量变化", "needs_y": True, "needs_cluster": False, "cat": "趋势"},
    "pie": {"name_zh": "构成比饼图", "desc_zh": "展示性别、年级、分组等人口学比例构成", "needs_y": False, "needs_cluster": False, "cat": "占比"},
    "scatter_simple": {"name_zh": "散点图 + 回归拟合线", "desc_zh": "看两个连续心理指标是否呈正/负线性相关", "needs_y": True, "needs_cluster": False, "cat": "关系"},
    "scatter_grouped": {"name_zh": "分组散点回归图", "desc_zh": "按群体分别画拟合线，观察斜率是否不同", "needs_y": True, "needs_cluster": True, "cat": "关系"},
    "splom": {"name_zh": "多变量散点矩阵", "desc_zh": "一张图扫清多个指标两两之间的散点分布", "needs_y": True, "needs_cluster": False, "cat": "关系"},
}


def _resolve_ui_dir() -> Path:
    candidates = [
        Path(__file__).resolve().parent / "apple_ui",
        Path.cwd() / "app" / "apple_ui",
    ]
    meipass = getattr(os.sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "app" / "apple_ui")
    for p in candidates:
        if p.exists() and (p / "index.html").exists():
            return p.resolve()
    return (Path(__file__).resolve().parent / "apple_ui").resolve()


class AppSessionState:
    """线程安全的单机桌面端分析状态容器。"""

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.lock = threading.RLock()
        base_out = output_dir or (Path(tempfile.gettempdir()) / "psych_engine_workspace")
        self.pipeline = AnalysisPipeline(output_dir=base_out)
        self.profile: Optional[SmartDatasetProfile] = None
        self.source_name: str = ""
        self.chart_options = ChartOptions(
            theme="spss_classic",
            dpi=300,
            error_bar="ci95",
            show_data_labels=False,
            show_sig_stars=True,
            show_normal_curve=True,
        )
        self.custom_spss_path: str = ""
        self._spss_checked: bool = False
        self._spss_info: Optional[Dict[str, Path]] = None
        self.chart_registry: Dict[str, ChartArtifact] = {}
        self._chart_seq: int = 0
        self.report_title: str = "心理学统计分析研究报告"
        self.report_author: str = "心理学研究课题组"
        self.last_export_dir: str = ""

    def get_spss_status(self, force_refresh: bool = False) -> Dict[str, Any]:
        with self.lock:
            if force_refresh or not self._spss_checked:
                self._spss_info = detect_local_spss(self.custom_spss_path or None)
                self._spss_checked = True
            return {
                "available": self._spss_info is not None,
                "spss_dir": str(self._spss_info["spss_dir"]) if self._spss_info else "",
                "custom_path": self.custom_spss_path,
            }

    def register_chart(self, artifact: ChartArtifact) -> Dict[str, Any]:
        with self.lock:
            self._chart_seq += 1
            uid = f"ch_{self._chart_seq:04d}"
            self.chart_registry[uid] = artifact
            return self.serialize_chart(uid, artifact)

    def serialize_chart(self, uid: str, artifact: ChartArtifact) -> Dict[str, Any]:
        return {
            "uid": uid,
            "chart_id": artifact.chart_id,
            "title": artifact.title,
            "chart_type": artifact.chart_type,
            "caption_apa": artifact.caption_apa,
            "note_apa": artifact.note_apa,
            "spss_syntax": artifact.spss_syntax,
            "engine_used": artifact.engine_used,
            "has_native_spss": bool(artifact.native_spss_png_bytes),
            "has_spv": bool(artifact.native_spv_bytes),
            "png_url": f"/api/chart/{uid}/png",
            "pdf_url": f"/api/chart/{uid}/pdf?download=1",
            "svg_url": f"/api/chart/{uid}/svg?download=1",
            "sps_url": f"/api/chart/{uid}/sps?download=1",
            "native_png_url": f"/api/chart/{uid}/native_png" if artifact.native_spss_png_bytes else "",
            "spv_url": f"/api/chart/{uid}/spv?download=1" if artifact.native_spv_bytes else "",
        }

    def serialize_card(self, card: InsightCard) -> Dict[str, Any]:
        charts_meta = [self.register_chart(ch) for ch in card.charts]
        return {
            "card_id": card.card_id,
            "title": card.title,
            "badge_text": card.badge_text,
            "badge_tone": card.badge_tone,
            "headline_zh": card.headline_zh,
            "method_reason_zh": card.method_reason_zh,
            "details_zh": list(card.details_zh),
            "apa_sentence": card.apa_sentence,
            "table": {
                "title": card.table_title,
                "columns": card.table_columns,
                "rows": card.table_rows,
            },
            "extra_tables": list(card.extra_tables),
            "charts": charts_meta,
        }

    def get_history_summary(self) -> Dict[str, Any]:
        with self.lock:
            items = []
            total_charts = 0
            for idx, h in enumerate(self.pipeline.analysis_history, start=1):
                c_list = list(h.get("charts") or [])
                total_charts += len(c_list)
                items.append(
                    {
                        "index": idx,
                        "title": str(h.get("title", f"分析模块 {idx}")),
                        "chart_count": len(c_list),
                        "has_result": isinstance(h.get("result"), AnalysisResult),
                    }
                )
            return {
                "count": len(items),
                "total_charts": total_charts,
                "items": items,
            }

    def _set_processed_data(
        self,
        raw_df: pd.DataFrame,
        meta: Optional[DatasetMetadata],
        source_name: str,
        auto_compute_scales: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            clean_df, clean_meta, profile = smart_preprocess_dataframe(raw_df, meta)
            if auto_compute_scales and profile.scale_groups:
                prev_likert = dict(profile.converted_likert_columns)
                prev_cat = dict(profile.converted_categorical_columns)
                prev_notes = list(profile.onboarding_notes)
                clean_df, clean_meta, created = compute_detected_scale_scores(
                    clean_df, clean_meta, profile.scale_groups
                )
                if created:
                    clean_df, clean_meta, profile = smart_preprocess_dataframe(clean_df, clean_meta)
                    profile.converted_likert_columns.update(prev_likert)
                    profile.converted_categorical_columns.update(prev_cat)
                    # 保留初次转换时的中文提示（去重）
                    merged_notes = list(profile.onboarding_notes)
                    for note in prev_notes[1:]:
                        if note not in merged_notes:
                            merged_notes.append(note)
                    merged_notes.append(
                        f"已自动反向计分并合成 {len(created)} 个量表维度均分列："
                        + "、".join(clean_meta.display_var(c) for c in created)
                    )
                    profile.onboarding_notes = merged_notes
            self.pipeline._data = clean_df.copy(deep=True)
            from cleaning import DataCleaner
            self.pipeline._cleaner = DataCleaner(self.pipeline._data)
            self.pipeline._source_path = Path(source_name)
            self.pipeline.dataset_meta = clean_meta
            self.pipeline.clear_history()
            self.profile = profile
            self.source_name = source_name
            self.chart_registry.clear()
            self._chart_seq = 0
            return self.build_status_payload()

    def build_status_payload(self) -> Dict[str, Any]:
        with self.lock:
            has_data = self.pipeline.data is not None and self.profile is not None
            columns_info: List[Dict[str, Any]] = []
            preview_columns: List[str] = []
            preview_rows: List[List[str]] = []

            if has_data:
                df = self.pipeline.data
                meta = self.pipeline.dataset_meta
                prof = self.profile
                skipped_set = set(prof.skipped_columns)
                grp_set = set(prof.grouping_columns)
                cont_set = set(prof.continuous_columns)
                scale_items = {it for g in prof.scale_groups.values() for it in g["items"]}

                for col in df.columns:
                    if col in skipped_set:
                        role = "skip"
                        role_zh = "编号/辅助列（已跳过）"
                    elif col in grp_set:
                        role = "group"
                        role_zh = "分组/分类变量"
                    elif col in scale_items:
                        role = "scale_item"
                        role_zh = "量表题项"
                    elif col in cont_set:
                        role = "continuous"
                        role_zh = "核心连续指标"
                    else:
                        role = "other"
                        role_zh = "其他变量"
                    ser = df[col]
                    columns_info.append(
                        {
                            "name": col,
                            "label": meta.display_var(col),
                            "raw_label": meta.variable_labels.get(col, ""),
                            "role": role,
                            "role_zh": role_zh,
                            "measure": meta.measure_types.get(col, "scale" if role == "continuous" else "nominal"),
                            "value_labels_text": meta.format_val_labels_text(col),
                            "n_unique": int(ser.dropna().nunique()),
                            "missing": int(ser.isna().sum()),
                            "is_numeric": bool(pd.api.types.is_numeric_dtype(ser)),
                        }
                    )

                # 前 8 行预览（将有值标签的列友好展示为“中文标签”）
                preview_cols_raw = list(df.columns[:12])
                preview_columns = [meta.display_var(c) for c in preview_cols_raw]
                for _, r in df[preview_cols_raw].head(8).iterrows():
                    row_cells = []
                    for c in preview_cols_raw:
                        v = r[c]
                        if pd.isna(v):
                            row_cells.append("—")
                        elif c in meta.value_labels:
                            row_cells.append(meta.display_val(c, v))
                        elif isinstance(v, float):
                            row_cells.append(f"{v:.2f}" if not v.is_integer() else str(int(v)))
                        else:
                            row_cells.append(str(v))
                    preview_rows.append(row_cells)

            return {
                "ok": True,
                "has_data": has_data,
                "source_name": self.source_name,
                "profile": self.profile.to_dict() if self.profile else None,
                "columns": columns_info,
                "preview": {"columns": preview_columns, "rows": preview_rows},
                "settings": {
                    "theme": self.chart_options.theme,
                    "dpi": self.chart_options.dpi,
                    "error_bar": self.chart_options.error_bar,
                    "show_data_labels": self.chart_options.show_data_labels,
                    "show_sig_stars": self.chart_options.show_sig_stars,
                    "show_normal_curve": self.chart_options.show_normal_curve,
                    "report_title": self.report_title,
                    "report_author": self.report_author,
                },
                "themes": THEME_LABELS,
                "chart_templates": CHART_TEMPLATE_DESCRIPTIONS,
                "spss_local": self.get_spss_status(force_refresh=False),
                "history": self.get_history_summary(),
                "last_export_dir": self.last_export_dir,
            }

    def collect_all_history_charts(self) -> List[ChartArtifact]:
        charts: List[ChartArtifact] = []
        for item in self.pipeline.analysis_history:
            charts.extend(list(item.get("charts") or []))
        if not charts and self.chart_registry:
            charts.extend(self.chart_registry.values())
        return charts

    def save_all_outputs_to_folder(
        self,
        parent_dir: Optional[str] = None,
        report_title: Optional[str] = None,
        report_author: Optional[str] = None,
        open_folder: bool = True,
    ) -> Dict[str, Any]:
        with self.lock:
            if self.pipeline.data is None:
                raise ValueError("尚未导入任何数据，请先导入问卷数据或一键体验示例数据。")
            if not self.pipeline.analysis_history and not self.chart_registry:
                # 若用户还没点分析就直接点导出，自动为他运行一次一键全自动体检，实现真正“零困惑一键出成果”！
                if self.profile is not None:
                    run_one_click_checkup(self.pipeline, self.profile, options=self.chart_options)

            r_title = (report_title or self.report_title or "心理学统计分析研究报告").strip()
            r_author = (report_author or self.report_author or "心理学研究课题组").strip()
            self.report_title = r_title
            self.report_author = r_author

            if parent_dir and str(parent_dir).strip():
                base_dir = Path(str(parent_dir).strip()).expanduser()
            else:
                # 默认保存到用户桌面（若不可用则回退到用户文档/临时目录）
                desktop = Path.home() / "Desktop"
                base_dir = desktop if desktop.exists() else Path.home()

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = base_dir / f"心理学分析成果_{stamp}"
            out_dir.mkdir(parents=True, exist_ok=True)

            history = self.pipeline.analysis_history
            meta = self.pipeline.dataset_meta

            # 1. Word (.docx) + HTML + Markdown
            docx_bytes = build_publication_docx(r_title, r_author, history, dataset_meta=meta)
            (out_dir / "心理学统计分析报告_APA7.docx").write_bytes(docx_bytes)

            html_str = build_publication_html(r_title, r_author, history, dataset_meta=meta)
            (out_dir / "心理学统计分析报告_APA7.html").write_text(html_str, encoding="utf-8")

            md_str = build_publication_markdown(r_title, r_author, history, dataset_meta=meta)
            (out_dir / "心理学统计分析报告_APA7.md").write_text(md_str, encoding="utf-8")

            # 2. SPSS 数据文件 (.sav) 与清洗后 CSV
            try:
                write_sav_with_metadata(self.pipeline.data, out_dir / "分析数据_含中文标签.sav", meta)
            except Exception:
                pass
            self.pipeline.data.to_csv(out_dir / "分析数据_清洗后.csv", index=False, encoding="utf-8-sig")

            # 3. 全部高分辨率图表（PNG / 矢量 PDF / SVG / SPSS .sps / 真 SPSS 27 .png & .spv）
            all_charts = self.collect_all_history_charts()
            if all_charts:
                (out_dir / "figures_png").mkdir(exist_ok=True)
                (out_dir / "figures_pdf").mkdir(exist_ok=True)
                (out_dir / "figures_svg").mkdir(exist_ok=True)
                (out_dir / "spss_syntax").mkdir(exist_ok=True)
                has_native = any(ch.native_spss_png_bytes or ch.native_spv_bytes for ch in all_charts)
                if has_native:
                    (out_dir / "spss_native").mkdir(exist_ok=True)
                for idx, ch in enumerate(all_charts, start=1):
                    stem = f"{idx:02d}_{ch.chart_id}".replace(" ", "_").replace("/", "_")
                    (out_dir / "figures_png" / f"{stem}.png").write_bytes(ch.png_bytes)
                    (out_dir / "figures_pdf" / f"{stem}.pdf").write_bytes(ch.pdf_bytes)
                    (out_dir / "figures_svg" / f"{stem}.svg").write_bytes(ch.svg_bytes)
                    (out_dir / "spss_syntax" / f"{stem}.sps").write_text(ch.spss_syntax, encoding="utf-8")
                    if ch.native_spss_png_bytes:
                        (out_dir / "spss_native" / f"{stem}_spss27.png").write_bytes(ch.native_spss_png_bytes)
                    if ch.native_spv_bytes:
                        (out_dir / "spss_native" / f"{stem}_output.spv").write_bytes(ch.native_spv_bytes)

            self.last_export_dir = str(out_dir)

            opened = False
            if open_folder and os.name == "nt":
                try:
                    os.startfile(str(out_dir))
                    opened = True
                except Exception:
                    opened = False

            return {
                "ok": True,
                "folder": str(out_dir),
                "opened": opened,
                "chart_count": len(all_charts),
                "analysis_count": len(history),
                "files": [
                    "心理学统计分析报告_APA7.docx",
                    "心理学统计分析报告_APA7.html",
                    "分析数据_含中文标签.sav",
                    f"figures_png/ ({len(all_charts)} 张 300 DPI 图)",
                    f"figures_pdf/ ({len(all_charts)} 张矢量图)",
                    f"spss_syntax/ ({len(all_charts)} 份可复现语法)",
                ],
            }


def _make_handler(state: AppSessionState, ui_dir: Path):
    class AppleDesktopHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # 静默常规访问日志，避免刷屏与无控制台异常
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            download_name: Optional[str] = None,
            status: int = 200,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if download_name:
                quoted = quote(download_name)
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quoted}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            if length > 60 * 1024 * 1024:
                raise ValueError("上传的数据体积超过 60 MB 限制，请适当精简后重试。")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            try:
                if path == "/api/health":
                    self._send_json({"ok": True})
                    return

                if path == "/api/status":
                    self._send_json(state.build_status_payload())
                    return

                if path.startswith("/api/chart/"):
                    parts = [p for p in path.split("/") if p]
                    # ["api", "chart", uid, fmt]
                    if len(parts) != 4:
                        self._send_json({"ok": False, "message_zh": "图表地址格式无效。"}, 404)
                        return
                    uid, fmt = parts[2], parts[3]
                    with state.lock:
                        ch = state.chart_registry.get(uid)
                    if ch is None:
                        self._send_json({"ok": False, "message_zh": "该图表已过期，请重新生成。"}, 404)
                        return
                    dl = qs.get("download", ["0"])[0] == "1"
                    stem = ch.chart_id.replace(" ", "_").replace("/", "_")
                    if fmt == "png":
                        self._send_bytes(ch.png_bytes, "image/png", f"{stem}.png" if dl else None)
                    elif fmt == "pdf":
                        self._send_bytes(ch.pdf_bytes, "application/pdf", f"{stem}.pdf" if dl else None)
                    elif fmt == "svg":
                        self._send_bytes(ch.svg_bytes, "image/svg+xml; charset=utf-8", f"{stem}.svg" if dl else None)
                    elif fmt == "sps":
                        self._send_bytes(ch.spss_syntax.encode("utf-8"), "text/plain; charset=utf-8", f"{stem}.sps" if dl else None)
                    elif fmt == "native_png":
                        if not ch.native_spss_png_bytes:
                            self._send_json({"ok": False, "message_zh": "尚未生成真 SPSS 27 原生图片。"}, 404)
                            return
                        self._send_bytes(ch.native_spss_png_bytes, "image/png", f"{stem}_spss27.png" if dl else None)
                    elif fmt == "spv":
                        if not ch.native_spv_bytes:
                            self._send_json({"ok": False, "message_zh": "尚未生成 SPSS .spv 输出文件。"}, 404)
                            return
                        self._send_bytes(ch.native_spv_bytes, "application/octet-stream", f"{stem}.spv")
                    else:
                        self._send_json({"ok": False, "message_zh": f"不支持的导出格式：{fmt}"}, 400)
                    return

                if path.startswith("/api/export/download/"):
                    kind = path.rsplit("/", 1)[-1].lower()
                    title = qs.get("title", [state.report_title])[0] or state.report_title
                    author = qs.get("author", [state.report_author])[0] or state.report_author
                    with state.lock:
                        if state.pipeline.data is None:
                            self._send_json({"ok": False, "message_zh": "请先导入数据后再下载报告。"}, 400)
                            return
                        history = state.pipeline.analysis_history
                        meta = state.pipeline.dataset_meta
                        if kind == "docx":
                            data = build_publication_docx(title, author, history, dataset_meta=meta)
                            self._send_bytes(
                                data,
                                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                "心理学统计分析报告_APA7.docx",
                            )
                        elif kind == "html":
                            data = build_publication_html(title, author, history, dataset_meta=meta).encode("utf-8")
                            self._send_bytes(data, "text/html; charset=utf-8", "心理学统计分析报告_APA7.html")
                        elif kind == "md":
                            data = build_publication_markdown(title, author, history, dataset_meta=meta).encode("utf-8")
                            self._send_bytes(data, "text/markdown; charset=utf-8", "心理学统计分析报告_APA7.md")
                        elif kind == "zip":
                            charts = state.collect_all_history_charts()
                            if not charts:
                                self._send_json({"ok": False, "message_zh": "当前尚未生成任何图表，请先一键体检或绘制图表。"}, 400)
                                return
                            data = package_charts_to_zip(charts)
                            self._send_bytes(data, "application/zip", "SPSS与APA高清图表合集.zip")
                        elif kind == "sav":
                            tmp = Path(tempfile.mkdtemp(prefix="sav_dl_"))
                            try:
                                p_sav = write_sav_with_metadata(state.pipeline.data, tmp / "dataset.sav", meta)
                                data = p_sav.read_bytes()
                            finally:
                                shutil.rmtree(tmp, ignore_errors=True)
                            self._send_bytes(data, "application/octet-stream", "分析数据_含中文标签.sav")
                        else:
                            self._send_json({"ok": False, "message_zh": f"未知导出类型：{kind}"}, 400)
                    return

                # 静态资源服务 (app/apple_ui/*)
                rel = "index.html" if path in ("/", "") else path.lstrip("/")
                target = (ui_dir / rel).resolve()
                if not str(target).startswith(str(ui_dir)) or not target.exists() or not target.is_file():
                    self._send_json({"ok": False, "message_zh": "请求的页面资源不存在。"}, 404)
                    return
                mime, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".js":
                    mime = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    mime = "text/css; charset=utf-8"
                elif target.suffix == ".html":
                    mime = "text/html; charset=utf-8"
                self._send_bytes(target.read_bytes(), mime or "application/octet-stream")
            except Exception as exc:
                self._send_json({"ok": False, "message_zh": f"处理请求时出现小插曲：{exc}"}, 500)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            try:
                body = self._read_json_body()

                if path == "/api/load_demo":
                    with state.lock:
                        from analysis import generate_psychology_demo_dataset
                        df, meta = generate_psychology_demo_dataset()
                        payload = state._set_processed_data(df, meta, "心理学内置示范数据 (N=180).sav", auto_compute_scales=False)
                    self._send_json(payload)
                    return

                if path == "/api/upload":
                    fname = str(body.get("filename") or "uploaded.csv").strip()
                    b64 = str(body.get("content_b64") or "")
                    auto_scales = bool(body.get("auto_compute_scales", True))
                    if not b64:
                        raise ValueError("未收到文件内容，请重新选择或拖入数据文件。")
                    suffix = Path(fname).suffix.lower()
                    if suffix not in (".csv", ".xlsx", ".xls", ".sav"):
                        raise ValueError("目前支持 Excel (.xlsx / .xls)、CSV (.csv) 和 SPSS (.sav) 文件。")
                    raw_bytes = base64.b64decode(b64)
                    tmp_dir = Path(tempfile.mkdtemp(prefix="psych_up_"))
                    try:
                        tmp_path = tmp_dir / f"upload{suffix}"
                        tmp_path.write_bytes(raw_bytes)
                        raw_df, raw_meta = read_data_with_metadata(tmp_path)
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    payload = state._set_processed_data(raw_df, raw_meta, fname, auto_compute_scales=auto_scales)
                    self._send_json(payload)
                    return

                if path == "/api/clean":
                    action = str(body.get("action") or "").strip()
                    with state.lock:
                        if state.pipeline.data is None or state.profile is None:
                            raise ValueError("请先导入数据后再执行整理操作。")
                        if action == "compute_scales":
                            new_df, new_meta, created = compute_detected_scale_scores(
                                state.pipeline.data, state.pipeline.dataset_meta, state.profile.scale_groups
                            )
                            if not created:
                                raise ValueError("数据中已存在对应量表维度分，或未检测到可合成的题组。")
                            payload = state._set_processed_data(new_df, new_meta, state.source_name, auto_compute_scales=False)
                            payload["notice_zh"] = f"已自动反向计分并新增 {len(created)} 个量表维度均分列！"
                            self._send_json(payload)
                            return
                        if action in ("fill_mean", "fill_median", "fill_mode", "drop_duplicates", "drop_missing_rows"):
                            state.pipeline.run_cleaning(action)
                            new_df = state.pipeline.get_current_data()
                            clean_df, clean_meta, prof = smart_preprocess_dataframe(new_df, state.pipeline.dataset_meta)
                            state.pipeline._data = clean_df
                            state.pipeline.dataset_meta = clean_meta
                            state.profile = prof
                            payload = state.build_status_payload()
                            action_names = {
                                "fill_mean": "均值填补空白",
                                "fill_median": "中位数填补空白",
                                "fill_mode": "众数填补空白",
                                "drop_duplicates": "一键删除重复答卷",
                                "drop_missing_rows": "剔除含空缺行",
                            }
                            payload["notice_zh"] = f"已完成「{action_names.get(action, action)}」，当前有效样本 {len(clean_df)} 行。"
                            self._send_json(payload)
                            return
                        raise ValueError(f"不支持的数据整理动作：{action}")

                if path == "/api/settings":
                    with state.lock:
                        if "theme" in body:
                            state.chart_options.theme = str(body["theme"])
                        if "dpi" in body:
                            state.chart_options.dpi = max(150, min(600, int(body["dpi"])))
                        if "error_bar" in body and body["error_bar"] in ("ci95", "se1", "sd1", "none"):
                            state.chart_options.error_bar = str(body["error_bar"])
                        if "show_data_labels" in body:
                            state.chart_options.show_data_labels = bool(body["show_data_labels"])
                        if "show_sig_stars" in body:
                            state.chart_options.show_sig_stars = bool(body["show_sig_stars"])
                        if "show_normal_curve" in body:
                            state.chart_options.show_normal_curve = bool(body["show_normal_curve"])
                        if "report_title" in body:
                            state.report_title = str(body["report_title"]).strip() or state.report_title
                        if "report_author" in body:
                            state.report_author = str(body["report_author"]).strip() or state.report_author
                        refresh_spss = False
                        if "custom_spss_path" in body:
                            state.custom_spss_path = str(body["custom_spss_path"]).strip()
                            refresh_spss = True
                        spss_st = state.get_spss_status(force_refresh=refresh_spss)
                    self._send_json({"ok": True, "settings": state.build_status_payload()["settings"], "spss_local": spss_st})
                    return

                if path == "/api/meta/update":
                    col = str(body.get("column") or "").strip()
                    with state.lock:
                        if state.pipeline.data is None or col not in state.pipeline.data.columns:
                            raise ValueError("找不到要修改的变量列。")
                        if "label" in body:
                            state.pipeline.dataset_meta.set_var_label(col, str(body["label"]))
                        if "measure" in body:
                            state.pipeline.dataset_meta.set_measure_type(col, str(body["measure"]))
                        if "value_labels_text" in body:
                            state.pipeline.dataset_meta.set_val_labels_from_text(col, str(body["value_labels_text"]))
                        payload = state.build_status_payload()
                    self._send_json(payload)
                    return

                if path == "/api/autopilot":
                    with state.lock:
                        if state.pipeline.data is None or state.profile is None:
                            raise ValueError("请先导入数据或点击“体验内置示例数据”。")
                        cards = run_one_click_checkup(state.pipeline, state.profile, options=state.chart_options)
                        out_cards = [state.serialize_card(c) for c in cards]
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "cards": out_cards, "history": hist})
                    return

                if path == "/api/goal/compare":
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据。")
                        card = run_smart_compare(
                            state.pipeline,
                            dv=str(body.get("dv") or ""),
                            group_var=body.get("group_var") or None,
                            options=state.chart_options,
                            force_method=str(body.get("method") or "auto"),
                            paired_var=body.get("paired_var") or None,
                            factor_b=body.get("factor_b") or None,
                            record=True,
                        )
                        out = state.serialize_card(card)
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "cards": [out], "history": hist})
                    return

                if path == "/api/goal/relation":
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据。")
                        card = run_smart_relationship(
                            state.pipeline,
                            variables=list(body.get("variables") or []),
                            target_y=body.get("target_y") or None,
                            mode=str(body.get("mode") or "auto"),
                            corr_method=str(body.get("corr_method") or "auto"),
                            options=state.chart_options,
                            record=True,
                        )
                        out = state.serialize_card(card)
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "cards": [out], "history": hist})
                    return

                if path == "/api/goal/scale":
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据。")
                        nf = body.get("n_factors")
                        nf_int = int(nf) if (nf is not None and str(nf).strip().isdigit() and int(nf) > 0) else None
                        cards = run_smart_scale_check(
                            state.pipeline,
                            items=list(body.get("items") or []),
                            reverse_items=list(body.get("reverse_items") or []),
                            run_efa=bool(body.get("run_efa", True)),
                            run_harman=bool(body.get("run_harman", True)),
                            n_factors=nf_int,
                            scale_name=str(body.get("scale_name") or "所选量表"),
                            options=state.chart_options,
                            record=True,
                        )
                        out_cards = [state.serialize_card(c) for c in cards]
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "cards": out_cards, "history": hist})
                    return

                if path == "/api/goal/mechanism":
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据。")
                        card = run_smart_mechanism(
                            state.pipeline,
                            x_var=str(body.get("x_var") or ""),
                            y_var=str(body.get("y_var") or ""),
                            mediator=body.get("mediator") or None,
                            moderator=body.get("moderator") or None,
                            model_kind=str(body.get("model_kind") or "mediation"),
                            n_boot=max(200, min(5000, int(body.get("n_boot") or 1500))),
                            options=state.chart_options,
                            record=True,
                        )
                        out = state.serialize_card(card)
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "cards": [out], "history": hist})
                    return

                if path == "/api/chart/custom":
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据后再绘图。")
                        opts = ChartOptions(
                            theme=str(body.get("theme") or state.chart_options.theme),
                            dpi=state.chart_options.dpi,
                            error_bar=str(body.get("error_bar") or state.chart_options.error_bar),
                            show_data_labels=bool(body.get("show_data_labels", state.chart_options.show_data_labels)),
                            show_sig_stars=state.chart_options.show_sig_stars,
                            show_normal_curve=bool(body.get("show_normal_curve", True)),
                            custom_title=str(body.get("custom_title") or ""),
                            custom_xlabel=str(body.get("custom_xlabel") or ""),
                            custom_ylabel=str(body.get("custom_ylabel") or ""),
                        )
                        art = build_custom_chart(
                            chart_kind=str(body.get("chart_kind") or "histogram"),
                            df=state.pipeline.get_current_data(),
                            meta=state.pipeline.dataset_meta,
                            x_var=str(body.get("x_var") or ""),
                            y_var=body.get("y_var") or None,
                            cluster_var=body.get("cluster_var") or None,
                            agg_func=str(body.get("agg_func") or "mean"),
                            fit_method=str(body.get("fit_method") or "linear"),
                            options=opts,
                        )
                        if bool(body.get("add_to_report", True)):
                            state.pipeline.analysis_history.append(
                                {
                                    "title": f"自定义 SPSS 图表：{art.title}",
                                    "result": None,
                                    "charts": [art],
                                    "interpretation": art.caption_apa,
                                }
                            )
                        serialized = state.register_chart(art)
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "chart": serialized, "history": hist})
                    return

                if path == "/api/chart/real_spss":
                    uid = str(body.get("chart_uid") or "").strip()
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据。")
                        ch = state.chart_registry.get(uid)
                        if ch is None:
                            raise ValueError("找不到指定图表，请重新生成后再调用真 SPSS 27。")
                        df_copy = state.pipeline.get_current_data()
                        meta_copy = DatasetMetadata.from_dict(state.pipeline.dataset_meta.to_dict())
                        syn = ch.spss_syntax
                        theme = state.chart_options.theme
                        custom_path = state.custom_spss_path or None

                    # 在锁外调用 SPSS 进程，不阻塞界面浏览其他标签
                    spss_res = run_real_spss_charts(
                        df_copy, meta_copy, syn, theme=theme, custom_spss_path=custom_path
                    )
                    if not spss_res.get("success"):
                        raise ValueError(str(spss_res.get("error") or "调用本机 SPSS 27 失败。"))

                    with state.lock:
                        ch.native_spss_png_bytes = spss_res["png_bytes_list"][0]
                        ch.native_spv_bytes = spss_res.get("spv_bytes")
                        ch.engine_used = "real_spss_27"
                        serialized = state.serialize_chart(uid, ch)
                    self._send_json({"ok": True, "chart": serialized, "spss_dir": spss_res.get("spss_dir", "")})
                    return

                if path == "/api/pro/run":
                    task = str(body.get("task") or "").strip()
                    with state.lock:
                        if state.pipeline.data is None:
                            raise ValueError("请先导入数据。")
                        df = state.pipeline.get_current_data()
                        meta = state.pipeline.dataset_meta
                        opts = state.chart_options

                        if task == "ancova":
                            dv = str(body.get("dv") or "")
                            gv = str(body.get("group_var") or "")
                            covs = list(body.get("covariates") or [])
                            res = state.pipeline.run_inferential_statistics("ancova", dependent_var=dv, group_var=gv, covariates=covs)
                            row = res.summary_table.iloc[0]
                            pv = float(row["p-value"])
                            headline = f"控制协变量后，不同「{meta.display_var(gv)}」在「{meta.display_var(dv)}」上的差异{'显著' if pv < 0.05 else '不显著'}（F = {float(row['Statistic (F)']):.2f}，p = {pv:.4f}）。"
                            title = f"协方差分析 (ANCOVA)：{meta.display_var(dv)}"
                        elif task == "pca":
                            cols = list(body.get("columns") or [])
                            nc = body.get("n_components")
                            res = state.pipeline.run_pca(cols, n_components=int(nc) if nc else None)
                            headline = f"主成分降维完成，共分析 {len(cols)} 个变量并绘制方差解释碎石图与载荷图。"
                            title = "主成分分析 (PCA)"
                        elif task == "kmeans":
                            cols = list(body.get("columns") or [])
                            k = max(2, min(8, int(body.get("n_clusters") or 3)))
                            res = state.pipeline.run_kmeans_cluster(cols, n_clusters=k)
                            headline = f"K-Means 聚类已将样本划分为 {k} 类典型人群画像。"
                            title = f"K-Means 人群画像聚类 (K={k})"
                        elif task == "sem_fit":
                            cols = list(body.get("columns") or [])
                            nf = max(1, int(body.get("n_factors") or 1))
                            res = state.pipeline.run_sem_fit(cols, n_factors=nf)
                            row = res.get_table("fit_indices").iloc[0]
                            headline = f"CFA/SEM 模型拟合评估完成：CFI = {float(row.get('CFI', 0)):.3f}，RMSEA = {float(row.get('RMSEA', 0)):.3f}。"
                            title = "验证性因子 / 结构方程拟合评估 (CFA/SEM)"
                        elif task == "bootstrap":
                            cols = list(body.get("columns") or [])
                            n_iter = max(200, min(5000, int(body.get("n_iterations") or 1000)))
                            res = state.pipeline.run_bootstrap(cols, n_iterations=n_iter)
                            headline = f"已完成 {n_iter} 次 Bootstrap 自助抽样稳健置信区间估计。"
                            title = f"Bootstrap 抽样估计 ({n_iter} 次)"
                        elif task == "likert":
                            cols = list(body.get("columns") or [])
                            res = state.pipeline.run_descriptive("likert", columns=cols)
                            headline = f"已生成 {len(cols)} 道李克特量表题的选项比例分布与发散堆叠条形图。"
                            title = "李克特量表题项分布图"
                        else:
                            raise ValueError(f"未知专业分析任务：{task}")

                        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
                        tbl = _df_to_table_payload(res.summary_table, meta, f"{title} · 结果表")
                        card = InsightCard(
                            card_id=f"pro_{task}",
                            title=title,
                            badge_text="分析完成",
                            badge_tone="info",
                            headline_zh=headline,
                            method_reason_zh="专业模式直接执行指定高级心理统计模型并同步生成配套 SPSS/APA 图表。",
                            details_zh=[],
                            apa_sentence="",
                            table_title=tbl["title"],
                            table_columns=tbl["columns"],
                            table_rows=tbl["rows"],
                            charts=charts,
                            result=res,
                        )
                        state.pipeline.record_analysis(title, res, charts=charts, interpretation=headline)
                        out = state.serialize_card(card)
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "cards": [out], "history": hist})
                    return

                if path == "/api/export/save_all":
                    res = state.save_all_outputs_to_folder(
                        parent_dir=body.get("parent_dir") or None,
                        report_title=body.get("report_title") or None,
                        report_author=body.get("report_author") or None,
                        open_folder=bool(body.get("open_folder", True)),
                    )
                    self._send_json(res)
                    return

                if path == "/api/history/clear":
                    with state.lock:
                        state.pipeline.clear_history()
                        hist = state.get_history_summary()
                    self._send_json({"ok": True, "history": hist})
                    return

                self._send_json({"ok": False, "message_zh": f"未知接口路径：{path}"}, 404)
            except ValueError as exc:
                self._send_json({"ok": False, "message_zh": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"ok": False, "message_zh": f"操作未能完成：{exc}"}, 400)

    return AppleDesktopHandler


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 0,
    state: Optional[AppSessionState] = None,
    ui_dir: Optional[Path] = None,
) -> Tuple[ThreadingHTTPServer, AppSessionState, int]:
    """创建本地线程化 HTTP 服务并返回 (server, state, actual_port)。"""
    app_state = state or AppSessionState()
    resolved_ui = ui_dir or _resolve_ui_dir()
    handler_cls = _make_handler(app_state, resolved_ui)
    server = ThreadingHTTPServer((host, int(port)), handler_cls)
    actual_port = int(server.server_address[1])
    return server, app_state, actual_port


def start_server_in_thread(
    host: str = "127.0.0.1",
    port: int = 0,
    state: Optional[AppSessionState] = None,
    ui_dir: Optional[Path] = None,
) -> Tuple[ThreadingHTTPServer, AppSessionState, int, threading.Thread]:
    """在后台守护线程中启动 HTTP 服务，供桌面端与自动化测试调用。"""
    server, app_state, actual_port = create_http_server(host=host, port=port, state=state, ui_dir=ui_dir)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
    t.start()
    return server, app_state, actual_port, t


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="心理学分析引擎 Apple 桌面端本地服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    srv, _, real_port = create_http_server(host=args.host, port=args.port)
    print(f"Psychology Analysis Engine Apple UI listening on http://{args.host}:{real_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
