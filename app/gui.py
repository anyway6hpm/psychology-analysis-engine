"""Psychology Analysis Engine 可视化图形界面 (Streamlit GUI V2.0 Pro)。

支持双引擎 SPSS 27 原生与 APA 7th 出版级图表、.sav 变量/值标签读写、
全流程心理学统计建模、独立 SPSS 图形构建器及真 Word 三线表自动嵌图报告导出。
"""

import os
import sys


def _setup_sys_path() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    meipass = getattr(sys, "_MEIPASS", None)
    exe_dir = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else None
    for p in [parent_dir, meipass, exe_dir, current_dir, os.getcwd()]:
        if p and os.path.exists(p) and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_setup_sys_path()

import hashlib
import json
import re
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import streamlit as st

from ai import AIInterpreter
from analysis import AnalysisResult, DatasetMetadata
from app.ui_components import render_chart_gallery
from pipeline import AnalysisPipeline, PipelineError
from reports import (
    APAReportConfig,
    build_publication_docx,
    build_publication_html,
    build_publication_markdown,
)
from visualization import (
    CHART_BUILDER_TEMPLATES,
    THEME_LABELS,
    ChartOptions,
    build_custom_chart,
    detect_local_spss,
    generate_charts_for_result,
    package_charts_to_zip,
    run_real_spss_charts,
)


def safe_json_loads(data_str: Any, default: Any = None) -> Any:
    if not isinstance(data_str, str):
        return data_str if isinstance(data_str, (dict, list)) else (default or {})
    try:
        cleaned = re.sub(r"<[^>]+>", '""', data_str)
        return json.loads(cleaned)
    except Exception:
        return default or {}


def safe_st_json(obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, (dict, list)):
        try:
            st.json(obj)
            return
        except Exception:
            pass
    if hasattr(obj, "to_dict"):
        try:
            res = obj.to_dict()
            if isinstance(res, (dict, list)):
                st.json(res)
                return
        except Exception:
            pass
    if hasattr(obj, "get_summary"):
        try:
            summary = obj.get_summary()
            if isinstance(summary, (dict, list)):
                st.json(summary)
                return
            if isinstance(summary, str):
                parsed = safe_json_loads(summary)
                if parsed:
                    st.json(parsed)
                    return
        except Exception:
            pass
    try:
        st.code(re.sub(r"<[^>]+>", "", str(obj)), language="text")
    except Exception:
        st.write(str(obj))


def safe_dataframe(df: Any, **kwargs: Any) -> None:
    if df is None:
        return
    kwargs.pop("use_container_width", None)
    try:
        st.dataframe(df, **kwargs)
    except Exception:
        try:
            st.table(df.head(100))
        except Exception:
            try:
                st.write(df.head(100).to_html(), unsafe_allow_html=True)
            except Exception:
                st.write(df)


def safe_get_table(res: Any) -> Any:
    if res is None:
        return None
    for attr in ["summary_table", "table", "df", "summary", "data", "result"]:
        val = getattr(res, attr, None)
        if val is not None and not callable(val):
            return val
    return None


def safe_infer_var_types(df: Any) -> Dict[str, List[str]]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {"continuous": [], "categorical": [], "ignored": []}
    continuous_vars: List[str] = []
    categorical_vars: List[str] = []
    ignored_vars: List[str] = []
    for col in df.columns:
        col_str = str(col)
        try:
            valid_series = df[col].dropna()
            if len(valid_series) == 0:
                ignored_vars.append(col_str)
                continue
            numeric_series = pd.to_numeric(valid_series, errors="coerce")
            valid_count = len(valid_series)
            numeric_valid_count = int(numeric_series.notna().sum())
            if valid_count > 0 and (numeric_valid_count / valid_count) > 0.8:
                valid_num = numeric_series.dropna()
                if len(valid_num) > 0 and valid_num.nunique() <= 10 and (valid_num % 1 == 0).all():
                    categorical_vars.append(col_str)
                else:
                    continuous_vars.append(col_str)
            else:
                categorical_vars.append(col_str)
        except Exception:
            categorical_vars.append(col_str)
    return {"continuous": continuous_vars, "categorical": categorical_vars, "ignored": ignored_vars}


class SafeTab:
    def __init__(self, name: str, is_active: bool = True, real_tab: Any = None):
        self.name = name
        self.is_active = is_active
        self.real_tab = real_tab

    def __enter__(self):
        if self.real_tab is not None and hasattr(self.real_tab, "__enter__"):
            return self.real_tab.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.real_tab is not None and hasattr(self.real_tab, "__exit__"):
            return self.real_tab.__exit__(exc_type, exc_val, exc_tb)
        return False

    def __bool__(self):
        return self.is_active


def create_safe_tabs(tabs_list: List[str]) -> List[SafeTab]:
    if hasattr(st, "tabs"):
        try:
            real_tabs = st.tabs(tabs_list)
            return [SafeTab(name, is_active=True, real_tab=rt) for name, rt in zip(tabs_list, real_tabs)]
        except Exception:
            pass
    selected_name = st.radio("选择功能模块视图", tabs_list, key="safe_tabs_radio")
    return [SafeTab(name, is_active=(name == selected_name)) for name in tabs_list]


def get_pipeline() -> AnalysisPipeline:
    if "pipeline" not in st.session_state:
        st.session_state["pipeline"] = AnalysisPipeline()
    return st.session_state["pipeline"]


def get_pipeline_data(p: Any) -> Optional[pd.DataFrame]:
    if p is None:
        return None
    for attr in ("raw_data", "clean_data_df", "data", "df", "_data"):
        val = getattr(p, attr, None)
        if val is not None and isinstance(val, pd.DataFrame):
            return val
    return None


def _options_signature(opts: ChartOptions) -> tuple:
    return (opts.theme, opts.dpi, opts.error_bar, opts.show_data_labels, opts.show_sig_stars, opts.show_normal_curve)


def _store_and_render_analysis(
    tab_key: str,
    title: str,
    res: AnalysisResult,
    pipeline: AnalysisPipeline,
    df: pd.DataFrame,
    meta: DatasetMetadata,
    opts: ChartOptions,
    auto_spss: bool = False,
    custom_spss_path: str = "",
) -> None:
    """保存分析结果、自动生成配套图表并记录到报告中心，随后持久化渲染。"""
    charts = generate_charts_for_result(res, df, meta=meta, options=opts)
    if auto_spss and charts:
        for idx, ch in enumerate(charts):
            if "PROCESS y=" in ch.spss_syntax or "* Amos" in ch.spss_syntax:
                continue
            s_res = run_real_spss_charts(
                df, meta, ch.spss_syntax, theme=opts.theme, custom_spss_path=custom_spss_path or None
            )
            if s_res["success"] and s_res["png_bytes_list"]:
                ch.native_spss_png_bytes = s_res["png_bytes_list"][0]
                ch.native_spv_bytes = s_res.get("spv_bytes")
                st.session_state[f"spss_native_{tab_key}_{idx}"] = {
                    "png": ch.native_spss_png_bytes,
                    "spv": ch.native_spv_bytes,
                }

    interp = res.interpretation
    if not interp:
        try:
            interp = AIInterpreter.interpret(res)
        except Exception:
            interp = ""

    pipeline.record_analysis(title=title, result=res, charts=charts, interpretation=interp)
    st.session_state.setdefault("tab_outputs", {})[tab_key] = {
        "title": title,
        "result": res,
        "charts": charts,
        "interpretation": interp,
        "opts_sig": _options_signature(opts),
    }


def _display_stored_output(
    tab_key: str,
    df: pd.DataFrame,
    meta: DatasetMetadata,
    opts: ChartOptions,
    custom_spss_path: str = "",
    spss_available: bool = False,
    extra_tables: Optional[Sequence[str]] = None,
) -> None:
    """从 SessionState 持久化渲染当前模块的表格、AI 解读与双引擎图表画廊。"""
    bundle = st.session_state.get("tab_outputs", {}).get(tab_key)
    if not bundle:
        return

    res: AnalysisResult = bundle["result"]
    if bundle.get("opts_sig") != _options_signature(opts):
        bundle["charts"] = generate_charts_for_result(res, df, meta=meta, options=opts)
        bundle["opts_sig"] = _options_signature(opts)

    st.markdown(f"#### 📋 {bundle['title']} — 统计结果主表")
    safe_dataframe(safe_get_table(res), use_container_width=True)

    for tbl_key in (extra_tables or []):
        if tbl_key in getattr(res, "_tables", {}):
            st.markdown(f"##### 附属结果表：`{tbl_key}`")
            safe_dataframe(res._tables[tbl_key], use_container_width=True)

    if bundle.get("interpretation"):
        st.info(f"💡 智能统计与学术解读：\n\n{bundle['interpretation']}")

    render_chart_gallery(
        charts=bundle.get("charts") or [],
        df=df,
        meta=meta,
        key_prefix=tab_key,
        theme=opts.theme,
        custom_spss_path=custom_spss_path,
        spss_available=spss_available,
    )


def run_app_gui() -> None:
    st.set_page_config(
        page_title="Psychology Analysis Engine - SPSS 原生双引擎统计与科研出图平台",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Microsoft YaHei', -apple-system, sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 50% -20%, #0F2027 0%, #1B2E3C 42%, #090D16 100%);
            color: #F8FAFC;
        }
        .tech-header-card {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(6, 182, 212, 0.14) 50%, rgba(99, 102, 241, 0.16) 100%);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 16px;
            padding: 1.8rem 2.2rem;
            margin-bottom: 1.6rem;
            box-shadow: 0 0 32px rgba(6, 182, 212, 0.22);
        }
        .tech-header-title {
            font-size: 2.15rem;
            font-weight: 800;
            background: linear-gradient(90deg, #00F2FE 0%, #4FACFE 45%, #818CF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.35rem;
        }
        .tech-header-subtitle {
            font-size: 1.0rem;
            color: #CBD5E1;
        }
        .cyber-badge {
            display: inline-block;
            padding: 0.2rem 0.7rem;
            border-radius: 9999px;
            font-size: 0.74rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            background: rgba(6, 182, 212, 0.15);
            color: #22D3EE;
            border: 1px solid rgba(34, 211, 238, 0.35);
            margin-bottom: 0.6rem;
        }
        .stButton>button {
            background: linear-gradient(90deg, #4F46E5 0%, #0EA5E9 100%) !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 8px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="tech-header-card">
            <div class="cyber-badge">DUAL-ENGINE VISUALIZATION • SPSS 27 NATIVE + APA 7TH EDITION</div>
            <div class="tech-header-title">Psychology Analysis Engine V2.0</div>
            <div class="tech-header-subtitle">全流程心理学统计建模、SPSS 27 原生图表双引擎与 APA 第 7 版出版级科研出图平台</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline = get_pipeline()

    with st.sidebar:
        st.markdown("### ⚡ 控制中心 / CONTROL")

        uploaded_file = st.file_uploader(
            "载入研究数据 (.sav / .csv / .xlsx)",
            type=["sav", "zsav", "csv", "xlsx", "xls"],
            help="原生支持 IBM SPSS (.sav/.zsav) 变量标签与值标签自动解析，以及 CSV / Excel。",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            file_sig = f"{uploaded_file.name}:{len(raw_bytes)}:{hashlib.md5(raw_bytes).hexdigest()[:8]}"
            if st.session_state.get("loaded_file_sig") != file_sig:
                try:
                    suffix = Path(uploaded_file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                        tmp_file.write(raw_bytes)
                        tmp_path = tmp_file.name
                    pipeline.load_data(tmp_path)
                    st.session_state["loaded_file_sig"] = file_sig
                    st.session_state["tab_outputs"] = {}
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                    st.success("✅ 数据载入成功！")
                except Exception as exc:
                    st.error(f"❌ 数据载入失败：{exc}")

        if st.button("🎯 一键载入心理学示范数据集 (N=180)"):
            pipeline.load_demo_data()
            st.session_state["loaded_file_sig"] = "demo_n180"
            st.session_state["tab_outputs"] = {}
            st.success("✅ 已载入 180 人正念干预示范数据（含完整中文变量/值标签）！")

        current_df = get_pipeline_data(pipeline)
        meta = pipeline.dataset_meta

        st.markdown("---")
        st.subheader("🎨 图表视觉与出版规范")
        theme_keys = list(THEME_LABELS.keys())
        selected_theme = st.selectbox(
            "视觉主题风格",
            options=theme_keys,
            format_func=lambda k: THEME_LABELS[k],
            index=0,
            key="global_theme",
        )
        eb_map = {
            "ci95": "95% 置信区间 (95% CI)",
            "se1": "±1 标准误 (±1 SE)",
            "sd1": "±1 标准差 (±1 SD)",
            "none": "不显示误差棒",
        }
        selected_eb = st.selectbox(
            "误差棒口径",
            options=list(eb_map.keys()),
            format_func=lambda k: eb_map[k],
            index=0,
            key="global_eb",
        )
        selected_dpi = st.select_slider("导出图像分辨率 (DPI)", options=[200, 300, 600], value=300, key="global_dpi")
        c_chk1, c_chk2 = st.columns(2)
        with c_chk1:
            show_labels = st.checkbox("显示数值标签", value=False, key="global_labels")
        with c_chk2:
            show_stars = st.checkbox("显著性星号", value=True, key="global_stars")

        chart_opts = ChartOptions(
            theme=selected_theme,
            dpi=int(selected_dpi),
            error_bar=selected_eb,
            show_data_labels=show_labels,
            show_sig_stars=show_stars,
        )

        st.markdown("---")
        st.subheader("🏛️ 本机 SPSS 27 原生引擎")
        custom_spss_path = st.text_input(
            "自定义 SPSS 安装目录（可选，留空自动探测）",
            value="",
            key="custom_spss_path",
        )
        spss_info = detect_local_spss(custom_spss_path or None)
        spss_available = spss_info is not None
        auto_spss = False
        if spss_available and spss_info is not None:
            st.success(f"🟢 已连接真 SPSS 内核\n`{spss_info['spss_dir']}`")
            auto_spss = st.checkbox("分析时自动同步直出真 SPSS 图", value=False, key="auto_spss_sync")
        else:
            st.info("🔵 独立 Python 1:1 复刻模式（免安装 SPSS 亦可秒出图）")

        if current_df is not None:
            st.markdown("---")
            st.subheader("🧹 快速数据清洗")
            missing_count = int(current_df.isnull().sum().sum())
            st.caption(f"样本 N={current_df.shape[0]}，变量={current_df.shape[1]}，缺失值={missing_count}")
            if missing_count > 0:
                clean_option = st.selectbox(
                    "缺失值处理策略",
                    ["删除缺失行 (Drop NaNs)", "均值填补 (Mean)", "中位数填补 (Median)", "众数填补 (Mode)"],
                )
                if st.button("执行清洗"):
                    if "删除" in clean_option:
                        pipeline.clean_data(action="drop_missing_rows")
                    elif "均值" in clean_option:
                        pipeline.clean_data(action="impute_missing", strategy="mean")
                    elif "中位数" in clean_option:
                        pipeline.clean_data(action="impute_missing", strategy="median")
                    else:
                        pipeline.clean_data(action="impute_missing", strategy="mode")
                    st.success("数据清洗完成！")
                    st.rerun()

    current_df = get_pipeline_data(pipeline)
    meta = pipeline.dataset_meta

    if current_df is None:
        st.info("👈 请在左侧控制中心上传 `.sav` / `.csv` / `.xlsx` 数据集，或点击 **「🎯 一键载入心理学示范数据集 (N=180)」** 立即体验全流程建模与 SPSS 原生出图。")
        return

    var_types = safe_infer_var_types(current_df)
    all_cols = current_df.columns.tolist()
    num_cols = current_df.select_dtypes(include=["number"]).columns.tolist()
    cont_cols = var_types["continuous"] or num_cols
    cat_cols = var_types["categorical"] or all_cols

    def _fmt_var(c: str) -> str:
        return meta.display_var(c, include_code=True)

    tabs = create_safe_tabs([
        "📊 数据与变量视图",
        "📈 描述统计与分布图",
        "🛡️ 信度效度与CMB",
        "⚖️ 组间差异与交叉",
        "🔮 相关与回归诊断",
        "🧬 中介调节 (PROCESS)",
        "🧠 高级多元与SEM",
        "🎨 SPSS 图形构建器",
        "📑 APA 出版报告中心",
    ])
    (
        tab_overview,
        tab_desc,
        tab_rel,
        tab_diff,
        tab_reg,
        tab_proc,
        tab_adv,
        tab_builder,
        tab_apa,
    ) = tabs

    # ==========================================================
    # Tab 1: 数据概览与 SPSS 变量视图
    # ==========================================================
    with tab_overview:
        if tab_overview:
            st.markdown("### 📊 数据视图与变量元数据管理 (SPSS Data & Variable View)")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("样本量 (N)", current_df.shape[0])
            c2.metric("变量数", current_df.shape[1])
            c3.metric("缺失值", int(current_df.isnull().sum().sum()))
            c4.metric("已定义标签变量", len(meta.variable_labels))

            safe_dataframe(current_df.head(100), use_container_width=True)

            col_v1, col_v2 = st.columns([1.3, 1.0])
            with col_v1:
                st.markdown("#### 🏷️ SPSS 变量标签与值标签编辑器")
                edit_col = st.selectbox("选择要编辑元数据的变量", all_cols, format_func=_fmt_var, key="meta_edit_col")
                new_lbl = st.text_input("变量标签 (Variable Label)", value=meta.variable_labels.get(edit_col, ""), key=f"lbl_in_{edit_col}")
                cur_measure = meta.measure_types.get(edit_col, "scale")
                new_measure = st.selectbox(
                    "测量尺度 (Measure)",
                    ["scale", "ordinal", "nominal"],
                    index=["scale", "ordinal", "nominal"].index(cur_measure if cur_measure in ("scale", "ordinal", "nominal") else "scale"),
                    key=f"meas_in_{edit_col}",
                )
                new_vals_txt = st.text_input(
                    "值标签 (Value Labels，格式: 1=男, 2=女)",
                    value=meta.format_val_labels_text(edit_col),
                    key=f"vals_in_{edit_col}",
                )
                if st.button("💾 保存变量元数据", key="save_meta_btn"):
                    try:
                        meta.set_var_label(edit_col, new_lbl)
                        meta.set_measure_type(edit_col, new_measure)
                        meta.set_val_labels_from_text(edit_col, new_vals_txt)
                        st.success(f"已更新 `{edit_col}` 的 SPSS 元数据！后续图表与 APA 报告将自动使用新标签。")
                    except Exception as exc:
                        st.error(f"保存失败：{exc}")

            with col_v2:
                st.markdown("#### 💾 导出带标签的 SPSS 数据集 (.sav)")
                st.caption("将当前数据（含清洗后结果与中英文变量/值标签）导出为标准 IBM SPSS `.sav` 文件，可直接用 SPSS 打开。")
                if st.button("生成 .sav 导出文件", key="gen_sav_btn"):
                    try:
                        sav_out = pipeline.save_sav_data("psychology_dataset_export.sav")
                        st.session_state["exported_sav_bytes"] = sav_out.read_bytes()
                        st.success("`.sav` 文件已生成！")
                    except Exception as exc:
                        st.error(f"导出失败：{exc}")
                if st.session_state.get("exported_sav_bytes"):
                    st.download_button(
                        label="📥 下载 SPSS 数据集 (.sav)",
                        data=st.session_state["exported_sav_bytes"],
                        file_name="psychology_dataset_export.sav",
                        mime="application/octet-stream",
                    )

                if st.button("🧠 自动分析全表变量类型"):
                    analyzer = pipeline.analyze_variables()
                    st.session_state["variable_info"] = analyzer
                if "variable_info" in st.session_state:
                    safe_st_json(st.session_state["variable_info"])

    # ==========================================================
    # Tab 2: 描述统计与分布图
    # ==========================================================
    with tab_desc:
        if tab_desc:
            st.markdown("### 📈 描述统计与分布诊断图 (Histogram / Boxplot / Q-Q / Pie)")
            desc_mode = st.radio(
                "选择描述统计类型",
                ["连续变量描述统计 (直方图 + 箱线图 + Q-Q图)", "分类变量频数分布 (柱状图 + 饼图)", "Likert 量表题目与总分 (100% 堆叠图)"],
                horizontal=True,
            )
            if "连续变量" in desc_mode:
                sel_vars = st.multiselect("选择连续变量", cont_cols, default=cont_cols[:2], format_func=_fmt_var, key="desc_cont_vars")
                if sel_vars and st.button("运行连续变量描述与分布出图", key="btn_desc_cont"):
                    res = pipeline.run_descriptive("continuous", sel_vars)
                    _store_and_render_analysis("desc_cont", "连续变量描述统计", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("desc_cont", current_df, meta, chart_opts, custom_spss_path, spss_available)
            elif "分类变量" in desc_mode:
                sel_cats = st.multiselect("选择分类变量", cat_cols, default=cat_cols[:2], format_func=_fmt_var, key="desc_cat_vars")
                if sel_cats and st.button("运行分类频数统计与出图", key="btn_desc_cat"):
                    res = pipeline.run_descriptive("categorical", sel_cats)
                    _store_and_render_analysis("desc_cat", "分类变量频数统计", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("desc_cat", current_df, meta, chart_opts, custom_spss_path, spss_available)
            else:
                likert_default = [c for c in num_cols if "anx_" in c or "mind_" in c][:5] or num_cols[:4]
                sel_likert = st.multiselect("选择 Likert 量表题目", num_cols, default=likert_default, format_func=_fmt_var, key="desc_likert_vars")
                if sel_likert and st.button("运行 Likert 量表统计与分布图", key="btn_desc_likert"):
                    res = pipeline.run_descriptive("likert", sel_likert)
                    _store_and_render_analysis("desc_likert", "Likert 量表描述统计", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("desc_likert", current_df, meta, chart_opts, custom_spss_path, spss_available)

    # ==========================================================
    # Tab 3: 信度、效度 (EFA) 与共同方法偏差 (CMB)
    # ==========================================================
    with tab_rel:
        if tab_rel:
            st.markdown("### 🛡️ 信度分析、Harman 共同方法偏差与探索性因子分析 (EFA)")
            default_items = [c for c in num_cols if c.startswith("anx_")] or num_cols[:5]
            default_rev = [c for c in default_items if c.endswith("r") or c.endswith("_r")]

            c_r, c_v = st.columns(2)
            with c_r:
                st.markdown("#### 1️⃣ 内部一致性信度 (α & ω + 反向计分)")
                rel_items = st.multiselect("选择量表题目 (≥2)", num_cols, default=default_items, format_func=_fmt_var, key="rel_items")
                rev_items = st.multiselect("反向计分题项 (可选)", rel_items, default=default_rev, format_func=_fmt_var, key="rel_rev")
                if rel_items and len(rel_items) >= 2 and st.button("运行信度分析与诊断图", key="btn_rel"):
                    res = pipeline.run_reliability(rel_items, reverse_items=rev_items or None)
                    _store_and_render_analysis("rel_out", "量表信度分析", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("rel_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["item_statistics"])

            with c_v:
                st.markdown("#### 2️⃣ 结构效度 (EFA 碎石图+平行分析) & Harman CMB")
                efa_default = [c for c in num_cols if c.startswith(("anx_", "mind_"))] or num_cols[:6]
                efa_items = st.multiselect("选择效度 / CMB 题项 (≥3)", num_cols, default=efa_default[:10], format_func=_fmt_var, key="efa_items")
                c_e1, c_e2 = st.columns(2)
                with c_e1:
                    auto_kaiser = st.checkbox("按特征值 > 1 自动定因子数", value=True, key="efa_auto_k")
                with c_e2:
                    n_fac = st.number_input("手动指定因子数", min_value=1, max_value=12, value=2, disabled=auto_kaiser, key="efa_nf")
                rotate_varimax = st.checkbox("Varimax 正交旋转", value=True, key="efa_rot")

                b_efa, b_cmb = st.columns(2)
                with b_efa:
                    if efa_items and len(efa_items) >= 3 and st.button("运行 KMO & EFA 因子分析", key="btn_efa"):
                        res = pipeline.run_validity(efa_items, n_factors=None if auto_kaiser else int(n_fac), rotate=rotate_varimax)
                        _store_and_render_analysis("efa_out", "EFA 结构效度分析", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                with b_cmb:
                    if efa_items and len(efa_items) >= 3 and st.button("运行 Harman 单因子 CMB 检验", key="btn_cmb"):
                        res_cmb = pipeline.run_harman_cmb(efa_items)
                        _store_and_render_analysis("cmb_out", "Harman 共同方法偏差检验", res_cmb, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

                _display_stored_output("efa_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["factor_loadings", "variance_explained"])
                _display_stored_output("cmb_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["variance_explained"])

    # ==========================================================
    # Tab 4: 组间差异与交叉列联检验
    # ==========================================================
    with tab_diff:
        if tab_diff:
            st.markdown("### ⚖️ 组间差异检验（t 检验 / 单双因素 ANOVA / ANCOVA / 非参数 / 卡方）")
            diff_choice = st.selectbox(
                "选择统计检验模型",
                [
                    "独立样本 t 检验 (Independent t-test)",
                    "配对样本 t 检验 (Paired-Samples t-test)",
                    "单因素方差分析 (One-Way ANOVA)",
                    "双因素方差分析 (Two-Way Factorial ANOVA + 交互轮廓图)",
                    "协方差分析 (ANCOVA)",
                    "非参数检验 (Mann-Whitney U / Kruskal-Wallis / Wilcoxon)",
                    "交叉列联表卡方检验 (Crosstab Chi-Square)",
                ],
                key="diff_method_sel",
            )

            if "独立样本" in diff_choice:
                bin_cats = [c for c in cat_cols if current_df[c].nunique(dropna=True) == 2] or cat_cols
                c1, c2, c3 = st.columns(3)
                g_col = c1.selectbox("分组变量 (刚好 2 水平)", bin_cats, format_func=_fmt_var, key="ind_t_g")
                dv_col = c2.selectbox("因变量 (Y)", cont_cols, format_func=_fmt_var, key="ind_t_y")
                eq_var = c3.checkbox("假设方差齐性 (Student's t)", value=True, key="ind_t_eq")
                if st.button("运行独立样本 t 检验与出图", key="btn_ind_t"):
                    res = pipeline.run_inferential_statistics("ttest_independent", dependent_var=dv_col, group_var=g_col, equal_var=eq_var)
                    _store_and_render_analysis("diff_out", f"独立样本 t 检验 ({dv_col} by {g_col})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            elif "配对样本" in diff_choice:
                c1, c2 = st.columns(2)
                def_v1 = num_cols.index("pre_score") if "pre_score" in num_cols else 0
                def_v2 = num_cols.index("post_score") if "post_score" in num_cols else min(1, len(num_cols) - 1)
                v1 = c1.selectbox("配对变量 1 (前测)", num_cols, index=def_v1, format_func=_fmt_var, key="pair_v1")
                v2 = c2.selectbox("配对变量 2 (后测)", num_cols, index=def_v2, format_func=_fmt_var, key="pair_v2")
                if st.button("运行配对样本 t 检验与轨迹图", key="btn_pair_t"):
                    res = pipeline.run_inferential_statistics("ttest_paired", dependent_var=v1, paired_var=v2)
                    _store_and_render_analysis("diff_out", f"配对样本 t 检验 ({v1} vs {v2})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            elif "单因素" in diff_choice:
                c1, c2 = st.columns(2)
                def_g = cat_cols.index("group") if "group" in cat_cols else 0
                def_y = cont_cols.index("anxiety") if "anxiety" in cont_cols else 0
                g_col = c1.selectbox("分组因子 (≥2 水平)", cat_cols, index=def_g, format_func=_fmt_var, key="aov1_g")
                dv_col = c2.selectbox("因变量 (Y)", cont_cols, index=def_y, format_func=_fmt_var, key="aov1_y")
                if st.button("运行单因素 ANOVA 与均值图", key="btn_aov1"):
                    res = pipeline.run_inferential_statistics("anova_oneway", dependent_var=dv_col, group_var=g_col)
                    _store_and_render_analysis("diff_out", f"单因素方差分析 ({dv_col} by {g_col})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            elif "双因素" in diff_choice:
                c1, c2, c3 = st.columns(3)
                def_fa = cat_cols.index("group") if "group" in cat_cols else 0
                def_fb = cat_cols.index("stress_condition") if "stress_condition" in cat_cols else min(1, len(cat_cols) - 1)
                def_y = cont_cols.index("anxiety") if "anxiety" in cont_cols else 0
                fa = c1.selectbox("因子 A (X 轴)", cat_cols, index=def_fa, format_func=_fmt_var, key="aov2_fa")
                fb = c2.selectbox("因子 B (分线)", [c for c in cat_cols if c != fa] or cat_cols, index=min(def_fb, max(0, len(cat_cols) - 2)), format_func=_fmt_var, key="aov2_fb")
                dv_col = c3.selectbox("因变量 (Y)", cont_cols, index=def_y, format_func=_fmt_var, key="aov2_y")
                if st.button("运行双因素 ANOVA 与交互轮廓图", key="btn_aov2"):
                    res = pipeline.run_anova_twoway(dependent_var=dv_col, factor_a=fa, factor_b=fb)
                    _store_and_render_analysis("diff_out", f"双因素方差分析 ({dv_col} by {fa} × {fb})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            elif "协方差" in diff_choice:
                c1, c2, c3 = st.columns(3)
                g_col = c1.selectbox("分组因子", cat_cols, format_func=_fmt_var, key="anc_g")
                dv_col = c2.selectbox("因变量 (Y)", cont_cols, format_func=_fmt_var, key="anc_y")
                covs = c3.multiselect("协变量 (Covariates)", [c for c in cont_cols if c != dv_col], default=[c for c in cont_cols if c != dv_col][:1], format_func=_fmt_var, key="anc_cov")
                if covs and st.button("运行 ANCOVA 与斜率图", key="btn_anc"):
                    res = pipeline.run_inferential_statistics("ancova", dependent_var=dv_col, group_var=g_col, covariates=covs)
                    _store_and_render_analysis("diff_out", f"协方差分析 ANCOVA ({dv_col})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            elif "非参数" in diff_choice:
                np_mode = st.radio("非参数场景", ["独立分组比较 (Mann-Whitney / Kruskal-Wallis)", "配对样本比较 (Wilcoxon)"], horizontal=True, key="np_mode")
                if "独立" in np_mode:
                    c1, c2 = st.columns(2)
                    g_col = c1.selectbox("分组变量", cat_cols, format_func=_fmt_var, key="np_g")
                    dv_col = c2.selectbox("检验变量", cont_cols, format_func=_fmt_var, key="np_y")
                    if st.button("运行非参数检验与分布图", key="btn_np_ind"):
                        res = pipeline.run_inferential_statistics("nonparametric", dependent_var=dv_col, group_var=g_col)
                        _store_and_render_analysis("diff_out", f"非参数检验 ({dv_col} by {g_col})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                else:
                    c1, c2 = st.columns(2)
                    v1 = c1.selectbox("变量 1", num_cols, format_func=_fmt_var, key="np_v1")
                    v2 = c2.selectbox("变量 2", [c for c in num_cols if c != v1] or num_cols, format_func=_fmt_var, key="np_v2")
                    if st.button("运行 Wilcoxon 配对检验", key="btn_np_pair"):
                        res = pipeline.run_inferential_statistics("nonparametric", dependent_var=v1, paired_var=v2)
                        _store_and_render_analysis("diff_out", f"Wilcoxon 配对检验 ({v1} vs {v2})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            else:
                c1, c2 = st.columns(2)
                r_var = c1.selectbox("行变量 (Row)", cat_cols, format_func=_fmt_var, key="chi_r")
                c_var = c2.selectbox("列变量 (Column)", [c for c in cat_cols if c != r_var] or cat_cols, format_func=_fmt_var, key="chi_c")
                if st.button("运行交叉卡方检验与簇状柱图", key="btn_chi"):
                    res = pipeline.run_crosstab_chisquare(r_var, c_var)
                    _store_and_render_analysis("diff_out", f"交叉列联卡方检验 ({r_var} × {c_var})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)

            _display_stored_output("diff_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["group_statistics", "cell_means", "simple_effects", "contingency_table"])

    # ==========================================================
    # Tab 5: 相关与回归诊断
    # ==========================================================
    with tab_reg:
        if tab_reg:
            st.markdown("### 🔮 相关分析、多元线性回归（含 SPSS 残差诊断三件套）与 Logistic 回归（含 ROC）")
            reg_mode = st.radio(
                "选择建模方法",
                ["相关矩阵与散点图矩阵 (SPLOM)", "多元线性回归 (OLS + SPSS 残差诊断)", "二元 Logistic 回归 (ROC + OR 森林图)"],
                horizontal=True,
                key="reg_mode_radio",
            )
            if "相关矩阵" in reg_mode:
                c_vars = st.multiselect("选择变量 (≥2)", cont_cols, default=cont_cols[:5], format_func=_fmt_var, key="corr_v_sel")
                c_method = st.radio("相关系数", ["pearson", "spearman", "kendall"], horizontal=True, key="corr_m_sel")
                if c_vars and len(c_vars) >= 2 and st.button("运行相关分析与热力图/SPLOM", key="btn_corr"):
                    res = pipeline.run_correlation(c_vars, method=c_method)
                    _store_and_render_analysis("reg_out", f"{c_method.capitalize()} 相关分析", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("reg_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["correlation_details"])
            elif "多元线性" in reg_mode:
                def_y = cont_cols.index("anxiety") if "anxiety" in cont_cols else 0
                dv = st.selectbox("因变量 (Y)", cont_cols, index=def_y, format_func=_fmt_var, key="ols_y")
                avail_x = [c for c in cont_cols if c != dv]
                ivs = st.multiselect("自变量 (X)", avail_x, default=avail_x[:3], format_func=_fmt_var, key="ols_x")
                if dv and ivs and st.button("运行多元线性回归与 SPSS 残差诊断出图", key="btn_ols"):
                    res = pipeline.run_linear_regression(dv, ivs)
                    _store_and_render_analysis("reg_out", f"多元线性回归 ({dv})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("reg_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["coefficients"])
            else:
                bin_nums = [c for c in num_cols if current_df[c].nunique(dropna=True) == 2] or num_cols
                dv = st.selectbox("二分类因变量 (0/1)", bin_nums, format_func=_fmt_var, key="log_y")
                avail_x = [c for c in cont_cols if c != dv]
                ivs = st.multiselect("预测自变量 (X)", avail_x, default=avail_x[:3], format_func=_fmt_var, key="log_x")
                if dv and ivs and st.button("运行 Logistic 回归与 ROC 曲线", key="btn_log"):
                    res = pipeline.run_logistic_regression(dv, ivs)
                    _store_and_render_analysis("reg_out", f"二元 Logistic 回归 ({dv})", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("reg_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["coefficients"])

    # ==========================================================
    # Tab 6: 中介与调节效应 (Hayes PROCESS Model 4 / 1 / 7 / 14)
    # ==========================================================
    with tab_proc:
        if tab_proc:
            st.markdown("### 🧬 中介效应、调节效应与有调节的中介 (Hayes PROCESS Model 4 / 1 / 7 / 14)")
            proc_mode = st.radio(
                "选择 PROCESS 模型",
                [
                    "Model 4：简单中介效应 + 学术路径图",
                    "Model 1：调节效应 + 简单斜率 & Johnson-Neyman 区间图",
                    "Model 7 / 14：有调节的中介模型 + 条件间接效应曲线",
                ],
                horizontal=True,
                key="proc_mode_radio",
            )
            def_x = cont_cols.index("stress") if "stress" in cont_cols else 0
            def_m = cont_cols.index("mindfulness") if "mindfulness" in cont_cols else min(1, len(cont_cols) - 1)
            def_y = cont_cols.index("anxiety") if "anxiety" in cont_cols else min(2, len(cont_cols) - 1)

            if "Model 4" in proc_mode:
                c1, c2, c3, c4 = st.columns(4)
                iv = c1.selectbox("自变量 (X)", cont_cols, index=def_x, format_func=_fmt_var, key="m4_x")
                m_v = c2.selectbox("中介变量 (M)", cont_cols, index=def_m, format_func=_fmt_var, key="m4_m")
                dv = c3.selectbox("因变量 (Y)", cont_cols, index=def_y, format_func=_fmt_var, key="m4_y")
                n_boot = c4.number_input("Bootstrap 次数", min_value=500, max_value=10000, value=2000, step=500, key="m4_boot")
                if len({iv, m_v, dv}) == 3 and st.button("🚀 运行 Model 4 中介效应与路径图", key="btn_m4"):
                    res = pipeline.run_process_mediation(iv=iv, dv=dv, mediator=m_v, n_boot=int(n_boot))
                    _store_and_render_analysis("proc_out", f"PROCESS Model 4 中介模型 ({iv}→{m_v}→{dv})", res, pipeline, current_df, meta, chart_opts)
                _display_stored_output("proc_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["path_coefficients"])

            elif "Model 1" in proc_mode:
                c1, c2, c3 = st.columns(3)
                iv = c1.selectbox("自变量 (X)", cont_cols, index=def_x, format_func=_fmt_var, key="m1_x")
                w_v = c2.selectbox("调节变量 (W)", cont_cols, index=def_m, format_func=_fmt_var, key="m1_w")
                dv = c3.selectbox("因变量 (Y)", cont_cols, index=def_y, format_func=_fmt_var, key="m1_y")
                if len({iv, w_v, dv}) == 3 and st.button("🚀 运行 Model 1 调节效应与 J-N 区间图", key="btn_m1"):
                    res = pipeline.run_process_moderation(iv=iv, dv=dv, moderator=w_v)
                    _store_and_render_analysis("proc_out", f"PROCESS Model 1 调节模型 ({iv}×{w_v}→{dv})", res, pipeline, current_df, meta, chart_opts)
                _display_stored_output("proc_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["simple_slopes"])

            else:
                c1, c2, c3, c4, c5 = st.columns(5)
                m_num = c1.selectbox("模型号", [7, 14], format_func=lambda x: f"Model {x} ({'W 调节前半段 a' if x == 7 else 'W 调节后半段 b'})", key="mm_num")
                iv = c2.selectbox("自变量 (X)", cont_cols, index=def_x, format_func=_fmt_var, key="mm_x")
                m_v = c3.selectbox("中介变量 (M)", cont_cols, index=def_m, format_func=_fmt_var, key="mm_m")
                w_v = c4.selectbox("调节变量 (W)", [c for c in cont_cols if c not in (iv, m_v)] or cont_cols, format_func=_fmt_var, key="mm_w")
                dv = c5.selectbox("因变量 (Y)", cont_cols, index=def_y, format_func=_fmt_var, key="mm_y")
                if len({iv, m_v, w_v, dv}) == 4 and st.button("🚀 运行有调节的中介模型与路径图", key="btn_mm"):
                    res = pipeline.run_process_moderated_mediation(iv=iv, dv=dv, mediator=m_v, moderator=w_v, model_number=int(m_num), n_boot=1000)
                    _store_and_render_analysis("proc_out", f"PROCESS Model {m_num} 有调节的中介模型", res, pipeline, current_df, meta, chart_opts)
                _display_stored_output("proc_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["path_coefficients"])

    # ==========================================================
    # Tab 7: 高级多元与测量模型 (PCA / K-Means / CFA-SEM / Bootstrap)
    # ==========================================================
    with tab_adv:
        if tab_adv:
            st.markdown("### 🧠 高级多元统计与测量模型（PCA / K-Means 聚类 / CFA-SEM / Bootstrap）")
            adv_mode = st.radio(
                "选择高级分析方法",
                ["主成分分析 (PCA + 双标图)", "K-Means 聚类分析 (中心轮廓图)", "CFA / SEM 模型拟合与路径图", "Bootstrap 自助抽样分布"],
                horizontal=True,
                key="adv_mode_radio",
            )
            adv_cols = st.multiselect("选择分析变量", cont_cols, default=cont_cols[:5], format_func=_fmt_var, key="adv_vars")
            if "PCA" in adv_mode:
                n_comp = st.number_input("保留主成分数", min_value=1, max_value=max(1, len(adv_cols)), value=min(2, max(1, len(adv_cols))), key="pca_nc")
                if len(adv_cols) >= 2 and st.button("运行 PCA 与双标图", key="btn_pca"):
                    res = pipeline.run_pca(adv_cols, n_components=int(n_comp))
                    _store_and_render_analysis("adv_out", "主成分分析 (PCA)", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("adv_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["component_loadings", "variance_explained"])
            elif "K-Means" in adv_mode:
                n_clu = st.number_input("聚类簇数 (Clusters)", min_value=2, max_value=10, value=3, key="km_nc")
                if len(adv_cols) >= 2 and st.button("运行 K-Means 聚类与轮廓图", key="btn_km"):
                    res = pipeline.run_kmeans_cluster(adv_cols, n_clusters=int(n_clu))
                    _store_and_render_analysis("adv_out", "K-Means 聚类分析", res, pipeline, current_df, meta, chart_opts, auto_spss, custom_spss_path)
                _display_stored_output("adv_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["cluster_centers"])
            elif "CFA" in adv_mode:
                sem_default = [c for c in num_cols if c.startswith("anx_")][:5] or cont_cols[:4]
                sem_cols = st.multiselect("选择测量指标 (≥3)", num_cols, default=sem_default, format_func=_fmt_var, key="sem_vars")
                if len(sem_cols) >= 3 and st.button("评估 CFA/SEM 拟合度与绘制测量路径图", key="btn_sem"):
                    res = pipeline.run_sem_fit(sem_cols, n_factors=1)
                    _store_and_render_analysis("adv_out", "CFA / SEM 测量模型拟合评估", res, pipeline, current_df, meta, chart_opts)
                _display_stored_output("adv_out", current_df, meta, chart_opts, custom_spss_path, spss_available)
            else:
                n_it = st.number_input("Bootstrap 重抽样次数", min_value=200, max_value=5000, value=1000, step=200, key="boot_it")
                if adv_cols and st.button("运行 Bootstrap 模拟与抽样分布图", key="btn_boot"):
                    res = pipeline.run_bootstrap(adv_cols[:4], n_iterations=int(n_it))
                    _store_and_render_analysis("adv_out", "Bootstrap 自助抽样估计", res, pipeline, current_df, meta, chart_opts)
                _display_stored_output("adv_out", current_df, meta, chart_opts, custom_spss_path, spss_available, extra_tables=["bootstrap_estimates"])

    # ==========================================================
    # Tab 8: 独立 SPSS 图形构建器 (Chart Builder)
    # ==========================================================
    with tab_builder:
        if tab_builder:
            st.markdown("### 🎨 SPSS 图形构建器 (Interactive Chart Builder — 13 种模板自由出图)")
            st.caption("自由选择任意 X 轴、Y 轴与分层变量，实时按 SPSS 经典 / SPSS 27 / APA 7th 风格渲染，支持一键调用本机真 SPSS 27 内核直出 `.png` 与 `.spv`。")

            cb1, cb2, cb3, cb4 = st.columns([1.3, 1.0, 1.0, 1.0])
            t_keys = list(CHART_BUILDER_TEMPLATES.keys())
            sel_kind = cb1.selectbox("选择图表模板", t_keys, format_func=lambda k: CHART_BUILDER_TEMPLATES[k]["label"], key="cb_kind")
            x_var = cb2.selectbox("X 轴 / 主变量", all_cols, index=min(3, len(all_cols) - 1), format_func=_fmt_var, key="cb_x")
            y_options = ["(计数 / 无 Y 变量)"] + cont_cols
            y_def_idx = (cont_cols.index("anxiety") + 1) if "anxiety" in cont_cols else (1 if cont_cols else 0)
            y_sel = cb3.selectbox("Y 轴数值变量", y_options, index=y_def_idx, format_func=lambda v: v if v.startswith("(") else _fmt_var(v), key="cb_y")
            cl_options = ["(无分层变量)"] + cat_cols
            cl_sel = cb4.selectbox("分组 / 聚类分色变量", cl_options, format_func=lambda v: v if v.startswith("(") else _fmt_var(v), key="cb_cl")

            o1, o2, o3, o4, o5 = st.columns(5)
            agg_func = o1.selectbox("汇总统计量", ["mean", "median", "count"], format_func=lambda k: {"mean": "均值 (Mean)", "median": "中位数", "count": "频数"}[k], key="cb_agg")
            fit_method = o2.selectbox("散点拟合线", ["linear", "quadratic", "none"], format_func=lambda k: {"linear": "线性拟合", "quadratic": "二次曲线", "none": "无拟合线"}[k], key="cb_fit")
            c_title = o3.text_input("自定义图标题 (可选)", value="", key="cb_title")
            c_xlab = o4.text_input("自定义 X 轴标签", value="", key="cb_xl")
            c_ylab = o5.text_input("自定义 Y 轴标签", value="", key="cb_yl")

            custom_opts = ChartOptions(
                theme=chart_opts.theme,
                dpi=chart_opts.dpi,
                error_bar=chart_opts.error_bar,
                show_data_labels=chart_opts.show_data_labels,
                show_sig_stars=chart_opts.show_sig_stars,
                custom_title=c_title,
                custom_xlabel=c_xlab,
                custom_ylabel=c_ylab,
            )
            y_arg = None if y_sel.startswith("(") else y_sel
            cl_arg = None if cl_sel.startswith("(") else cl_sel

            if st.button("🎨 生成图表预览", key="btn_cb_render"):
                try:
                    art = build_custom_chart(
                        chart_kind=sel_kind,
                        df=current_df,
                        meta=meta,
                        x_var=x_var,
                        y_var=y_arg,
                        cluster_var=cl_arg,
                        agg_func=agg_func,
                        fit_method=fit_method,
                        options=custom_opts,
                    )
                    st.session_state["cb_last_chart"] = [art]
                except Exception as exc:
                    st.error(f"图表生成失败：{exc}")

            if st.session_state.get("cb_last_chart"):
                render_chart_gallery(
                    charts=st.session_state["cb_last_chart"],
                    df=current_df,
                    meta=meta,
                    key_prefix="chart_builder",
                    theme=chart_opts.theme,
                    custom_spss_path=custom_spss_path,
                    spss_available=spss_available,
                )

    # ==========================================================
    # Tab 9: APA 7th 出版级图文报告中心
    # ==========================================================
    with tab_apa:
        if tab_apa:
            st.markdown("### 📑 APA 第 7 版出版级学术报告中心（真·Word 三线表 + 自动嵌图）")
            history = pipeline.analysis_history
            total_figs = sum(len(item.get("charts") or []) for item in history)
            st.info(f"当前会话已累积 **{len(history)}** 个分析模块结果与 **{total_figs}** 张高清统计图表。")

            hc1, hc2 = st.columns([2, 1])
            with hc1:
                report_title = st.text_input("论文 / 报告主标题", value="心理学实验与问卷统计分析研究报告", key="rep_title")
                author_name = st.text_input("作者 / 课题组署名", value="心理学研究团队", key="rep_author")
            with hc2:
                st.write("")
                st.write("")
                if st.button("⚡ 若记录为空，自动运行一组核心分析用于报告", key="btn_auto_populate"):
                    if not history:
                        r1 = pipeline.run_descriptive("continuous", cont_cols[:3])
                        _store_and_render_analysis("auto_desc", "核心变量描述统计", r1, pipeline, current_df, meta, chart_opts)
                        if len(cont_cols) >= 3:
                            r2 = pipeline.run_correlation(cont_cols[:4], method="pearson")
                            _store_and_render_analysis("auto_corr", "变量相关矩阵分析", r2, pipeline, current_df, meta, chart_opts)
                        st.rerun()
                if history and st.button("🗑️ 清空当前报告累积记录", key="btn_clear_hist"):
                    pipeline.clear_history()
                    st.rerun()

            if history:
                with st.expander("📋 查看已纳入报告的分析章节清单", expanded=True):
                    for idx, item in enumerate(history, start=1):
                        st.write(f"**{idx}. {item['title']}** — 含 {len(item.get('charts') or [])} 张插图")

                docx_bytes = build_publication_docx(report_title, author_name, history, dataset_meta=meta)
                html_str = build_publication_html(report_title, author_name, history, dataset_meta=meta)
                md_str = build_publication_markdown(report_title, author_name, history, dataset_meta=meta)
                all_charts = [ch for item in history for ch in (item.get("charts") or [])]
                all_zip = package_charts_to_zip(all_charts) if all_charts else b""

                d1, d2, d3, d4 = st.columns(4)
                d1.download_button(
                    label="📄 下载真三线表图文 Word (.docx)",
                    data=docx_bytes,
                    file_name="APA_Publication_Report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
                d2.download_button(
                    label="🌐 下载图文网页报告 (.html)",
                    data=html_str.encode("utf-8"),
                    file_name="APA_Publication_Report.html",
                    mime="text/html",
                )
                d3.download_button(
                    label="📥 下载 Markdown (.md)",
                    data=md_str.encode("utf-8"),
                    file_name="APA_Publication_Report.md",
                    mime="text/markdown",
                )
                if all_zip:
                    d4.download_button(
                        label="📦 打包全部图表+语法 (.zip)",
                        data=all_zip,
                        file_name="APA_All_Figures_Bundle.zip",
                        mime="application/zip",
                    )

                with st.expander("👁️ 预览 Markdown 报告正文", expanded=False):
                    st.markdown(md_str)


try:
    run_app_gui()
except Exception:
    st.markdown(
        f"""
        <div style="background: rgba(239, 68, 68, 0.15); border: 1px solid #EF4444; border-radius: 12px; padding: 1.5rem; color: #F8FAFC;">
            <h3 style="color: #FCA5A5; margin-top: 0;">⚠️ 运行护航引擎已拦截未捕捉异常</h3>
            <pre style="background: #0F172A; color: #FCA5A5; padding: 1rem; border-radius: 8px; overflow-x: auto;">{traceback.format_exc()}</pre>
        </div>
        """,
        unsafe_allow_html=True,
    )
