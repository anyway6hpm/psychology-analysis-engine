"""Streamlit 图表画廊、双引擎真 SPSS 27 直出交互组件与结果持久化辅助器。"""

from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

from analysis.dataset_meta import DatasetMetadata
from visualization import (
    ChartArtifact,
    package_charts_to_zip,
    run_real_spss_charts,
)


def safe_st_image(img_bytes: bytes, caption: str = "") -> None:
    """兼容 Streamlit 1.68+ (width='stretch') 与旧版 (use_container_width=True) 的无警告图片容器。"""
    try:
        st.image(img_bytes, caption=caption, width="stretch")
    except TypeError:
        try:
            st.image(img_bytes, caption=caption, use_container_width=True)
        except TypeError:
            st.image(img_bytes, caption=caption)


def render_chart_gallery(
    charts: List[ChartArtifact],
    df: pd.DataFrame,
    meta: DatasetMetadata,
    key_prefix: str,
    theme: str = "spss_classic",
    custom_spss_path: str = "",
    spss_available: bool = False,
) -> None:
    """渲染高分辨率统计图表画廊，支持 PNG/PDF/SVG/.sps/.spv 导出及一键联动真 SPSS 27 直出。"""
    if not charts:
        return

    st.markdown("---")
    hdr_col, zip_col = st.columns([3, 1.3])
    with hdr_col:
        st.markdown(f"#### 🖼️ SPSS 原生 & 出版级统计图表（共 {len(charts)} 张）")
    with zip_col:
        # 合并已生成的真 SPSS 图表到打包中
        for idx, ch in enumerate(charts):
            cached = st.session_state.get(f"spss_native_{key_prefix}_{idx}")
            if isinstance(cached, dict) and cached.get("png"):
                ch.native_spss_png_bytes = cached["png"]
                ch.native_spv_bytes = cached.get("spv")
        zip_bytes = package_charts_to_zip(charts)
        st.download_button(
            label="📦 打包全部图表+语法 (.zip)",
            data=zip_bytes,
            file_name=f"{key_prefix}_charts_bundle.zip",
            mime="application/zip",
            key=f"zip_{key_prefix}",
        )

    for idx, ch in enumerate(charts):
        cache_key = f"spss_native_{key_prefix}_{idx}"
        cached_native = st.session_state.get(cache_key)
        if isinstance(cached_native, dict) and cached_native.get("png"):
            ch.native_spss_png_bytes = cached_native["png"]
            ch.native_spv_bytes = cached_native.get("spv")

        with st.container():
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(56,189,248,0.28);
                            border-radius: 12px; padding: 0.9rem 1.1rem; margin-bottom: 1rem;">
                    <div style="font-weight:700; color:#38BDF8; font-size:1.02rem;">Figure {idx + 1}: {ch.title}</div>
                    <div style="color:#94A3B8; font-size:0.85rem; margin-top:2px;">{ch.caption_apa}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if ch.native_spss_png_bytes:
                c_left, c_right = st.columns(2)
                with c_left:
                    st.caption("🎨 Python 1:1 复刻 / APA 出版级渲染")
                    safe_st_image(ch.png_bytes, caption=ch.note_apa)
                with c_right:
                    st.caption("🏛️ 本机真 IBM SPSS Statistics 27 原生直出")
                    safe_st_image(ch.native_spss_png_bytes, caption="由本机 IBM SPSS 27 SpssClient 后台渲染导出")
            else:
                safe_st_image(ch.png_bytes, caption=ch.note_apa)

            # 导出与双引擎直出工具栏
            b_cols = st.columns([1, 1, 1, 1.1, 1.5])
            stem = f"{key_prefix}_{idx + 1}_{ch.chart_id}".replace(" ", "_")
            with b_cols[0]:
                st.download_button(
                    label="📥 PNG",
                    data=ch.png_bytes,
                    file_name=f"{stem}.png",
                    mime="image/png",
                    key=f"dl_png_{key_prefix}_{idx}",
                )
            with b_cols[1]:
                st.download_button(
                    label="📐 PDF",
                    data=ch.pdf_bytes,
                    file_name=f"{stem}.pdf",
                    mime="application/pdf",
                    key=f"dl_pdf_{key_prefix}_{idx}",
                )
            with b_cols[2]:
                st.download_button(
                    label="✒️ SVG",
                    data=ch.svg_bytes,
                    file_name=f"{stem}.svg",
                    mime="image/svg+xml",
                    key=f"dl_svg_{key_prefix}_{idx}",
                )
            with b_cols[3]:
                st.download_button(
                    label="📜 .sps",
                    data=ch.spss_syntax.encode("utf-8"),
                    file_name=f"{stem}.sps",
                    mime="text/plain",
                    key=f"dl_sps_{key_prefix}_{idx}",
                )
            with b_cols[4]:
                can_run_spss = spss_available and ("PROCESS y=" not in ch.spss_syntax) and ("* Amos" not in ch.spss_syntax)
                if can_run_spss:
                    if st.button("🏛️ 真 SPSS 27 直出", key=f"btn_spss_{key_prefix}_{idx}"):
                        with st.spinner("正在后台静默唤醒 IBM SPSS Statistics 27 引擎渲染原生图表..."):
                            spss_res = run_real_spss_charts(
                                df=df,
                                meta=meta,
                                spss_chart_commands=ch.spss_syntax,
                                theme=theme,
                                custom_spss_path=custom_spss_path or None,
                            )
                        if spss_res["success"] and spss_res["png_bytes_list"]:
                            # 若单次语法输出多张图，取最匹配或首张并保留全部
                            st.session_state[cache_key] = {
                                "png": spss_res["png_bytes_list"][0],
                                "all_pngs": spss_res["png_bytes_list"],
                                "spv": spss_res.get("spv_bytes"),
                            }
                            st.rerun()
                        else:
                            st.warning(spss_res.get("error") or "SPSS 27 未返回图像。")
                else:
                    st.caption("纯 Python 独立引擎渲染")

            if ch.native_spss_png_bytes or ch.native_spv_bytes:
                n_cols = st.columns([1.4, 1.4, 2.2])
                if ch.native_spss_png_bytes:
                    with n_cols[0]:
                        st.download_button(
                            label="📥 下载真 SPSS 原生 PNG",
                            data=ch.native_spss_png_bytes,
                            file_name=f"{stem}_spss27_native.png",
                            mime="image/png",
                            key=f"dl_spss_png_{key_prefix}_{idx}",
                        )
                if ch.native_spv_bytes:
                    with n_cols[1]:
                        st.download_button(
                            label="📊 下载 SPSS 输出文档 (.spv)",
                            data=ch.native_spv_bytes,
                            file_name=f"{stem}.spv",
                            mime="application/octet-stream",
                            key=f"dl_spss_spv_{key_prefix}_{idx}",
                        )

            with st.expander(f"📜 查看对应 IBM SPSS 语法 (.sps) — {ch.title}", expanded=False):
                st.code(ch.spss_syntax, language="sql")
