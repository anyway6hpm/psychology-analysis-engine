"""面向傻瓜式智能导入器、全自动体检引擎与 Apple 风格本地桌面服务的端到端测试。"""

import base64
import io
import json
from pathlib import Path
import urllib.error
import urllib.request
import zipfile

from docx import Document
import numpy as np
import pandas as pd
import pytest

from app.web_server import AppSessionState, start_server_in_thread
from cleaning import compute_detected_scale_scores, smart_preprocess_dataframe
from pipeline import AnalysisPipeline
from pipeline.auto_pilot import (
    run_one_click_checkup,
    run_smart_compare,
    run_smart_mechanism,
    run_smart_relationship,
    run_smart_scale_check,
)


def _make_wenjuanxing_df() -> pd.DataFrame:
    """构造典型问卷星脏数据：含序号、耗时、IP、中文李克特文字、中文分组、空缺、反向题。"""
    rng = np.random.default_rng(7)
    n = 48
    agree_opts = ["非常不同意", "比较不同意", "一般", "比较同意", "非常同意"]
    conform_opts = ["A.完全不符合", "B.比较不符合", "C.一般", "D.比较符合", "E.完全符合"]

    latent = rng.normal(0, 1, size=n)
    def pick(opts, shift=0.0, rev=False):
        idx = np.clip(np.rint(2.0 + 0.9 * latent + shift + rng.normal(0, 0.55, size=n)), 0, 4).astype(int)
        if rev:
            idx = 4 - idx
        return [opts[i] for i in idx]

    df = pd.DataFrame(
        {
            "序号": np.arange(1, n + 1),
            "提交答卷时间": [f"2026/05/01 10:{i:02d}:00" for i in range(n)],
            "所用时间": [f"{120 + i}秒" for i in range(n)],
            "来自IP": [f"192.168.1.{i + 1}" for i in range(n)],
            "性别": rng.choice(["男", "女"], size=n),
            "分组": np.repeat(["对照组", "实验组"], n // 2),
            "stress_1": pick(agree_opts),
            "stress_2": pick(agree_opts),
            "stress_3": pick(agree_opts),
            "stress_4r": pick(agree_opts, rev=True),
            "mind_1": pick(conform_opts, shift=0.2),
            "mind_2": pick(conform_opts, shift=0.2),
            "mind_3": pick(conform_opts, shift=0.2),
            "睡眠分": np.round(np.clip(7.0 - 0.8 * latent + rng.normal(0, 0.6, size=n), 2, 10), 1),
        }
    )
    # 混入问卷星常见空缺和伪缺失字符
    df.loc[0, "stress_1"] = "(空)"
    df.loc[1, "睡眠分"] = np.nan
    df.loc[2, "性别"] = "跳过"
    return df


def test_smart_importer_wenjuanxing_auto_conversion() -> None:
    raw = _make_wenjuanxing_df()
    clean_df, meta, profile = smart_preprocess_dataframe(raw)

    assert "序号" in profile.skipped_columns
    assert "提交答卷时间" in profile.skipped_columns
    assert "所用时间" in profile.skipped_columns
    assert "来自IP" in profile.skipped_columns

    # 中文 5 点同意度与带 A./E. 前缀符合度均应转为 1..5 数值并保留中文值标签
    for col in ("stress_1", "stress_2", "stress_3", "stress_4r", "mind_1", "mind_2", "mind_3"):
        assert col in profile.converted_likert_columns
        assert pd.api.types.is_numeric_dtype(clean_df[col])
        assert col in meta.value_labels
        assert meta.display_val(col, 1) in ("非常不同意", "完全不符合")

    # 文本分类分组列应转为整数编码且图表显示原中文
    assert "性别" in profile.converted_categorical_columns
    assert "分组" in profile.converted_categorical_columns
    assert meta.display_val("性别", 1) == "男"
    assert meta.display_val("分组", 2) == "实验组"

    # 自动发现量表题组与反向题
    assert "stress" in profile.scale_groups
    assert "stress_4r" in profile.scale_groups["stress"]["reverse_items"]
    assert "mind" in profile.scale_groups

    # 自动反向计分合成维度均分列
    scored_df, scored_meta, created = compute_detected_scale_scores(clean_df, meta, profile.scale_groups)
    assert "stress_mean" in created
    assert "mind_mean" in created
    assert scored_df["stress_mean"].notna().sum() >= 45
    assert scored_meta.display_var("stress_mean") != "stress_mean"


def test_autopilot_and_all_smart_goals(tmp_path: Path) -> None:
    pipe = AnalysisPipeline(output_dir=tmp_path)
    df = pipe.load_demo_data()
    clean_df, clean_meta, profile = smart_preprocess_dataframe(df, pipe.dataset_meta)
    pipe._data = clean_df
    pipe.dataset_meta = clean_meta

    cards = run_one_click_checkup(pipe, profile)
    assert len(cards) >= 5
    assert len(pipe.analysis_history) >= 5
    for c in cards:
        assert c.headline_zh
        assert len(c.charts) >= 1

    # 2组 / 3组 / 配对 / 双因素 / 卡方
    c_2g = run_smart_compare(pipe, dv="anxiety", group_var="gender")
    assert c_2g.charts and c_2g.apa_sentence
    c_paired = run_smart_compare(pipe, dv="pre_score", paired_var="post_score")
    assert c_paired.charts and "前后" in c_paired.headline_zh or "前" in c_paired.title
    c_2w = run_smart_compare(pipe, dv="anxiety", group_var="group", factor_b="stress_condition")
    assert c_2w.charts and "交互" in c_2w.headline_zh
    c_chi = run_smart_compare(pipe, dv="clinical_risk", group_var="group", force_method="chisquare")
    assert c_chi.charts

    # 相关 / 线性回归 / Logistic 回归
    c_corr = run_smart_relationship(pipe, variables=["stress", "mindfulness", "anxiety"], mode="correlation")
    assert len(c_corr.charts) >= 1
    c_lin = run_smart_relationship(pipe, variables=["stress", "mindfulness"], target_y="anxiety", mode="regression")
    assert len(c_lin.charts) >= 1
    c_log = run_smart_relationship(pipe, variables=["anxiety", "depression"], target_y="clinical_risk", mode="regression")
    assert len(c_log.charts) >= 1

    # 问卷量表体检（含反向题 + EFA + Harman）
    scale_cards = run_smart_scale_check(
        pipe,
        items=["anx_1", "anx_2", "anx_3", "anx_4", "anx_5r"],
        reverse_items=["anx_5r"],
        scale_name="焦虑量表",
    )
    assert len(scale_cards) >= 2
    assert any("Cronbach" in sc.headline_zh for sc in scale_cards)

    # 作用机制（中介 + 调节 + Model 7）
    c_m4 = run_smart_mechanism(pipe, x_var="stress", mediator="mindfulness", y_var="anxiety", model_kind="mediation", n_boot=300)
    assert c_m4.charts
    c_m1 = run_smart_mechanism(pipe, x_var="stress", moderator="mindfulness", y_var="anxiety", model_kind="moderation")
    assert len(c_m1.charts) >= 2
    c_m7 = run_smart_mechanism(pipe, x_var="stress", mediator="mindfulness", moderator="sleep_quality", y_var="anxiety", model_kind="model7", n_boot=250)
    assert c_m7.charts


def _http_json(url: str, body=None):
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=40) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_apple_web_server_full_http_roundtrip(tmp_path: Path) -> None:
    state = AppSessionState(output_dir=tmp_path / "work")
    server, _, port, _ = start_server_in_thread(host="127.0.0.1", port=0, state=state)
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. 静态资源与健康检查
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert "心理学分析引擎" in r.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/apple-style.css") as r:
            assert r.status == 200
        with urllib.request.urlopen(f"{base}/app.js") as r:
            assert r.status == 200

        code, health = _http_json(f"{base}/api/health")
        assert code == 200 and health["ok"] is True

        # 2. 上传问卷星中文脏 CSV 并验证自动体检 + 一键出图
        wjx_csv = _make_wenjuanxing_df().to_csv(index=False).encode("utf-8-sig")
        code, up_res = _http_json(
            f"{base}/api/upload",
            {
                "filename": "问卷星原始导出版.csv",
                "content_b64": base64.b64encode(wjx_csv).decode("ascii"),
                "auto_compute_scales": True,
            },
        )
        assert code == 200 and up_res["has_data"] is True
        assert up_res["profile"]["n_rows"] == 48
        assert len(up_res["profile"]["converted_likert_columns"]) >= 7

        code, wjx_auto = _http_json(f"{base}/api/autopilot", {})
        assert code == 200 and len(wjx_auto["cards"]) >= 3

        # 3. 切换内置示范数据，跑通全部目标接口 + 图形构建器 + 专业模式
        code, demo = _http_json(f"{base}/api/load_demo", {})
        assert code == 200 and demo["profile"]["n_rows"] == 180

        code, auto_res = _http_json(f"{base}/api/autopilot", {})
        assert code == 200 and len(auto_res["cards"]) >= 5
        first_chart = auto_res["cards"][0]["charts"][0]

        # 图表 PNG / PDF / SVG / SPS 下载
        for suffix, magic in [("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<"), ("sps", b"*")]:
            with urllib.request.urlopen(f"{base}/api/chart/{first_chart['uid']}/{suffix}") as r:
                blob = r.read()
                assert r.status == 200 and len(blob) > 20
                if suffix in ("png", "pdf"):
                    assert blob.startswith(magic)

        # 自定义图形构建器
        code, custom_res = _http_json(
            f"{base}/api/chart/custom",
            {"chart_kind": "bar_clustered", "x_var": "group", "y_var": "anxiety", "cluster_var": "stress_condition"},
        )
        assert code == 200 and custom_res["chart"]["uid"].startswith("ch_")

        # 专业模式任务
        code, pro_res = _http_json(
            f"{base}/api/pro/run",
            {"task": "ancova", "dv": "post_score", "group_var": "group", "covariates": ["pre_score"]},
        )
        assert code == 200 and len(pro_res["cards"]) == 1

        # 4. 一键保存到指定文件夹（关闭自动弹资源管理器）并验证 .docx & 图表目录
        export_parent = tmp_path / "exports"
        export_parent.mkdir()
        code, save_res = _http_json(
            f"{base}/api/export/save_all",
            {"parent_dir": str(export_parent), "report_title": "自动化验证报告", "open_folder": False},
        )
        assert code == 200 and save_res["ok"] is True
        out_folder = Path(save_res["folder"])
        docx_path = out_folder / "心理学统计分析报告_APA7.docx"
        assert docx_path.exists()
        doc = Document(str(docx_path))
        assert len(doc.tables) >= 3
        assert len(list((out_folder / "figures_png").glob("*.png"))) >= 5
        assert len(list((out_folder / "spss_syntax").glob("*.sps"))) >= 5
        assert (out_folder / "分析数据_含中文标签.sav").exists()

        # 5. 直接流式下载 ZIP / DOCX
        with urllib.request.urlopen(f"{base}/api/export/download/zip") as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
            assert any(name.endswith(".png") for name in zf.namelist())

        # 6. 非法输入返回友好中文错误而非崩溃堆栈
        bad_req = urllib.request.Request(
            f"{base}/api/goal/compare",
            data=json.dumps({"dv": "non_existent_col", "group_var": "group"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400
        err_payload = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_payload["ok"] is False
        assert "Traceback" not in err_payload["message_zh"]
    finally:
        server.shutdown()
        server.server_close()


def test_apple_css_wcag_contrast_pairs() -> None:
    """验证 Apple 风格浅色与深色模式全部核心文字配色达到 >= 4.5:1 WCAG AA 对比度。"""
    def blend(fg_rgba, bg_rgb):
        r, g, b, a = fg_rgba
        br, bg, bb = bg_rgb
        return (a * r + (1 - a) * br, a * g + (1 - a) * bg, a * b + (1 - a) * bb)

    def luminance(rgb):
        vals = []
        for ch in rgb:
            c = ch / 255.0
            vals.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

    def ratio(fg_rgba, bg_rgb):
        l1 = luminance(blend(fg_rgba, bg_rgb))
        l2 = luminance(bg_rgb)
        hi, lo = max(l1, l2), min(l1, l2)
        return (hi + 0.05) / (lo + 0.05)

    # Light mode pairs
    white = (255, 255, 255)
    grouped_l = (242, 242, 247)
    assert ratio((0, 0, 0, 1.0), white) >= 4.5
    assert ratio((60, 60, 67, 0.73), white) >= 4.5
    assert ratio((60, 60, 67, 0.73), grouped_l) >= 4.5
    assert ratio((255, 255, 255, 1.0), (0, 113, 236)) >= 4.5      # white on --accent-fill
    assert ratio((0, 98, 206, 1.0), white) >= 4.5                 # --accent-text on white
    assert ratio((20, 122, 50, 1.0), (226, 247, 232)) >= 4.5      # --green-text on --green-soft
    assert ratio((153, 82, 0, 1.0), (255, 240, 219)) >= 4.5       # --orange-text on --orange-soft

    # Dark mode pairs
    cell_d = (28, 28, 30)
    black = (0, 0, 0)
    assert ratio((255, 255, 255, 1.0), cell_d) >= 4.5
    assert ratio((235, 235, 245, 0.68), cell_d) >= 4.5
    assert ratio((235, 235, 245, 0.68), black) >= 4.5
    assert ratio((255, 255, 255, 1.0), (9, 116, 223)) >= 4.5      # white on dark --accent-fill
    assert ratio((77, 163, 255, 1.0), cell_d) >= 4.5              # dark --accent-text on cell
    assert ratio((94, 227, 132, 1.0), cell_d) >= 4.5              # dark --green-text on cell
    assert ratio((255, 179, 64, 1.0), cell_d) >= 4.5              # dark --orange-text on cell
