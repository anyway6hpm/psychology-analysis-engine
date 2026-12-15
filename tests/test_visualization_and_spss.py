"""双引擎 SPSS 原生出图、.sav 元数据读写、扩展统计方法与 Word 三线表嵌图测试。"""

import io
import zipfile
from pathlib import Path

import pytest

from analysis import DatasetMetadata, generate_psychology_demo_dataset
from app import read_data_with_metadata, write_sav_with_metadata
from pipeline import AnalysisPipeline
from reports import build_publication_docx, build_publication_html, build_publication_markdown
from visualization import (
    CHART_BUILDER_TEMPLATES,
    THEMES,
    ChartOptions,
    build_custom_chart,
    detect_local_spss,
    generate_charts_for_result,
    package_charts_to_zip,
    run_real_spss_charts,
)


@pytest.fixture(scope="module")
def demo_bundle():
    return generate_psychology_demo_dataset(seed=2026)


def test_sav_roundtrip_with_chinese_labels(tmp_path: Path, demo_bundle) -> None:
    df, meta = demo_bundle
    sav_path = tmp_path / "demo_chinese.sav"
    write_sav_with_metadata(df, sav_path, meta)
    assert sav_path.exists()

    df_back, meta_back = read_data_with_metadata(sav_path)
    assert df_back.shape == df.shape
    assert meta_back.variable_labels.get("anxiety") == "状态焦虑得分"
    assert meta_back.value_labels.get("gender", {}).get("1") == "男"
    assert meta_back.value_labels.get("group", {}).get("2") == "正念训练组"
    assert meta_back.display_val("group", 2.0) == "正念训练组"


def test_extended_statistical_methods(demo_bundle) -> None:
    df, _ = demo_bundle
    pipe = AnalysisPipeline()
    pipe._data = df.copy()

    # 1. Two-Way ANOVA
    res_2w = pipe.run_anova_twoway("anxiety", "group", "stress_condition")
    s_2w = res_2w.get_table("summary")
    assert len(s_2w) == 4
    assert "cell_means" in res_2w._tables
    assert "simple_effects" in res_2w._tables

    # 2. Crosstab Chi-Square
    res_chi = pipe.run_crosstab_chisquare("gender", "clinical_risk")
    assert "contingency_table" in res_chi._tables
    assert res_chi.summary_table.loc[0, "N"] == len(df)

    # 3. Harman CMB & Horn Parallel Analysis
    items = ["anx_1", "anx_2", "anx_3", "anx_4", "anx_5r", "mind_1", "mind_2", "mind_3"]
    res_cmb = pipe.run_harman_cmb(items)
    assert "First Factor Variance (%)" in res_cmb.summary_table.columns
    res_efa = pipe.run_validity(items, n_factors=2)
    assert "Random Eigenvalue (95%)" in res_efa.get_table("scree_plot_data").columns

    # 4. PROCESS Model 1 with Johnson-Neyman
    res_m1 = pipe.run_process_moderation(iv="stress", dv="anxiety", moderator="mindfulness")
    assert "jn_curve" in res_m1._tables
    assert "jn_roots" in res_m1.to_dict()["metadata"]

    # 5. PROCESS Model 7 & 14
    res_m7 = pipe.run_process_moderated_mediation(
        iv="stress", dv="anxiety", mediator="mindfulness", moderator="sleep_quality", model_number=7, n_boot=300
    )
    assert res_m7.analysis_type == "process_moderated_mediation"
    assert "conditional_indirect_curve" in res_m7._tables

    res_m14 = pipe.run_process_moderated_mediation(
        iv="stress", dv="anxiety", mediator="mindfulness", moderator="sleep_quality", model_number=14, n_boot=300
    )
    assert res_m14.to_dict()["metadata"]["model_number"] == 14


def test_all_charts_and_themes_render_cleanly(demo_bundle) -> None:
    df, meta = demo_bundle
    pipe = AnalysisPipeline()
    pipe._data = df.copy()
    pipe.dataset_meta = meta

    results = [
        pipe.run_descriptive("continuous", ["anxiety"]),
        pipe.run_descriptive("categorical", ["group"]),
        pipe.run_descriptive("likert", ["anx_1", "anx_2", "anx_3"]),
        pipe.run_reliability(["anx_1", "anx_2", "anx_3", "anx_4", "anx_5r"], reverse_items=["anx_5r"]),
        pipe.run_validity(["anx_1", "anx_2", "anx_3", "mind_1", "mind_2", "mind_3"], n_factors=2),
        pipe.run_harman_cmb(["anx_1", "anx_2", "anx_3", "mind_1", "mind_2", "mind_3"]),
        pipe.run_inferential_statistics("ttest_independent", dependent_var="anxiety", group_var="gender"),
        pipe.run_inferential_statistics("ttest_paired", dependent_var="pre_score", paired_var="post_score"),
        pipe.run_inferential_statistics("anova_oneway", dependent_var="anxiety", group_var="group"),
        pipe.run_anova_twoway("anxiety", "group", "stress_condition"),
        pipe.run_inferential_statistics("ancova", dependent_var="anxiety", group_var="group", covariates=["stress"]),
        pipe.run_crosstab_chisquare("gender", "clinical_risk"),
        pipe.run_correlation(["stress", "mindfulness", "anxiety", "depression"]),
        pipe.run_linear_regression("anxiety", ["stress", "mindfulness"]),
        pipe.run_logistic_regression("clinical_risk", ["anxiety", "depression"]),
        pipe.run_process_mediation("stress", "anxiety", "mindfulness", n_boot=300),
        pipe.run_process_moderation("stress", "anxiety", "mindfulness"),
        pipe.run_process_moderated_mediation("stress", "anxiety", "mindfulness", "sleep_quality", model_number=7, n_boot=250),
        pipe.run_pca(["stress", "mindfulness", "anxiety", "depression"], n_components=2),
        pipe.run_kmeans_cluster(["stress", "mindfulness", "anxiety"], n_clusters=3),
        pipe.run_sem_fit(["anx_1", "anx_2", "anx_3", "anx_4"], n_factors=1),
        pipe.run_bootstrap(["anxiety"], n_iterations=200),
    ]

    for theme_key in THEMES.keys():
        opts = ChartOptions(theme=theme_key, dpi=150, show_data_labels=True)
        total_charts = 0
        for res in results:
            arts = generate_charts_for_result(res, df, meta=meta, options=opts)
            assert len(arts) >= 1
            for art in arts:
                assert art.png_bytes.startswith(b"\x89PNG")
                assert art.pdf_bytes.startswith(b"%PDF")
                assert b"<svg" in art.svg_bytes
                assert len(art.spss_syntax.strip()) > 0
                total_charts += 1
        assert total_charts >= 25


def test_chart_builder_all_templates_and_zip(demo_bundle) -> None:
    df, meta = demo_bundle
    opts = ChartOptions(theme="spss_modern", dpi=150)
    built = []
    for kind in CHART_BUILDER_TEMPLATES.keys():
        art = build_custom_chart(
            chart_kind=kind,
            df=df,
            meta=meta,
            x_var="stress" if kind in ("histogram", "scatter_simple", "scatter_grouped", "splom") else "group",
            y_var="anxiety",
            cluster_var="stress_condition",
            options=opts,
        )
        assert art.png_bytes.startswith(b"\x89PNG")
        built.append(art)

    zip_bytes = package_charts_to_zip(built)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert any(n.startswith("figures_png/") and n.endswith(".png") for n in names)
        assert any(n.startswith("figures_pdf/") and n.endswith(".pdf") for n in names)
        assert any(n.startswith("spss_syntax/") and n.endswith(".sps") for n in names)


def test_publication_docx_and_html_with_embedded_figures(demo_bundle) -> None:
    df, meta = demo_bundle
    pipe = AnalysisPipeline()
    pipe._data = df.copy()
    pipe.dataset_meta = meta

    r1 = pipe.run_anova_twoway("anxiety", "group", "stress_condition")
    c1 = generate_charts_for_result(r1, df, meta=meta, options=ChartOptions(theme="apa_color", dpi=150))
    r2 = pipe.run_process_mediation("stress", "anxiety", "mindfulness", n_boot=300)
    c2 = generate_charts_for_result(r2, df, meta=meta, options=ChartOptions(theme="apa_color", dpi=150))

    history = [
        {"title": "双因素方差分析", "result": r1, "charts": c1, "interpretation": "交互效应显著。"},
        {"title": "中介效应检验", "result": r2, "charts": c2, "interpretation": r2.interpretation},
    ]
    docx_bytes = build_publication_docx("测试APA报告", "心理学团队", history, dataset_meta=meta)
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        names = zf.namelist()
        assert "word/document.xml" in names
        assert any(n.startswith("word/media/image") for n in names)
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert "w:tblBorders" in doc_xml
        assert "Figure 1" in doc_xml

    html_out = build_publication_html("测试APA报告", "心理学团队", history, dataset_meta=meta)
    assert "data:image/png;base64," in html_out
    assert '<table class="apa-table">' in html_out

    md_out = build_publication_markdown("测试APA报告", "心理学团队", history, dataset_meta=meta)
    assert "Table 1" in md_out


def test_local_real_spss27_integration_if_installed(demo_bundle) -> None:
    info = detect_local_spss()
    if info is None:
        pytest.skip("本机未检测到 IBM SPSS Statistics 集成环境，跳过真 SPSS 内核联调测试。")

    df, meta = demo_bundle
    res = run_real_spss_charts(
        df=df,
        meta=meta,
        spss_chart_commands="FREQUENCIES VARIABLES=anxiety /FORMAT=NOTABLE /HISTOGRAM NORMAL /ORDER=ANALYSIS.",
        theme="spss_classic",
        timeout=90,
    )
    assert res["success"] is True, res.get("error")
    assert len(res["png_bytes_list"]) >= 1
    assert res["png_bytes_list"][0].startswith(b"\x89PNG")
    assert res["spv_bytes"] is not None and len(res["spv_bytes"]) > 500
