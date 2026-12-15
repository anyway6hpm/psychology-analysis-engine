"""APA 报告格式、导出、异常和 AnalysisResult 对接测试。"""

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from analysis import (
    AnalysisResult,
    describe_categorical,
    describe_continuous,
    describe_likert,
)
from reports import (
    APAReport,
    APAReportConfig,
    APAReportEngine,
    APATable,
    ReportConfigurationError,
    ReportDataError,
    ReportExportError,
    UnsupportedReportTypeError,
    generate_apa_report,
)
from reports.formatters import format_ci, format_number, format_percentage
from reports.renderers import HTMLRenderer, MarkdownRenderer


@pytest.fixture
def descriptive_data() -> pd.DataFrame:
    """创建覆盖三类报告的示例数据。"""
    return pd.DataFrame(
        {
            "age": [18.0, 19.0, 20.0, 21.0, 22.0],
            "group": ["A", "A", "B", "B", None],
            "q1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "q2": [2.0, 3.0, 4.0, 5.0, 1.0],
            "q3": [3.0, 4.0, None, 1.0, 2.0],
        }
    )


def test_number_formatting() -> None:
    """验证小数位、负零、缺失和无穷值格式化。"""
    assert format_number(1.234, 2) == "1.23"
    assert format_number(-0.001, 2) == "0.00"
    assert format_number(float("nan"), 2) == "—"
    assert format_number(float("inf"), 2) == "—"
    assert format_number(None, 2) == "—"


def test_ci_and_percentage_formatting() -> None:
    """验证置信区间和百分比遵循约定格式。"""
    assert format_ci(1.234, 2.345, 2) == "[1.23, 2.35]"
    assert format_ci(None, 2.0, 2) == "—"
    assert format_percentage(33.333, 1) == "33.3%"


@pytest.mark.parametrize("decimals", [-1, 7, True, 1.5])
def test_invalid_decimals_are_rejected(decimals: Any) -> None:
    """验证非法小数位参数被拒绝。"""
    with pytest.raises(ReportConfigurationError):
        format_number(1.0, decimals)


def test_non_numeric_value_is_rejected() -> None:
    """验证无法转换的数值产生报告数据异常。"""
    with pytest.raises(ReportDataError):
        format_number("not-number")


def test_continuous_apa_report(descriptive_data: pd.DataFrame) -> None:
    """验证连续变量报告包含 APA 字段、注释和叙述。"""
    result = describe_continuous(descriptive_data, ["age"])

    report = generate_apa_report(result)

    assert report.analysis_type == "continuous_descriptive"
    assert report.tables[0].columns == [
        "Variable",
        "[[N]]",
        "[[M]]",
        "[[SD]]",
        "95% CI",
        "Min",
        "Max",
    ]
    assert report.tables[0].rows[0][0] == "age"
    assert "[[M]]" in report.narrative[0]


def test_categorical_apa_report(descriptive_data: pd.DataFrame) -> None:
    """验证分类报告包含频数、百分比和最高频类别叙述。"""
    result = describe_categorical(descriptive_data, ["group"])

    report = APAReportEngine().build(result)

    assert report.tables[0].columns == ["Variable", "Category", "[[N]]", "%"]
    assert report.tables[0].rows[0] == ["group", "A", "2", "40.0"]
    assert report.tables[0].rows[1][0] == ""
    assert report.tables[0].rows[-1] == ["", "Total", "5", "100.0"]
    assert "频数最高" in report.narrative[0]
    assert report.tables[0].note == "[[N]] = frequency."


def test_categorical_value_labels_are_rendered(
    descriptive_data: pd.DataFrame,
) -> None:
    """验证编码类别显示为研究者提供的标签并写入表注。"""
    data = descriptive_data.assign(gender=[1, 2, 1, 2, 1])
    result = describe_categorical(data, ["gender"])
    config = APAReportConfig(
        category_labels={"gender": {1: "Male", 2: "Female"}}
    )

    report = generate_apa_report(result, config=config)

    assert [row[1] for row in report.tables[0].rows] == [
        "Male",
        "Female",
        "Total",
    ]
    assert report.tables[0].note == (
        "[[N]] = frequency. 1 = Male, 2 = Female."
    )


def test_binary_numeric_categories_require_complete_labels() -> None:
    """验证二元数字编码缺少完整映射时拒绝生成正式报告。"""
    data = pd.DataFrame({"gender": [1, 2, 1, 2]})
    result = describe_categorical(data, ["gender"])

    with pytest.raises(ReportDataError):
        generate_apa_report(result)
    with pytest.raises(ReportDataError):
        generate_apa_report(
            result,
            config=APAReportConfig(
                category_labels={"gender": {1: "Male"}}
            ),
        )


def test_rounding_note_is_only_added_when_needed() -> None:
    """验证百分比显示合计不为 100 时才添加舍入说明。"""
    data = pd.DataFrame({"group": ["A", "B", "C"]})

    report = generate_apa_report(describe_categorical(data, ["group"]))

    assert "Percentages may not sum to 100" in report.tables[0].note


def test_numeric_categories_are_sorted_naturally() -> None:
    """验证数值类别升序、缺失最后，并添加合计行。"""
    data = pd.DataFrame(
        {"age": [10, 12, 9, 11, 13, 8, 10, None]}
    )

    report = generate_apa_report(describe_categorical(data, ["age"]))
    rows = report.tables[0].rows

    assert [row[1] for row in rows] == [
        "8",
        "9",
        "10",
        "11",
        "12",
        "13",
        "<缺失>",
        "Total",
    ]
    assert rows[-1] == ["", "Total", "8", "100.0"]


def test_likert_apa_report(descriptive_data: pd.DataFrame) -> None:
    """验证 Likert 报告包含题目行、总分行和缺失数。"""
    result = describe_likert(descriptive_data, ["q1", "q2", "q3"])

    report = generate_apa_report(result)

    assert len(report.tables[0].rows) == 4
    assert report.tables[0].rows[-1][0] == "Scale"
    assert report.tables[0].rows[-1][1] == "Total Score"
    assert "量表总分" in report.narrative[0]


def test_custom_config_and_title(descriptive_data: pd.DataFrame) -> None:
    """验证自定义小数位、标题、表号和关闭叙述。"""
    config = APAReportConfig(decimals=3, include_narrative=False)
    result = describe_continuous(descriptive_data, ["age"])

    report = APAReportEngine(config).build(result, "自定义标题", 3)

    assert report.title == "自定义标题"
    assert report.tables[0].number == 3
    assert report.tables[0].rows[0][2] == "20.000"
    assert report.narrative == []


def test_markdown_renderer(descriptive_data: pd.DataFrame) -> None:
    """验证 Markdown 包含表号、斜体符号、注释和结果段落。"""
    report = generate_apa_report(
        describe_continuous(descriptive_data, ["age"])
    )

    markdown = report.to_markdown()

    assert "**Table 1**" in markdown
    assert "*M*" in markdown
    assert "*Note.*" in markdown
    assert "## Results" in markdown


def test_html_renderer_and_escaping() -> None:
    """验证 HTML 使用三线表 CSS、语义标签并转义用户文本。"""
    result = AnalysisResult(
        "categorical_descriptive",
        {
            "summary": pd.DataFrame(
                {
                    "Variable": ["group<script>"],
                    "Category": ["A&B"],
                    "Count": [2],
                    "Percentage": [100.0],
                }
            )
        },
        {},
    )

    content = generate_apa_report(result).to_html()

    assert "<!DOCTYPE html>" in content
    assert "border-top: 2px solid" in content
    assert "border-bottom: 2px solid" in content
    assert "<thead>" in content
    assert "group&lt;script&gt;" in content
    assert "A&amp;B" in content
    assert "group<script>" not in content


@pytest.mark.parametrize("suffix", ["md", "html"])
def test_report_export(
    tmp_path: Path, descriptive_data: pd.DataFrame, suffix: str
) -> None:
    """验证 APAReport 能导出 Markdown 和 HTML。"""
    report = generate_apa_report(
        describe_continuous(descriptive_data, ["age"])
    )
    path = tmp_path / ("report." + suffix)

    returned = report.export(path)

    assert returned == path
    assert path.exists()
    assert path.stat().st_size > 0


def test_analysis_result_report_integration(
    tmp_path: Path, descriptive_data: pd.DataFrame
) -> None:
    """验证 AnalysisResult 的 APA 方法和 HTML 导出分支。"""
    result = describe_continuous(descriptive_data, ["age"])
    html_path = tmp_path / "report.html"

    assert "**Table 1**" in result.to_apa_markdown()
    assert "<!DOCTYPE html>" in result.to_apa_html()
    assert result.export_report(tmp_path / "report.md").exists()
    assert result.export(html_path) == html_path
    assert "apa-table" in html_path.read_text(encoding="utf-8")


def test_existing_markdown_behavior_is_preserved() -> None:
    """验证通用 to_markdown 仍输出原来的纯表格。"""
    result = AnalysisResult(
        "test", {"summary": pd.DataFrame({"value": [1]})}, {}
    )

    markdown = result.to_markdown()

    assert markdown.startswith("| value |")
    assert "Table 1" not in markdown


def test_unsupported_analysis_type() -> None:
    """验证不支持的分析类型给出明确异常。"""
    result = AnalysisResult(
        "unsupported_type_xyz", {"summary": pd.DataFrame({"x": [1]})}, {}
    )

    with pytest.raises(UnsupportedReportTypeError):
        generate_apa_report(result)



def test_missing_required_columns() -> None:
    """验证报告适配器拒绝字段不完整的分析结果。"""
    result = AnalysisResult(
        "continuous_descriptive",
        {"summary": pd.DataFrame({"Variable": ["age"]})},
        {},
    )

    with pytest.raises(ReportDataError):
        generate_apa_report(result)


def test_report_does_not_modify_analysis_result(
    descriptive_data: pd.DataFrame,
) -> None:
    """验证报告生成不会修改 AnalysisResult 中的原始表。"""
    result = describe_continuous(descriptive_data, ["age"])
    original = result.to_dataframe()

    generate_apa_report(result).to_html()

    pd.testing.assert_frame_equal(result.to_dataframe(), original)


def test_config_validation() -> None:
    """验证报告配置拒绝非法缺失标记、语言和叙述选项。"""
    with pytest.raises(ReportConfigurationError):
        APAReportConfig(missing_marker="")
    with pytest.raises(ReportConfigurationError):
        APAReportConfig(include_narrative="yes")
    with pytest.raises(ReportConfigurationError):
        APAReportConfig(locale="en-US")
    with pytest.raises(ReportConfigurationError):
        APAReportEngine(config="invalid")
    with pytest.raises(ReportConfigurationError):
        APAReportConfig(category_labels="invalid")


def test_engine_validation(descriptive_data: pd.DataFrame) -> None:
    """验证引擎拒绝非法结果、标题和表号。"""
    engine = APAReportEngine()
    result = describe_continuous(descriptive_data, ["age"])
    with pytest.raises(TypeError):
        engine.build(pd.DataFrame())
    with pytest.raises(ReportConfigurationError):
        engine.build(result, title="")
    with pytest.raises(ReportConfigurationError):
        engine.build(result, table_number=0)


def test_table_and_report_validation() -> None:
    """验证内部模型拒绝不一致表格和空报告。"""
    with pytest.raises(ReportConfigurationError):
        APATable(0, "Title", ["A"], [["1"]], "")
    with pytest.raises(ReportConfigurationError):
        APATable(1, "", ["A"], [["1"]], "")
    with pytest.raises(ReportConfigurationError):
        APATable(1, "Title", ["A", "B"], [["1"]], "")
    with pytest.raises(ReportConfigurationError):
        APAReport("test", "Title", [], [])


def test_renderer_type_validation() -> None:
    """验证渲染器拒绝非 APAReport 输入。"""
    with pytest.raises(TypeError):
        MarkdownRenderer().render("invalid")
    with pytest.raises(TypeError):
        HTMLRenderer().render("invalid")


def test_report_export_errors(tmp_path: Path) -> None:
    """验证报告导出拒绝非法扩展名、路径和不存在目录。"""
    table = APATable(1, "Title", ["A"], [["1"]], "Note")
    report = APAReport("test", "Title", [], [table])
    with pytest.raises(ReportExportError):
        report.export(tmp_path / "report.txt")
    with pytest.raises(ReportExportError):
        report.export(tmp_path / "missing" / "report.md")
    with pytest.raises(ReportExportError):
        report.export(object())


def test_report_export_file_system_error(tmp_path: Path) -> None:
    """验证目标为同名目录时文件系统异常被统一处理。"""
    table = APATable(1, "Title", ["A"], [["1"]], "Note")
    report = APAReport("test", "Title", [], [table])
    directory_path = tmp_path / "report.html"
    directory_path.mkdir()

    with pytest.raises(ReportExportError):
        report.export(directory_path)
