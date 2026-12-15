"""Psychology Analysis Engine V1 的唯一命令行入口。"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from analysis import AnalysisResult
from pipeline import AnalysisPipeline, PipelineError
from reports import APAReportConfig


InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], None]


def _parse_columns(text: str) -> Optional[List[str]]:
    """把用户输入的英文逗号分隔列名转换为列表。"""
    columns = [item.strip() for item in text.split(",") if item.strip()]
    return columns or None


def _parse_category_labels(
    text: str, default_variable: Optional[str] = None
) -> Dict[str, Dict[str, str]]:
    """解析“变量:编码=标签”的分类变量值标签。"""
    if not text.strip():
        return {}
    result = {}  # type: Dict[str, Dict[str, str]]
    for variable_block in text.split(";"):
        if ":" not in variable_block and default_variable:
            variable_block = default_variable + ":" + variable_block
        if ":" not in variable_block:
            raise ValueError("值标签必须包含变量名和冒号。")
        variable, definitions = variable_block.split(":", 1)
        variable = variable.strip()
        if not variable:
            raise ValueError("值标签中的变量名不能为空。")
        mapping = {}  # type: Dict[str, str]
        for definition in definitions.split(","):
            if "=" not in definition:
                raise ValueError("每个值标签必须使用“编码=标签”格式。")
            code, label = definition.split("=", 1)
            code = code.strip()
            label = label.strip()
            if not code or not label:
                raise ValueError("值标签的编码和标签都不能为空。")
            mapping[code] = label
        result[variable] = mapping
    return result


def _show_result(result: AnalysisResult, output: OutputFunction) -> None:
    """在终端中以 Markdown 表格显示统一分析结果。"""
    output(result.to_markdown())


def _save_result(
    pipeline: AnalysisPipeline,
    result: AnalysisResult,
    base_name: str,
    output: OutputFunction,
) -> None:
    """保存 JSON 和 CSV，并向用户显示实际文件位置。"""
    paths = pipeline.save_standard_outputs(result, base_name)
    output("完整结果已保存：{0}".format(paths["json"]))
    output("主结果表已保存：{0}".format(paths["csv"]))


def _save_apa_reports(
    pipeline: AnalysisPipeline,
    result: AnalysisResult,
    base_name: str,
    output: OutputFunction,
    config: Optional[APAReportConfig] = None,
) -> None:
    """保存 APA 三线表报告，并向用户显示文件位置。"""
    paths = pipeline.save_apa_reports(result, base_name, config=config)
    output("APA 三线表已保存：{0}".format(paths["html"]))
    output("Markdown 报告已保存：{0}".format(paths["markdown"]))


def _cleaning_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示数据清洗子菜单并执行用户选择。"""
    actions = {
        "1": "missing_summary",
        "2": "drop_missing_rows",
        "3": "drop_missing_columns",
        "4": "fill_mean",
        "5": "fill_median",
        "6": "fill_mode",
        "7": "drop_duplicates",
        "8": "drop_duplicates_by_columns",
    }
    while True:
        output(
            "\n数据清洗：\n"
            "1 查看缺失值\n2 删除缺失行\n3 删除缺失列\n"
            "4 均值填补\n5 中位数填补\n6 众数填补\n"
            "7 删除完全重复行\n8 按指定列删除重复值\n0 返回"
        )
        choice = prompt("请选择：").strip()
        if choice == "0":
            return
        if choice not in actions:
            output("无效选择，请重新输入。")
            continue
        columns = None  # type: Optional[Sequence[str]]
        if choice in ("2", "4", "5", "6"):
            columns = _parse_columns(
                prompt("列名（英文逗号分隔，留空表示自动选择）：")
            )
        elif choice == "8":
            columns = _parse_columns(
                prompt("用于判断重复的列名（英文逗号分隔）：")
            )
        result = pipeline.run_cleaning(actions[choice], columns)
        _show_result(result, output)
        _save_result(pipeline, result, "cleaning_result", output)
        if choice != "1":
            data_path = pipeline.save_current_data()
            output("清洗后数据已保存：{0}".format(data_path))


def _descriptive_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示描述统计子菜单并执行用户选择。"""
    analysis_types = {
        "1": ("continuous", "continuous_descriptive"),
        "2": ("categorical", "categorical_descriptive"),
        "3": ("likert", "likert_descriptive"),
    }
    while True:
        output("\n描述统计：\n1 连续变量\n2 分类变量\n3 Likert量表\n0 返回")
        choice = prompt("请选择：").strip()
        if choice == "0":
            return
        if choice not in analysis_types:
            output("无效选择，请重新输入。")
            continue
        analysis_type, base_name = analysis_types[choice]
        columns = _parse_columns(
            prompt("分析列名（英文逗号分隔；前两类可留空自动选择）：")
        )
        result = pipeline.run_descriptive(analysis_type, columns)
        report_config = None  # type: Optional[APAReportConfig]
        if analysis_type == "categorical":
            label_text = prompt(
                "类别标签（单列可输入 1=Male,2=Female；多列用变量:编码=标签）："
            )
            try:
                default_variable = (
                    columns[0] if columns and len(columns) == 1 else None
                )
                if default_variable is None:
                    variables = result.to_dict()["metadata"].get(
                        "variables", []
                    )
                    if len(variables) == 1:
                        default_variable = str(variables[0])
                labels = _parse_category_labels(
                    label_text, default_variable=default_variable
                )
            except ValueError as exc:
                output("类别标签格式错误：{0}".format(exc))
                continue
            report_config = APAReportConfig(category_labels=labels)
        _show_result(result, output)
        _save_result(pipeline, result, base_name, output)
        _save_apa_reports(
            pipeline, result, base_name, output, config=report_config
        )


def _reliability_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示信度分析菜单并执行量表信度计算。"""
    output("\n信度分析 (Cronbach's Alpha & McDonald's Omega)：")
    items = _parse_columns(
        prompt("分析题目列名（英文逗号分隔，必须指定至少 2 项）：")
    )
    if not items or len(items) < 2:
        output("信度分析至少需要指定 2 个分析题目。")
        return
    reverse_items = _parse_columns(
        prompt("反向计分题目列名（英文逗号分隔，若无请留空）：")
    )
    scale_min_str = prompt("量表最小值（如 Likert 1-5 中的 1，留空自动获取）：").strip()
    scale_max_str = prompt("量表最大值（如 Likert 1-5 中的 5，留空自动获取）：").strip()
    try:
        scale_min = float(scale_min_str) if scale_min_str else None
        scale_max = float(scale_max_str) if scale_max_str else None
    except ValueError:
        output("量表最大/最小值必须是有效数字。")
        return

    result = pipeline.run_reliability(
        columns=items,
        reverse_items=reverse_items,
        scale_min=scale_min,
        scale_max=scale_max,
    )
    _show_result(result, output)
    output("\n[逐项统计量 (Item Statistics)]")
    output(result.to_markdown("item_statistics"))
    _save_result(pipeline, result, "reliability_analysis", output)
    _save_apa_reports(pipeline, result, "reliability_analysis", output)


def _validity_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示效度与因子分析菜单并执行分析。"""
    output("\n效度分析 (KMO, Bartlett 球形检验 & 探索性因子分析 EFA)：")
    items = _parse_columns(
        prompt("分析题目列名（英文逗号分隔，必须指定至少 3 项）：")
    )
    if not items or len(items) < 3:
        output("效度分析至少需要指定 3 个分析题目。")
        return
    factors_str = prompt("提取因子数量（留空按特征值 > 1 自动决定）：").strip()
    rotate_str = prompt("是否进行方差最大正交旋转 Varimax？(Y/n)：").strip().lower()

    n_factors = None
    if factors_str:
        try:
            n_factors = int(factors_str)
        except ValueError:
            output("因子数量必须是有效整数。")
            return

    rotate = rotate_str != "n"

    result = pipeline.run_validity(
        columns=items,
        n_factors=n_factors,
        rotate=rotate,
    )
    output("\n[1. KMO & Bartlett 检验结果]")
    _show_result(result, output)
    output("\n[2. 因子载荷矩阵 (Factor Loadings & Communality)]")
    output(result.to_markdown("factor_loadings"))
    output("\n[3. 解释的总方差 (Total Variance Explained)]")
    output(result.to_markdown("variance_explained"))

    _save_result(pipeline, result, "validity_analysis", output)
    _save_apa_reports(pipeline, result, "validity_analysis", output)


def _statistics_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示推断统计子菜单并执行选择。"""
    while True:
        output(
            "\n推断统计：\n"
            "1 独立样本 t 检验\n2 配对样本 t 检验\n"
            "3 单因素方差分析 (ANOVA)\n4 协方差分析 (ANCOVA)\n"
            "5 非参数检验\n0 返回"
        )
        choice = prompt("请选择：").strip()
        if choice == "0":
            return
        if choice not in ("1", "2", "3", "4", "5"):
            output("无效选择，请重新输入。")
            continue

        dep_var = prompt("因变量 (Dependent Variable) 列名：").strip()
        if not dep_var:
            output("因变量不能为空。")
            continue

        result = None
        base_name = "inferential_statistics"

        if choice == "1":
            group_var = prompt("分组变量 (Group Variable，需刚好 2 类) 列名：").strip()
            eq_var_str = prompt("假设方差齐性？(Y/n)：").strip().lower()
            equal_var = eq_var_str != "n"
            result = pipeline.run_inferential_statistics(
                test_type="ttest_independent",
                dependent_var=dep_var,
                group_var=group_var,
                equal_var=equal_var,
            )
            base_name = "ttest_independent"
        elif choice == "2":
            paired_var = prompt("配对变量 (Paired Variable) 列名：").strip()
            result = pipeline.run_inferential_statistics(
                test_type="ttest_paired",
                dependent_var=dep_var,
                paired_var=paired_var,
            )
            base_name = "ttest_paired"
        elif choice == "3":
            group_var = prompt("分组变量 (Group Variable) 列名：").strip()
            result = pipeline.run_inferential_statistics(
                test_type="anova_oneway",
                dependent_var=dep_var,
                group_var=group_var,
            )
            base_name = "anova_oneway"
        elif choice == "4":
            group_var = prompt("分组变量 (Group Variable) 列名：").strip()
            covs = _parse_columns(prompt("协变量列名（英文逗号分隔）："))
            result = pipeline.run_inferential_statistics(
                test_type="ancova",
                dependent_var=dep_var,
                group_var=group_var,
                covariates=covs,
            )
            base_name = "ancova"
        elif choice == "5":
            group_var = prompt("分组变量（留空表示做配对检验）：").strip() or None
            paired_var = (
                None
                if group_var
                else prompt("配对变量列名：").strip() or None
            )
            result = pipeline.run_inferential_statistics(
                test_type="nonparametric",
                dependent_var=dep_var,
                group_var=group_var,
                paired_var=paired_var,
            )
            base_name = "nonparametric_test"

        if result:
            _show_result(result, output)
            _save_result(pipeline, result, base_name, output)
            _save_apa_reports(pipeline, result, base_name, output)


def _regression_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示相关与回归分析子菜单。"""
    while True:
        output(
            "\n相关与回归：\n"
            "1 相关分析 (Pearson / Spearman / Kendall)\n"
            "2 多元线性回归 (OLS Linear Regression)\n"
            "3 二项 Logistic 回归\n"
            "4 中介效应分析 (Mediation & Sobel Test)\n"
            "5 调节效应分析 (Moderation)\n0 返回"
        )
        choice = prompt("请选择：").strip()
        if choice == "0":
            return

        result = None
        base_name = "regression_analysis"

        if choice == "1":
            cols = _parse_columns(prompt("分析变量列名（英文逗号分隔，至少 2 项）："))
            method = prompt("相关系数类型 (pearson/spearman/kendall，默认 pearson)：").strip() or "pearson"
            if cols and len(cols) >= 2:
                result = pipeline.run_correlation(cols, method=method)
                base_name = "correlation_analysis"
        elif choice == "2":
            dep = prompt("因变量 (Y) 列名：").strip()
            indeps = _parse_columns(prompt("自变量 (X) 列名（英文逗号分隔）："))
            if dep and indeps:
                result = pipeline.run_linear_regression(dep, indeps)
                base_name = "linear_regression"
        elif choice == "3":
            dep = prompt("二项因变量 (Y) 列名：").strip()
            indeps = _parse_columns(prompt("自变量 (X) 列名（英文逗号分隔）："))
            if dep and indeps:
                result = pipeline.run_logistic_regression(dep, indeps)
                base_name = "logistic_regression"
        elif choice == "4":
            x_v = prompt("自变量 (X) 列名：").strip()
            m_v = prompt("中介变量 (M) 列名：").strip()
            y_v = prompt("因变量 (Y) 列名：").strip()
            if x_v and m_v and y_v:
                result = pipeline.run_mediation(x_v, m_v, y_v)
                base_name = "mediation_analysis"
        elif choice == "5":
            x_v = prompt("自变量 (X) 列名：").strip()
            z_v = prompt("调节变量 (Z) 列名：").strip()
            y_v = prompt("因变量 (Y) 列名：").strip()
            if x_v and z_v and y_v:
                result = pipeline.run_moderation(x_v, z_v, y_v)
                base_name = "moderation_analysis"
        else:
            output("无效选择，请重新输入。")
            continue

        if result:
            _show_result(result, output)
            _save_result(pipeline, result, base_name, output)
            _save_apa_reports(pipeline, result, base_name, output)


def _advanced_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示高级分析子菜单。"""
    while True:
        output(
            "\n高级分析：\n"
            "1 主成分分析 (PCA)\n"
            "2 K-Means 聚类分析\n"
            "3 CFA / SEM 拟合度指标评估\n"
            "4 Bootstrap 自助抽样模拟\n0 返回"
        )
        choice = prompt("请选择：").strip()
        if choice == "0":
            return

        result = None
        base_name = "advanced_analysis"

        if choice == "1":
            cols = _parse_columns(prompt("分析变量列名（英文逗号分隔）："))
            n_c = prompt("保留主成分数（留空按特征值 > 1 自动决定）：").strip()
            n_comp = int(n_c) if n_c else None
            if cols:
                result = pipeline.run_pca(cols, n_components=n_comp)
                base_name = "pca_analysis"
        elif choice == "2":
            cols = _parse_columns(prompt("分析变量列名（英文逗号分隔）："))
            n_k = prompt("聚类簇数 (K，默认 3)：").strip()
            n_clusters = int(n_k) if n_k else 3
            if cols:
                result = pipeline.run_kmeans_cluster(cols, n_clusters=n_clusters)
                base_name = "kmeans_cluster"
        elif choice == "3":
            cols = _parse_columns(prompt("分析变量列名（英文逗号分隔）："))
            if cols:
                result = pipeline.run_sem_fit(cols)
                base_name = "sem_fit_evaluation"
        elif choice == "4":
            cols = _parse_columns(prompt("分析变量列名（英文逗号分隔）："))
            if cols:
                result = pipeline.run_bootstrap(cols)
                base_name = "bootstrap_simulation"
        else:
            output("无效选择，请重新输入。")
            continue

        if result:
            _show_result(result, output)
            _save_result(pipeline, result, base_name, output)
            _save_apa_reports(pipeline, result, base_name, output)
            _save_publication_report(pipeline, result, base_name, output)


def _save_publication_report(
    pipeline: AnalysisPipeline,
    result: AnalysisResult,
    base_name: str,
    output: OutputFunction,
) -> None:
    """自动生成并保存包含 AI 解读的出版级报告。"""
    pub_paths = pipeline.save_publication_report(result, base_name)
    output("出版级报告 (APA + AI解读) 已保存：{0}".format(pub_paths["markdown"]))


def _ai_menu(
    pipeline: AnalysisPipeline,
    prompt: InputFunction,
    output: OutputFunction,
) -> None:
    """显示 AI 智能解读与出版级报告菜单。"""
    output("\nAI 智能学术解读与出版级报告引擎：")
    cols = _parse_columns(prompt("选择需要进行 AI 智能解读的量表/题目列名（英文逗号分隔）："))
    if not cols or len(cols) < 2:
        output("AI 智能解读至少需要指定 2 个分析变量。")
        return

    result = pipeline.run_reliability(cols)
    _show_result(result, output)
    ai_interpretation = pipeline.run_ai_interpretation(result)
    output("\n" + ai_interpretation)
    _save_publication_report(pipeline, result, "ai_academic_report", output)


def run_cli(
    input_func: Optional[InputFunction] = None,
    output_func: Optional[OutputFunction] = None,
    output_dir: Optional[Path] = None,
) -> int:
    """启动完整交互流程，并返回适合操作系统使用的退出码。"""
    prompt = input_func or input
    output = output_func or print
    destination = output_dir or Path(__file__).resolve().parent / "output"
    try:
        pipeline = AnalysisPipeline(destination)
        file_path = prompt("请输入 CSV 或 XLSX 文件路径：").strip().strip('"')
        data = pipeline.load_data(file_path)
        output(
            "数据载入成功：{0} 行，{1} 列。".format(
                data.shape[0], data.shape[1]
            )
        )
        while True:
            output(
                "\nPsychology Analysis Engine\n"
                "1 数据清洗\n2 变量识别\n3 描述统计\n4 信度分析\n"
                "5 效度分析\n6 推断统计\n7 相关与回归\n8 高级分析\n"
                "9 AI 结果学术解读与出版级报告\n0 退出"
            )
            choice = prompt("请选择：").strip()
            try:
                if choice == "0":
                    output("分析流程已结束。")
                    return 0
                if choice == "1":
                    _cleaning_menu(pipeline, prompt, output)
                elif choice == "2":
                    result = pipeline.run_variable_analysis()
                    _show_result(result, output)
                    _save_result(pipeline, result, "variable_analysis", output)
                    _save_publication_report(pipeline, result, "variable_analysis", output)
                elif choice == "3":
                    _descriptive_menu(pipeline, prompt, output)
                elif choice == "4":
                    _reliability_menu(pipeline, prompt, output)
                elif choice == "5":
                    _validity_menu(pipeline, prompt, output)
                elif choice == "6":
                    _statistics_menu(pipeline, prompt, output)
                elif choice == "7":
                    _regression_menu(pipeline, prompt, output)
                elif choice == "8":
                    _advanced_menu(pipeline, prompt, output)
                elif choice == "9":
                    _ai_menu(pipeline, prompt, output)
                else:
                    output("无效选择，请重新输入。")
            except PipelineError as exc:
                output("操作失败：{0}".format(exc))
    except (EOFError, KeyboardInterrupt):




        output("\n操作已取消。")
        return 130
    except PipelineError as exc:
        output("启动失败：{0}".format(exc))
        return 1
    except Exception as exc:
        output("发生未预期错误：{0}".format(exc))
        return 1



def main() -> int:
    """作为唯一软件入口启动命令行应用。"""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
