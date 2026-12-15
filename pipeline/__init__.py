"""Psychology Analysis Engine 的应用流程编排层。"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from analysis import (
    AnalysisResult,
    DatasetMetadata,
    describe_categorical,
    describe_continuous,
    describe_likert,
    generate_psychology_demo_dataset,
)
from app.data_reader import read_data_file, read_data_with_metadata, write_sav_with_metadata
from cleaning import DataCleaner
from variable_analyzer import VariableAnalyzer
from reliability import analyze_reliability
from validity import analyze_validity, run_harman_cmb
from statistics import (
    ancova,
    anova_oneway,
    anova_twoway,
    crosstab_chisquare,
    nonparametric_test,
    ttest_independent,
    ttest_paired,
)
from regression import (
    analyze_correlation,
    analyze_linear_regression,
    analyze_logistic_regression,
    analyze_mediation,
    analyze_moderation,
)
from advanced import (
    analyze_kmeans_cluster,
    analyze_pca,
    analyze_sem_fit,
    run_bootstrap_simulation,
)
from ai import AIInterpreter
from reports import APAReportConfig, generate_apa_report
from pipeline.process_engine import (
    ProcessEngineError,
    run_process_analysis,
    run_process_mediation,
    run_process_moderated_mediation,
    run_process_moderation,
)

FilePath = Union[str, Path]


class PipelineError(Exception):
    """应用流程载入、分析或保存失败时抛出的统一异常。"""


class AnalysisPipeline:
    """管理数据载入、清洗、变量识别、描述统计和结果保存。"""

    CLEANING_ACTIONS = {
        "missing_summary",
        "drop_missing_rows",
        "drop_missing_columns",
        "fill_mean",
        "fill_median",
        "fill_mode",
        "drop_duplicates",
        "drop_duplicates_by_columns",
    }
    DESCRIPTIVE_TYPES = {"continuous", "categorical", "likert"}

    def __init__(self, output_dir: FilePath = "output") -> None:
        """设置结果目录，并初始化尚未载入数据的流程。"""
        try:
            self.output_dir = Path(output_dir).expanduser()
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except (TypeError, ValueError, OSError) as exc:
            raise PipelineError("无法创建输出文件夹：{0}".format(output_dir)) from exc
        self._data = None  # type: Optional[pd.DataFrame]
        self._cleaner = None  # type: Optional[DataCleaner]
        self._source_path = None  # type: Optional[Path]
        self._dataset_meta = DatasetMetadata()
        self.analysis_history = []  # type: List[Dict[str, Any]]

    @property
    def dataset_meta(self) -> DatasetMetadata:
        """返回当前数据集的 SPSS 变量与值标签元数据对象。"""
        return self._dataset_meta

    @dataset_meta.setter
    def dataset_meta(self, meta: DatasetMetadata) -> None:
        self._dataset_meta = meta if isinstance(meta, DatasetMetadata) else DatasetMetadata()

    def record_analysis(
        self,
        title: str,
        result: AnalysisResult,
        charts: Optional[List[Any]] = None,
        interpretation: str = "",
    ) -> None:
        """把一次分析结果、生成图表与 AI 解读记录到报告中心历史栈。"""
        self.analysis_history.append(
            {
                "title": str(title),
                "result": result,
                "charts": list(charts or []),
                "interpretation": interpretation or result.interpretation or "",
            }
        )

    def clear_history(self) -> None:
        """清空已记录的分析历史。"""
        self.analysis_history.clear()

    def load_demo_data(self) -> pd.DataFrame:
        """一键载入内置心理学示范数据集与完整中英文变量/值标签。"""
        df, meta = generate_psychology_demo_dataset()
        self._data = df.copy(deep=True)
        self._cleaner = DataCleaner(self._data)
        self._source_path = Path("psychology_demo_n180.sav")
        self._dataset_meta = meta
        self.analysis_history.clear()
        return self.get_current_data()

    def _require_data(self) -> pd.DataFrame:
        """返回当前数据；尚未载入时给出明确错误。"""
        if self._data is None:
            raise PipelineError("尚未载入数据文件。")
        return self._data

    @property
    def raw_data(self) -> Optional[pd.DataFrame]:
        """安全导出当前底层原始数据 (DataFrame)，未载入数据时返回 None。"""
        return self._data

    @property
    def clean_data_df(self) -> Optional[pd.DataFrame]:
        """安全导出当前清洗后的数据 (DataFrame)，未载入数据时返回 None。"""
        return self._data

    @property
    def data(self) -> Optional[pd.DataFrame]:
        """安全导出当前数据 (DataFrame)，未载入数据时返回 None。"""
        return self._data

    @property
    def df(self) -> Optional[pd.DataFrame]:
        """安全导出当前数据 (DataFrame)，未载入数据时返回 None。"""
        return self._data

    def clean_data(self, action: str = "missing_summary", strategy: str = "mean", columns: Optional[Sequence[str]] = None) -> AnalysisResult:
        """适配 GUI 的数据清洗调用桥接方法。"""
        if action == "impute_missing":
            if strategy == "mean":
                action = "fill_mean"
            elif strategy == "median":
                action = "fill_median"
            elif strategy == "mode":
                action = "fill_mode"
        return self.run_cleaning(action=action, columns=columns)

    def analyze_variables(self) -> Any:
        """适配 GUI 的变量智能识别桥接方法。"""
        data = self._require_data()
        return VariableAnalyzer(data)

    def run_analysis(self, analysis_type: str, **kwargs: Any) -> AnalysisResult:
        """通用分析接口桥接，分发到对应具体分析入口。"""
        if analysis_type in ("descriptive_continuous", "continuous"):
            cols = kwargs.get("columns")
            return self.run_descriptive("continuous", columns=cols)
        elif analysis_type in ("descriptive_categorical", "categorical"):
            cols = kwargs.get("columns")
            return self.run_descriptive("categorical", columns=cols)
        elif analysis_type in ("descriptive_likert", "likert"):
            cols = kwargs.get("columns")
            return self.run_descriptive("likert", columns=cols)
        elif analysis_type == "reliability":
            items = kwargs.get("items") or kwargs.get("columns") or []
            return self.run_reliability(columns=items)
        elif analysis_type in ("validity_efa", "validity"):
            cols = kwargs.get("columns") or []
            n_factors = kwargs.get("n_factors")
            return self.run_validity(columns=cols, n_factors=n_factors)
        elif analysis_type == "ttest_independent":
            group = kwargs.get("group_column") or kwargs.get("group_var")
            target = kwargs.get("target_column") or kwargs.get("dependent_var")
            return self.run_inferential_statistics("ttest_independent", dependent_var=target, group_var=group)
        elif analysis_type == "anova_oneway":
            group = kwargs.get("group_column") or kwargs.get("group_var")
            target = kwargs.get("target_column") or kwargs.get("dependent_var")
            return self.run_inferential_statistics("anova_oneway", dependent_var=target, group_var=group)
        elif analysis_type == "correlation":
            cols = kwargs.get("columns") or []
            method = kwargs.get("method", "pearson")
            return self.run_correlation(columns=cols, method=method)
        elif analysis_type == "linear_regression":
            dv = kwargs.get("dependent_variable") or kwargs.get("dependent_var")
            ivs = kwargs.get("independent_variables") or kwargs.get("independent_vars") or []
            return self.run_linear_regression(dependent_var=dv, independent_vars=ivs)
        elif analysis_type == "logistic_regression":
            dv = kwargs.get("dependent_variable") or kwargs.get("dependent_var")
            ivs = kwargs.get("independent_variables") or kwargs.get("independent_vars") or []
            return self.run_logistic_regression(dependent_var=dv, independent_vars=ivs)
        elif analysis_type == "mediation":
            return self.run_mediation(kwargs.get("x_var"), kwargs.get("mediator_var"), kwargs.get("y_var"), kwargs.get("covariates"))
        elif analysis_type == "moderation":
            return self.run_moderation(kwargs.get("x_var"), kwargs.get("moderator_var"), kwargs.get("y_var"))
        elif analysis_type in ("process_mediation", "process_m4", "mediation_process"):
            iv = kwargs.get("iv") or kwargs.get("x_var")
            dv = kwargs.get("dv") or kwargs.get("y_var")
            mediator = kwargs.get("mediator") or kwargs.get("mediator_var") or kwargs.get("m_var")
            n_boot = kwargs.get("n_boot") or kwargs.get("nsim") or 5000
            covariates = kwargs.get("covariates")
            return self.run_process_mediation(iv=iv, dv=dv, mediator=mediator, covariates=covariates, n_boot=n_boot)
        elif analysis_type in ("process_moderation", "process_m1", "moderation_process"):
            iv = kwargs.get("iv") or kwargs.get("x_var")
            dv = kwargs.get("dv") or kwargs.get("y_var")
            moderator = kwargs.get("moderator") or kwargs.get("moderator_var") or kwargs.get("w_var")
            return self.run_process_moderation(iv=iv, dv=dv, moderator=moderator)
        elif analysis_type in ("process", "brucer_process", "brucer", "process_r"):
            iv = kwargs.get("iv") or kwargs.get("x_var")
            dv = kwargs.get("dv") or kwargs.get("y_var")
            mediator = kwargs.get("mediator") or kwargs.get("mediators") or kwargs.get("mediator_var")
            moderator = kwargs.get("moderator") or kwargs.get("moderators") or kwargs.get("moderator_var")
            if isinstance(mediator, (list, tuple)) and len(mediator) > 0:
                mediator = mediator[0]
            if isinstance(moderator, (list, tuple)) and len(moderator) > 0:
                moderator = moderator[0]
            n_boot = kwargs.get("n_boot") or kwargs.get("nsim") or 5000
            return self.run_process_analysis(iv=iv, dv=dv, mediator=mediator, moderator=moderator, n_boot=n_boot)
        elif analysis_type == "pca":
            return self.run_pca(kwargs.get("columns"), n_components=kwargs.get("n_components"))
        elif analysis_type == "kmeans":
            return self.run_kmeans_cluster(kwargs.get("columns"), n_clusters=kwargs.get("n_clusters", 3))
        else:
            raise PipelineError("未知的分析类型：{0}".format(analysis_type))

    def run_process_mediation(
        self,
        iv: str,
        dv: str,
        mediator: str,
        covariates: Optional[Sequence[str]] = None,
        n_boot: int = 5000,
        seed: int = 42,
    ) -> AnalysisResult:
        """运行基于纯 Python (NumPy/OLS/Bootstrap) 的 Hayes PROCESS Model 4 中介效应分析。"""
        data = self._require_data()
        try:
            return run_process_mediation(data, iv=iv, dv=dv, mediator=mediator, covariates=covariates, n_boot=n_boot, seed=seed)
        except Exception as exc:
            raise PipelineError("PROCESS 中介效应分析执行失败：{0}".format(exc)) from exc

    def run_process_moderation(
        self,
        iv: str,
        dv: str,
        moderator: str,
        n_boot: int = 1000,
        seed: int = 42,
    ) -> AnalysisResult:
        """运行基于纯 Python (NumPy/OLS/Mean-centering) 的 Hayes PROCESS Model 1 调节效应分析。"""
        data = self._require_data()
        try:
            return run_process_moderation(data, iv=iv, dv=dv, moderator=moderator, n_boot=n_boot, seed=seed)
        except Exception as exc:
            raise PipelineError("PROCESS 调节效应分析执行失败：{0}".format(exc)) from exc

    def run_process_analysis(
        self,
        iv: str,
        dv: str,
        mediator: Optional[str] = None,
        moderator: Optional[str] = None,
        n_boot: int = 5000,
        seed: int = 42,
    ) -> AnalysisResult:
        """通用 PROCESS 分析入口。"""
        data = self._require_data()
        try:
            return run_process_analysis(data, iv=iv, dv=dv, mediator=mediator, moderator=moderator, n_boot=n_boot, seed=seed)
        except Exception as exc:
            raise PipelineError("PROCESS 分析执行失败：{0}".format(exc)) from exc

    def generate_report(self, config: Optional[APAReportConfig] = None) -> str:
        """生成 APA 规范文本报告。"""
        data = self._require_data()
        res = describe_continuous(data)
        report = generate_apa_report(res, config=config)
        return str(report.summary_text) if hasattr(report, "summary_text") else str(report)

    @staticmethod
    def _normalize_columns(
        columns: Optional[Sequence[str]], required: bool = False
    ) -> Optional[List[str]]:
        """把界面传入的列参数转换为清洁的列名列表。"""
        if columns is None:
            if required:
                raise PipelineError("此操作必须指定至少一列。")
            return None
        if isinstance(columns, (str, bytes)):
            raise PipelineError("columns 必须是列名列表。")
        try:
            normalized = [str(column).strip() for column in columns]
        except TypeError as exc:
            raise PipelineError("columns 必须是可以遍历的列名列表。") from exc
        normalized = [column for column in normalized if column]
        if not normalized and required:
            raise PipelineError("此操作必须指定至少一列。")
        return normalized or None

    def load_data(self, file_path: FilePath) -> pd.DataFrame:
        """读取 CSV、Excel 或 SPSS (.sav)，同步载入元数据并重置当前清洗状态。"""
        try:
            data, meta = read_data_with_metadata(file_path)
            self._data = data.copy(deep=True)
            self._cleaner = DataCleaner(self._data)
            self._source_path = Path(file_path).expanduser()
            self._dataset_meta = meta
            return self.get_current_data()
        except Exception as exc:
            raise PipelineError("无法载入数据文件：{0}".format(file_path)) from exc

    def save_sav_data(self, file_name: str = "exported_dataset.sav") -> Path:
        """将当前数据及变量/值标签导出为 SPSS .sav 文件。"""
        data = self._require_data()
        safe_name = Path(file_name).name
        if safe_name != file_name:
            raise PipelineError("file_name 只能是文件名，不能包含目录。")
        return write_sav_with_metadata(
            data, self.output_dir / safe_name, self._dataset_meta
        )

    def get_current_data(self) -> pd.DataFrame:
        """返回当前流程数据的副本，避免界面绕过流程直接修改。"""
        return self._require_data().copy(deep=True)

    def _cleaning_result(
        self, action: str, summary: pd.DataFrame
    ) -> AnalysisResult:
        """把清洗结果和日志包装成统一 AnalysisResult。"""
        if self._cleaner is None:
            raise PipelineError("尚未初始化数据清洗器。")
        return AnalysisResult(
            analysis_type="data_cleaning",
            tables={
                "summary": summary,
                "data": self._cleaner.get_data(),
                "cleaning_log": self._cleaner.get_cleaning_log(),
            },
            metadata={
                "action": action,
                "source_file": str(self._source_path),
                "dimension_change": self._cleaner.get_dimension_change(),
            },
        )

    def run_cleaning(
        self,
        action: str,
        columns: Optional[Sequence[str]] = None,
    ) -> AnalysisResult:
        """调用既有 DataCleaner 执行一次清洗或缺失值检查。"""
        self._require_data()
        if action not in self.CLEANING_ACTIONS:
            raise PipelineError("未知数据清洗操作：{0}".format(action))
        if self._cleaner is None:
            raise PipelineError("尚未初始化数据清洗器。")
        normalized = self._normalize_columns(
            columns, required=action == "drop_duplicates_by_columns"
        )
        try:
            if action == "missing_summary":
                summary = self._cleaner.get_missing_summary()
                return self._cleaning_result(action, summary)
            if action == "drop_missing_rows":
                cleaned = self._cleaner.drop_missing_rows(normalized)
            elif action == "drop_missing_columns":
                cleaned = self._cleaner.drop_missing_columns()
            elif action == "fill_mean":
                cleaned = self._cleaner.fill_missing_with_mean(normalized)
            elif action == "fill_median":
                cleaned = self._cleaner.fill_missing_with_median(normalized)
            elif action == "fill_mode":
                cleaned = self._cleaner.fill_missing_with_mode(normalized)
            elif action == "drop_duplicates":
                cleaned = self._cleaner.drop_duplicates()
            else:
                cleaned = self._cleaner.drop_duplicates_by_columns(
                    normalized or []
                )
            self._data = cleaned.copy(deep=True)
            return self._cleaning_result(action, cleaned)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(
                "数据清洗操作失败：{0}".format(action)
            ) from exc

    def run_variable_analysis(self) -> AnalysisResult:
        """调用既有 VariableAnalyzer 生成变量信息和数据集概览。"""
        data = self._require_data()
        try:
            analyzer = VariableAnalyzer(data)
            information = analyzer.generate_variable_info()
            overview = analyzer.get_dataset_overview()
            return AnalysisResult(
                analysis_type="variable_analysis",
                tables={"summary": information},
                metadata={
                    "source_file": str(self._source_path),
                    "dataset_overview": overview,
                },
            )
        except Exception as exc:
            raise PipelineError("变量识别流程执行失败。") from exc

    def run_descriptive(
        self,
        analysis_type: str,
        columns: Optional[Sequence[str]] = None,
    ) -> AnalysisResult:
        """调用既有描述统计入口分析连续、分类或 Likert 变量。"""
        data = self._require_data()
        if analysis_type not in self.DESCRIPTIVE_TYPES:
            raise PipelineError(
                "未知描述统计类型：{0}".format(analysis_type)
            )
        normalized = self._normalize_columns(
            columns, required=analysis_type == "likert"
        )
        try:
            if analysis_type == "continuous":
                return describe_continuous(data, normalized)
            if analysis_type == "categorical":
                return describe_categorical(data, normalized)
            return describe_likert(data, normalized or [])
        except Exception as exc:
            raise PipelineError(
                "描述统计流程执行失败：{0}".format(analysis_type)
            ) from exc

    def run_reliability(
        self,
        columns: Sequence[str],
        reverse_items: Optional[Sequence[str]] = None,
        scale_min: Optional[float] = None,
        scale_max: Optional[float] = None,
    ) -> AnalysisResult:
        """调用既有 analyze_reliability 执行量表信度分析。"""
        data = self._require_data()
        normalized_cols = self._normalize_columns(columns, required=True)
        if not normalized_cols:
            raise PipelineError("信度分析必须指定分析题目。")
        normalized_reverse = self._normalize_columns(reverse_items, required=False)
        try:
            return analyze_reliability(
                data,
                normalized_cols,
                reverse_items=normalized_reverse,
                scale_min=scale_min,
                scale_max=scale_max,
            )
        except Exception as exc:
            raise PipelineError("信度分析流程执行失败：{0}".format(exc)) from exc

    def run_validity(
        self,
        columns: Sequence[str],
        n_factors: Optional[int] = None,
        rotate: bool = True,
    ) -> AnalysisResult:
        """调用既有 analyze_validity 执行结构效度与因子分析。"""
        data = self._require_data()
        normalized_cols = self._normalize_columns(columns, required=True)
        if not normalized_cols:
            raise PipelineError("效度分析必须指定分析题目。")
        try:
            return analyze_validity(
                data,
                normalized_cols,
                n_factors=n_factors,
                rotate=rotate,
            )
        except Exception as exc:
            raise PipelineError("效度分析流程执行失败：{0}".format(exc)) from exc

    def run_harman_cmb(self, columns: Sequence[str]) -> AnalysisResult:
        """调用 run_harman_cmb 执行 Harman 单因子共同方法偏差检验。"""
        data = self._require_data()
        normalized_cols = self._normalize_columns(columns, required=True)
        if not normalized_cols:
            raise PipelineError("共同方法偏差检验必须指定分析题目。")
        try:
            return run_harman_cmb(data, normalized_cols)
        except Exception as exc:
            raise PipelineError("Harman 共同方法偏差检验失败：{0}".format(exc)) from exc

    def run_anova_twoway(
        self,
        dependent_var: str,
        factor_a: str,
        factor_b: str,
    ) -> AnalysisResult:
        """调用 anova_twoway 执行双因素方差分析。"""
        data = self._require_data()
        try:
            return anova_twoway(data, dependent_var, factor_a, factor_b)
        except Exception as exc:
            raise PipelineError("双因素方差分析执行失败：{0}".format(exc)) from exc

    def run_crosstab_chisquare(
        self,
        row_var: str,
        col_var: str,
    ) -> AnalysisResult:
        """调用 crosstab_chisquare 执行交叉列联表卡方检验。"""
        data = self._require_data()
        try:
            return crosstab_chisquare(data, row_var, col_var)
        except Exception as exc:
            raise PipelineError("交叉卡方检验执行失败：{0}".format(exc)) from exc

    def run_process_moderated_mediation(
        self,
        iv: str,
        dv: str,
        mediator: str,
        moderator: str,
        model_number: int = 7,
        covariates: Optional[Sequence[str]] = None,
        n_boot: int = 2000,
        seed: int = 42,
    ) -> AnalysisResult:
        """运行 Hayes PROCESS Model 7 / 14 有调节的中介效应分析。"""
        data = self._require_data()
        try:
            return run_process_moderated_mediation(
                data,
                iv=iv,
                dv=dv,
                mediator=mediator,
                moderator=moderator,
                model_number=model_number,
                covariates=covariates,
                n_boot=n_boot,
                seed=seed,
            )
        except Exception as exc:
            raise PipelineError("有调节的中介效应分析执行失败：{0}".format(exc)) from exc

    def run_inferential_statistics(
        self,
        test_type: str,
        dependent_var: str,
        group_var: Optional[str] = None,
        paired_var: Optional[str] = None,
        covariates: Optional[Sequence[str]] = None,
        equal_var: bool = True,
    ) -> AnalysisResult:
        """调用既有推断统计模块执行 t 检验、ANOVA、ANCOVA 或非参数检验。"""
        data = self._require_data()
        dep = str(dependent_var).strip()
        if not dep:
            raise PipelineError("推断统计必须指定因变量 (dependent_var)。")

        norm_covs = self._normalize_columns(covariates, required=False)
        try:
            if test_type == "ttest_independent":
                if not group_var:
                    raise PipelineError("独立样本 t 检验必须指定分组变量 (group_var)。")
                return ttest_independent(data, dep, group_var, equal_var=equal_var)
            if test_type == "ttest_paired":
                if not paired_var:
                    raise PipelineError("配对样本 t 检验必须指定配对变量 (paired_var)。")
                return ttest_paired(data, dep, paired_var)
            if test_type == "anova_oneway":
                if not group_var:
                    raise PipelineError("单因素方差分析必须指定分组变量 (group_var)。")
                return anova_oneway(data, dep, group_var)
            if test_type == "ancova":
                if not group_var or not norm_covs:
                    raise PipelineError("ANCOVA 必须同时指定分组变量与协变量。")
                return ancova(data, dep, group_var, norm_covs)
            if test_type == "nonparametric":
                return nonparametric_test(
                    data, dep, group_var=group_var, paired_var=paired_var
                )
            raise PipelineError("未知的推断统计检验类型：{0}".format(test_type))
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError("推断统计流程执行失败：{0}".format(exc)) from exc

    def run_correlation(
        self, columns: Sequence[str], method: str = "pearson"
    ) -> AnalysisResult:
        """调用既有 analyze_correlation 执行相关分析。"""
        data = self._require_data()
        norm_cols = self._normalize_columns(columns, required=True)
        if not norm_cols:
            raise PipelineError("相关分析必须指定分析变量。")
        try:
            return analyze_correlation(data, norm_cols, method=method)
        except Exception as exc:
            raise PipelineError("相关分析流程执行失败：{0}".format(exc)) from exc

    def run_linear_regression(
        self, dependent_var: str, independent_vars: Sequence[str]
    ) -> AnalysisResult:
        """调用既有 analyze_linear_regression 执行多元线性回归。"""
        data = self._require_data()
        norm_indeps = self._normalize_columns(independent_vars, required=True)
        if not norm_indeps:
            raise PipelineError("线性回归必须指定自变量。")
        try:
            return analyze_linear_regression(data, dependent_var, norm_indeps)
        except Exception as exc:
            raise PipelineError("线性回归流程执行失败：{0}".format(exc)) from exc

    def run_logistic_regression(
        self, dependent_var: str, independent_vars: Sequence[str]
    ) -> AnalysisResult:
        """调用既有 analyze_logistic_regression 执行 Logistic 回归。"""
        data = self._require_data()
        norm_indeps = self._normalize_columns(independent_vars, required=True)
        if not norm_indeps:
            raise PipelineError("Logistic 回归必须指定自变量。")
        try:
            return analyze_logistic_regression(data, dependent_var, norm_indeps)
        except Exception as exc:
            raise PipelineError("Logistic 回归流程执行失败：{0}".format(exc)) from exc

    def run_mediation(
        self,
        x_var: str,
        mediator_var: str,
        y_var: str,
        covariates: Optional[Sequence[str]] = None,
    ) -> AnalysisResult:
        """调用既有 analyze_mediation 执行中介效应分析。"""
        data = self._require_data()
        norm_covs = self._normalize_columns(covariates, required=False)
        try:
            return analyze_mediation(
                data, x_var, mediator_var, y_var, covariates=norm_covs
            )
        except Exception as exc:
            raise PipelineError("中介效应分析流程执行失败：{0}".format(exc)) from exc

    def run_moderation(
        self, x_var: str, moderator_var: str, y_var: str
    ) -> AnalysisResult:
        """调用既有 analyze_moderation 执行调节效应分析。"""
        data = self._require_data()
        try:
            return analyze_moderation(data, x_var, moderator_var, y_var)
        except Exception as exc:
            raise PipelineError("调节效应分析流程执行失败：{0}".format(exc)) from exc

    def run_pca(
        self, columns: Sequence[str], n_components: Optional[int] = None
    ) -> AnalysisResult:
        """调用既有 analyze_pca 执行主成分分析。"""
        data = self._require_data()
        norm_cols = self._normalize_columns(columns, required=True)
        if not norm_cols:
            raise PipelineError("PCA 必须指定分析变量。")
        try:
            return analyze_pca(data, norm_cols, n_components=n_components)
        except Exception as exc:
            raise PipelineError("PCA 流程执行失败：{0}".format(exc)) from exc

    def run_kmeans_cluster(
        self, columns: Sequence[str], n_clusters: int = 3
    ) -> AnalysisResult:
        """调用既有 analyze_kmeans_cluster 执行 K-Means 聚类分析。"""
        data = self._require_data()
        norm_cols = self._normalize_columns(columns, required=True)
        if not norm_cols:
            raise PipelineError("K-Means 聚类必须指定分析变量。")
        try:
            return analyze_kmeans_cluster(data, norm_cols, n_clusters=n_clusters)
        except Exception as exc:
            raise PipelineError("聚类分析流程执行失败：{0}".format(exc)) from exc

    def run_sem_fit(
        self, columns: Sequence[str], n_factors: int = 1
    ) -> AnalysisResult:
        """调用既有 analyze_sem_fit 评估模型拟合指标。"""
        data = self._require_data()
        norm_cols = self._normalize_columns(columns, required=True)
        if not norm_cols:
            raise PipelineError("CFA/SEM 拟合评估必须指定分析变量。")
        try:
            return analyze_sem_fit(data, norm_cols, n_factors=n_factors)
        except Exception as exc:
            raise PipelineError("CFA/SEM 拟合评估流程执行失败：{0}".format(exc)) from exc

    def run_bootstrap(
        self,
        columns: Sequence[str],
        n_iterations: int = 1000,
        ci_level: float = 0.95,
    ) -> AnalysisResult:
        """调用既有 run_bootstrap_simulation 执行 Bootstrap 自助抽样。"""
        data = self._require_data()
        norm_cols = self._normalize_columns(columns, required=True)
        if not norm_cols:
            raise PipelineError("Bootstrap 抽样必须指定分析变量。")
        try:
            return run_bootstrap_simulation(
                data, norm_cols, n_iterations=n_iterations, ci_level=ci_level
            )
        except Exception as exc:
            raise PipelineError("Bootstrap 抽样流程执行失败：{0}".format(exc)) from exc

    def save_result(
        self, result: AnalysisResult, file_name: str
    ) -> Path:
        """把 AnalysisResult 保存到 output 文件夹并阻止路径越界。"""
        if not isinstance(result, AnalysisResult):
            raise PipelineError("result 必须是 AnalysisResult。")
        if not isinstance(file_name, str) or not file_name.strip():
            raise PipelineError("file_name 必须是非空字符串。")
        safe_name = Path(file_name).name
        if safe_name != file_name or safe_name in (".", ".."):
            raise PipelineError("file_name 只能是文件名，不能包含目录。")
        try:
            return result.export(self.output_dir / safe_name)
        except Exception as exc:
            raise PipelineError("结果保存失败：{0}".format(file_name)) from exc

    def save_current_data(self, file_name: str = "cleaned_data.csv") -> Path:
        """把当前数据保存为 CSV 或 Excel 文件。"""
        data = self._require_data()
        safe_name = Path(file_name).name
        if safe_name != file_name:
            raise PipelineError("file_name 只能是文件名，不能包含目录。")
        path = self.output_dir / safe_name
        try:
            if path.suffix.lower() == ".csv":
                data.to_csv(path, index=False, encoding="utf-8-sig")
            elif path.suffix.lower() == ".xlsx":
                data.to_excel(path, index=False)
            else:
                raise PipelineError("当前数据只支持保存为 CSV 或 XLSX。")
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError("当前数据保存失败：{0}".format(path)) from exc
        return path

    def save_standard_outputs(
        self, result: AnalysisResult, base_name: str
    ) -> Dict[str, Path]:
        """同时保存完整 JSON 和主结果 CSV。"""
        if not isinstance(base_name, str) or not base_name.strip():
            raise PipelineError("base_name 必须是非空字符串。")
        if Path(base_name).name != base_name:
            raise PipelineError("base_name 不能包含目录。")
        return {
            "json": self.save_result(result, base_name + ".json"),
            "csv": self.save_result(result, base_name + ".csv"),
        }

    def save_apa_reports(
        self,
        result: AnalysisResult,
        base_name: str,
        config: Optional[APAReportConfig] = None,
    ) -> Dict[str, Path]:
        """把描述统计结果保存为 APA Markdown 和 HTML 报告。"""
        if not isinstance(result, AnalysisResult):
            raise PipelineError("result 必须是 AnalysisResult。")
        if not isinstance(base_name, str) or not base_name.strip():
            raise PipelineError("base_name 必须是非空字符串。")
        if Path(base_name).name != base_name:
            raise PipelineError("base_name 不能包含目录。")
        try:
            report = generate_apa_report(result, config=config)
            return {
                "markdown": report.export(
                    self.output_dir / (base_name + "_report.md")
                ),
                "html": report.export(
                    self.output_dir / (base_name + "_report.html")
                ),
            }
        except Exception as exc:
            raise PipelineError(
                "APA 报告保存失败：{0}（{1}）".format(base_name, exc)
            ) from exc

    def run_ai_interpretation(self, result: AnalysisResult) -> str:
        """调用 AIInterpreter 生成心理学学术解读。"""
        if not isinstance(result, AnalysisResult):
            raise PipelineError("result 必须是 AnalysisResult 对象。")
        try:
            return AIInterpreter.interpret(result)
        except Exception as exc:
            raise PipelineError("AI 结果解读失败：{0}".format(exc)) from exc

    def save_publication_report(
        self,
        result: AnalysisResult,
        base_name: str,
        config: Optional[APAReportConfig] = None,
    ) -> Dict[str, Path]:
        """生成并保存整合 APA 三线表与 AI 学术解读的出版级论文报告。"""
        if not isinstance(result, AnalysisResult):
            raise PipelineError("result 必须是 AnalysisResult。")
        if not isinstance(base_name, str) or not base_name.strip():
            raise PipelineError("base_name 必须是非空字符串。")
        if Path(base_name).name != base_name:
            raise PipelineError("base_name 不能包含目录。")

        try:
            apa_paths = self.save_apa_reports(result, base_name, config=config)
            ai_text = self.run_ai_interpretation(result)
            prompt_text = AIInterpreter.generate_llm_prompt(result)

            pub_md_path = self.output_dir / (base_name + "_publication_report.md")
            apa_md_content = apa_paths["markdown"].read_text(encoding="utf-8")

            pub_md_content = (
                "# 出版级心理学研究报告 (Publication-Ready Report)\n\n"
                + apa_md_content
                + "\n\n---\n\n"
                + ai_text
                + "\n\n---\n\n"
                + "### 🤖 LLM Prompt (用于外接大模型生成完整论文讨论段落)\n\n"
                + "```text\n"
                + prompt_text
                + "\n```\n"
            )
            pub_md_path.write_text(pub_md_content, encoding="utf-8")

            return {
                "markdown": pub_md_path,
                "apa_html": apa_paths["html"],
                "apa_md": apa_paths["markdown"],
            }
        except Exception as exc:
            raise PipelineError("出版级报告保存失败：{0}".format(exc)) from exc
