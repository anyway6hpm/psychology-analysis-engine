"""变量名称、数据类型和分析角色的独立识别模块。"""

import re
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd


class VariableAnalysisError(Exception):
    """变量识别模块所有自定义异常的基础类型。"""


class VariableNotFoundError(VariableAnalysisError):
    """请求分析的变量不存在时抛出的异常。"""


class VariableTypeError(VariableAnalysisError):
    """变量的数据类型无法识别时抛出的异常。"""


class VariableAnalyzer:
    """识别数据集中每个变量的类型、角色和心理测量线索。"""

    ROLE_ID = "ID变量"
    ROLE_GROUP = "分组变量"
    ROLE_CONTINUOUS = "连续变量"
    ROLE_CATEGORICAL = "分类变量"
    ROLE_LIKERT = "Likert量表变量"
    ROLE_DATE = "日期变量"
    INFORMATION_COLUMNS = [
        "变量名称",
        "数据类型",
        "变量角色",
        "唯一值数量",
        "缺失率(%)",
        "存在重复值",
        "适合作为量表题目",
        "可能需要反向计分",
        "反向计分提示",
    ]

    def __init__(self, data: pd.DataFrame) -> None:
        """复制输入数据，保证变量识别过程不会修改原始数据。"""
        self._validate_dataframe(data)
        self._data = data.copy(deep=True)

    @staticmethod
    def _validate_dataframe(data: pd.DataFrame) -> None:
        """确认输入对象是 pandas DataFrame。"""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data 必须是 pandas.DataFrame 数据表。")

    def _get_series(self, variable_name: str) -> pd.Series:
        """按名称取得变量，并在列不存在时提供清晰异常。"""
        if not isinstance(variable_name, str):
            raise TypeError("variable_name 必须是字符串。")
        if variable_name not in self._data.columns:
            raise VariableNotFoundError(
                "数据集中不存在变量：{0}".format(variable_name)
            )
        return self._data[variable_name]

    @staticmethod
    def _normalize_name(variable_name: str) -> str:
        """统一变量名格式，便于可靠匹配命名线索。"""
        return re.sub(r"[\s\-]+", "_", variable_name.strip().lower())

    @staticmethod
    def _contains_any(text: str, markers: Sequence[str]) -> bool:
        """判断文本是否包含给定线索中的任意一个。"""
        return any(marker in text for marker in markers)

    @classmethod
    def _has_id_hint(cls, variable_name: str) -> bool:
        """根据变量名判断是否存在明确的 ID 命名线索。"""
        name = cls._normalize_name(variable_name)
        english_match = bool(
            re.search(
                r"(^id$|_id$|^id_|participant|subject|respondent|case_id)",
                name,
            )
        )
        chinese_match = cls._contains_any(
            name, ["编号", "序号", "受试者", "被试"]
        )
        return english_match or chinese_match

    @classmethod
    def _has_group_hint(cls, variable_name: str) -> bool:
        """根据变量名判断是否存在明确的分组变量线索。"""
        name = cls._normalize_name(variable_name)
        markers = [
            "group",
            "condition",
            "treatment",
            "cohort",
            "gender",
            "sex",
            "组别",
            "分组",
            "实验条件",
            "性别",
        ]
        return cls._contains_any(name, markers)

    @classmethod
    def _has_item_hint(cls, variable_name: str) -> bool:
        """根据变量名判断是否存在题目或量表条目线索。"""
        name = cls._normalize_name(variable_name)
        english_match = bool(
            re.search(r"(^q\d+|^item_?\d+|question|likert|scale_item)", name)
        )
        chinese_match = cls._contains_any(name, ["题目", "条目", "量表题"])
        return english_match or chinese_match

    @classmethod
    def _has_reverse_hint(cls, variable_name: str) -> bool:
        """根据变量名识别明确的反向计分标记。"""
        name = cls._normalize_name(variable_name)
        english_match = bool(
            re.search(r"(^|_)(r|rev|reverse|reversed|neg)(_|$)", name)
        )
        chinese_match = cls._contains_any(name, ["反向", "逆向", "反计分"])
        return english_match or chinese_match

    def get_variable_names(self) -> List[str]:
        """按照数据集原始顺序返回全部变量名称。"""
        try:
            return [str(column) for column in self._data.columns]
        except Exception as exc:
            raise VariableAnalysisError("无法读取变量名称。") from exc

    def detect_data_type(self, variable_name: str) -> str:
        """把 pandas 类型统一识别为五种平台基础数据类型。"""
        series = self._get_series(variable_name)
        try:
            if pd.api.types.is_bool_dtype(series.dtype):
                return "bool"
            if pd.api.types.is_datetime64_any_dtype(series.dtype):
                return "datetime"
            if pd.api.types.is_integer_dtype(series.dtype):
                return "int"
            if pd.api.types.is_float_dtype(series.dtype):
                return "float"
            if pd.api.types.is_string_dtype(series.dtype) or (
                pd.api.types.is_object_dtype(series.dtype)
            ):
                return "string"
        except (TypeError, ValueError) as exc:
            raise VariableTypeError(
                "无法识别变量“{0}”的数据类型。".format(variable_name)
            ) from exc
        except Exception as exc:
            raise VariableTypeError(
                "识别变量“{0}”时发生未知错误。".format(variable_name)
            ) from exc
        raise VariableTypeError(
            "变量“{0}”的数据类型暂不支持：{1}".format(
                variable_name, series.dtype
            )
        )

    def get_unique_count(self, variable_name: str) -> int:
        """统计变量中不包含缺失值的唯一值数量。"""
        series = self._get_series(variable_name)
        try:
            return int(series.nunique(dropna=True))
        except Exception as exc:
            raise VariableAnalysisError(
                "无法统计变量“{0}”的唯一值。".format(variable_name)
            ) from exc

    def get_missing_rate(self, variable_name: str) -> float:
        """计算变量缺失值占全部样本的百分比。"""
        series = self._get_series(variable_name)
        try:
            sample_size = len(series.index)
            if sample_size == 0:
                return 0.0
            return round(float(series.isna().sum()) / sample_size * 100, 2)
        except Exception as exc:
            raise VariableAnalysisError(
                "无法计算变量“{0}”的缺失率。".format(variable_name)
            ) from exc

    def has_duplicate_values(self, variable_name: str) -> bool:
        """判断变量的非缺失值中是否存在重复。"""
        series = self._get_series(variable_name)
        try:
            non_missing = series.dropna()
            return bool(non_missing.duplicated(keep=False).any())
        except Exception as exc:
            raise VariableAnalysisError(
                "无法检查变量“{0}”的重复值。".format(variable_name)
            ) from exc

    def _is_likert_candidate(self, variable_name: str) -> bool:
        """根据离散水平、范围和命名线索判断 Likert 候选变量。"""
        series = self._get_series(variable_name).dropna()
        if series.empty or not pd.api.types.is_numeric_dtype(series.dtype):
            return False
        if pd.api.types.is_bool_dtype(series.dtype):
            return False
        try:
            numeric_values = series.astype(float)
            integer_like = bool(
                ((numeric_values % 1).abs() < 0.000000001).all()
            )
            if not integer_like:
                return False
            unique_count = int(numeric_values.nunique())
            minimum = float(numeric_values.min())
            maximum = float(numeric_values.max())
            within_common_range = minimum >= 0 and maximum <= 7
            enough_levels = 4 <= unique_count <= 7
            three_level_item = (
                unique_count == 3 and self._has_item_hint(variable_name)
            )
            return within_common_range and (enough_levels or three_level_item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise VariableAnalysisError(
                "无法判断变量“{0}”是否为 Likert 变量。".format(
                    variable_name
                )
            ) from exc
        except Exception as exc:
            raise VariableAnalysisError(
                "识别 Likert 变量时发生未知错误：{0}".format(variable_name)
            ) from exc

    def detect_role(self, variable_name: str) -> str:
        """按照固定优先级识别变量在后续分析中的主要角色。"""
        series = self._get_series(variable_name)
        data_type = self.detect_data_type(variable_name)
        unique_count = self.get_unique_count(variable_name)
        non_missing_count = int(series.notna().sum())
        unique_rate = (
            float(unique_count) / non_missing_count
            if non_missing_count > 0
            else 0.0
        )

        if data_type == "datetime":
            return self.ROLE_DATE
        if self._has_id_hint(variable_name) and unique_rate >= 0.8:
            return self.ROLE_ID
        if data_type == "bool" or self._has_group_hint(variable_name):
            return self.ROLE_GROUP
        if self._is_likert_candidate(variable_name):
            return self.ROLE_LIKERT
        if data_type == "string":
            return self.ROLE_CATEGORICAL
        if unique_count <= 2:
            return self.ROLE_GROUP
        if non_missing_count and unique_count <= 10 and unique_rate <= 0.2:
            return self.ROLE_CATEGORICAL
        return self.ROLE_CONTINUOUS

    def is_scale_item(self, variable_name: str) -> bool:
        """判断变量是否适合作为心理量表题目候选项。"""
        try:
            return bool(
                self.detect_role(variable_name) == self.ROLE_LIKERT
                and self.get_unique_count(variable_name) >= 3
                and self.get_missing_rate(variable_name) <= 50.0
            )
        except VariableAnalysisError:
            raise
        except Exception as exc:
            raise VariableAnalysisError(
                "无法判断变量“{0}”是否适合作为量表题目。".format(
                    variable_name
                )
            ) from exc

    def get_reverse_scoring_hint(
        self, variable_name: str
    ) -> Tuple[bool, str]:
        """提示可能需要反向计分的量表变量，但绝不修改数据。"""
        suitable = self.is_scale_item(variable_name)
        marked = self._has_reverse_hint(variable_name)
        if suitable and marked:
            return (
                True,
                "变量名含明确反向标记；请结合问卷原文和计分手册确认。",
            )
        if not suitable and marked:
            return (
                False,
                "变量名虽含反向标记，但当前取值不符合 Likert 题目规则。",
            )
        return False, "未发现明确反向命名标记。"

    def analyze_variable(self, variable_name: str) -> Dict[str, Any]:
        """生成单个变量的完整、可解释识别结果。"""
        try:
            reverse_candidate, reverse_reason = (
                self.get_reverse_scoring_hint(variable_name)
            )
            return {
                "变量名称": variable_name,
                "数据类型": self.detect_data_type(variable_name),
                "变量角色": self.detect_role(variable_name),
                "唯一值数量": self.get_unique_count(variable_name),
                "缺失率(%)": self.get_missing_rate(variable_name),
                "存在重复值": self.has_duplicate_values(variable_name),
                "适合作为量表题目": self.is_scale_item(variable_name),
                "可能需要反向计分": reverse_candidate,
                "反向计分提示": reverse_reason,
            }
        except VariableAnalysisError:
            raise
        except Exception as exc:
            raise VariableAnalysisError(
                "分析变量“{0}”时发生未知错误。".format(variable_name)
            ) from exc

    def generate_variable_info(self) -> pd.DataFrame:
        """按照原始列顺序生成完整变量信息表。"""
        try:
            records = [
                self.analyze_variable(variable_name)
                for variable_name in self.get_variable_names()
            ]
            return pd.DataFrame(records, columns=self.INFORMATION_COLUMNS)
        except VariableAnalysisError:
            raise
        except Exception as exc:
            raise VariableAnalysisError("无法生成变量信息表。") from exc

    def get_dataset_overview(self) -> Dict[str, int]:
        """汇总样本量、变量数以及各主要变量角色的数量。"""
        try:
            information = self.generate_variable_info()
            role_counts = information["变量角色"].value_counts()
            return {
                "样本量": int(self._data.shape[0]),
                "变量数": int(self._data.shape[1]),
                "连续变量数量": int(
                    role_counts.get(self.ROLE_CONTINUOUS, 0)
                ),
                "分类变量数量": int(
                    role_counts.get(self.ROLE_CATEGORICAL, 0)
                ),
                "Likert变量数量": int(
                    role_counts.get(self.ROLE_LIKERT, 0)
                ),
                "分组变量数量": int(role_counts.get(self.ROLE_GROUP, 0)),
                "ID变量数量": int(role_counts.get(self.ROLE_ID, 0)),
                "日期变量数量": int(role_counts.get(self.ROLE_DATE, 0)),
            }
        except VariableAnalysisError:
            raise
        except Exception as exc:
            raise VariableAnalysisError("无法生成数据集概览。") from exc
