"""Psychology Analysis Engine 的独立数据清洗模块。"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd


FilePath = Union[str, Path]
KeepOption = Union[str, bool]


class DataCleaningError(Exception):
    """数据清洗模块所有自定义异常的基础类型。"""


class InvalidColumnError(DataCleaningError):
    """指定列不存在或列参数无效时抛出的异常。"""


class InvalidCleaningOptionError(DataCleaningError):
    """清洗选项不在允许范围内时抛出的异常。"""


class CleaningOperationError(DataCleaningError):
    """清洗操作无法安全完成时抛出的异常。"""


class DataCleaner:
    """在数据副本上执行清洗，并完整记录每一次成功操作。"""

    def __init__(self, data: pd.DataFrame) -> None:
        """复制输入数据，避免清洗过程意外修改调用者的原始数据。"""
        self._validate_dataframe(data)
        self._data = data.copy(deep=True)
        self._original_shape = tuple(data.shape)
        self._log = []  # type: List[Dict[str, Any]]

    @staticmethod
    def _validate_dataframe(data: pd.DataFrame) -> None:
        """确认输入对象是 pandas DataFrame。"""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data 必须是 pandas.DataFrame 数据表。")

    def _normalize_columns(
        self, columns: Optional[Sequence[str]], allow_none: bool = True
    ) -> Optional[List[str]]:
        """检查列参数并转换为稳定的列名列表。"""
        if columns is None:
            if allow_none:
                return None
            raise InvalidColumnError("必须至少指定一列。")
        if isinstance(columns, (str, bytes)):
            raise InvalidColumnError("columns 必须是列名列表，不能是单个字符串。")
        try:
            normalized = list(columns)
        except TypeError as exc:
            raise InvalidColumnError("columns 必须是可以遍历的列名列表。") from exc
        if not normalized:
            raise InvalidColumnError("columns 不能为空列表。")
        missing_columns = [
            column for column in normalized if column not in self._data.columns
        ]
        if missing_columns:
            raise InvalidColumnError(
                "以下列不存在：{0}".format(", ".join(map(str, missing_columns)))
            )
        return normalized

    @staticmethod
    def _validate_how(how: str) -> None:
        """确认缺失值删除规则只能是 any 或 all。"""
        if how not in ("any", "all"):
            raise InvalidCleaningOptionError("how 只能是 'any' 或 'all'。")

    @staticmethod
    def _validate_keep(keep: KeepOption) -> None:
        """确认重复值保留规则符合 pandas 约定。"""
        if keep not in ("first", "last", False):
            raise InvalidCleaningOptionError(
                "keep 只能是 'first'、'last' 或 False。"
            )

    def _record_operation(
        self,
        operation: str,
        details: Dict[str, Any],
        before_shape: Sequence[int],
        after_shape: Sequence[int],
    ) -> None:
        """把一次成功清洗操作追加到内部日志。"""
        self._log.append(
            {
                "时间": datetime.now().isoformat(timespec="seconds"),
                "操作": operation,
                "参数": json.dumps(details, ensure_ascii=False, sort_keys=True),
                "操作前行数": int(before_shape[0]),
                "操作前列数": int(before_shape[1]),
                "操作后行数": int(after_shape[0]),
                "操作后列数": int(after_shape[1]),
                "删除行数": int(before_shape[0] - after_shape[0]),
                "删除列数": int(before_shape[1] - after_shape[1]),
            }
        )

    def _apply_operation(
        self,
        operation: str,
        details: Dict[str, Any],
        transform: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> pd.DataFrame:
        """以原子方式执行操作，成功后才更新数据并写入日志。"""
        before_shape = self._data.shape
        working_data = self._data.copy(deep=True)
        try:
            cleaned_data = transform(working_data)
            self._validate_dataframe(cleaned_data)
        except DataCleaningError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise CleaningOperationError(
                "清洗操作“{0}”失败：{1}".format(operation, exc)
            ) from exc
        except Exception as exc:
            raise CleaningOperationError(
                "清洗操作“{0}”发生未知错误。".format(operation)
            ) from exc

        self._data = cleaned_data
        self._record_operation(
            operation, details, before_shape, self._data.shape
        )
        return self.get_data()

    def get_data(self) -> pd.DataFrame:
        """返回当前清洗结果的副本，防止外部代码绕过日志修改数据。"""
        return self._data.copy(deep=True)

    def get_missing_summary(self) -> pd.DataFrame:
        """返回每一列的缺失值数量和缺失率。"""
        try:
            missing_count = self._data.isna().sum()
            row_count = len(self._data.index)
            if row_count == 0:
                missing_rate = missing_count.astype(float)
            else:
                missing_rate = missing_count.div(row_count).mul(100)
            return pd.DataFrame(
                {
                    "列名": [str(column) for column in self._data.columns],
                    "缺失值数量": missing_count.tolist(),
                    "缺失率(%)": missing_rate.round(2).tolist(),
                }
            )
        except Exception as exc:
            raise CleaningOperationError("无法计算缺失值统计。") from exc

    def drop_missing_rows(
        self,
        columns: Optional[Sequence[str]] = None,
        how: str = "any",
    ) -> pd.DataFrame:
        """删除指定列中含缺失值的行，默认检查全部列。"""
        normalized = self._normalize_columns(columns)
        self._validate_how(how)

        def transform(data: pd.DataFrame) -> pd.DataFrame:
            """在工作副本上删除符合条件的缺失行。"""
            return data.dropna(axis=0, how=how, subset=normalized).reset_index(
                drop=True
            )

        return self._apply_operation(
            "删除含缺失值的行",
            {"columns": normalized, "how": how},
            transform,
        )

    def drop_missing_columns(self, how: str = "any") -> pd.DataFrame:
        """删除含缺失值的列，可选择删除任意缺失或全部缺失的列。"""
        self._validate_how(how)

        def transform(data: pd.DataFrame) -> pd.DataFrame:
            """在工作副本上删除符合条件的缺失列。"""
            return data.dropna(axis=1, how=how)

        return self._apply_operation(
            "删除含缺失值的列", {"how": how}, transform
        )

    def _fill_numeric_missing(
        self, method: str, columns: Optional[Sequence[str]]
    ) -> pd.DataFrame:
        """使用均值或中位数填补指定数值列。"""
        normalized = self._normalize_columns(columns)
        if normalized is None:
            normalized = [
                column
                for column in self._data.select_dtypes(
                    include="number"
                ).columns
                if self._data[column].isna().any()
            ]
        non_numeric = [
            column
            for column in normalized
            if not pd.api.types.is_numeric_dtype(self._data[column])
        ]
        if non_numeric:
            raise InvalidColumnError(
                "{0}填补只适用于数值列：{1}".format(
                    method, ", ".join(map(str, non_numeric))
                )
            )

        def transform(data: pd.DataFrame) -> pd.DataFrame:
            """计算填补值并替换数值列中的缺失值。"""
            for column in normalized:
                fill_value = (
                    data[column].mean()
                    if method == "均值"
                    else data[column].median()
                )
                if pd.isna(fill_value):
                    raise CleaningOperationError(
                        "列“{0}”全部缺失，无法进行{1}填补。".format(
                            column, method
                        )
                    )
                data[column] = data[column].fillna(fill_value)
            return data

        return self._apply_operation(
            "按{0}填补缺失值".format(method),
            {"columns": normalized},
            transform,
        )

    def fill_missing_with_mean(
        self, columns: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """使用各数值列自身的均值填补缺失值。"""
        return self._fill_numeric_missing("均值", columns)

    def fill_missing_with_median(
        self, columns: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """使用各数值列自身的中位数填补缺失值。"""
        return self._fill_numeric_missing("中位数", columns)

    def fill_missing_with_mode(
        self, columns: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """使用每列众数填补缺失值，支持数值列和分类列。"""
        normalized = self._normalize_columns(columns)
        if normalized is None:
            normalized = [
                column
                for column in self._data.columns
                if self._data[column].isna().any()
            ]

        def transform(data: pd.DataFrame) -> pd.DataFrame:
            """计算每列第一个众数并替换该列缺失值。"""
            for column in normalized:
                modes = data[column].dropna().mode()
                if modes.empty:
                    raise CleaningOperationError(
                        "列“{0}”全部缺失，无法进行众数填补。".format(column)
                    )
                data[column] = data[column].fillna(modes.iloc[0])
            return data

        return self._apply_operation(
            "按众数填补缺失值", {"columns": normalized}, transform
        )

    def drop_duplicates(self, keep: KeepOption = "first") -> pd.DataFrame:
        """按照整行内容删除完全重复的数据。"""
        self._validate_keep(keep)

        def transform(data: pd.DataFrame) -> pd.DataFrame:
            """删除整行重复记录并重建连续索引。"""
            return data.drop_duplicates(keep=keep).reset_index(drop=True)

        return self._apply_operation(
            "删除完全重复数据", {"keep": keep}, transform
        )

    def drop_duplicates_by_columns(
        self, columns: Sequence[str], keep: KeepOption = "first"
    ) -> pd.DataFrame:
        """根据指定列删除重复记录，并保留约定的一条记录。"""
        normalized = self._normalize_columns(columns, allow_none=False)
        self._validate_keep(keep)

        def transform(data: pd.DataFrame) -> pd.DataFrame:
            """按照指定列识别重复记录并重建连续索引。"""
            return data.drop_duplicates(
                subset=normalized, keep=keep
            ).reset_index(drop=True)

        return self._apply_operation(
            "按指定列删除重复数据",
            {"columns": normalized, "keep": keep},
            transform,
        )

    def get_dimension_change(self) -> Dict[str, int]:
        """比较初始数据和当前数据的行列维度变化。"""
        try:
            current_shape = self._data.shape
            return {
                "原始行数": int(self._original_shape[0]),
                "原始列数": int(self._original_shape[1]),
                "当前行数": int(current_shape[0]),
                "当前列数": int(current_shape[1]),
                "减少行数": int(self._original_shape[0] - current_shape[0]),
                "减少列数": int(self._original_shape[1] - current_shape[1]),
            }
        except Exception as exc:
            raise CleaningOperationError("无法计算数据维度变化。") from exc

    def get_cleaning_log(self) -> pd.DataFrame:
        """以 DataFrame 形式返回全部成功清洗操作。"""
        columns = [
            "时间",
            "操作",
            "参数",
            "操作前行数",
            "操作前列数",
            "操作后行数",
            "操作后列数",
            "删除行数",
            "删除列数",
        ]
        try:
            return pd.DataFrame(self._log, columns=columns)
        except Exception as exc:
            raise CleaningOperationError("无法生成清洗日志。") from exc

    def export_cleaning_log(self, file_path: FilePath) -> Path:
        """把清洗日志导出为 UTF-8 BOM 编码的 CSV 文件。"""
        try:
            path = Path(file_path).expanduser()
        except (TypeError, ValueError) as exc:
            raise CleaningOperationError("日志路径必须是字符串或 Path。") from exc
        if path.suffix.lower() != ".csv":
            raise CleaningOperationError("清洗日志目前只支持导出为 .csv 文件。")
        if not path.parent.exists():
            raise CleaningOperationError(
                "日志输出文件夹不存在：{0}".format(path.parent)
            )
        try:
            self.get_cleaning_log().to_csv(
                path, index=False, encoding="utf-8-sig"
            )
        except (OSError, PermissionError) as exc:
            raise CleaningOperationError(
                "无法写入清洗日志：{0}".format(path)
            ) from exc
        except Exception as exc:
            raise CleaningOperationError("导出清洗日志时发生未知错误。") from exc
        return path
