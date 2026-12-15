"""Excel、CSV、SPSS (.sav) 文件读取、元数据提取与数据基础检查模块。"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from analysis.dataset_meta import DatasetMetadata, normalize_code_key


FilePath = Union[str, Path]
SheetName = Union[str, int]


class DataReaderError(Exception):
    """数据读取模块的基础异常。"""


class UnsupportedFileError(DataReaderError):
    """文件格式不受支持时抛出的异常。"""


class DataFileNotFoundError(DataReaderError):
    """数据文件不存在时抛出的异常。"""


class DataFileReadError(DataReaderError):
    """数据文件存在但无法读取时抛出的异常。"""


def _validate_file(file_path: FilePath, allowed_suffixes: List[str]) -> Path:
    """检查文件是否存在，并确认文件扩展名是否符合要求。"""
    try:
        path = Path(file_path).expanduser()
    except (TypeError, ValueError) as exc:
        raise DataFileReadError("文件路径必须是字符串或 Path 对象。") from exc

    if not path.exists():
        raise DataFileNotFoundError("找不到数据文件：{0}".format(path))
    if not path.is_file():
        raise DataFileReadError("指定路径不是文件：{0}".format(path))
    if path.suffix.lower() not in allowed_suffixes:
        raise UnsupportedFileError(
            "不支持文件格式 {0}，允许的格式为：{1}".format(
                path.suffix or "无扩展名", ", ".join(allowed_suffixes)
            )
        )
    return path


def _validate_dataframe(data: pd.DataFrame) -> None:
    """确认传入对象是 pandas 数据表，避免后续函数产生难懂错误。"""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data 必须是 pandas.DataFrame 数据表。")


def read_excel(
    file_path: FilePath,
    sheet_name: SheetName = 0,
    header: Optional[int] = 0,
) -> pd.DataFrame:
    """读取 Excel 文件，并返回 pandas 数据表。"""
    path = _validate_file(file_path, [".xlsx", ".xls"])
    try:
        return pd.read_excel(path, sheet_name=sheet_name, header=header)
    except (ValueError, ImportError, OSError) as exc:
        raise DataFileReadError(
            "Excel 文件无法读取：{0}。原始原因：{1}".format(path, exc)
        ) from exc
    except Exception as exc:
        raise DataFileReadError(
            "读取 Excel 文件时发生未知错误：{0}".format(path)
        ) from exc


def read_csv(
    file_path: FilePath,
    encoding: str = "utf-8-sig",
    separator: str = ",",
) -> pd.DataFrame:
    """按指定编码和分隔符读取 CSV 文件，多编码自动回退。"""
    path = _validate_file(file_path, [".csv"])
    encodings = [encoding, "utf-8-sig", "gbk", "gb2312", "gb18030", "latin1"]
    seen = set()
    unique_encodings = [e for e in encodings if not (e in seen or seen.add(e))]

    last_exc = None
    for enc in unique_encodings:
        try:
            return pd.read_csv(path, encoding=enc, sep=separator)
        except (UnicodeDecodeError, UnicodeError):
            continue
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            last_exc = exc
            break
        except Exception as exc:
            last_exc = exc
            break

    if last_exc:
        raise DataFileReadError(
            "CSV 文件无法读取：{0}。原始原因：{1}".format(path, last_exc)
        ) from last_exc
    raise DataFileReadError(
        "CSV 编码无法自动解析，尝试过的编码：{0}".format(", ".join(unique_encodings))
    )



def read_sav(file_path: FilePath) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """读取 IBM SPSS Statistics (.sav / .zsav) 文件并完整提取变量与值标签。"""
    path = _validate_file(file_path, [".sav", ".zsav"])
    try:
        import pyreadstat
    except ImportError as exc:
        raise DataFileReadError(
            "未安装 pyreadstat，无法读取 SPSS .sav 文件。"
        ) from exc

    try:
        df, meta = pyreadstat.read_sav(str(path), apply_value_formats=False)
        var_labels = dict(getattr(meta, "column_names_to_labels", {}) or {})
        raw_val_labels = getattr(meta, "variable_value_labels", {}) or {}
        val_labels: Dict[str, Dict[str, str]] = {}
        for col, mapping in raw_val_labels.items():
            if isinstance(mapping, dict):
                val_labels[str(col)] = {
                    normalize_code_key(k): str(v) for k, v in mapping.items()
                }
        measures = dict(getattr(meta, "variable_measure", {}) or {})
        ds_meta = DatasetMetadata(
            variable_labels=var_labels,
            value_labels=val_labels,
            measure_types=measures,
        )
        return df, ds_meta
    except Exception as exc:
        raise DataFileReadError(
            "SPSS .sav 文件无法读取：{0}。原始原因：{1}".format(path, exc)
        ) from exc


def write_sav_with_metadata(
    data: pd.DataFrame,
    file_path: FilePath,
    metadata: Optional[DatasetMetadata] = None,
) -> Path:
    """将 DataFrame 与变量/值标签写入 SPSS .sav 文件。"""
    _validate_dataframe(data)
    try:
        import pyreadstat
    except ImportError as exc:
        raise DataFileReadError(
            "未安装 pyreadstat，无法导出 SPSS .sav 文件。"
        ) from exc

    path = Path(file_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    export_df = data.copy()

    # 规范列名以符合 SPSS 变量名规范（去空格及首字符合法化，避免 pyreadstat 报错）
    col_map: Dict[str, str] = {}
    used_names = set()
    for idx, col in enumerate(export_df.columns):
        base = str(col).strip().replace(" ", "_").replace("-", "_").replace(".", "_")
        if not base or base[0].isdigit():
            base = f"v_{base or idx + 1}"
        candidate = base
        suffix_num = 1
        while candidate in used_names:
            candidate = f"{base}_{suffix_num}"
            suffix_num += 1
        used_names.add(candidate)
        col_map[str(col)] = candidate
    export_df.columns = [col_map[str(c)] for c in export_df.columns]

    var_labels: Dict[str, str] = {}
    val_labels: Dict[str, Dict[Any, str]] = {}
    measures: Dict[str, str] = {}

    if metadata is not None:
        for orig_col, new_col in col_map.items():
            if orig_col in metadata.variable_labels:
                var_labels[new_col] = metadata.variable_labels[orig_col]
            elif orig_col != new_col:
                var_labels[new_col] = orig_col
            if orig_col in metadata.measure_types:
                measures[new_col] = metadata.measure_types[orig_col]
            if orig_col in metadata.value_labels:
                # 若该列在 DataFrame 中为数值型，尝试把编码键还原为 int/float，匹配 pyreadstat 要求
                is_num = pd.api.types.is_numeric_dtype(export_df[new_col].dtype)
                converted_map: Dict[Any, str] = {}
                for k_str, label in metadata.value_labels[orig_col].items():
                    if is_num:
                        try:
                            num_val = float(k_str)
                            converted_key: Any = int(num_val) if num_val.is_integer() else num_val
                            converted_map[converted_key] = label
                            continue
                        except (TypeError, ValueError):
                            pass
                    converted_map[str(k_str)] = label
                if converted_map:
                    val_labels[new_col] = converted_map

    try:
        pyreadstat.write_sav(
            export_df,
            str(path),
            column_labels=var_labels or None,
            variable_value_labels=val_labels or None,
            variable_measure=measures or None,
        )
    except Exception as exc:
        raise DataFileReadError(
            "SPSS .sav 文件导出失败：{0}。原始原因：{1}".format(path, exc)
        ) from exc
    return path


def read_data_with_metadata(
    file_path: FilePath,
) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """根据扩展名读取 Excel、CSV 或 SPSS (.sav) 数据及配套元信息。"""
    try:
        suffix = Path(file_path).suffix.lower()
    except (TypeError, ValueError) as exc:
        raise DataFileReadError("文件路径必须是字符串或 Path 对象。") from exc

    if suffix in [".xlsx", ".xls"]:
        return read_excel(file_path), DatasetMetadata()
    if suffix == ".csv":
        return read_csv(file_path), DatasetMetadata()
    if suffix in [".sav", ".zsav"]:
        return read_sav(file_path)
    raise UnsupportedFileError(
        "仅支持 .sav、.zsav、.xlsx、.xls 和 .csv 文件，当前格式为：{0}".format(
            suffix or "无扩展名"
        )
    )


def read_data_file(file_path: FilePath) -> pd.DataFrame:
    """根据扩展名自动选择 Excel、CSV 或 SPSS 读取函数并返回 DataFrame。"""
    df, _ = read_data_with_metadata(file_path)
    return df


def get_first_rows(data: pd.DataFrame, row_count: int = 10) -> pd.DataFrame:
    """返回数据表开头的指定行数，默认返回前十行。"""
    _validate_dataframe(data)
    if not isinstance(row_count, int) or isinstance(row_count, bool):
        raise TypeError("row_count 必须是整数。")
    if row_count <= 0:
        raise ValueError("row_count 必须大于 0。")
    return data.head(row_count).copy()


def get_column_names(data: pd.DataFrame) -> List[str]:
    """返回数据表中的全部列名。"""
    _validate_dataframe(data)
    return [str(column) for column in data.columns]


def get_data_types(data: pd.DataFrame) -> pd.DataFrame:
    """返回每一列的名称和 pandas 数据类型。"""
    _validate_dataframe(data)
    return pd.DataFrame(
        {
            "列名": get_column_names(data),
            "数据类型": [str(data_type) for data_type in data.dtypes],
        }
    )


def count_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """统计每列缺失值的数量和百分比。"""
    _validate_dataframe(data)
    missing_count = data.isna().sum()
    row_count = len(data.index)
    if row_count == 0:
        missing_percent = missing_count.astype(float)
    else:
        missing_percent = missing_count.div(row_count).mul(100)
    return pd.DataFrame(
        {
            "列名": get_column_names(data),
            "缺失值数量": missing_count.tolist(),
            "缺失值百分比": missing_percent.round(2).tolist(),
        }
    )


def get_basic_info(data: pd.DataFrame) -> Dict[str, Any]:
    """汇总数据行列数、缺失情况、重复行和内存占用。"""
    _validate_dataframe(data)
    row_count, column_count = data.shape
    missing_count = int(data.isna().sum().sum())
    total_cells = int(row_count * column_count)
    missing_percent = (
        round(missing_count / total_cells * 100, 2) if total_cells else 0.0
    )
    return {
        "行数": int(row_count),
        "列数": int(column_count),
        "总单元格数": total_cells,
        "缺失值总数": missing_count,
        "缺失值总百分比": missing_percent,
        "完整行数": int(data.dropna().shape[0]),
        "重复行数": int(data.duplicated().sum()),
        "内存占用字节": int(data.memory_usage(deep=True).sum()),
    }


def inspect_data(data: pd.DataFrame) -> Dict[str, Any]:
    """一次性生成前十行、列名、类型、缺失值和基本信息。"""
    _validate_dataframe(data)
    return {
        "前十行": get_first_rows(data),
        "列名": get_column_names(data),
        "数据类型": get_data_types(data),
        "缺失值统计": count_missing_values(data),
        "基本信息": get_basic_info(data),
    }
