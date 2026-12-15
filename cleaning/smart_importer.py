"""面向非统计专业与问卷星/Excel 用户的智能数据导入与自动体检模块。

自动完成：
1. 清理问卷星常见非分析列（序号、提交时间、耗时、来源、IP 等）并标注跳过，不误入统计分析；
2. 识别并自动转换常见中文/英文 5 点与 7 点李克特文字选项（支持 A./1、/(5) 前缀）为标准数字编码，
   同时把原始中文选项写入 DatasetMetadata.value_labels，确保图表与 SPSS .sav 保留可读中文；
3. 识别二分类/多分类中文文本分组列（如 性别=男/女、分组=实验组/对照组），自动编码并保存值标签；
4. 统一清理空白、NA、无、跳过、-99/-999 等伪缺失值；
5. 自动识别同前缀量表题组（如 anx_1..anx_5r、Q1_1..Q1_5）、反向计分题及前后测配对变量；
6. 生成数据健康评分与全中文大白话导入体检说明。
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.dataset_meta import DatasetMetadata, normalize_code_key


# 常见非分析列关键词（问卷星、见数、Credamo、腾讯问卷、通用调查）
_SKIP_COL_KEYWORDS = (
    "序号",
    "编号",
    "提交答卷时间",
    "提交时间",
    "答卷时间",
    "开始时间",
    "结束时间",
    "填写时间",
    "所用时间",
    "答题时长",
    "耗时",
    "来源详情",
    "来自ip",
    "ip地址",
    "微信昵称",
    "openid",
    "timestamp",
    "submit_time",
    "start_time",
    "duration",
    "ip_address",
    "user_agent",
    "respondent_id",
    "participant_id",
    "subject_id",
)
_SKIP_COL_EXACT = {"id", "no", "no.", "index", "来源", "ip", "渠道", "姓名", "手机号", "邮箱", "备注"}

# 常见缺失值字符串标记
_MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "nil",
    "-",
    "--",
    "无",
    "空",
    "(空)",
    "（空）",
    "跳过",
    "(跳过)",
    "（跳过）",
    "未填",
    "缺失",
    "-99",
    "-999",
    "999",
}

# 5 点李克特文字量表模板（文本 -> 分值）
_LIKERT_5_TEMPLATES: List[Tuple[str, Dict[str, int], Dict[str, str]]] = [
    (
        "5点同意度量表",
        {
            "非常不同意": 1, "完全不同意": 1, "很不赞同": 1, "非常不赞同": 1, "极不同意": 1, "strongly disagree": 1,
            "比较不同意": 2, "不太同意": 2, "不同意": 2, "不赞同": 2, "disagree": 2,
            "一般": 3, "不确定": 3, "中立": 3, "说不清": 3, "不好说": 3, "neutral": 3, "neither": 3,
            "比较同意": 4, "基本同意": 4, "同意": 4, "赞同": 4, "agree": 4,
            "非常同意": 5, "完全同意": 5, "很赞同": 5, "非常赞同": 5, "极同意": 5, "strongly agree": 5,
        },
        {"1": "非常不同意", "2": "比较不同意", "3": "一般", "4": "比较同意", "5": "非常同意"},
    ),
    (
        "5点符合度量表",
        {
            "完全不符合": 1, "非常不符合": 1, "极不符合": 1, "很不符合": 1,
            "比较不符合": 2, "不太符合": 2, "不符合": 2, "基本不符合": 2,
            "一般": 3, "不确定": 3, "有时符合": 3, "说不清": 3, "中立": 3,
            "比较符合": 4, "基本符合": 4, "符合": 4, "较符合": 4,
            "完全符合": 5, "非常符合": 5, "极符合": 5, "很符合": 5,
        },
        {"1": "完全不符合", "2": "比较不符合", "3": "一般", "4": "比较符合", "5": "完全符合"},
    ),
    (
        "5点频率量表",
        {
            "从不": 1, "从来没有": 1, "从没有": 1, "几乎从不": 1, "没有": 1, "never": 1,
            "很少": 2, "偶尔": 2, "极少": 2, "rarely": 2, "seldom": 2,
            "有时": 3, "有时候": 3, "一般": 3, "sometimes": 3,
            "经常": 4, "常常": 4, "多数时候": 4, "often": 4,
            "总是": 5, "一直": 5, "每次": 5, "每天": 5, "几乎总是": 5, "always": 5,
        },
        {"1": "从不", "2": "很少", "3": "有时", "4": "经常", "5": "总是"},
    ),
    (
        "5点满意度量表",
        {
            "非常不满意": 1, "很不满意": 1, "极不满意": 1, "完全不满意": 1,
            "比较不满意": 2, "不太满意": 2, "不满意": 2,
            "一般": 3, "中立": 3, "不确定": 3,
            "比较满意": 4, "基本满意": 4, "满意": 4,
            "非常满意": 5, "很满意": 5, "极满意": 5, "完全满意": 5,
        },
        {"1": "非常不满意", "2": "比较不满意", "3": "一般", "4": "比较满意", "5": "非常满意"},
    ),
]

# 7 点李克特文字量表模板（文本 -> 分值）
_LIKERT_7_TEMPLATES: List[Tuple[str, Dict[str, int], Dict[str, str]]] = [
    (
        "7点同意度量表",
        {
            "非常不同意": 1, "完全不同意": 1, "极不同意": 1,
            "不同意": 2, "很不同意": 2,
            "比较不同意": 3, "有点不同意": 3, "略不同意": 3,
            "一般": 4, "不确定": 4, "中立": 4,
            "比较同意": 5, "有点同意": 5, "略同意": 5,
            "同意": 6, "很同意": 6,
            "非常同意": 7, "完全同意": 7, "极同意": 7,
        },
        {
            "1": "非常不同意", "2": "不同意", "3": "有点不同意",
            "4": "一般", "5": "有点同意", "6": "同意", "7": "非常同意",
        },
    ),
    (
        "7点符合度量表",
        {
            "完全不符合": 1, "非常不符合": 1,
            "不符合": 2, "很不符合": 2,
            "比较不符合": 3, "有点不符合": 3, "不太符合": 3,
            "一般": 4, "不确定": 4, "中立": 4,
            "比较符合": 5, "有点符合": 5, "较符合": 5,
            "符合": 6, "很符合": 6,
            "完全符合": 7, "非常符合": 7,
        },
        {
            "1": "完全不符合", "2": "不符合", "3": "有点不符合",
            "4": "一般", "5": "有点符合", "6": "符合", "7": "完全符合",
        },
    ),
]

_PREFIX_STRIP_RE = re.compile(r"^\s*(?:[\(（【\[]?\s*[A-Ga-g0-9]{1,2}\s*[\)）】\]]?[\.\、\-\:\s：]+)\s*")
_LEADING_NUM_RE = re.compile(r"^\s*[\(（]?\s*([1-9])\s*[\)）]?(?:[\.\、\-\:\s：分]+(.*))?$")
_ITEM_PREFIX_RE = re.compile(r"^(.+?)[_\-\s]?(\d{1,2})([rR]|_r|_R|-r|-R|\(反向\)|（反向）)?$")
_REVERSE_HINT_RE = re.compile(r"(?:[_\-]r$|r$|反向|逆向|\(r\)|（r）)", re.IGNORECASE)


@dataclass
class SmartDatasetProfile:
    """智能导入后的全量数据体检画像。"""

    n_rows: int = 0
    n_cols: int = 0
    missing_cells: int = 0
    missing_ratio: float = 0.0
    duplicate_rows: int = 0
    health_score: int = 100
    skipped_columns: List[str] = field(default_factory=list)
    converted_likert_columns: Dict[str, str] = field(default_factory=dict)
    converted_categorical_columns: Dict[str, Dict[str, str]] = field(default_factory=dict)
    continuous_columns: List[str] = field(default_factory=list)
    grouping_columns: List[str] = field(default_factory=list)
    binary_columns: List[str] = field(default_factory=list)
    scale_groups: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    paired_candidates: List[Tuple[str, str]] = field(default_factory=list)
    onboarding_notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "missing_cells": self.missing_cells,
            "missing_ratio": round(self.missing_ratio, 4),
            "duplicate_rows": self.duplicate_rows,
            "health_score": self.health_score,
            "skipped_columns": list(self.skipped_columns),
            "converted_likert_columns": dict(self.converted_likert_columns),
            "converted_categorical_columns": dict(self.converted_categorical_columns),
            "continuous_columns": list(self.continuous_columns),
            "grouping_columns": list(self.grouping_columns),
            "binary_columns": list(self.binary_columns),
            "scale_groups": dict(self.scale_groups),
            "paired_candidates": [list(p) for p in self.paired_candidates],
            "onboarding_notes": list(self.onboarding_notes),
            "warnings": list(self.warnings),
        }


def _clean_text_token(val: Any) -> str:
    text = str(val).strip()
    stripped = _PREFIX_STRIP_RE.sub("", text).strip()
    return stripped or text


def _is_skip_column(col_name: str, series: pd.Series) -> bool:
    low = str(col_name).strip().lower()
    if low in _SKIP_COL_EXACT:
        return True
    for kw in _SKIP_COL_KEYWORDS:
        if kw in low:
            return True
    # 像 "1、序号" 这类带题号前缀的问卷星非分析列
    no_prefix = _PREFIX_STRIP_RE.sub("", low).strip()
    if no_prefix in _SKIP_COL_EXACT:
        return True
    for kw in _SKIP_COL_KEYWORDS:
        if kw in no_prefix:
            return True
    # 若是长自由文本（平均字数 > 20 且几乎不重复）也跳过
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna().astype(str).str.strip()
        if len(non_null) >= 10:
            avg_len = float(non_null.str.len().mean())
            uniq_ratio = float(non_null.nunique()) / max(len(non_null), 1)
            if avg_len > 20 and uniq_ratio > 0.7:
                return True
    return False


def _try_convert_likert_series(series: pd.Series) -> Optional[Tuple[pd.Series, str, Dict[str, str]]]:
    """尝试把中文/英文李克特文字序列转为 1..5 或 1..7 数值编码，并保留原始值标签。"""
    non_null = series.dropna()
    if len(non_null) == 0:
        return None
    raw_texts = [str(v).strip() for v in non_null.tolist()]
    cleaned_unique = {_clean_text_token(t).lower(): t for t in raw_texts if t}
    if not cleaned_unique or len(cleaned_unique) > 9:
        return None

    # 1. 先检查是否全部包含明确前缀数字且后跟中文描述（如 "1.非常不同意", "5 非常同意"）
    prefix_num_map: Dict[str, Tuple[int, str]] = {}
    all_prefixed = True
    for raw in set(raw_texts):
        m = _LEADING_NUM_RE.match(raw)
        if m and m.group(2) and len(m.group(2).strip()) >= 1:
            code = int(m.group(1))
            prefix_num_map[raw] = (code, m.group(2).strip())
        else:
            all_prefixed = False
            break
    if all_prefixed and 2 <= len(prefix_num_map) <= 7:
        codes = {v[0] for v in prefix_num_map.values()}
        if min(codes) >= 1 and max(codes) <= 7:
            val_labels = {str(code): lbl for code, lbl in sorted(set(prefix_num_map.values()))}
            converted = series.map(
                lambda x: np.nan if pd.isna(x) else prefix_num_map.get(str(x).strip(), (np.nan, ""))[0]
            )
            return converted.astype(float), f"{max(codes)}点数字前缀李克特量表", val_labels

    # 2. 尝试 7 点模板（仅当存在中间 7 点特有词如“有点同意/有点不同意”或唯一值 > 5）
    has_7_cue = len(cleaned_unique) > 5 or any(
        any(k in tok for k in ("有点", "略")) for tok in cleaned_unique
    )
    templates_to_try = (_LIKERT_7_TEMPLATES + _LIKERT_5_TEMPLATES) if has_7_cue else (_LIKERT_5_TEMPLATES + _LIKERT_7_TEMPLATES)

    for tpl_name, word_map, default_labels in templates_to_try:
        matched = 0
        observed_labels: Dict[str, str] = {}
        raw_to_code: Dict[str, int] = {}
        for raw in set(raw_texts):
            tok = _clean_text_token(raw).lower()
            code = word_map.get(tok)
            if code is None:
                # 兜底尝试纯数字字符串（混杂情形如 "1" 和 "非常同意"）
                if tok.isdigit() and 1 <= int(tok) <= 7:
                    code = int(tok)
            if code is not None:
                matched += 1
                raw_to_code[raw] = code
                observed_labels.setdefault(str(code), _clean_text_token(raw))

        ratio = matched / max(len(set(raw_texts)), 1)
        if ratio >= 0.85 and len(raw_to_code) >= 2:
            final_labels = dict(default_labels)
            final_labels.update(observed_labels)
            converted = series.map(
                lambda x: np.nan if pd.isna(x) else raw_to_code.get(str(x).strip(), np.nan)
            )
            return converted.astype(float), tpl_name, final_labels

    return None


def _try_convert_categorical_text_series(
    col_name: str, series: pd.Series
) -> Optional[Tuple[pd.Series, Dict[str, str]]]:
    """将短文本分类列（如 男/女、大一~大四、实验组/对照组）自动映射为 SPSS 兼容整数编码并保留值标签。"""
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if len(non_null) < 4:
        return None
    unique_vals = list(dict.fromkeys(non_null.tolist()))
    if not (2 <= len(unique_vals) <= 10):
        return None
    if float(non_null.str.len().mean()) > 16:
        return None

    # 对常见中文顺序做人性化排序
    preferred_orders = [
        ["男", "女"],
        ["对照组", "控制组", "等待控制组", "实验组", "干预组", "正念训练组", "认知行为组"],
        ["大一", "大二", "大三", "大四", "研一", "研二", "研三", "博士"],
        ["高中及以下", "专科", "大专", "本科", "硕士", "博士"],
        ["否", "是"],
        ["低", "中", "高"],
    ]
    ordered = list(unique_vals)
    for pref in preferred_orders:
        if all(u in pref for u in unique_vals):
            ordered = sorted(unique_vals, key=lambda v: pref.index(v))
            break

    mapping = {txt: idx for idx, txt in enumerate(ordered, start=1)}
    val_labels = {str(idx): txt for txt, idx in mapping.items()}
    converted = series.map(lambda x: np.nan if pd.isna(x) else mapping.get(str(x).strip(), np.nan))
    return converted.astype(float), val_labels


def _detect_scale_groups(
    df: pd.DataFrame,
    meta: DatasetMetadata,
    skipped_cols: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """自动发现同前缀量表题组（如 anx_1..anx_5r, mind_1..mind_5, Q1_1..Q1_5）与反向题。"""
    skipped_set = set(skipped_cols)
    buckets: Dict[str, List[Tuple[int, str]]] = {}

    for col in df.columns:
        if col in skipped_set:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        vals = df[col].dropna()
        if len(vals) < 5:
            continue
        # 仅将取值像李克特量表（整数或半整数，范围在 0~10 内，且至少有 2 个不同取值）的题纳入候选
        vmin, vmax = float(vals.min()), float(vals.max())
        if vmin < 0 or vmax > 10 or vals.nunique() < 2 or vals.nunique() > 10:
            continue
        if not np.all(np.isclose(vals.values, np.round(vals.values), atol=1e-6)):
            continue

        m = _ITEM_PREFIX_RE.match(str(col).strip())
        if not m:
            continue
        prefix = m.group(1).strip("_- ")
        num = int(m.group(2))
        if not prefix:
            continue
        buckets.setdefault(prefix, []).append((num, col))

    groups: Dict[str, Dict[str, Any]] = {}
    for prefix, pairs in buckets.items():
        if len(pairs) < 3:
            continue
        pairs_sorted = sorted(pairs, key=lambda x: x[0])
        items = [c for _, c in pairs_sorted]
        reverse_items = []
        for c in items:
            lbl = meta.display_var(c)
            if _REVERSE_HINT_RE.search(c) or "反向" in lbl or "逆向" in lbl:
                reverse_items.append(c)
        all_vals = pd.concat([df[c].dropna() for c in items])
        smin = int(round(float(all_vals.min())))
        smax = int(round(float(all_vals.max())))
        # 推断量表可读中文名
        first_lbl = meta.display_var(items[0])
        if first_lbl != items[0] and ("题" in first_lbl or "_" in first_lbl):
            display_name = re.split(r"题\d|[_－-]", first_lbl)[0].strip() + "量表"
        else:
            display_name = f"{prefix.upper()} 量表 ({len(items)}题)"
        groups[prefix] = {
            "items": items,
            "reverse_items": reverse_items,
            "scale_min": min(1, smin) if smin >= 1 else smin,
            "scale_max": max(5, smax) if smax <= 5 else smax,
            "display_name": display_name,
        }
    return groups


def _detect_paired_candidates(cols: Sequence[str], meta: DatasetMetadata) -> List[Tuple[str, str]]:
    """自动识别前测/后测配对变量（如 pre_score / post_score 或 焦虑前测 / 焦虑后测）。"""
    pairs: List[Tuple[str, str]] = []
    col_set = set(cols)
    for col in cols:
        low = col.lower()
        if "pre" in low:
            cand = re.sub(r"pre", "post", col, flags=re.IGNORECASE)
            if cand in col_set and cand != col:
                pairs.append((col, cand))
        elif "前测" in col:
            cand = col.replace("前测", "后测")
            if cand in col_set and cand != col:
                pairs.append((col, cand))
        elif "前" in meta.display_var(col):
            lbl_post = meta.display_var(col).replace("前", "后")
            for other in cols:
                if other != col and meta.display_var(other) == lbl_post:
                    pairs.append((col, other))
                    break
    # 去重
    seen = set()
    unique_pairs = []
    for a, b in pairs:
        if (a, b) not in seen:
            seen.add((a, b))
            unique_pairs.append((a, b))
    return unique_pairs


def smart_preprocess_dataframe(
    raw_df: pd.DataFrame,
    meta: Optional[DatasetMetadata] = None,
) -> Tuple[pd.DataFrame, DatasetMetadata, SmartDatasetProfile]:
    """对导入的原始数据做无感智能预处理与体检，返回 (清洗后DF, 更新后Metadata, 体检画像)。"""
    df = raw_df.copy(deep=True)
    # 清理列名前后空白
    rename_map = {}
    seen_names: Dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        clean = str(col).strip()
        if not clean or clean.lower().startswith("unnamed:"):
            clean = f"var_{idx + 1}"
        if clean in seen_names:
            seen_names[clean] += 1
            clean = f"{clean}_{seen_names[clean]}"
        else:
            seen_names[clean] = 1
        rename_map[col] = clean
    df.rename(columns=rename_map, inplace=True)

    meta_out = DatasetMetadata.from_dict(meta.to_dict()) if meta is not None else DatasetMetadata()
    profile = SmartDatasetProfile(n_rows=int(len(df)), n_cols=int(len(df.columns)))

    # 1. 统一伪缺失值标记（仅对 object / string 列）
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(
                lambda x: np.nan
                if (pd.isna(x) or str(x).strip().lower() in _MISSING_TOKENS)
                else str(x).strip()
            )

    # 2. 识别跳过列、尝试数值化、李克特文字转数字、短文本分类编码
    for col in df.columns:
        ser = df[col]
        if _is_skip_column(col, ser):
            profile.skipped_columns.append(col)
            continue

        if pd.api.types.is_numeric_dtype(ser):
            continue

        # 尝试纯数字字符串直接转数字（如问卷星导出带引号的数字列）
        non_null = ser.dropna()
        if len(non_null) > 0:
            numeric_try = pd.to_numeric(non_null, errors="coerce")
            if float(numeric_try.notna().mean()) >= 0.92:
                df[col] = pd.to_numeric(ser, errors="coerce")
                continue

        # 尝试李克特文字选项转换
        likert_res = _try_convert_likert_series(ser)
        if likert_res is not None:
            conv_ser, tpl_name, val_labels = likert_res
            df[col] = conv_ser
            profile.converted_likert_columns[col] = tpl_name
            if col not in meta_out.value_labels:
                meta_out.value_labels[col] = val_labels
            meta_out.set_measure_type(col, "ordinal")
            continue

        # 尝试短文本分类列转 SPSS 整数编码 + 保留中文值标签
        cat_res = _try_convert_categorical_text_series(col, ser)
        if cat_res is not None:
            conv_ser, val_labels = cat_res
            df[col] = conv_ser
            profile.converted_categorical_columns[col] = val_labels
            if col not in meta_out.value_labels:
                meta_out.value_labels[col] = val_labels
            meta_out.set_measure_type(col, "nominal")
            continue

    # 3. 检测量表题组与变量角色
    profile.scale_groups = _detect_scale_groups(df, meta_out, profile.skipped_columns)
    all_scale_items = {item for grp in profile.scale_groups.values() for item in grp["items"]}

    skipped_set = set(profile.skipped_columns)
    for col in df.columns:
        if col in skipped_set:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        ser = df[col].dropna()
        n_uniq = int(ser.nunique())
        if n_uniq <= 1:
            continue

        measure_hint = meta_out.measure_types.get(col, "")
        has_val_labels = col in meta_out.value_labels
        is_int_like = bool(np.all(np.isclose(ser.values, np.round(ser.values), atol=1e-6)))

        if col in all_scale_items:
            continue

        if measure_hint == "nominal" or (has_val_labels and n_uniq <= 8) or (is_int_like and 2 <= n_uniq <= 6 and measure_hint != "scale"):
            profile.grouping_columns.append(col)
            if n_uniq == 2:
                profile.binary_columns.append(col)
        else:
            profile.continuous_columns.append(col)

    # 若数据集全是问卷量表题项而没有总分/均分列，把题项也备选或自动建议合成维度分
    if not profile.continuous_columns and all_scale_items:
        profile.continuous_columns = [c for c in df.columns if c in all_scale_items]

    profile.paired_candidates = _detect_paired_candidates(profile.continuous_columns, meta_out)

    # 4. 计算缺失率、重复行与数据健康评分
    analysis_cols = [c for c in df.columns if c not in skipped_set]
    if analysis_cols and len(df) > 0:
        sub = df[analysis_cols]
        profile.missing_cells = int(sub.isna().sum().sum())
        profile.missing_ratio = float(profile.missing_cells) / float(max(sub.size, 1))
        profile.duplicate_rows = int(sub.duplicated().sum())

    score = 100
    if profile.missing_ratio > 0.15:
        score -= 25
    elif profile.missing_ratio > 0.05:
        score -= 12
    elif profile.missing_cells > 0:
        score -= 5
    if profile.duplicate_rows > 0:
        score -= min(15, 3 + profile.duplicate_rows)
    if profile.n_rows < 20:
        score -= 15
    profile.health_score = max(40, min(100, score))

    # 5. 生成通俗易懂的中文体检引导说明
    profile.onboarding_notes.append(
        f"共读取 {profile.n_rows} 份有效问卷/被试样本，识别出 {len(profile.continuous_columns)} 个核心指标、"
        f"{len(profile.grouping_columns)} 个分组变量与 {len(profile.scale_groups)} 组量表题项。"
    )
    if profile.converted_likert_columns:
        profile.onboarding_notes.append(
            f"已自动将 {len(profile.converted_likert_columns)} 列中文选项（如“非常同意~非常不同意”）转为标准数字分值，并保留中文标签用于出图。"
        )
    if profile.converted_categorical_columns:
        names = "、".join(list(profile.converted_categorical_columns.keys())[:4])
        profile.onboarding_notes.append(
            f"已自动将 {len(profile.converted_categorical_columns)} 个文字分组列（{names}）编码为标准 SPSS 分类变量，图表与表格仍显示原中文名称。"
        )
    if profile.skipped_columns:
        names = "、".join(profile.skipped_columns[:4])
        profile.onboarding_notes.append(
            f"已智能跳过 {len(profile.skipped_columns)} 个编号/时间类非分析列（{names}），避免干扰统计结果。"
        )
    if profile.scale_groups:
        rev_cnt = sum(len(g["reverse_items"]) for g in profile.scale_groups.values())
        if rev_cnt > 0:
            profile.onboarding_notes.append(
                f"已自动识别 {len(profile.scale_groups)} 套量表题组，并检测到 {rev_cnt} 道反向计分题，将在信度与合分时自动反向处理。"
            )
    if profile.missing_cells > 0:
        profile.warnings.append(
            f"数据包含 {profile.missing_cells} 个空白单元格（占比 {profile.missing_ratio * 100:.1f}%），分析时将自动按题对/列对安全排除，您也可一键填补。"
        )
    if profile.duplicate_rows > 0:
        profile.warnings.append(
            f"检测到 {profile.duplicate_rows} 行完全重复的答卷记录，建议检查或在清理栏一键去重。"
        )

    return df, meta_out, profile


def compute_detected_scale_scores(
    df: pd.DataFrame,
    meta: DatasetMetadata,
    scale_groups: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, DatasetMetadata, List[str]]:
    """根据识别出的量表题组自动反向计分并计算各维度均分列（若尚未存在同名汇总列）。"""
    out_df = df.copy(deep=True)
    out_meta = DatasetMetadata.from_dict(meta.to_dict())
    created: List[str] = []

    for prefix, info in scale_groups.items():
        score_col = f"{prefix}_mean"
        if score_col in out_df.columns or prefix in out_df.columns:
            continue
        items = [c for c in info.get("items", []) if c in out_df.columns]
        if len(items) < 2:
            continue
        rev_set = set(info.get("reverse_items", []))
        smin = float(info.get("scale_min", 1))
        smax = float(info.get("scale_max", 5))

        block = pd.DataFrame(index=out_df.index)
        for col in items:
            vals = pd.to_numeric(out_df[col], errors="coerce")
            if col in rev_set:
                vals = (smin + smax) - vals
            block[col] = vals
        out_df[score_col] = block.mean(axis=1).round(3)
        out_meta.set_var_label(score_col, f"{info.get('display_name', prefix)}均分")
        out_meta.set_measure_type(score_col, "scale")
        created.append(score_col)

    return out_df, out_meta, created
