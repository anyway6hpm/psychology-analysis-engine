"""数据集元信息（变量标签、值标签、测量尺度）与心理学示范数据集生成器。"""

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


def normalize_code_key(value: Any) -> str:
    """将数字或字符串编码规范为无多余 `.0` 的标准字符串键。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return str(value)
        if float(value).is_integer():
            return str(int(round(float(value))))
        return str(value)
    text = str(value).strip()
    try:
        num = float(text)
        if math.isfinite(num) and num.is_integer():
            return str(int(round(num)))
    except (TypeError, ValueError):
        pass
    return text


class DatasetMetadata:
    """保存 SPSS 风格的变量标签、值标签与测量尺度（scale/ordinal/nominal）。"""

    VALID_MEASURES = ("scale", "ordinal", "nominal")

    def __init__(
        self,
        variable_labels: Optional[Mapping[str, str]] = None,
        value_labels: Optional[Mapping[str, Mapping[Any, str]]] = None,
        measure_types: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.variable_labels: Dict[str, str] = {}
        self.value_labels: Dict[str, Dict[str, str]] = {}
        self.measure_types: Dict[str, str] = {}

        if variable_labels:
            for col, label in variable_labels.items():
                col_s = str(col).strip()
                lbl_s = str(label).strip() if label is not None else ""
                if col_s and lbl_s:
                    self.variable_labels[col_s] = lbl_s

        if value_labels:
            for col, mapping in value_labels.items():
                col_s = str(col).strip()
                if not col_s or not isinstance(mapping, Mapping):
                    continue
                norm_map: Dict[str, str] = {}
                for k, v in mapping.items():
                    key = normalize_code_key(k)
                    val = str(v).strip() if v is not None else ""
                    if key and val:
                        norm_map[key] = val
                if norm_map:
                    self.value_labels[col_s] = norm_map

        if measure_types:
            for col, measure in measure_types.items():
                col_s = str(col).strip()
                m_s = str(measure).strip().lower() if measure else ""
                if col_s and m_s in self.VALID_MEASURES:
                    self.measure_types[col_s] = m_s

    def display_var(self, col: str, include_code: bool = False) -> str:
        """返回变量的展示标签；若无变量标签则回退为变量名。"""
        col_s = str(col)
        label = self.variable_labels.get(col_s, "").strip()
        if not label or label == col_s:
            return col_s
        if include_code:
            return f"{label} ({col_s})"
        return label

    def display_val(self, col: str, val: Any) -> str:
        """返回指定取值对应的 SPSS 值标签；若无则规范化原始值文本。"""
        if val is None:
            return "<缺失>"
        try:
            if pd.isna(val):
                return "<缺失>"
        except (TypeError, ValueError):
            pass

        col_s = str(col)
        mapping = self.value_labels.get(col_s, {})
        if mapping:
            raw_key = str(val).strip()
            if raw_key in mapping:
                return mapping[raw_key]
            norm_key = normalize_code_key(val)
            if norm_key in mapping:
                return mapping[norm_key]
        return normalize_code_key(val)

    def apply_value_labels_to_series(self, col: str, series: pd.Series) -> pd.Series:
        """将序列的值批量映射为可读值标签（保留缺失值）。"""
        if str(col) not in self.value_labels:
            return series
        return series.apply(lambda v: np.nan if pd.isna(v) else self.display_val(col, v))

    def set_var_label(self, col: str, label: str) -> None:
        """设置或清空单个变量的标签。"""
        col_s = str(col).strip()
        if not col_s:
            return
        lbl_s = str(label).strip() if label is not None else ""
        if lbl_s:
            self.variable_labels[col_s] = lbl_s
        else:
            self.variable_labels.pop(col_s, None)

    def set_measure_type(self, col: str, measure: str) -> None:
        """设置变量测量尺度（scale / ordinal / nominal）。"""
        col_s = str(col).strip()
        m_s = str(measure).strip().lower()
        if col_s and m_s in self.VALID_MEASURES:
            self.measure_types[col_s] = m_s

    def set_val_labels_from_text(self, col: str, spec: str) -> Dict[str, str]:
        """解析如 `1=男, 2=女` 或 `1:对照组; 2:干预组` 的值标签字符串。"""
        col_s = str(col).strip()
        if not col_s:
            return {}
        text = str(spec or "").strip()
        if not text:
            self.value_labels.pop(col_s, None)
            return {}

        # 支持英文逗号、中文逗号、分号和换行分隔
        normalized_sep = (
            text.replace("；", ";")
            .replace("，", ",")
            .replace("\n", ",")
            .replace(";", ",")
        )
        mapping: Dict[str, str] = {}
        for chunk in normalized_sep.split(","):
            part = chunk.strip()
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
            elif ":" in part:
                k, v = part.split(":", 1)
            elif "：" in part:
                k, v = part.split("：", 1)
            else:
                raise ValueError(f"值标签条目格式无效：'{part}'，请使用 1=男 格式。")
            key = normalize_code_key(k.strip())
            val = v.strip()
            if not key or not val:
                raise ValueError(f"值标签编码和标签均不能为空：'{part}'。")
            mapping[key] = val

        if mapping:
            self.value_labels[col_s] = mapping
        else:
            self.value_labels.pop(col_s, None)
        return dict(mapping)

    def format_val_labels_text(self, col: str) -> str:
        """将列的值标签字典格式化为 `1=男, 2=女` 可编辑文本。"""
        mapping = self.value_labels.get(str(col), {})
        if not mapping:
            return ""
        return ", ".join(f"{k}={v}" for k, v in mapping.items())

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "variable_labels": dict(self.variable_labels),
            "value_labels": {k: dict(v) for k, v in self.value_labels.items()},
            "measure_types": dict(self.measure_types),
        }

    @classmethod
    def from_dict(cls, payload: Optional[Mapping[str, Any]]) -> "DatasetMetadata":
        """从字典反序列化构建 DatasetMetadata。"""
        if not payload or not isinstance(payload, Mapping):
            return cls()
        return cls(
            variable_labels=payload.get("variable_labels"),
            value_labels=payload.get("value_labels"),
            measure_types=payload.get("measure_types"),
        )


def generate_psychology_demo_dataset(seed: int = 2026) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """生成用于全流程心理学统计与 SPSS/APA 出图演示的真实感研究数据集 (N=180)。"""
    rng = np.random.default_rng(seed)
    n = 180

    participant_id = np.arange(1, n + 1)
    gender = rng.choice([1, 2], size=n, p=[0.44, 0.56])
    grade = rng.choice([1, 2, 3, 4], size=n, p=[0.28, 0.27, 0.25, 0.20])
    group = np.repeat([1, 2, 3], n // 3)
    rng.shuffle(group)
    stress_condition = np.tile([1, 2], n // 2)
    rng.shuffle(stress_condition)

    # 潜变量与心理构念（含清晰交互效应、中介效应与调节效应）
    # 正念训练组(2)和认知行为组(3)具有更高的正念特质基础
    group_mind_boost = np.where(group == 2, 0.75, np.where(group == 3, 0.45, 0.0))
    trait_mind = rng.normal(3.2, 0.65, size=n) + group_mind_boost

    # 感知压力 (X) 与实验压力情境关联
    cond_stress_shift = np.where(stress_condition == 2, 0.90, -0.35)
    stress = np.clip(rng.normal(3.1, 0.68, size=n) + cond_stress_shift, 1.0, 5.5)

    # 正念水平 (M/W): 既受干预分组影响，也部分受压力负向影响（支撑 Model 4 中介）
    mindfulness = np.clip(
        3.9 + 0.55 * (trait_mind - 3.2) - 0.36 * (stress - 3.1) + rng.normal(0, 0.42, size=n),
        1.2,
        5.0,
    )

    # 状态焦虑 (Y): 受压力正向影响，受正念缓冲，且存在 压力×正念 调节效应与 分组×压力情境 2x2 交互效应
    s_c = stress - np.mean(stress)
    m_c = mindfulness - np.mean(mindfulness)
    interaction_group_cond = np.where((group == 1) & (stress_condition == 2), 0.75, 0.0) - np.where(
        (group == 2) & (stress_condition == 2), 0.45, 0.0
    )
    anxiety = np.clip(
        3.0
        + 0.62 * s_c
        - 0.54 * m_c
        - 0.42 * (s_c * m_c)
        + interaction_group_cond
        + rng.normal(0, 0.48, size=n),
        1.0,
        5.5,
    )

    # 抑郁得分 & 睡眠质量 & 学业表现
    depression = np.clip(
        2.3 + 0.58 * (anxiety - 3.0) + 0.25 * s_c - 0.22 * m_c + rng.normal(0, 0.42, size=n),
        1.0,
        5.0,
    )
    sleep_quality = np.clip(
        7.2 - 1.15 * (anxiety - 3.0) - 0.65 * (depression - 2.3) + 0.55 * m_c + rng.normal(0, 0.85, size=n),
        1.0,
        10.0,
    )
    academic_perf = np.clip(
        76.0 - 4.2 * (anxiety - 3.0) + 3.8 * m_c + rng.normal(0, 5.2, size=n),
        45.0,
        99.0,
    )

    # 前测 / 后测（正念训练组与认知行为组改善更明显）
    pre_score = np.clip(62.0 + 3.5 * (anxiety - 3.0) + rng.normal(0, 6.5, size=n), 35.0, 95.0)
    post_delta = np.where(group == 1, -1.2, np.where(group == 2, -9.8, -7.2))
    post_score = np.clip(pre_score + post_delta + rng.normal(0, 4.2, size=n), 30.0, 95.0)

    # 故意在部分连续变量末尾保留少量典型离群点，便于演示 SPSS 箱线图 o / * 异常值编号标注
    anxiety[7] = 5.45
    anxiety[42] = 5.85
    sleep_quality[19] = 1.15

    # 量表题项（1-5 Likert，适合信度、Harman CMB 与 2 因子 EFA）
    def _likert_items(latent: np.ndarray, loadings: List[float], reverse_last: bool = False) -> np.ndarray:
        cols = []
        for idx, ld in enumerate(loadings):
            raw = 3.0 + ld * (latent - np.mean(latent)) / max(np.std(latent), 1e-6) + rng.normal(0, 0.52, size=n)
            scored = np.clip(np.rint(raw), 1, 5).astype(int)
            if reverse_last and idx == len(loadings) - 1:
                scored = 6 - scored
            cols.append(scored)
        return np.column_stack(cols)

    anx_items = _likert_items(anxiety, [1.10, 1.05, 1.15, 0.98, 1.02], reverse_last=True)
    mind_items = _likert_items(mindfulness, [1.08, 1.12, 1.00, 1.06, 0.95], reverse_last=False)
    dep_items = _likert_items(depression, [1.05, 1.10, 0.98, 1.04], reverse_last=False)

    # 二分类高风险指标（Logistic 回归 + ROC 演示）
    risk_logit = -0.6 + 1.65 * (anxiety - 3.0) + 1.15 * (depression - 2.3) - 0.85 * m_c
    risk_prob = 1.0 / (1.0 + np.exp(-risk_logit))
    clinical_risk = (rng.uniform(0, 1, size=n) < risk_prob).astype(int)

    df = pd.DataFrame(
        {
            "id": participant_id,
            "gender": gender,
            "grade": grade,
            "group": group,
            "stress_condition": stress_condition,
            "stress": np.round(stress, 2),
            "mindfulness": np.round(mindfulness, 2),
            "anxiety": np.round(anxiety, 2),
            "depression": np.round(depression, 2),
            "sleep_quality": np.round(sleep_quality, 2),
            "academic_perf": np.round(academic_perf, 1),
            "pre_score": np.round(pre_score, 1),
            "post_score": np.round(post_score, 1),
            "clinical_risk": clinical_risk,
            "anx_1": anx_items[:, 0],
            "anx_2": anx_items[:, 1],
            "anx_3": anx_items[:, 2],
            "anx_4": anx_items[:, 3],
            "anx_5r": anx_items[:, 4],
            "mind_1": mind_items[:, 0],
            "mind_2": mind_items[:, 1],
            "mind_3": mind_items[:, 2],
            "mind_4": mind_items[:, 3],
            "mind_5": mind_items[:, 4],
            "dep_1": dep_items[:, 0],
            "dep_2": dep_items[:, 1],
            "dep_3": dep_items[:, 2],
            "dep_4": dep_items[:, 3],
        }
    )

    meta = DatasetMetadata(
        variable_labels={
            "id": "被试编号",
            "gender": "性别",
            "grade": "年级",
            "group": "心理干预分组",
            "stress_condition": "压力实验情境",
            "stress": "感知压力总分",
            "mindfulness": "正念觉知水平",
            "anxiety": "状态焦虑得分",
            "depression": "抑郁倾向得分",
            "sleep_quality": "主观睡眠质量",
            "academic_perf": "学业成绩表现",
            "pre_score": "干预前焦虑测验",
            "post_score": "干预后焦虑测验",
            "clinical_risk": "心理高风险筛查",
            "anx_1": "焦虑题1_紧张不安",
            "anx_2": "焦虑题2_担忧失控",
            "anx_3": "焦虑题3_心神不宁",
            "anx_4": "焦虑题4_容易疲倦",
            "anx_5r": "焦虑题5_从容平静(反向)",
            "mind_1": "正念题1_专注当下",
            "mind_2": "正念题2_觉察情绪",
            "mind_3": "正念题3_接纳体验",
            "mind_4": "正念题4_不加评判",
            "mind_5": "正念题5_身体扫描",
            "dep_1": "抑郁题1_情绪低落",
            "dep_2": "抑郁题2_兴趣减退",
            "dep_3": "抑郁题3_精力不足",
            "dep_4": "抑郁题4_自我否定",
        },
        value_labels={
            "gender": {"1": "男", "2": "女"},
            "grade": {"1": "大一", "2": "大二", "3": "大三", "4": "大四"},
            "group": {"1": "等待控制组", "2": "正念训练组", "3": "认知行为组"},
            "stress_condition": {"1": "低压力情境", "2": "高压力情境"},
            "clinical_risk": {"0": "低风险", "1": "高风险"},
        },
        measure_types={
            "id": "nominal",
            "gender": "nominal",
            "grade": "ordinal",
            "group": "nominal",
            "stress_condition": "nominal",
            "clinical_risk": "nominal",
            "stress": "scale",
            "mindfulness": "scale",
            "anxiety": "scale",
            "depression": "scale",
            "sleep_quality": "scale",
            "academic_perf": "scale",
            "pre_score": "scale",
            "post_score": "scale",
        },
    )
    return df, meta
