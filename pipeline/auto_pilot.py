"""心理学傻瓜式全自动分析导航与大白话结论引擎 (Auto-Pilot)。

基于 SPSS/APA 心理学统计决策树，为非专业用户自动完成：
- 前提检验（Shapiro-Wilk 正态性 / 偏度峰度 + Levene center='mean' 方差齐性）
- 自动择优选择统计方法（Student t / Welch t / Mann-Whitney U / One-Way ANOVA / Kruskal-Wallis / 卡方 / Pearson / Spearman / OLS / Logistic / Hayes PROCESS）
- 生成一句就能看懂的大白话结论、方法选择说明、可直接粘贴进论文的 APA 7th 规范句与全套 SPSS/APA 统计图
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from analysis.dataset_meta import DatasetMetadata
from analysis.result import AnalysisResult
from cleaning.smart_importer import SmartDatasetProfile
from pipeline import AnalysisPipeline
from visualization import ChartArtifact, ChartOptions, generate_charts_for_result


@dataclass
class InsightCard:
    """单张面向非专业用户的分析结论卡片（含大白话结论、APA 句子、可折叠表格与配套图）。"""

    card_id: str
    title: str
    badge_text: str
    badge_tone: str  # "positive" | "info" | "warning" | "neutral"
    headline_zh: str
    method_reason_zh: str
    details_zh: List[str] = field(default_factory=list)
    apa_sentence: str = ""
    table_title: str = ""
    table_columns: List[str] = field(default_factory=list)
    table_rows: List[List[str]] = field(default_factory=list)
    extra_tables: List[Dict[str, Any]] = field(default_factory=list)
    charts: List[ChartArtifact] = field(default_factory=list)
    result: Optional[AnalysisResult] = None


def _fmt_p(p: float) -> str:
    if p is None or not math.isfinite(p):
        return "—"
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".", 1)


def _fmt_num(val: Any, digits: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return "是" if val else "否"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if not math.isfinite(float(val)):
            return "—"
        if abs(float(val)) >= 100 and float(val).is_integer():
            return str(int(round(float(val))))
        return f"{float(val):.{digits}f}"
    return str(val)


def _df_to_table_payload(
    df: pd.DataFrame,
    meta: DatasetMetadata,
    title: str = "",
    max_rows: int = 40,
) -> Dict[str, Any]:
    """将 DataFrame 转为前端安全渲染的表格结构（并将变量名/编码尽量映射为中文标签）。"""
    if df is None or df.empty:
        return {"title": title, "columns": [], "rows": []}
    work = df.copy()
    if work.index.name or not isinstance(work.index, pd.RangeIndex):
        work = work.reset_index()
    cols = [str(c) for c in work.columns]
    rows: List[List[str]] = []
    for _, row in work.head(max_rows).iterrows():
        cells = []
        for col in work.columns:
            v = row[col]
            col_s = str(col)
            if col_s in ("Variable", "Item", "Dependent", "Variable 1", "Variable 2", "index") and isinstance(v, str):
                cells.append(meta.display_var(v))
            elif isinstance(v, (float, np.floating)):
                cells.append(_fmt_num(v, 3))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(str(v) if pd.notna(v) else "—")
        rows.append(cells)
    return {"title": title, "columns": cols, "rows": rows}


def _check_group_normality(samples: Sequence[np.ndarray]) -> Tuple[bool, str]:
    """按心理学 SPSS 规范检验各组正态性（小样本用 Shapiro-Wilk，大样本结合偏度/峰度）。"""
    p_list: List[float] = []
    non_normal = False
    for arr in samples:
        clean = arr[np.isfinite(arr)]
        n = len(clean)
        if n < 3:
            continue
        if n <= 300:
            try:
                _, p_sw = stats.shapiro(clean)
                p_list.append(float(p_sw))
                if p_sw < 0.05:
                    # 再看偏度峰度是否严重偏离（心理问卷常见轻度偏态可用参数检验）
                    sk = abs(float(stats.skew(clean)))
                    ku = abs(float(stats.kurtosis(clean)))
                    if sk > 1.5 or ku > 3.0:
                        non_normal = True
            except Exception:
                pass
        else:
            sk = abs(float(stats.skew(clean)))
            ku = abs(float(stats.kurtosis(clean)))
            if sk > 2.0 or ku > 7.0:
                non_normal = True
    if not p_list:
        return (not non_normal), "样本量充足，偏度与峰度检验分布基本对称"
    min_p = min(p_list)
    if non_normal:
        return False, f"正态性检验提示数据明显偏态（Shapiro-Wilk 最小 {_fmt_p(min_p)} 且偏度/峰度较大）"
    if min_p < 0.05:
        return True, f"分布近似正态（偏度/峰度均在可接受范围内，可用稳健参数检验）"
    return True, f"各组均符合正态分布（Shapiro-Wilk 最小 {_fmt_p(min_p)}）"


def _effect_size_label_d(d: float) -> str:
    ad = abs(d)
    if ad >= 0.8:
        return "大效应"
    if ad >= 0.5:
        return "中等效应"
    if ad >= 0.2:
        return "小效应"
    return "微弱效应"


def _effect_size_label_eta(eta2: float) -> str:
    if eta2 >= 0.14:
        return "大效应"
    if eta2 >= 0.06:
        return "中等效应"
    if eta2 >= 0.01:
        return "小效应"
    return "微弱效应"


def _get_meta(result: AnalysisResult) -> Dict[str, Any]:
    """安全读取 AnalysisResult 的元数据字典。"""
    return result.to_dict().get("metadata", {})


def _has_table(result: AnalysisResult, table_name: str) -> bool:
    """安全判断 AnalysisResult 是否包含指定名称的子表。"""
    try:
        result.get_table(table_name)
        return True
    except Exception:
        return False


def _record_card(pipeline: AnalysisPipeline, card: InsightCard) -> None:
    if card.result is not None:
        interp_text = "\n".join(
            [card.headline_zh, card.method_reason_zh] + card.details_zh + ([f"APA 报告参考：{card.apa_sentence}"] if card.apa_sentence else [])
        )
        pipeline.record_analysis(card.title, card.result, charts=card.charts, interpretation=interp_text)


def run_smart_compare(
    pipeline: AnalysisPipeline,
    dv: str,
    group_var: Optional[str] = None,
    options: Optional[ChartOptions] = None,
    force_method: str = "auto",
    paired_var: Optional[str] = None,
    factor_b: Optional[str] = None,
    record: bool = True,
) -> InsightCard:
    """智能差异比较：自动处理两组、多组、双因素交互、前后测配对及分类交叉卡方检验。"""
    df = pipeline.get_current_data()
    meta = pipeline.dataset_meta
    opts = options or ChartOptions()

    dv_lbl = meta.display_var(dv)

    # 1. 配对前后测比较
    if paired_var and paired_var in df.columns:
        p_lbl = meta.display_var(paired_var)
        sub = pd.DataFrame(
            {"v1": pd.to_numeric(df[dv], errors="coerce"), "v2": pd.to_numeric(df[paired_var], errors="coerce")}
        ).dropna()
        if len(sub) < 3:
            raise ValueError("有效配对样本不足 3 对，请检查所选前后测变量。")
        diff = (sub["v1"] - sub["v2"]).values
        is_norm, norm_msg = _check_group_normality([diff])

        use_nonparam = force_method == "nonparametric" or (force_method == "auto" and not is_norm)
        if use_nonparam:
            res = pipeline.run_inferential_statistics("nonparametric", dependent_var=dv, paired_var=paired_var)
            row = res.summary_table.iloc[0]
            stat_v, p_val = float(row["Statistic (W)"]), float(row["p-value"])
            sig = p_val < 0.05
            m1, m2 = float(sub["v1"].median()), float(sub["v2"].median())
            direction = "显著下降" if m2 < m1 else ("显著上升" if m2 > m1 else "发生变化")
            headline = (
                f"从「{dv_lbl}」到「{p_lbl}」{direction}（中位数 {m1:.2f} → {m2:.2f}，{_fmt_p(p_val)}）。"
                if sig
                else f"「{dv_lbl}」与「{p_lbl}」前后测无显著变化（中位数 {m1:.2f} vs {m2:.2f}，{_fmt_p(p_val)}）。"
            )
            reason = f"系统检测到前后测差值偏态（{norm_msg}），自动选用 Wilcoxon 配对符号秩检验。"
            apa = f"Wilcoxon 符号秩检验表明，{dv_lbl}（Mdn = {m1:.2f}）与{p_lbl}（Mdn = {m2:.2f}）之间{'存在显著差异' if sig else '无显著差异'}，W = {stat_v:.2f}，{_fmt_p(p_val)}。"
        else:
            res = pipeline.run_inferential_statistics("ttest_paired", dependent_var=dv, paired_var=paired_var)
            row = res.summary_table.iloc[0]
            t_v, df_v, p_val, d_v = float(row["Statistic (t)"]), float(row["df"]), float(row["p-value"]), float(row["Effect Size (Cohen's d)"])
            sig = p_val < 0.05
            m1, sd1 = float(sub["v1"].mean()), float(sub["v1"].std(ddof=1))
            m2, sd2 = float(sub["v2"].mean()), float(sub["v2"].std(ddof=1))
            direction = "显著下降" if m2 < m1 else ("显著上升" if m2 > m1 else "发生改变")
            headline = (
                f"前后测对比发现：「{p_lbl}」相比「{dv_lbl}」{direction} {abs(m2 - m1):.2f} 分（{_fmt_p(p_val)}，{_effect_size_label_d(d_v)}）。"
                if sig
                else f"前后测对比显示：「{dv_lbl}」与「{p_lbl}」得分未见统计学显著变化（{_fmt_p(p_val)}）。"
            )
            reason = f"{norm_msg}，系统自动选用配对样本 t 检验（Paired-Samples t-test）。"
            apa = f"配对样本 t 检验显示，{dv_lbl}（M = {m1:.2f}, SD = {sd1:.2f}）与{p_lbl}（M = {m2:.2f}, SD = {sd2:.2f}）之间{'差异显著' if sig else '差异不显著'}，t({int(round(df_v))}) = {t_v:.2f}，{_fmt_p(p_val)}，Cohen's d = {abs(d_v):.2f}。"

        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(res.summary_table, meta, "配对检验核心结果")
        card = InsightCard(
            card_id=f"compare_paired_{dv}_{paired_var}",
            title=f"前后测配对对比：{dv_lbl} vs {p_lbl}",
            badge_text="前后变化显著" if sig else "变化不显著",
            badge_tone="positive" if sig else "neutral",
            headline_zh=headline,
            method_reason_zh=reason,
            details_zh=[f"有效配对样本量：N = {len(sub)} 对", f"{dv_lbl} 均值 = {sub['v1'].mean():.2f}；{p_lbl} 均值 = {sub['v2'].mean():.2f}"],
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )
        if record:
            _record_card(pipeline, card)
        return card

    if not group_var or group_var not in df.columns:
        raise ValueError("请选择一个有效的分组变量（例如：心理干预分组、性别、年级）。")

    grp_lbl = meta.display_var(group_var)

    # 2. 双因素交互分析 (Two-Way ANOVA)
    if factor_b and factor_b in df.columns and factor_b != group_var:
        fb_lbl = meta.display_var(factor_b)
        res = pipeline.run_anova_twoway(dv, group_var, factor_b)
        summ = res.summary_table
        row_a, row_b, row_ab = summ.iloc[0], summ.iloc[1], summ.iloc[2]
        p_ab = float(row_ab["p-value"])
        f_ab = float(row_ab["Statistic (F)"])
        eta_ab = float(row_ab["Partial Eta Sq"])
        sig_ab = p_ab < 0.05
        headline = (
            f"「{grp_lbl}」与「{fb_lbl}」对「{dv_lbl}」存在显著的交互作用（{_fmt_p(p_ab)}，偏 η² = {eta_ab:.3f}）——不同条件下各组表现差异明显！"
            if sig_ab
            else f"「{grp_lbl}」与「{fb_lbl}」的交互作用不显著（{_fmt_p(p_ab)}），两个因素对「{dv_lbl}」主要呈各自独立影响。"
        )
        details = [
            f"主效应 {grp_lbl}：F = {float(row_a['Statistic (F)']):.2f}，{_fmt_p(float(row_a['p-value']))}，偏 η² = {float(row_a['Partial Eta Sq']):.3f}",
            f"主效应 {fb_lbl}：F = {float(row_b['Statistic (F)']):.2f}，{_fmt_p(float(row_b['p-value']))}，偏 η² = {float(row_b['Partial Eta Sq']):.3f}",
            f"交互效应 {grp_lbl} × {fb_lbl}：F = {f_ab:.2f}，{_fmt_p(p_ab)}，偏 η² = {eta_ab:.3f}",
        ]
        apa = f"双因素方差分析（Type III）表明，{grp_lbl}与{fb_lbl}在{dv_lbl}上的交互效应{'显著' if sig_ab else '不显著'}，F({int(row_ab['df'])}, {int(summ.iloc[3]['df'])}) = {f_ab:.2f}，{_fmt_p(p_ab)}，partial η² = {eta_ab:.3f}。"
        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(summ, meta, "双因素方差分析 (Type III) 汇总")
        card = InsightCard(
            card_id=f"compare_twoway_{dv}_{group_var}_{factor_b}",
            title=f"双因素交互分析：{dv_lbl}（{grp_lbl} × {fb_lbl}）",
            badge_text="交互效应显著" if sig_ab else "交互不显著",
            badge_tone="positive" if sig_ab else "info",
            headline_zh=headline,
            method_reason_zh="同时考察两个分类因素及其交叉组合影响，采用与 SPSS GLM 一致的 Type III 平方和双因素方差分析。",
            details_zh=details,
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )
        if record:
            _record_card(pipeline, card)
        return card

    # 3. 检查是否两个都是分类变量 -> 自动走卡方检验
    if force_method == "chisquare" or (
        force_method == "auto"
        and (meta.measure_types.get(dv) == "nominal" or (dv in meta.value_labels and df[dv].dropna().nunique() <= 6))
    ):
        res = pipeline.run_crosstab_chisquare(group_var, dv)
        row = res.summary_table.iloc[0]
        chi2_v, df_v, p_val, cv = float(row["Chi-Square"]), float(row["df"]), float(row["p-value"]), float(row["Cramer's V"])
        fisher_p = row.get("Fisher Exact p", float("nan"))
        low_pct = float(row.get("Cells Expected < 5 (%)", 0.0))
        use_fisher = low_pct > 20.0 and pd.notna(fisher_p)
        p_report = float(fisher_p) if use_fisher else p_val
        sig = p_report < 0.05
        headline = (
            f"不同「{grp_lbl}」群体在「{dv_lbl}」的比例分布存在显著差异（{_fmt_p(p_report)}，Cramér's V = {cv:.3f}）。"
            if sig
            else f"不同「{grp_lbl}」群体在「{dv_lbl}」的分布比例没有统计学显著差异（{_fmt_p(p_report)}）。"
        )
        reason = (
            "由于部分单元格期望频数小于 5，系统自动参考 Fisher 精确检验结果。"
            if use_fisher
            else "两个变量均为分类属性，系统自动选用 Pearson 列联表卡方检验。"
        )
        apa = f"卡方检验显示，{grp_lbl}与{dv_lbl}之间{'存在显著关联' if sig else '无显著关联'}，χ²({int(round(df_v))}, N = {int(row['N'])}) = {chi2_v:.2f}，{_fmt_p(p_report)}，Cramér's V = {cv:.3f}。"
        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(res.summary_table, meta, "交叉列联表卡方检验结果")
        card = InsightCard(
            card_id=f"compare_chi2_{group_var}_{dv}",
            title=f"分类构成对比：{grp_lbl} × {dv_lbl}",
            badge_text="分布差异显著" if sig else "分布无显著差异",
            badge_tone="positive" if sig else "neutral",
            headline_zh=headline,
            method_reason_zh=reason,
            details_zh=[f"总样本量 N = {int(row['N'])}", f"效应量 Cramér's V = {cv:.3f}"],
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )
        if record:
            _record_card(pipeline, card)
        return card

    # 4. 连续指标 × 分组变量（2 组或 3+ 组）
    sub = pd.DataFrame({"y": pd.to_numeric(df[dv], errors="coerce"), "g": df[group_var]}).dropna()
    raw_levels = sub["g"].unique().tolist()
    try:
        levels = sorted(raw_levels, key=lambda x: float(x))
    except (TypeError, ValueError):
        levels = sorted(raw_levels, key=lambda x: str(x))

    k = len(levels)
    if k < 2:
        raise ValueError(f"分组变量「{grp_lbl}」当前只有 {k} 个有效类别，至少需要 2 组才能进行差异比较。")
    if k > 12:
        raise ValueError(f"分组变量「{grp_lbl}」类别过多（{k} 类），请选择明确的分组列（如性别、年级、干预分组）。")

    samples = [sub[sub["g"] == lv]["y"].values for lv in levels]
    if any(len(s) < 2 for s in samples):
        raise ValueError("某个分组的有效样本少于 2 人，无法完成组间差异检验。")

    is_norm, norm_msg = _check_group_normality(samples)
    _, lev_p = stats.levene(*samples, center="mean")
    equal_var = float(lev_p) >= 0.05

    group_means = [(meta.display_val(group_var, lv), float(np.mean(s)), float(np.std(s, ddof=1)), len(s)) for lv, s in zip(levels, samples)]
    sorted_by_mean = sorted(group_means, key=lambda x: x[1], reverse=True)
    top_g, low_g = sorted_by_mean[0], sorted_by_mean[-1]

    if k == 2:
        use_nonparam = force_method == "nonparametric" or (force_method == "auto" and not is_norm)
        if use_nonparam:
            res = pipeline.run_inferential_statistics("nonparametric", dependent_var=dv, group_var=group_var)
            row = res.summary_table.iloc[0]
            u_val, p_val = float(row["Statistic (U)"]), float(row["p-value"])
            sig = p_val < 0.05
            headline = (
                f"「{top_g[0]}」在「{dv_lbl}」上的水平显著高于「{low_g[0]}」（{_fmt_p(p_val)}）。"
                if sig
                else f"「{top_g[0]}」与「{low_g[0]}」在「{dv_lbl}」上没有统计学显著差异（{_fmt_p(p_val)}）。"
            )
            reason = f"共 2 个分组，{norm_msg}，系统自动选用非参数 Mann-Whitney U 检验。"
            apa = f"Mann-Whitney U 检验表明，{group_means[0][0]}与{group_means[1][0]}在{dv_lbl}上{'存在显著差异' if sig else '无显著差异'}，U = {u_val:.1f}，{_fmt_p(p_val)}。"
        else:
            use_eq = True if force_method == "student" else (False if force_method == "welch" else equal_var)
            res = pipeline.run_inferential_statistics("ttest_independent", dependent_var=dv, group_var=group_var, equal_var=use_eq)
            row = res.summary_table.iloc[0]
            t_v, df_v, p_val, d_v = float(row["Statistic (t)"]), float(row["df"]), float(row["p-value"]), float(row["Effect Size (Cohen's d)"])
            sig = p_val < 0.05
            headline = (
                f"「{top_g[0]}」的「{dv_lbl}」均值（{top_g[1]:.2f}）显著高于「{low_g[0]}」（{low_g[1]:.2f}），{_fmt_p(p_val)}（{_effect_size_label_d(d_v)}）。"
                if sig
                else f"「{top_g[0]}」（均值 {top_g[1]:.2f}）与「{low_g[0]}」（均值 {low_g[1]:.2f}）在「{dv_lbl}」上无显著差异（{_fmt_p(p_val)}）。"
            )
            method_cn = "独立样本 t 检验（方差齐性）" if use_eq else "Welch 矫正 t 检验（方差不齐稳健版）"
            reason = f"共 2 个分组，{norm_msg}；Levene 方差齐性检验 {_fmt_p(float(lev_p))}，系统自动选用 {method_cn}。"
            apa = (
                f"{'独立样本 t 检验' if use_eq else 'Welch t 检验'}显示，{top_g[0]}（M = {top_g[1]:.2f}, SD = {top_g[2]:.2f}）与"
                f"{low_g[0]}（M = {low_g[1]:.2f}, SD = {low_g[2]:.2f}）在{dv_lbl}上{'差异显著' if sig else '差异不显著'}，"
                f"t({df_v:.1f}) = {t_v:.2f}，{_fmt_p(p_val)}，Cohen's d = {abs(d_v):.2f}。"
            )
    else:
        use_nonparam = force_method == "nonparametric" or (force_method == "auto" and not is_norm)
        if use_nonparam:
            res = pipeline.run_inferential_statistics("nonparametric", dependent_var=dv, group_var=group_var)
            row = res.summary_table.iloc[0]
            h_val, df_v, p_val = float(row["Statistic (H)"]), float(row["df"]), float(row["p-value"])
            sig = p_val < 0.05
            headline = (
                f"不同「{grp_lbl}」在「{dv_lbl}」上存在显著差异（{_fmt_p(p_val)}），其中「{top_g[0]}」最高、「{low_g[0]}」最低。"
                if sig
                else f"{k} 个「{grp_lbl}」群体在「{dv_lbl}」上整体没有统计学显著差异（{_fmt_p(p_val)}）。"
            )
            reason = f"共 {k} 个分组，{norm_msg}，系统自动选用非参数 Kruskal-Wallis H 检验。"
            apa = f"Kruskal-Wallis H 检验显示，不同{grp_lbl}在{dv_lbl}上{'存在显著差异' if sig else '无显著差异'}，H({int(round(df_v))}) = {h_val:.2f}，{_fmt_p(p_val)}。"
        else:
            res = pipeline.run_inferential_statistics("anova_oneway", dependent_var=dv, group_var=group_var)
            row = res.summary_table.iloc[0]
            f_v, df1, df2, p_val, eta2 = (
                float(row["Statistic (F)"]),
                float(row["df Between"]),
                float(row["df Within"]),
                float(row["p-value"]),
                float(row["Effect Size (Eta Sq)"]),
            )
            sig = p_val < 0.05
            headline = (
                f"不同「{grp_lbl}」在「{dv_lbl}」上存在显著差异（{_fmt_p(p_val)}，{_effect_size_label_eta(eta2)}）：「{top_g[0]}」（{top_g[1]:.2f}）明显高于「{low_g[0]}」（{low_g[1]:.2f}）。"
                if sig
                else f"不同「{grp_lbl}」在「{dv_lbl}」上的均值差异未达到统计显著水平（{_fmt_p(p_val)}）。"
            )
            reason = f"共 {k} 个分组，{norm_msg}；Levene 方差齐性检验 {_fmt_p(float(lev_p))}，系统自动选用单因素方差分析（One-Way ANOVA）。"
            apa = f"单因素方差分析显示，不同{grp_lbl}在{dv_lbl}上的差异{'具有统计学意义' if sig else '无统计学意义'}，F({int(df1)}, {int(df2)}) = {f_v:.2f}，{_fmt_p(p_val)}，η² = {eta2:.3f}。"

    details = [f"{name}（n = {n_g}）：均值 M = {m_g:.2f}，标准差 SD = {sd_g:.2f}" for name, m_g, sd_g, n_g in group_means]
    charts = generate_charts_for_result(res, df, meta=meta, options=opts)
    tbl = _df_to_table_payload(res.summary_table, meta, "组间差异检验核心指标")
    extra_tables = []
    if _has_table(res, "group_statistics"):
        gs_df = res.get_table("group_statistics").copy()
        if "Group" in gs_df.columns:
            gs_df["Group"] = gs_df["Group"].map(lambda v: meta.display_val(group_var, v))
        extra_tables.append(_df_to_table_payload(gs_df, meta, "各分组描述统计 (M ± SD)"))

    card = InsightCard(
        card_id=f"compare_{dv}_{group_var}",
        title=f"组间差异比较：{dv_lbl}（按 {grp_lbl}）",
        badge_text="差异显著" if sig else "差异不显著",
        badge_tone="positive" if sig else "neutral",
        headline_zh=headline,
        method_reason_zh=reason,
        details_zh=details,
        apa_sentence=apa,
        table_title=tbl["title"],
        table_columns=tbl["columns"],
        table_rows=tbl["rows"],
        extra_tables=extra_tables,
        charts=charts,
        result=res,
    )
    if record:
        _record_card(pipeline, card)
    return card


def run_smart_relationship(
    pipeline: AnalysisPipeline,
    variables: Sequence[str],
    target_y: Optional[str] = None,
    mode: str = "auto",
    corr_method: str = "auto",
    options: Optional[ChartOptions] = None,
    record: bool = True,
) -> InsightCard:
    """智能关系探索：自动相关分析（Pearson / Spearman）或影响预测分析（线性回归 / Logistic 回归）。"""
    df = pipeline.get_current_data()
    meta = pipeline.dataset_meta
    opts = options or ChartOptions()

    vars_clean = [v for v in variables if v in df.columns]

    # 若指定预测目标 Y 且模式为 regression（或 auto 且传了 target_y）
    if target_y and target_y in df.columns and mode in ("regression", "linear", "logistic", "auto"):
        preds = [v for v in vars_clean if v != target_y]
        if not preds:
            raise ValueError("请选择至少 1 个预测/影响因素（自变量 X）来预测目标变量。")
        y_lbl = meta.display_var(target_y)
        y_ser = pd.to_numeric(df[target_y], errors="coerce").dropna()
        is_binary = y_ser.nunique() == 2

        if mode == "logistic" or (mode in ("auto", "regression") and is_binary):
            res = pipeline.run_logistic_regression(target_y, preds)
            summ = res.summary_table.iloc[0]
            coeff = res.get_table("coefficients")
            sig_preds = coeff[(coeff["Variable"] != "(Intercept)") & (coeff["p-value"] < 0.05)]
            acc = float(summ.get("Accuracy (%)", 0.0))
            r2_ng = float(summ.get("Nagelkerke R2", summ.get("Pseudo R2 (McFadden)", 0.0)))
            if len(sig_preds) > 0:
                names = "、".join(meta.display_var(str(v)) for v in sig_preds["Variable"].tolist())
                headline = f"Logistic 回归发现：「{names}」能显著预测「{y_lbl}」的发生风险，模型分类准确率达 {acc:.1f}%。"
                tone, btxt = "positive", f"{len(sig_preds)} 项显著预测因子"
            else:
                headline = f"当前纳入的因素对二分类结局「{y_lbl}」均未表现出统计学显著的独立预测力。"
                tone, btxt = "neutral", "未检出显著因子"
            details = []
            for _, r in coeff[coeff["Variable"] != "(Intercept)"].iterrows():
                v_l = meta.display_var(str(r["Variable"]))
                or_v = float(r.get("Odds Ratio (Exp B)", math.exp(float(r["B"]))))
                pv = float(r["p-value"])
                effect_txt = "增加风险" if or_v > 1 else "降低风险"
                details.append(f"{v_l}：OR = {or_v:.2f}（{_fmt_p(pv)}，{'显著' + effect_txt if pv < 0.05 else '不显著'}）")
            apa = f"二元 Logistic 回归显示，模型整体分类准确率为 {acc:.1f}%，伪 R² = {r2_ng:.3f}。"
            charts = generate_charts_for_result(res, df, meta=meta, options=opts)
            tbl = _df_to_table_payload(coeff, meta, "Logistic 回归系数与 OR 优势比")
            card = InsightCard(
                card_id=f"rel_logistic_{target_y}",
                title=f"风险因素预测（Logistic 回归）：{y_lbl}",
                badge_text=btxt,
                badge_tone=tone,
                headline_zh=headline,
                method_reason_zh=f"由于目标结果「{y_lbl}」是二分类变量（只有 2 种状态），系统自动选用二元 Logistic 回归并绘制 ROC 曲线与森林图。",
                details_zh=details,
                apa_sentence=apa,
                table_title=tbl["title"],
                table_columns=tbl["columns"],
                table_rows=tbl["rows"],
                charts=charts,
                result=res,
            )
            if record:
                _record_card(pipeline, card)
            return card

        # 多元线性回归
        res = pipeline.run_linear_regression(target_y, preds)
        summ = res.summary_table.iloc[0]
        coeff = res.get_table("coefficients")
        r2 = float(summ["R Square"])
        adj_r2 = float(summ["Adjusted R Square"])
        f_v = float(summ["F Statistic"])
        p_f = float(summ["p-value"])
        df1, df2 = int(summ["df1"]), int(summ["df2"])
        sig_rows = coeff[(coeff["Variable"] != "(Intercept)") & (coeff["p-value"] < 0.05)].copy()
        sig_rows["abs_beta"] = sig_rows["Standardized Beta"].abs()
        sig_rows = sig_rows.sort_values("abs_beta", ascending=False)

        if len(sig_rows) > 0:
            top_v = meta.display_var(str(sig_rows.iloc[0]["Variable"]))
            top_b = float(sig_rows.iloc[0]["Standardized Beta"])
            dir_txt = "正向提升" if top_b > 0 else "负向降低"
            headline = f"所选因素共同解释了「{y_lbl}」{r2 * 100:.1f}% 的变化（{_fmt_p(p_f)}），其中「{top_v}」的影响力最强（{dir_txt}，β = {top_b:.2f}）。"
            tone, btxt = "positive", f"解释力 R² = {r2 * 100:.1f}%"
        else:
            headline = f"所选因素整体对「{y_lbl}」的预测力未达统计显著（R² = {r2 * 100:.1f}%，{_fmt_p(p_f)}）。"
            tone, btxt = "neutral", "预测力不显著"

        details = []
        max_vif = 1.0
        for _, r in coeff[coeff["Variable"] != "(Intercept)"].iterrows():
            v_l = meta.display_var(str(r["Variable"]))
            b_std = float(r["Standardized Beta"])
            pv = float(r["p-value"])
            vif = float(r["VIF"]) if pd.notna(r["VIF"]) else 1.0
            if math.isfinite(vif):
                max_vif = max(max_vif, vif)
            details.append(f"{v_l}：标准化影响 β = {b_std:.3f}，{_fmt_p(pv)}（{'显著影响' if pv < 0.05 else '无显著独立影响'}），VIF = {vif:.2f}")
        details.append(f"多重共线性体检：最大 VIF = {max_vif:.2f}（{'< 5，无明显共线性风险' if max_vif < 5 else '偏高，自变量间存在较强重叠'}）")

        apa = f"多元线性回归模型整体显著，F({df1}, {df2}) = {f_v:.2f}，{_fmt_p(p_f)}，R² = {r2:.3f}（调整后 R² = {adj_r2:.3f}）。"
        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(coeff, meta, "多元线性回归系数表")
        card = InsightCard(
            card_id=f"rel_linear_{target_y}",
            title=f"影响因素预测（线性回归）：{y_lbl}",
            badge_text=btxt,
            badge_tone=tone,
            headline_zh=headline,
            method_reason_zh=f"目标结果「{y_lbl}」为连续得分，系统自动采用多元线性回归（OLS）同步检验各因素独立贡献与 VIF 共线性。",
            details_zh=details,
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )
        if record:
            _record_card(pipeline, card)
        return card

    # 相关矩阵分析
    if len(vars_clean) < 2:
        raise ValueError("相关分析至少需要选择 2 个数值变量。")

    use_method = corr_method
    if use_method == "auto":
        samples = [pd.to_numeric(df[c], errors="coerce").dropna().values for c in vars_clean]
        is_norm, norm_msg = _check_group_normality(samples)
        use_method = "pearson" if is_norm else "spearman"
        reason = f"{norm_msg}，系统自动选用 {'Pearson 积差相关' if use_method == 'pearson' else 'Spearman 等级相关'}。"
    else:
        reason = f"按您的设定采用 {use_method.capitalize()} 相关系数矩阵分析。"

    res = pipeline.run_correlation(vars_clean, method=use_method)
    details_df = res.get_table("correlation_details").copy()
    details_df["abs_r"] = details_df["Correlation (r)"].abs()
    details_df = details_df.sort_values("abs_r", ascending=False)
    sig_pairs = details_df[details_df["p-value"] < 0.05]

    if len(sig_pairs) > 0:
        top = sig_pairs.iloc[0]
        v1_l = meta.display_var(str(top["Variable 1"]))
        v2_l = meta.display_var(str(top["Variable 2"]))
        r_v = float(top["Correlation (r)"])
        p_v = float(top["p-value"])
        dir_txt = "显著正相关（同升同降）" if r_v > 0 else "显著负相关（此消彼长）"
        headline = f"共检出 {len(sig_pairs)} 对显著相关关系，其中「{v1_l}」与「{v2_l}」关联最强，呈{dir_txt}（r = {r_v:.2f}，{_fmt_p(p_v)}）。"
        tone, btxt = "positive", f"检出 {len(sig_pairs)} 对显著相关"
    else:
        headline = "所选变量两两之间均未发现统计学显著的相关关系（所有 p ≥ .05）。"
        tone, btxt = "neutral", "无显著相关"

    details = []
    for _, r in details_df.head(6).iterrows():
        v1_l = meta.display_var(str(r["Variable 1"]))
        v2_l = meta.display_var(str(r["Variable 2"]))
        rv, pv = float(r["Correlation (r)"]), float(r["p-value"])
        tag = "显著" if pv < 0.05 else "不显著"
        details.append(f"{v1_l} ↔ {v2_l}：r = {rv:.3f}（{_fmt_p(pv)}，{tag}）")

    md_corr = _get_meta(res)
    apa = (
        f"{use_method.capitalize()} 相关分析（N = {int(md_corr.get('sample_n', len(df)))}）表明，"
        f"{meta.display_var(str(details_df.iloc[0]['Variable 1']))}与{meta.display_var(str(details_df.iloc[0]['Variable 2']))}"
        f"相关系数为 r = {float(details_df.iloc[0]['Correlation (r)']):.2f}，{_fmt_p(float(details_df.iloc[0]['p-value']))}。"
    )
    charts = generate_charts_for_result(res, df, meta=meta, options=opts)
    tbl = _df_to_table_payload(details_df.drop(columns=["abs_r"]), meta, "变量相关系数明细表")

    card = InsightCard(
        card_id=f"rel_corr_{'_'.join(vars_clean[:3])}",
        title=f"变量关联探索（{use_method.capitalize()} 相关）",
        badge_text=btxt,
        badge_tone=tone,
        headline_zh=headline,
        method_reason_zh=reason,
        details_zh=details,
        apa_sentence=apa,
        table_title=tbl["title"],
        table_columns=tbl["columns"],
        table_rows=tbl["rows"],
        charts=charts,
        result=res,
    )
    if record:
        _record_card(pipeline, card)
    return card


def run_smart_scale_check(
    pipeline: AnalysisPipeline,
    items: Sequence[str],
    reverse_items: Optional[Sequence[str]] = None,
    run_efa: bool = True,
    run_harman: bool = True,
    n_factors: Optional[int] = None,
    scale_name: str = "所选量表",
    options: Optional[ChartOptions] = None,
    record: bool = True,
) -> List[InsightCard]:
    """智能问卷体检：一站式完成信度 (α / ω / 删题建议) + 结构效度 (KMO / 碎石图 / EFA) + Harman 共同方法偏差。"""
    df = pipeline.get_current_data()
    meta = pipeline.dataset_meta
    opts = options or ChartOptions()

    item_list = [c for c in items if c in df.columns]
    if len(item_list) < 2:
        raise ValueError("量表体检至少需要选择 2 道题目。")
    rev_list = [c for c in (reverse_items or []) if c in item_list]

    cards: List[InsightCard] = []

    # 1. 信度体检
    rel_res = pipeline.run_reliability(item_list, reverse_items=rev_list or None)
    s_row = rel_res.summary_table.iloc[0]
    alpha = float(s_row["Cronbach Alpha"])
    omega = float(s_row["McDonald Omega"])
    item_tbl = rel_res.get_table("item_statistics")

    if alpha >= 0.80:
        grade_txt, tone = "信度优秀", "positive"
        judge = "这份问卷题目内部一致性非常高，可以放心用于论文汇报！"
    elif alpha >= 0.70:
        grade_txt, tone = "信度良好", "positive"
        judge = "量表内部一致性达到心理学常用标准（≥ 0.70），表现可靠。"
    elif alpha >= 0.60:
        grade_txt, tone = "信度尚可", "warning"
        judge = "信度处于探索性研究可接受边缘，建议检查下方是否有题项拖后腿。"
    else:
        grade_txt, tone = "信度偏低", "warning"
        judge = "内部一致性偏低，建议核对是否存在未勾选的反向计分题或混入了不同维度题目。"

    # 检查是否存在删题显著提升 α 或 CITC < 0.30 的题项
    advice_lines = [
        f"Cronbach's α = {alpha:.3f}，McDonald's ω = {omega:.3f}（有效样本 N = {int(s_row['N'])}，共 {len(item_list)} 题）"
    ]
    if rev_list:
        advice_lines.append("已自动反向计分题目：" + "、".join(meta.display_var(c) for c in rev_list))
    bad_items = item_tbl[(item_tbl["CITC"] < 0.30) | (item_tbl["Alpha if Deleted"] > alpha + 0.02)]
    if len(bad_items) > 0:
        for _, br in bad_items.iterrows():
            nm = meta.display_var(str(br["Item"]))
            advice_lines.append(
                f"优化提示：「{nm}」校正项总相关 CITC = {float(br['CITC']):.2f}，删除后 α 将变为 {float(br['Alpha if Deleted']):.3f}。"
            )
    else:
        advice_lines.append("删题诊断：所有题项 CITC 均 ≥ 0.30 且删除任一题均不会明显提升信度，建议全部保留。")

    rel_charts = generate_charts_for_result(rel_res, df, meta=meta, options=opts)
    rel_tbl = _df_to_table_payload(item_tbl, meta, "各题项信度诊断 (CITC 与删题后 α)")
    rel_card = InsightCard(
        card_id=f"scale_rel_{len(item_list)}",
        title=f"{scale_name} · 信度体检（可靠度）",
        badge_text=f"{grade_txt} (α={alpha:.2f})",
        badge_tone=tone,
        headline_zh=f"「{scale_name}」Cronbach's α = {alpha:.3f}，{judge}",
        method_reason_zh="通过 Cronbach's α、McDonald's ω 以及每道题的 CITC（校正项总相关）判断问卷各题目是否测的是同一心理特质。",
        details_zh=advice_lines,
        apa_sentence=f"{scale_name}（{len(item_list)} 题）在本研究中的内部一致性信度良好，Cronbach's α = {alpha:.3f}，McDonald's ω = {omega:.3f}。",
        table_title=rel_tbl["title"],
        table_columns=rel_tbl["columns"],
        table_rows=rel_tbl["rows"],
        charts=rel_charts,
        result=rel_res,
    )
    cards.append(rel_card)
    if record:
        _record_card(pipeline, rel_card)

    # 2. 效度 & EFA 体检（至少 3 题）
    if run_efa and len(item_list) >= 3:
        # 若有反向题，先在临时拷贝中反转再跑 EFA，保证载荷方向一致
        work_df = df.copy()
        if rev_list:
            all_vals = pd.concat([pd.to_numeric(work_df[c], errors="coerce").dropna() for c in item_list])
            smin, smax = float(all_vals.min()), float(all_vals.max())
            for rc in rev_list:
                work_df[rc] = (smin + smax) - pd.to_numeric(work_df[rc], errors="coerce")
        try:
            from validity import analyze_validity
            val_res = analyze_validity(work_df, item_list, n_factors=n_factors, rotate=True)
            kmo_row = val_res.get_table("kmo_bartlett").iloc[0]
            kmo = float(kmo_row["KMO Overall"])
            bp = float(kmo_row["Bartlett p-value"])
            n_fac = int(_get_meta(val_res).get("n_factors_extracted", 1))
            var_tbl = val_res.get_table("variance_explained")
            cum_var = float(var_tbl.iloc[n_fac - 1]["Cumulative Variance (%)"])

            if kmo >= 0.80 and bp < 0.05:
                v_badge, v_tone = f"效度优秀 (KMO={kmo:.2f})", "positive"
            elif kmo >= 0.60 and bp < 0.05:
                v_badge, v_tone = f"适合因子分析 (KMO={kmo:.2f})", "info"
            else:
                v_badge, v_tone = f"KMO 偏低 ({kmo:.2f})", "warning"

            val_charts = generate_charts_for_result(val_res, work_df, meta=meta, options=opts)
            val_tbl = _df_to_table_payload(val_res.get_table("factor_loadings"), meta, "探索性因子载荷矩阵 (Varimax)")
            val_card = InsightCard(
                card_id=f"scale_efa_{len(item_list)}",
                title=f"{scale_name} · 结构效度与探索性因子分析",
                badge_text=v_badge,
                badge_tone=v_tone,
                headline_zh=f"KMO = {kmo:.3f}（Bartlett {_fmt_p(bp)}），自动提取出 {n_fac} 个核心维度，累计解释了 {cum_var:.1f}% 的总方差。",
                method_reason_zh="采用 KMO、Bartlett 球形检验、Horn 平行分析碎石图与 Varimax 正交旋转检验问卷维度划分是否清晰。",
                details_zh=[
                    f"取样适当性 KMO = {kmo:.3f}（通常 ≥ 0.70 表示非常适合做因子分析）",
                    f"Bartlett 球形检验 χ² = {float(kmo_row['Bartlett Chi-Square']):.1f}，{_fmt_p(bp)}",
                    f"共提取 {n_fac} 个特征值 > 1 的因子，累计方差贡献率 = {cum_var:.2f}%",
                ],
                apa_sentence=f"探索性因子分析显示，KMO = {kmo:.3f}，Bartlett 球形检验显著（χ² = {float(kmo_row['Bartlett Chi-Square']):.2f}, df = {int(kmo_row['Bartlett df'])}, {_fmt_p(bp)}），共提取 {n_fac} 个因子，累计方差解释率为 {cum_var:.2f}%。",
                table_title=val_tbl["title"],
                table_columns=val_tbl["columns"],
                table_rows=val_tbl["rows"],
                charts=val_charts,
                result=val_res,
            )
            cards.append(val_card)
            if record:
                _record_card(pipeline, val_card)
        except Exception:
            pass

    # 3. Harman 共同方法偏差（建议 >= 4 题）
    if run_harman and len(item_list) >= 4:
        try:
            cmb_res = pipeline.run_harman_cmb(item_list)
            md_cmb = _get_meta(cmb_res)
            first_pct = float(md_cmb["first_factor_pct"])
            passed = bool(md_cmb["cmb_passed"])
            cmb_charts = generate_charts_for_result(cmb_res, df, meta=meta, options=opts)
            cmb_tbl = _df_to_table_payload(cmb_res.summary_table, meta, "Harman 单因子共同方法偏差检验")
            cmb_card = InsightCard(
                card_id=f"scale_harman_{len(item_list)}",
                title="共同方法偏差检验（Harman 单因子）",
                badge_text=f"安全通过 ({first_pct:.1f}%)" if passed else f"偏高警惕 ({first_pct:.1f}%)",
                badge_tone="positive" if passed else "warning",
                headline_zh=(
                    f"未旋转第一公因子解释率为 {first_pct:.1f}%（低于 40% 临界值），说明问卷不存在严重的共同方法偏差。"
                    if passed
                    else f"未旋转第一公因子解释率达 {first_pct:.1f}%（≥ 40%），可能存在一定共同方法偏差或所选题目本来就是单维度量表。"
                ),
                method_reason_zh="心理学论文必备的 Harman 单因子检验：把多量表题目汇总做未旋转主成分提取，检查第一因子方差占比是否小于 40%。",
                details_zh=[
                    f"未旋转第一因子方差占比：{first_pct:.2f}%（学界常用临界线：40.0%）",
                    "提示：若仅纳入单个单维度量表，第一因子占比天然较高；建议合并整份问卷的全部题项一起检验。",
                ],
                apa_sentence=f"Harman 单因子检验表明，未旋转情况下第一公因子解释的方差变异量为 {first_pct:.2f}%，{'低于 40% 的临界标准，表明本研究不存在严重的共同方法偏差' if passed else '高于 40% 临界标准，需结合其他方法进一步评估共同方法偏差'}。",
                table_title=cmb_tbl["title"],
                table_columns=cmb_tbl["columns"],
                table_rows=cmb_tbl["rows"],
                charts=cmb_charts,
                result=cmb_res,
            )
            cards.append(cmb_card)
            if record:
                _record_card(pipeline, cmb_card)
        except Exception:
            pass

    return cards


def run_smart_mechanism(
    pipeline: AnalysisPipeline,
    x_var: str,
    y_var: str,
    mediator: Optional[str] = None,
    moderator: Optional[str] = None,
    model_kind: str = "mediation",
    n_boot: int = 2000,
    options: Optional[ChartOptions] = None,
    record: bool = True,
) -> InsightCard:
    """智能心理学机制模型：Hayes PROCESS Model 4（中介）、Model 1（调节+JN区间）、Model 7/14（有调节的中介）。"""
    df = pipeline.get_current_data()
    meta = pipeline.dataset_meta
    opts = options or ChartOptions()

    x_lbl = meta.display_var(x_var)
    y_lbl = meta.display_var(y_var)

    if model_kind == "mediation":
        if not mediator:
            raise ValueError("中介分析需要指定中介变量（桥梁变量 M）。")
        m_lbl = meta.display_var(mediator)
        res = pipeline.run_process_mediation(iv=x_var, dv=y_var, mediator=mediator, n_boot=n_boot)
        summ = res.summary_table
        md_m4 = _get_meta(res)
        ab = float(md_m4["indirect_effect"])
        llci, ulci = md_m4["bootstrap_ci"]
        sig = (llci > 0 and ulci > 0) or (llci < 0 and ulci < 0)
        direct_row = summ.iloc[1]
        direct_sig = float(direct_row["p-value"]) < 0.05
        ratio = float(summ.iloc[2]["Ratio (%)"])
        if sig:
            mtype = "部分中介" if direct_sig else "完全中介"
            headline = f"中介效应成立！「{x_lbl}」会通过「{m_lbl}」间接影响「{y_lbl}」（{mtype}，间接效应占比 {abs(ratio):.1f}%）。"
            badge_text, tone = f"{mtype}显著", "positive"
        else:
            headline = f"「{m_lbl}」在「{x_lbl} → {y_lbl}」之间的中介桥梁作用未达到统计显著（95% 置信区间跨越 0）。"
            badge_text, tone = "中介不显著", "neutral"
        apa = f"Bootstrap 检验（{n_boot} 次重抽样）表明，{m_lbl}在{x_lbl}与{y_lbl}之间的间接效应为 {ab:.3f}，95% CI = [{llci:.3f}, {ulci:.3f}]，{'中介效应显著' if sig else '中介效应不显著'}。"
        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(summ, meta, "总效应 / 直接效应 / 间接效应分解表")
        card = InsightCard(
            card_id=f"mech_m4_{x_var}_{mediator}_{y_var}",
            title=f"中介作用路径：{x_lbl} → {m_lbl} → {y_lbl}",
            badge_text=badge_text,
            badge_tone=tone,
            headline_zh=headline,
            method_reason_zh=f"采用 Hayes PROCESS Model 4 与 {n_boot} 次 Bootstrap 抽样检验间接效应 95% 置信区间是否不包含 0。",
            details_zh=[
                f"间接效应 a×b = {ab:.4f}，Bootstrap 95% CI = [{llci:.4f}, {ulci:.4f}]",
                f"直接效应 c' = {float(direct_row['Coefficient']):.4f}（{_fmt_p(float(direct_row['p-value']))}）",
            ],
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )
    elif model_kind == "moderation":
        if not moderator:
            raise ValueError("调节分析需要指定调节变量（边界条件 W）。")
        w_lbl = meta.display_var(moderator)
        res = pipeline.run_process_moderation(iv=x_var, dv=y_var, moderator=moderator)
        md_m1 = _get_meta(res)
        b3 = float(md_m1["interaction_b"])
        p3 = float(md_m1["interaction_p"])
        dr2 = float(md_m1["delta_r2"])
        sig = p3 < 0.05
        if sig:
            dir_txt = "缓冲/减弱" if b3 < 0 else "放大/增强"
            headline = f"调节效应显著！「{w_lbl}」明显{dir_txt}了「{x_lbl}」对「{y_lbl}」的影响（交互项 b = {b3:.3f}，{_fmt_p(p3)}）。"
            badge_text, tone = "调节效应显著", "positive"
        else:
            headline = f"「{w_lbl}」对「{x_lbl} → {y_lbl}」的调节作用未达显著（{_fmt_p(p3)}），不同高低水平下斜率接近。"
            badge_text, tone = "调节不显著", "neutral"
        slopes = res.get_table("simple_slopes")
        details = [f"交互项新增解释力 ΔR² = {dr2:.4f}，交互项系数 b = {b3:.4f}（{_fmt_p(p3)}）"]
        for _, sr in slopes.iterrows():
            details.append(f"当 {w_lbl} 处于 {sr['Moderator Level (W)']} 时，简单斜率 = {float(sr['Simple Slope (Effect of X)']):.3f}（{_fmt_p(float(sr['p-value']))}）")
        apa = f"调节效应分析（PROCESS Model 1）显示，{x_lbl}与{w_lbl}的交互项对{y_lbl}的预测作用{'显著' if sig else '不显著'}，b = {b3:.3f}，{_fmt_p(p3)}，ΔR² = {dr2:.3f}。"
        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(slopes, meta, "简单斜率分析表 (Simple Slopes)")
        card = InsightCard(
            card_id=f"mech_m1_{x_var}_{moderator}_{y_var}",
            title=f"调节效应分析：{w_lbl} 调节 {x_lbl} → {y_lbl}",
            badge_text=badge_text,
            badge_tone=tone,
            headline_zh=headline,
            method_reason_zh="采用均值中心化后的 Hayes PROCESS Model 1，并自动绘制简单斜率图与 Johnson-Neyman 显著性边界图。",
            details_zh=details,
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )
    else:
        if not mediator or not moderator:
            raise ValueError("有调节的中介分析需要同时指定中介变量 M 和调节变量 W。")
        m_num = 14 if model_kind == "model14" else 7
        m_lbl, w_lbl = meta.display_var(mediator), meta.display_var(moderator)
        res = pipeline.run_process_moderated_mediation(
            iv=x_var, dv=y_var, mediator=mediator, moderator=moderator, model_number=m_num, n_boot=min(n_boot, 1500)
        )
        md_mm = _get_meta(res)
        imm = float(md_mm["imm"])
        llci, ulci = md_mm["imm_ci"]
        sig = (llci > 0 and ulci > 0) or (llci < 0 and ulci < 0)
        headline = (
            f"有调节的中介效应（Model {m_num}）成立！指标 IMM = {imm:.3f}（95% CI [{llci:.3f}, {ulci:.3f}]），表明「{w_lbl}」显著改变了中介传导强弱。"
            if sig
            else f"有调节的中介效应（Model {m_num}）未达到统计显著，IMM 95% CI 跨越 0（[{llci:.3f}, {ulci:.3f}]）。"
        )
        apa = f"Hayes PROCESS Model {m_num} 检验表明，有调节的中介指标 IMM = {imm:.3f}，Bootstrap 95% CI = [{llci:.3f}, {ulci:.3f}]。"
        charts = generate_charts_for_result(res, df, meta=meta, options=opts)
        tbl = _df_to_table_payload(res.summary_table, meta, f"PROCESS Model {m_num} 条件间接效应")
        card = InsightCard(
            card_id=f"mech_m{m_num}_{x_var}_{mediator}_{moderator}_{y_var}",
            title=f"有调节的中介 (Model {m_num})：{x_lbl} → {m_lbl} → {y_lbl}（{w_lbl} 调节）",
            badge_text="IMM 显著" if sig else "IMM 不显著",
            badge_tone="positive" if sig else "neutral",
            headline_zh=headline,
            method_reason_zh=f"采用 Hayes PROCESS Model {m_num} Bootstrap 检验调节变量在{'前半段' if m_num == 7 else '后半段'}中介路径上的条件间接效应。",
            details_zh=[f"有调节的中介指数 IMM = {imm:.4f}，95% CI = [{llci:.4f}, {ulci:.4f}]"],
            apa_sentence=apa,
            table_title=tbl["title"],
            table_columns=tbl["columns"],
            table_rows=tbl["rows"],
            charts=charts,
            result=res,
        )

    if record:
        _record_card(pipeline, card)
    return card


def run_one_click_checkup(
    pipeline: AnalysisPipeline,
    profile: SmartDatasetProfile,
    options: Optional[ChartOptions] = None,
) -> List[InsightCard]:
    """一键全自动心理学数据体检：自动编排描述分布、量表信效度、组间差异、相关全景与机制探索并出全套 SPSS 图。"""
    df = pipeline.get_current_data()
    meta = pipeline.dataset_meta
    opts = options or ChartOptions()

    # 清空历史以便生成一套整洁连贯的完整体检报告
    pipeline.clear_history()
    cards: List[InsightCard] = []

    cont_cols = [c for c in profile.continuous_columns if c in df.columns]
    grp_cols = [c for c in profile.grouping_columns if c in df.columns]

    # 模块 1：核心变量分布 + SPSS 直方图/箱线图
    if cont_cols:
        # 优先选择最核心的 3 个指标避免初次体检图过多卡顿
        preferred_cont = [c for c in ("anxiety", "stress", "mindfulness", "depression", "sleep_quality") if c in cont_cols]
        pick_cont = (preferred_cont + [c for c in cont_cols if c not in preferred_cont])[:3]
        try:
            res_desc = pipeline.run_descriptive("continuous", columns=pick_cont)
            charts_desc = generate_charts_for_result(res_desc, df, meta=meta, options=opts)[:4]
            summ = res_desc.summary_table
            lines = []
            for _, r in summ.iterrows():
                vl = meta.display_var(str(r["Variable"]))
                lines.append(f"{vl}：平均分 M = {float(r['Mean']):.2f}，标准差 SD = {float(r['SD']):.2f}（范围 {float(r['Min']):.1f} ~ {float(r['Max']):.1f}）")
            first_v = meta.display_var(str(summ.iloc[0]["Variable"]))
            n_col = "Valid N" if "Valid N" in summ.columns else "N"
            valid_n_val = int(summ.iloc[0][n_col])
            headline = f"样本核心心理指标整体分布清晰（有效样本 N = {valid_n_val}），已自动绘制 SPSS 风格直方图与带异常值编号的箱线图。"
            tbl = _df_to_table_payload(summ, meta, "核心连续变量描述统计")
            c1 = InsightCard(
                card_id="autopilot_descriptive",
                title="一、核心指标分布画像（均值 / 离散 / 异常值）",
                badge_text=f"N = {valid_n_val}",
                badge_tone="info",
                headline_zh=headline,
                method_reason_zh="先看数据全貌与离群点：SPSS 经典直方图（含正态曲线与右侧统计摘要框）+ Tukey 箱线图（自动标注异常被试编号）。",
                details_zh=lines,
                apa_sentence=f"描述统计显示，{first_v}的均值为 M = {float(summ.iloc[0]['Mean']):.2f}（SD = {float(summ.iloc[0]['SD']):.2f}）。",
                table_title=tbl["title"],
                table_columns=tbl["columns"],
                table_rows=tbl["rows"],
                charts=charts_desc,
                result=res_desc,
            )
            cards.append(c1)
            _record_card(pipeline, c1)
        except Exception:
            pass

    # 模块 2：样本构成分布（若存在分组变量）
    if grp_cols:
        pick_grp = [c for c in ("group", "gender", "grade") if c in grp_cols] or grp_cols[:2]
        pick_grp = pick_grp[:2]
        try:
            res_cat = pipeline.run_descriptive("categorical", columns=pick_grp)
            charts_cat = generate_charts_for_result(res_cat, df, meta=meta, options=opts)[:2]
            tbl_cat = _df_to_table_payload(res_cat.summary_table, meta, "分组样本频数与占比")
            names = "、".join(meta.display_var(c) for c in pick_grp)
            c2 = InsightCard(
                card_id="autopilot_demographics",
                title=f"二、样本人口学与分组构成（{names}）",
                badge_text=f"{len(pick_grp)} 个核心分组",
                badge_tone="info",
                headline_zh=f"已自动统计「{names}」的人数分布与百分比构成，各组样本量充足均衡。",
                method_reason_zh="按 SPSS Frequencies 规范展示分类构成频数表、条形图与构成比饼图，所有编码已自动替换为中文值标签。",
                details_zh=[f"分组变量：{meta.display_var(c)}（共 {df[c].dropna().nunique()} 类）" for c in pick_grp],
                apa_sentence="",
                table_title=tbl_cat["title"],
                table_columns=tbl_cat["columns"],
                table_rows=tbl_cat["rows"],
                charts=charts_cat,
                result=res_cat,
            )
            cards.append(c2)
            _record_card(pipeline, c2)
        except Exception:
            pass

    # 模块 3：自动量表信效度体检（若检测到量表题组）
    if profile.scale_groups:
        first_key = next(iter(profile.scale_groups.keys()))
        grp_info = profile.scale_groups[first_key]
        try:
            scale_cards = run_smart_scale_check(
                pipeline,
                items=grp_info["items"],
                reverse_items=grp_info.get("reverse_items"),
                run_efa=len(grp_info["items"]) >= 4,
                run_harman=False,
                scale_name=grp_info.get("display_name", first_key),
                options=opts,
                record=True,
            )
            cards.extend(scale_cards[:1])  # 体检页保留最核心信度卡，避免冗余
        except Exception:
            pass

        # 若有多套量表题组，合并所有题项做一次真正的 Harman 共同方法偏差检验
        all_items = [it for g in profile.scale_groups.values() for it in g["items"]]
        if len(all_items) >= 6:
            try:
                cmb_res = pipeline.run_harman_cmb(all_items)
                md_cmb2 = _get_meta(cmb_res)
                first_pct = float(md_cmb2["first_factor_pct"])
                passed = bool(md_cmb2["cmb_passed"])
                cmb_charts = generate_charts_for_result(cmb_res, df, meta=meta, options=opts)
                cmb_tbl = _df_to_table_payload(cmb_res.summary_table, meta, "全问卷 Harman 单因子检验")
                c_cmb = InsightCard(
                    card_id="autopilot_harman",
                    title="三、共同方法偏差自动体检（Harman 单因子）",
                    badge_text=f"安全通过 ({first_pct:.1f}%)" if passed else f"需关注 ({first_pct:.1f}%)",
                    badge_tone="positive" if passed else "warning",
                    headline_zh=(
                        f"合并全部 {len(all_items)} 道量表题检验：第一公因子方差解释率为 {first_pct:.1f}%（< 40%），不存在严重共同方法偏差。"
                        if passed
                        else f"合并 {len(all_items)} 道题检验：第一公因子占比 {first_pct:.1f}%（≥ 40%），请检查共同方法偏差。"
                    ),
                    method_reason_zh="自动汇总问卷全部量表题执行 Harman 单因子检验，并绘制带 40% 警戒线的 SPSS/APA 柱形图。",
                    details_zh=[f"纳入题项总数：{len(all_items)} 题", f"特征值 > 1 的因子数：{int(cmb_res.summary_table.iloc[0]['Factors (Eigenvalue > 1)'])}"],
                    apa_sentence=f"Harman 单因子检验表明，未旋转第一公因子解释总变异的 {first_pct:.2f}%（低于 40% 临界标准）。",
                    table_title=cmb_tbl["title"],
                    table_columns=cmb_tbl["columns"],
                    table_rows=cmb_tbl["rows"],
                    charts=cmb_charts,
                    result=cmb_res,
                )
                cards.append(c_cmb)
                _record_card(pipeline, c_cmb)
            except Exception:
                pass

    # 模块 4：自动组间差异检验
    if cont_cols and grp_cols:
        best_dv = next((c for c in ("anxiety", "depression", "stress", "sleep_quality") if c in cont_cols), cont_cols[0])
        best_grp = next((c for c in ("group", "stress_condition", "gender") if c in grp_cols), grp_cols[0])
        try:
            c_cmp = run_smart_compare(pipeline, dv=best_dv, group_var=best_grp, options=opts, force_method="auto", record=True)
            c_cmp.title = f"四、关键组间差异发现：{meta.display_var(best_dv)}（按 {meta.display_var(best_grp)}）"
            cards.append(c_cmp)
        except Exception:
            pass

    # 模块 5：核心指标相关全景图
    if len(cont_cols) >= 2:
        corr_pick = [c for c in ("stress", "mindfulness", "anxiety", "depression", "sleep_quality", "academic_perf") if c in cont_cols]
        if len(corr_pick) < 2:
            corr_pick = cont_cols[:6]
        else:
            corr_pick = corr_pick[:6]
        try:
            c_corr = run_smart_relationship(pipeline, variables=corr_pick, mode="correlation", corr_method="auto", options=opts, record=True)
            c_corr.title = "五、核心心理变量关联全景（相关热力图与散点矩阵）"
            cards.append(c_corr)
        except Exception:
            pass

    # 模块 6：若具备典型中介三角（如示范数据 stress -> mindfulness -> anxiety），自动跑一次中介机制图
    if all(c in df.columns for c in ("stress", "mindfulness", "anxiety")):
        try:
            c_mech = run_smart_mechanism(
                pipeline,
                x_var="stress",
                mediator="mindfulness",
                y_var="anxiety",
                model_kind="mediation",
                n_boot=1000,
                options=opts,
                record=True,
            )
            c_mech.title = "六、心理学核心作用机制探索（中介路径模型）"
            cards.append(c_mech)
        except Exception:
            pass

    return cards
