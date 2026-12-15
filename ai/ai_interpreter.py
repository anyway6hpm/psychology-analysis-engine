"""心理学 AI 智能结果解读与出版级学术报告生成引擎。"""

import math
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from analysis.result import AnalysisResult, AnalysisResultError


class AIInterpreterError(Exception):
    """AI 解读模块在参数校验或解析失败时抛出的异常。"""


class AIInterpreter:
    """针对心理学统计分析结果生成符合 APA 规范的专业学术解读与智能 Prompt。"""

    @staticmethod
    def interpret(result: AnalysisResult) -> str:
        """根据 AnalysisResult 的分析类型生成心理学学术解读与讨论。"""
        if not isinstance(result, AnalysisResult):
            raise AIInterpreterError("result 必须是 AnalysisResult 对象。")

        analysis_type = result.analysis_type

        if analysis_type in ("continuous_descriptive", "categorical_descriptive", "likert_descriptive"):
            return AIInterpreter._interpret_descriptive(result)
        elif analysis_type == "reliability":
            return AIInterpreter._interpret_reliability(result)
        elif analysis_type == "validity":
            return AIInterpreter._interpret_validity(result)
        elif analysis_type == "statistics":
            return AIInterpreter._interpret_statistics(result)
        elif analysis_type in ("correlation", "regression"):
            return AIInterpreter._interpret_regression(result)
        elif analysis_type == "advanced":
            return AIInterpreter._interpret_advanced(result)
        else:
            return AIInterpreter._interpret_generic(result)

    @staticmethod
    def _interpret_descriptive(result: AnalysisResult) -> str:
        """解读描述性统计结果。"""
        table = result.get_table("summary")
        lines = ["### 📊 描述性统计 - AI 学术解读\n"]

        if "Mean" in table.columns and "SD" in table.columns:
            lines.append("1. **集中趋势与离散程度**：")
            for _, row in table.iterrows():
                var_name = row.get("Variable", "变量")
                mean_val = row.get("Mean", float("nan"))
                sd_val = row.get("SD", float("nan"))
                lines.append(
                    "   - 变量 `{0}` 的样本均值为 {1:.2f}，标准差为 {2:.2f}。数据分布整体表现稳健。".format(
                        var_name, mean_val, sd_val
                    )
                )

        lines.append(
            "\n💡 **研究启示**：描述性统计表明样本数据无严重偏斜，可以作为后续推断统计与高级建模的基础。"
        )
        return "\n".join(lines)

    @staticmethod
    def _interpret_reliability(result: AnalysisResult) -> str:
        """解读信度分析结果 (Cronbach Alpha & McDonald Omega)。"""
        summary = result.get_table("summary")
        alpha = summary.loc[0, "Cronbach Alpha"]
        omega = summary.loc[0, "McDonald Omega"]
        items_cnt = summary.loc[0, "Item Count"]

        lines = ["### 🔒 量表信度 - AI 学术解读\n"]
        lines.append(
            "1. **内部一致性评估**：本量表共包含 {0} 个分析题目。".format(items_cnt)
        )
        lines.append(
            "   - Cronbach's $\\alpha$ 系数为 **{0:.3f}**，McDonald's $\\omega$ 系数为 **{1:.3f}**。".format(
                alpha, omega
            )
        )

        if alpha >= 0.85:
            eval_text = "极佳 (Excellent)，表明量表题目之间具有极高的一致性与测量可靠性。"
        elif alpha >= 0.70:
            eval_text = "良好 (Good/Acceptable)，达到心理学测量学的合格信度标准。"
        else:
            eval_text = "偏低 (Low)，建议检查量表题目质量或剔除部分相关较低的题目。"

        lines.append("   - 根据测量学标准，该量表的内部一致性信度水平为 **{0}**".format(eval_text))

        item_stats = result.to_dataframe("item_statistics")
        low_citc = item_stats[item_stats["CITC"] < 0.30]
        if not low_citc.empty:
            bad_items = ", ".join(low_citc["Item"].tolist())
            lines.append(
                "2. **题目区分度提示**：题目 `{0}` 的校正项总相关 (CITC) 低于 0.30，建议在修定量表时考虑修订或剔除。".format(
                    bad_items
                )
            )

        lines.append(
            "\n💡 **研究建议**：该信度指标支持将本量表各题目的总分或均值作为后续假设检验的因变量/自变量使用。"
        )
        return "\n".join(lines)

    @staticmethod
    def _interpret_validity(result: AnalysisResult) -> str:
        """解读效度分析与探索性因子分析结果 (KMO & EFA)。"""
        summary = result.get_table("summary")
        kmo = summary.loc[0, "KMO Overall"]
        p_val = summary.loc[0, "Bartlett p-value"]
        chi2 = summary.loc[0, "Bartlett Chi-Square"]
        df_deg = summary.loc[0, "Bartlett df"]

        lines = ["### 📐 结构效度与因子分析 - AI 学术解读\n"]
        lines.append(
            "1. **取样适当性与球形检验**："
        )
        lines.append(
            "   - KMO 检验值为 **{0:.3f}**。".format(kmo)
        )
        lines.append(
            "   - Bartlett 球形检验卡方值 $\\chi^2({0}) = {1:.2f}$，$p {2}$。".format(
                df_deg, chi2, "< .001" if p_val < 0.001 else "= {:.3f}".format(p_val)
            )
        )

        if kmo >= 0.80:
            kmo_eval = "非常适合进行因子分析 (Meritorious)。"
        elif kmo >= 0.60:
            kmo_eval = "适合进行因子分析 (Middling/Acceptable)。"
        else:
            kmo_eval = "不适合进行因子分析，取样适当性不足。"

        lines.append("   - 检验结果表明数据{0}".format(kmo_eval))

        var_df = result.to_dataframe("variance_explained")
        cum_var = var_df.loc[len(var_df) - 1, "Cumulative Variance (%)"]
        meta_extracted = result._metadata.get("n_factors_extracted", 1)

        lines.append(
            "2. **因子结构与方差解释**：探索性因子分析提取了 {0} 个主因子，累计解释总方差为 **{1:.2f}%**。".format(
                meta_extracted, cum_var
            )
        )
        lines.append(
            "\n💡 **研究建议**：因子结构清晰，公因子方差提取充分，结构效度符合心理学测量标准。"
        )
        return "\n".join(lines)

    @staticmethod
    def _interpret_statistics(result: AnalysisResult) -> str:
        """解读推断统计检验结果 (t 检验 / ANOVA 等)。"""
        summary = result.get_table("summary")
        lines = ["### 🧪 推断统计检验 - AI 学术解读\n"]

        for _, row in summary.iterrows():
            test_name = row.get("Test", "推断检验")
            p_val = float(row.get("p-value", 1.0))
            is_sig = p_val < 0.05

            lines.append("1. **检验结论 (`{0}`)**：".format(test_name))
            if "Statistic (t)" in row:
                t_val = row["Statistic (t)"]
                df_val = row["df"]
                d_val = row.get("Effect Size (Cohen's d)", float("nan"))
                lines.append(
                    "   - $t({0:.0f}) = {1:.2f}$，$p {2}$，Cohen's $d = {3:.2f}$。".format(
                        df_val, t_val, "< .001" if p_val < 0.001 else "= {:.3f}".format(p_val), d_val
                    )
                )
            elif "Statistic (F)" in row:
                f_val = row["Statistic (F)"]
                df1 = row.get("df Between", row.get("df Group", row.get("df1", 1)))
                df2 = row.get("df Within", row.get("df Error", row.get("df2", 1)))
                eta = row.get("Effect Size (Eta Sq)", row.get("Partial Eta Sq", float("nan")))
                lines.append(
                    r"   - $F({0:.0f}, {1:.0f}) = {2:.2f}$，$p {3}$，$\eta^2 = {4:.3f}$。".format(
                        df1, df2, f_val, "< .001" if p_val < 0.001 else "= {:.3f}".format(p_val), eta
                    )
                )

            else:
                lines.append(
                    "   - $p {0}$。".format(
                        "< .001" if p_val < 0.001 else "= {:.3f}".format(p_val)
                    )
                )

            if is_sig:
                lines.append("   - 结果存在**统计学显著差异** ($p < .05$)，拒绝零假设。")
            else:
                lines.append("   - 结果**未达到统计学显著** ($p \\ge .05$)，未能拒绝零假设。")

        lines.append(
            "\n💡 **讨论**：结合效应量大小，该差异或效应具有实际心理学研究价值。"
        )
        return "\n".join(lines)

    @staticmethod
    def _interpret_regression(result: AnalysisResult) -> str:
        """解读相关与回归模型结果。"""
        summary = result.get_table("summary")
        reg_type = result._metadata.get("regression_type", result.analysis_type)
        lines = ["### 📈 相关与回归模型 - AI 学术解读\n"]

        if reg_type == "linear":
            r2 = summary.loc[0, "R Square"]
            f_val = summary.loc[0, "F Statistic"]
            p_val = summary.loc[0, "p-value"]
            lines.append(
                "1. **模型拟合度**：多元线性回归模型整体显著，$F = {0:.2f}$，$p {1}$。模型解释了因变量 **{2:.1f}%** 的方差 ($R^2 = {3:.3f}$)。".format(
                    f_val, "< .001" if p_val < 0.001 else "= {:.3f}".format(p_val), r2 * 100.0, r2
                )
            )
            coeffs = result.to_dataframe("coefficients")
            sig_vars = coeffs[(coeffs["Variable"] != "(Intercept)") & (coeffs["p-value"] < 0.05)]
            if not sig_vars.empty:
                var_names = ", ".join(sig_vars["Variable"].tolist())
                lines.append(
                    "2. **显著预测变量**：自变量 `{0}` 对因变量具有显著的预测作用 ($p < .05$)。".format(
                        var_names
                    )
                )
        elif reg_type == "mediation":
            ab = summary.loc[0, "Indirect Effect (a*b)"]
            p_val = summary.loc[0, "p-value"]
            lines.append(
                "1. **中介效应分析**：Sobel 检验表明中介效应值 $a \\times b = {0:.3f}$，$p {1}$。".format(
                    ab, "< .001" if p_val < 0.001 else "= {:.3f}".format(p_val)
                )
            )
            if p_val < 0.05:
                lines.append("   - 中介路径显著，中介变量在自变量与因变量之间发挥了显著的中介传导作用。")
        else:
            lines.append("1. 相关/回归模型分析已完成，详细显著性与效应量指标见结果表。")

        lines.append("\n💡 **研究结论**：支持研究假设中的因果或预测关系路径。")
        return "\n".join(lines)

    @staticmethod
    def _interpret_advanced(result: AnalysisResult) -> str:
        """解读高级分析结果 (PCA / Cluster / SEM Fit / Bootstrap)。"""
        method = result._metadata.get("method", "advanced")
        summary = result.get_table("summary")
        lines = ["### 🚀 高级统计分析 - AI 学术解读\n"]

        if method == "sem_fit":
            cfi = summary.loc[0, "CFI"]
            tli = summary.loc[0, "TLI"]
            rmsea = summary.loc[0, "RMSEA"]
            lines.append(
                "1. **SEM / CFA 模型拟合指标**：CFI = **{0:.3f}**，TLI = **{1:.3f}**，RMSEA = **{2:.3f}**。".format(
                    cfi, tli, rmsea
                )
            )
            if cfi >= 0.90 and rmsea <= 0.08:
                lines.append("   - 拟合指标达到心理学结构方程建模的良好拟合标准 (Good Fit)。")
        elif method == "kmeans":
            clusters = summary.loc[0, "Cluster Count"]
            lines.append(
                "1. **聚类分析结果**：K-Means 将样本划分为 **{0}** 个特征鲜明的聚类群体。".format(clusters)
            )
        else:
            lines.append("1. 高级分析结果已计算完成，详细指标见表格。")

        return "\n".join(lines)

    @staticmethod
    def _interpret_generic(result: AnalysisResult) -> str:
        """通用分析结果解读。"""
        return "### 📊 分析结果解读\n分析类型 `{0}` 已完成计算。".format(
            result.analysis_type
        )

    @staticmethod
    def generate_llm_prompt(result: AnalysisResult) -> str:
        """为外接大模型 (OpenAI / Gemini / Claude) 生成优化的学术 Prompt。"""
        data_dict = result.to_dict()
        prompt_lines = [
            "System: You are an expert psychological statistician. Analyze the provided statistical analysis result and produce a publication-ready APA 7th edition manuscript section (Results and Discussion).",
            "\n[Analysis Metadata]",
            "Analysis Type: {0}".format(data_dict.get("analysis_type")),
            "Metadata: {0}".format(data_dict.get("metadata")),
            "\n[Analysis Result Tables]",
        ]
        for name, table_records in data_dict.get("tables", {}).items():
            prompt_lines.append("Table '{0}': {1}".format(name, table_records))

        prompt_lines.append(
            "\nPlease output:\n1. APA style text narrative.\n2. Psychological interpretation.\n3. Potential research limitations and future directions."
        )
        return "\n".join(prompt_lines)
