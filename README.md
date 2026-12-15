# Psychology Analysis Engine V3.0

<p align="center">
  <strong>Apple 极简桌面风格 · 零门槛心理学数据分析与 SPSS 27 原生 / APA 7th 自动出图软件</strong><br/>
  <em>Apple macOS-Style Idiot-Proof Psychological Data Analysis, IBM SPSS 27 Dual-Engine Charting & APA 7th Publication Suite</em>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"/>
  <img alt="License" src="https://img.shields.io/badge/License-MIT-10B981"/>
  <img alt="UI" src="https://img.shields.io/badge/Desktop_UI-Apple_HIG_macOS_Style-0071EC"/>
  <img alt="SPSS 27 Dual-Engine" src="https://img.shields.io/badge/Chart_Engine-SPSS_27_%2B_Python_1:1-0EA5E9"/>
  <img alt="APA 7th" src="https://img.shields.io/badge/Report-APA_7th_DOCX_%2F_HTML_%2F_MD-6366F1"/>
</p>

---

## 🖥️ Apple 风格桌面端界面一览 / Desktop UI Showcase

采用符合 Apple Human Interface Guidelines 的两层毛玻璃极简界面，默认**小白模式**（零统计黑话、一句大白话结论、一键全自动体检并保存到桌面文件夹），顶部原生分段控件可随时切换至**专业模式**解锁 Hayes PROCESS、高级多元统计与 SPSS 变量标签视图，并支持浅色 / 深色外观切换。

| 拖入即用 · 欢迎与智能导入 | 问卷自动体检与目标快捷导航 |
| :---: | :---: |
| ![Apple Welcome UI](docs/assets/ui_01_apple_welcome.png) | ![Apple Loaded Health UI](docs/assets/ui_02_apple_loaded_health.png) |

<p align="center">
  <img src="docs/assets/ui_03_apple_autopilot_spss.png" width="90%" alt="One-Click Autopilot & SPSS Charts"/>
  <br/>
  <em>一键全自动数据体检：大白话结论 + 可一键复制的 APA 7th 论文汇报句 + 双列高清 SPSS 原生风格图表（点击放大可调用本机真 SPSS 27 原生重绘）</em>
</p>

---

## ✨ 核心亮点 / Key Features

1. **零门槛傻瓜式导入与全自动体检 (Smart Importer & Auto-Pilot)**
   - **自动读懂问卷星 / Excel 脏数据**：自动跳过 `序号` / `提交时间` / `所用时间` / `来自IP` 等非分析列；自动将中文 5 点 / 7 点李克特文字（如“非常不同意~非常同意”、“A.完全不符合~E.完全符合”）与中文分组列转为标准 SPSS 数值编码并保留中文值标签；自动识别同前缀量表题组与反向计分题。
   - **自动选对统计方法并写大白话结论**：根据 Shapiro-Wilk 正态性检验与 Levene 方差齐性检验自动选择 Student t / Welch t / Mann-Whitney U / One-Way ANOVA / Kruskal-Wallis / 卡方 / Pearson / Spearman / 线性回归 / Logistic 回归，同时给出可直接粘贴进毕业论文的 APA 7th 汇报句。
   - **一键保存全套成果文件夹**：一键生成包含 **APA 第 7 版真三线表 Word (`.docx`)**、独立图文 `.html`、带中文标签 `.sav`、全部 300/600 DPI `PNG / 矢量 PDF / SVG` 及 `.sps` 语法的成果文件夹并自动打开目录。
2. **双引擎 SPSS 原生出图体系 (Dual-Engine SPSS Native + Pure-Python Replica)**
   - **纯 Python 1:1 像素级复刻引擎**：无需本机安装 SPSS，秒级生成与 IBM SPSS 27 `LegacyDefault.sgt` / `chart_style.sgt` 视觉规范高度一致的统计图表（`#F0F0F0` 灰底四边框、经典卡其 `#D3CE97` / IBM Carbon 蓝 `#1192E8`、直方图右侧独立 `Mean / Std. Dev. / N` 统计框、箱线图 `o` / `*` 离群值被试编号标注）。
   - **可选本机真 IBM SPSS Statistics 27 联动内核**：自动探测本机 SPSS 27（通过开始菜单快捷方式 / Program Files / `SPSS_PYTHON_EXE`），点击任意图表放大后可一键静默调用 `SpssClient` 运行真实 `.sps` 语法并左右对比导出 **真 SPSS 27 原生 PNG + `.spv` 文件**。
3. **四套可切换科研视觉主题 (4 Switchable Chart Themes)**
   - `spss_classic`：SPSS 经典原生灰底风 (`LegacyDefault.sgt`)
   - `spss_modern`：SPSS 27 现代原生蓝风 (`chart_style.sgt`)
   - `apa_color`：APA 第 7 版学术期刊彩图风（无上右边框、显著性星号比较括号 `* / ** / ***`）
   - `apa_gray`：APA 第 7 版 / 《心理学报》黑白灰印刷风（区分线型、斜线填充与标记点）
4. **小白模式 + 专业模式全栈统计能力**
   - **小白向导**：开始与导入、一键全自动体检、对比各组差异（含前后测与双因素交互）、探索变量关系（相关热力图 / 散点矩阵 / 线性与 Logistic 回归）、问卷量表体检（Cronbach's α / McDonald's ω / CITC 删题建议 / EFA 碎石图 + Horn 平行分析 / Harman 共同方法偏差）、13 模板可视化 SPSS 图形构建器、一键 Word 报告导出。
   - **专业工具**：纯 Python **Hayes PROCESS 引擎**（Model 4 中介路径图、Model 1 调节简单斜率 + **Johnson-Neyman 显著区间图**、Model 7 & 14 有调节的中介）、协方差 ANCOVA、PCA 双标图、K-Means 聚类、CFA/SEM 模型拟合、Bootstrap 自助抽样、李克特发散堆叠图、SPSS 变量与值标签实时编辑器。

---

## 🖼️ SPSS 与 APA 出版级出图展示 / Chart Gallery

| SPSS 经典原生直方图（右侧独立统计框） | SPSS 经典分组箱线图（`o` 离群值编号） |
| :---: | :---: |
| ![SPSS Classic Histogram](docs/assets/01_spss_classic_histogram.png) | ![SPSS Classic Boxplot](docs/assets/02_spss_classic_boxplot.png) |

| EFA 碎石图 + Horn 平行分析阈值 | SPSS 27 双因素交互效应轮廓图 |
| :---: | :---: |
| ![EFA Scree Plot](docs/assets/03_spss_efa_scree_parallel.png) | ![SPSS 27 Interaction](docs/assets/04_spss27_interaction_profile.png) |

| SPSS 回归标准化残差正态 P-P 图 | APA 7th PROCESS Model 4 中介路径图 |
| :---: | :---: |
| ![Regression P-P Plot](docs/assets/05_spss_regression_pp_plot.png) | ![PROCESS Mediation](docs/assets/06_apa7_process_mediation_path.png) |

<p align="center">
  <img src="docs/assets/07_apa7_johnson_neyman_moderation.png" width="70%" alt="Johnson-Neyman Moderation Plot"/>
  <br/>
  <em>Hayes PROCESS Model 1 Johnson-Neyman 调节效应显著区间图</em>
</p>

---

## 🚀 快速开始 / Quick Start

### 方式 1：直接运行 Windows 独立桌面版（免安装 Python 与 SPSS）
1. 前往本仓库 [Releases](../../releases) 页面下载 `PsychologyAnalysisEngine-v3.0.0-Windows-x64.zip`。
2. 解压后双击 `PsychologyAnalysisEngine.exe` 即可毫秒级启动 Apple 风格原生桌面窗口。

### 方式 2：从源码运行 / Run from Source

```bash
# 1. 克隆仓库并安装依赖 (Python 3.10+)
git clone https://github.com/anyway6hpm/psychology-analysis-engine.git
cd psychology-analysis-engine
pip install -r requirements.txt

# 2. 启动 Apple 风格原生桌面应用 (PyWebView + 内置极速服务)
python app/desktop.py

# 或单独在浏览器中打开 Apple 风格界面
python -m app.web_server --port 8765

# 或启动命令行交互 CLI
python main.py
```

### 方式 3：Python API 调用

```python
from analysis import generate_psychology_demo_dataset
from cleaning import smart_preprocess_dataframe
from pipeline import AnalysisPipeline
from pipeline.auto_pilot import run_one_click_checkup
from visualization import ChartOptions

df, meta = generate_psychology_demo_dataset()
clean_df, clean_meta, profile = smart_preprocess_dataframe(df, meta)

pipe = AnalysisPipeline("output")
pipe._data = clean_df
pipe.dataset_meta = clean_meta

cards = run_one_click_checkup(pipe, profile, options=ChartOptions(theme="spss_classic", dpi=300))
for card in cards:
    print(card.title, "->", card.headline_zh)
```

---

## 🧪 运行自动化测试 / Run Tests

```bash
python -m pytest -q
```

---

## 📄 开源协议 / License

本项目基于 [MIT License](LICENSE) 开源。
