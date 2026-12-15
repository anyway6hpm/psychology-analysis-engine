/* Psychology Analysis Engine — Apple macOS Desktop Frontend Controller */
(function () {
  "use strict";

  const VIEW_TITLES = {
    home: "开始与导入",
    autopilot: "一键全自动体检",
    compare: "对比各组差异",
    relation: "探索变量关系",
    scale: "问卷量表体检",
    charts: "画一张 SPSS 图",
    export: "导出 Word 与图表",
    mechanism: "中介与调节模型",
    pro_advanced: "高级心理统计",
    variables: "变量标签与引擎",
  };

  const TEMPLATE_SVGS = {
    histogram: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><rect x="4" y="13" width="3" height="7"/><rect x="7" y="8" width="3" height="12"/><rect x="10" y="5" width="4" height="15"/><rect x="14" y="9" width="3" height="11"/><rect x="17" y="14" width="3" height="6"/></svg>',
    boxplot: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M8 4v4M8 16v4M5 4h6M5 20h6"/><rect x="5" y="8" width="6" height="8" rx="1"/><path d="M5 12h6M16 6v3M16 15v3M13 6h6M13 18h6"/><rect x="13" y="9" width="6" height="6" rx="1"/></svg>',
    bar_simple: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><rect x="5" y="11" width="3.5" height="9" rx="0.8"/><rect x="10.2" y="6" width="3.5" height="14" rx="0.8"/><rect x="15.5" y="13" width="3.5" height="7" rx="0.8"/></svg>',
    bar_clustered: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><rect x="4" y="10" width="3" height="10"/><rect x="7.5" y="6" width="3" height="14"/><rect x="13.5" y="12" width="3" height="8"/><rect x="17" y="8" width="3" height="12"/></svg>',
    bar_stacked: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><rect x="5" y="8" width="4" height="12"/><path d="M5 14h4"/><rect x="14" y="5" width="4" height="15"/><path d="M14 11h4"/></svg>',
    errorbar: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M7 5v14M5 5h4M5 19h4"/><circle cx="7" cy="12" r="2.2" fill="currentColor"/><path d="M17 7v11M15 7h4M15 18h4"/><circle cx="17" cy="12.5" r="2.2" fill="currentColor"/></svg>',
    line_simple: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><path d="m4 15 5-5 5 3 6-7"/><circle cx="4" cy="15" r="1.5"/><circle cx="9" cy="10" r="1.5"/><circle cx="14" cy="13" r="1.5"/><circle cx="20" cy="6" r="1.5"/></svg>',
    line_multiple: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><path d="m4 16 8-4 8-6"/><path d="m4 9 8 4 8 3" stroke-dasharray="3 2"/></svg>',
    area: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18"/><path d="M4 20v-6l5-5 5 3 6-6v14z" fill="currentColor" fill-opacity="0.16"/></svg>',
    pie: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 3v9l7.5 4.5"/></svg>',
    scatter_simple: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18M4 18 20 6"/><circle cx="7" cy="14" r="1.4" fill="currentColor"/><circle cx="11" cy="13" r="1.4" fill="currentColor"/><circle cx="14" cy="9" r="1.4" fill="currentColor"/><circle cx="17" cy="8" r="1.4" fill="currentColor"/></svg>',
    scatter_grouped: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 20h18M4 17 19 8M4 11 19 15"/><circle cx="8" cy="14" r="1.5"/><circle cx="15" cy="10" r="1.5"/><rect x="7" y="10" width="2.5" height="2.5"/><rect x="14" y="13" width="2.5" height="2.5"/></svg>',
    splom: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/><rect x="13" y="13" width="8" height="8" rx="1"/></svg>',
  };

  const state = {
    app: null,
    currentView: "home",
    mode: "beginner", // "beginner" | "pro"
    compareMode: "group",
    relMode: "correlation",
    relSelected: new Set(),
    scaleSelected: new Set(),
    scaleReverse: new Set(),
    chartTemplate: "histogram",
    mechKind: "mediation",
    proTask: "ancova",
    proSelected: new Set(),
    chartsById: {},
    activeLightboxUid: null,
    autopilotCards: [],
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  let toastTimer = null;
  function showToast(msg, isError) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.toggle("error", Boolean(isError));
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), isError ? 4200 : 2600);
  }

  let activeRequests = 0;
  function setLoading(on) {
    activeRequests = Math.max(0, activeRequests + (on ? 1 : -1));
    $("loadingBar").classList.toggle("active", activeRequests > 0);
  }

  async function api(path, body) {
    setLoading(true);
    try {
      const opts = body !== undefined
        ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
        : { method: "GET" };
      const resp = await fetch(path, opts);
      const data = await resp.json();
      if (!resp.ok || data.ok === false) {
        throw new Error(data.message_zh || "操作未能完成，请检查选择项后重试。");
      }
      return data;
    } catch (err) {
      showToast(err.message || "网络或本地服务异常，请重试。", true);
      throw err;
    } finally {
      setLoading(false);
    }
  }

  function switchView(viewId) {
    state.currentView = viewId;
    document.querySelectorAll(".view-panel").forEach((p) => {
      p.classList.toggle("active", p.id === "view-" + viewId);
    });
    document.querySelectorAll(".sidebar-item").forEach((btn) => {
      if (btn.dataset.view === viewId) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });
    $("toolbarTitle").textContent = VIEW_TITLES[viewId] || "心理学分析引擎";

    // 若直接进入一键全自动体检页且已有数据但尚未运行，自动为其运行一次
    if (viewId === "autopilot" && state.app && state.app.has_data && state.autopilotCards.length === 0) {
      runAutopilot();
    }
    if (viewId === "export") {
      renderExportView();
    }
    if (viewId === "variables") {
      renderVariableView();
    }
  }

  function setAppMode(mode) {
    state.mode = mode;
    $("modeSegmented").querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
    });
    $("navProGroup").classList.toggle("hidden", mode !== "pro");
    if (mode === "beginner" && ["mechanism", "pro_advanced", "variables"].includes(state.currentView)) {
      switchView("home");
    }
  }

  function toggleAppearance() {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    $("iconAppearance").innerHTML = isDark
      ? '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>'
      : '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>';
  }

  function updateHistoryUI(history) {
    if (!history) return;
    if (state.app) state.app.history = history;
    $("navExportBadge").textContent = String(history.count || 0);
    renderExportView();
  }

  function renderSpssStatus(spss) {
    if (!spss) return;
    const dot = $("spssStatusDot");
    const txt = $("spssStatusText");
    const badge = $("settingsSpssBadge");
    const detail = $("settingsSpssDetail");
    if (spss.available) {
      dot.classList.remove("muted");
      txt.textContent = "本机真 SPSS 27 已就绪";
      if (badge) {
        badge.className = "badge badge--positive";
        badge.textContent = "已连接真 SPSS 27";
      }
      if (detail) detail.textContent = "已自动发现本机 IBM SPSS Statistics，可在任意图表预览中一键真原生重绘并导出 .spv。";
    } else {
      dot.classList.add("muted");
      txt.textContent = "纯 Python 1:1 SPSS 引擎";
      if (badge) {
        badge.className = "badge badge--info";
        badge.textContent = "内置 1:1 复刻引擎";
      }
      if (detail) detail.textContent = "未检测到本机 IBM SPSS，当前使用内置 1:1 SPSS 复刻引擎，仍可导出全部高清图与 .sps 语法。";
    }
  }

  function optionLabel(colObj) {
    return colObj.label && colObj.label !== colObj.name
      ? `${colObj.label} (${colObj.name})`
      : colObj.name;
  }

  function populateSelect(el, cols, preferredList, allowEmptyLabel) {
    if (!el) return;
    const prev = el.value;
    let html = "";
    if (allowEmptyLabel) {
      html += `<option value="">${escapeHtml(allowEmptyLabel)}</option>`;
    }
    cols.forEach((c) => {
      html += `<option value="${escapeHtml(c.name)}">${escapeHtml(optionLabel(c))}</option>`;
    });
    el.innerHTML = html;

    if (prev && cols.some((c) => c.name === prev)) {
      el.value = prev;
      return;
    }
    if (preferredList) {
      for (const p of preferredList) {
        if (cols.some((c) => c.name === p)) {
          el.value = p;
          return;
        }
      }
    }
    if (!allowEmptyLabel && cols.length > 0) {
      el.value = cols[0].name;
    }
  }

  function syncAllControlsFromApp() {
    const app = state.app;
    if (!app) return;

    renderSpssStatus(app.spss_local);
    updateHistoryUI(app.history);
    if (app.settings) {
      $("globalThemeSelect").value = app.settings.theme || "spss_classic";
      $("globalDpiSelect").value = String(app.settings.dpi || 300);
      $("exportTitleInput").value = app.settings.report_title || "心理学统计分析研究报告";
      $("exportAuthorInput").value = app.settings.report_author || "心理学研究课题组";
    }
    if (app.spss_local && app.spss_local.custom_path) {
      $("customSpssPathInput").value = app.spss_local.custom_path;
    }

    const pill = $("toolbarDatasetPill");
    if (!app.has_data) {
      pill.textContent = "未导入数据";
      pill.classList.remove("loaded");
      $("homeEmptyState").classList.remove("hidden");
      $("homeLoadedState").classList.add("hidden");
      renderEmptyPlaceholders();
      return;
    }

    const prof = app.profile;
    pill.textContent = `${app.source_name.replace(/\.[^.]+$/, "")} · ${prof.n_rows}人`;
    pill.classList.add("loaded");
    $("homeEmptyState").classList.add("hidden");
    $("homeLoadedState").classList.remove("hidden");

    $("loadedTitle").textContent = app.source_name;
    $("loadedSub").textContent = "数据已通过自动体检与中文标签映射，直接点击右侧蓝色按钮即可一键出全套 SPSS 图表与结论。";
    $("healthScoreBadge").textContent = `数据健康分 ${prof.health_score}`;
    $("healthScoreBadge").className = "badge " + (prof.health_score >= 85 ? "badge--positive" : "badge--warning");

    // KPI 网格
    $("homeKpiGrid").innerHTML = `
      <div class="kpi-tile"><div class="kpi-label">有效样本人数</div><div class="kpi-value">${prof.n_rows}</div><div class="kpi-sub">共 ${prof.n_cols} 列字段</div></div>
      <div class="kpi-tile"><div class="kpi-label">核心心理指标</div><div class="kpi-value">${prof.continuous_columns.length}</div><div class="kpi-sub">可直接对比与相关分析</div></div>
      <div class="kpi-tile"><div class="kpi-label">分组分类变量</div><div class="kpi-value">${prof.grouping_columns.length}</div><div class="kpi-sub">如分组、性别、年级</div></div>
      <div class="kpi-tile"><div class="kpi-label">自动识别量表</div><div class="kpi-value">${Object.keys(prof.scale_groups || {}).length}</div><div class="kpi-sub">支持一键信效度体检</div></div>
    `;

    // 智能导入引导摘要
    $("onboardingNotesBox").innerHTML = (prof.onboarding_notes || [])
      .map((n) => `<div>• ${escapeHtml(n)}</div>`)
      .join("");

    // 警告与一键清洗操作
    const warnHtml = (prof.warnings || []).map((w) => `<div class="warning-banner"><span>${escapeHtml(w)}</span></div>`).join("");
    $("homeWarningsBox").innerHTML = warnHtml;

    const cleanBtns = [];
    if (prof.missing_cells > 0) {
      cleanBtns.push(`<button type="button" class="btn btn--tinted btn--sm" data-clean="fill_mean">用均值一键填补空缺</button>`);
      cleanBtns.push(`<button type="button" class="btn btn--neutral btn--sm" data-clean="drop_missing_rows">剔除含空缺行</button>`);
    }
    if (prof.duplicate_rows > 0) {
      cleanBtns.push(`<button type="button" class="btn btn--tinted btn--sm" data-clean="drop_duplicates">一键删除重复答卷</button>`);
    }
    if (Object.keys(prof.scale_groups || {}).length > 0) {
      cleanBtns.push(`<button type="button" class="btn btn--neutral btn--sm" data-clean="compute_scales">自动反向计分并合成维度均分列</button>`);
    }
    $("quickCleanRow").innerHTML = cleanBtns.join("");
    $("quickCleanRow").querySelectorAll("[data-clean]").forEach((btn) => {
      btn.addEventListener("click", () => runQuickClean(btn.dataset.clean));
    });

    // 数据前 8 行预览
    if (app.preview && app.preview.columns.length) {
      $("homePreviewTable").innerHTML = renderDataTableHtml(app.preview.columns, app.preview.rows);
    }

    // 填充所有下拉框与多选胶囊
    const allCols = app.columns.filter((c) => c.role !== "skip");
    const contCols = app.columns.filter((c) => c.role === "continuous" || (c.is_numeric && c.role !== "skip" && c.role !== "group"));
    const grpCols = app.columns.filter((c) => c.role === "group");
    const numCols = app.columns.filter((c) => c.is_numeric && c.role !== "skip");
    const nonSkipCols = allCols.length ? allCols : app.columns;

    // 对比差异页
    populateSelect($("cmpDvSelect"), contCols.length ? contCols : nonSkipCols, ["anxiety", "depression", "sleep_quality", "stress"]);
    populateSelect($("cmpGroupSelect"), grpCols.length ? grpCols : nonSkipCols, ["group", "stress_condition", "gender", "grade"]);
    const pairedPref = prof.paired_candidates && prof.paired_candidates.length ? prof.paired_candidates[0] : ["pre_score", "post_score"];
    populateSelect($("cmpPairedSelect"), contCols.length ? contCols : nonSkipCols, [pairedPref[1], "post_score"]);
    populateSelect($("cmpFactorBSelect"), grpCols.length ? grpCols : nonSkipCols, ["stress_condition", "gender", "grade"]);

    // 探索关系页
    populateSelect($("relTargetSelect"), numCols.length ? numCols : nonSkipCols, ["anxiety", "clinical_risk", "academic_perf"]);
    const defaultRelVars = contCols.map((c) => c.name).filter((n) => ["stress", "mindfulness", "anxiety", "depression", "sleep_quality"].includes(n));
    state.relSelected = new Set(defaultRelVars.length >= 2 ? defaultRelVars : (contCols.slice(0, 5).map((c) => c.name)));
    renderChipSelector($("relVarChips"), numCols.length ? numCols : nonSkipCols, state.relSelected);

    // 问卷量表体检页
    const scaleGroups = prof.scale_groups || {};
    const groupKeys = Object.keys(scaleGroups);
    const scalePresetEl = $("scalePresetChips");
    if (groupKeys.length > 0) {
      $("scaleDetectedCard").classList.remove("hidden");
      scalePresetEl.innerHTML = groupKeys.map((k) => {
        const g = scaleGroups[k];
        return `<button type="button" class="chip chip--quick" data-scale-key="${escapeHtml(k)}">${escapeHtml(g.display_name)}（${g.items.length}题）</button>`;
      }).join("") + (groupKeys.length > 1 ? `<button type="button" class="chip chip--quick" data-scale-key="__ALL__">合并全部量表题项（Harman 推荐）</button>` : "");

      scalePresetEl.querySelectorAll("[data-scale-key]").forEach((btn) => {
        btn.addEventListener("click", () => applyScalePreset(btn.dataset.scaleKey));
      });
      if (state.scaleSelected.size === 0) {
        const firstG = scaleGroups[groupKeys[0]];
        state.scaleSelected = new Set(firstG.items);
        state.scaleReverse = new Set(firstG.reverse_items || []);
        $("scaleNameInput").value = firstG.display_name || groupKeys[0];
      }
    } else {
      $("scaleDetectedCard").classList.add("hidden");
      if (state.scaleSelected.size === 0) {
        state.scaleSelected = new Set(numCols.slice(0, 5).map((c) => c.name));
      }
    }
    const scalePool = app.columns.filter((c) => c.role === "scale_item");
    const scaleCandidates = scalePool.length >= 2 ? scalePool : numCols;
    renderScaleChips(scaleCandidates);

    // 图表构建器
    renderChartTemplates();
    populateSelect($("cbXSelect"), nonSkipCols, ["anxiety", "group", "stress"]);
    populateSelect($("cbYSelect"), numCols, ["anxiety", "sleep_quality"], "不指定（按人数频数）");
    populateSelect($("cbClusterSelect"), grpCols.length ? grpCols : nonSkipCols, ["stress_condition", "gender", "group"], "不分组");
    updateChartBuilderFields();

    // 专业模式：PROCESS 中介调节
    populateSelect($("mechX"), contCols.length ? contCols : numCols, ["stress"]);
    populateSelect($("mechM"), contCols.length ? contCols : numCols, ["mindfulness"]);
    populateSelect($("mechW"), contCols.length ? contCols : numCols, ["mindfulness", "sleep_quality"]);
    populateSelect($("mechY"), contCols.length ? contCols : numCols, ["anxiety", "depression"]);

    // 专业模式：高级统计
    populateSelect($("proAncovaDv"), contCols.length ? contCols : numCols, ["post_score", "anxiety"]);
    populateSelect($("proAncovaGrp"), grpCols.length ? grpCols : nonSkipCols, ["group", "gender"]);
    populateSelect($("proAncovaCov"), contCols.length ? contCols : numCols, ["pre_score", "stress"]);
    state.proSelected = new Set((contCols.length >= 3 ? contCols : numCols).slice(0, 5).map((c) => c.name));
    renderChipSelector($("proVarChips"), numCols, state.proSelected);

    renderVariableView();
  }

  function renderEmptyPlaceholders() {
    const emptyBox = `<div class="card empty-state"><h3>还没有导入数据哦</h3><p class="t-subhead">请先回到「开始与导入」拖入您的 Excel / CSV / 问卷星表格，或者点击体验内置心理学示范数据。</p><button type="button" class="btn btn--prominent mt-4" onclick="document.getElementById('btnLoadDemo').click()">一键体验内置示例数据</button></div>`;
    ["autopilotResults", "compareResults", "relationResults", "scaleResults", "mechanismResults", "proResults"].forEach((id) => {
      const el = $(id);
      if (el && !el.innerHTML.trim()) el.innerHTML = emptyBox;
    });
  }

  function renderChipSelector(container, cols, selectedSet, onChange) {
    container.innerHTML = cols.map((c) => {
      const active = selectedSet.has(c.name);
      return `<button type="button" class="chip" data-col="${escapeHtml(c.name)}" aria-pressed="${active}">${escapeHtml(c.label || c.name)}</button>`;
    }).join("");
    container.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.dataset.col;
        if (selectedSet.has(col)) selectedSet.delete(col);
        else selectedSet.add(col);
        btn.setAttribute("aria-pressed", String(selectedSet.has(col)));
        if (onChange) onChange();
      });
    });
  }

  function applyScalePreset(key) {
    const groups = (state.app && state.app.profile && state.app.profile.scale_groups) || {};
    if (key === "__ALL__") {
      const items = [];
      const revs = [];
      Object.values(groups).forEach((g) => {
        items.push(...g.items);
        revs.push(...(g.reverse_items || []));
      });
      state.scaleSelected = new Set(items);
      state.scaleReverse = new Set(revs);
      $("scaleNameInput").value = "全问卷合并题项";
    } else if (groups[key]) {
      state.scaleSelected = new Set(groups[key].items);
      state.scaleReverse = new Set(groups[key].reverse_items || []);
      $("scaleNameInput").value = groups[key].display_name || key;
    }
    const scalePool = state.app.columns.filter((c) => c.role === "scale_item");
    const numCols = state.app.columns.filter((c) => c.is_numeric && c.role !== "skip");
    renderScaleChips(scalePool.length >= 2 ? scalePool : numCols);
    showToast("已自动选中该量表题项与反向计分题");
  }

  function renderScaleChips(candidates) {
    renderChipSelector($("scaleItemChips"), candidates, state.scaleSelected, () => {
      // 同步更新反向题候选池（只保留在已选题中的）
      for (const r of Array.from(state.scaleReverse)) {
        if (!state.scaleSelected.has(r)) state.scaleReverse.delete(r);
      }
      const chosenObjs = candidates.filter((c) => state.scaleSelected.has(c.name));
      renderChipSelector($("scaleReverseChips"), chosenObjs, state.scaleReverse);
    });
    const chosenObjs = candidates.filter((c) => state.scaleSelected.has(c.name));
    renderChipSelector($("scaleReverseChips"), chosenObjs, state.scaleReverse);
  }

  function renderDataTableHtml(columns, rows) {
    if (!columns || !columns.length) return "";
    const ths = columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
    const trs = (rows || []).map((r) => `<tr>${r.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`).join("");
    return `<table class="apa-data-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
  }

  function renderInsightCards(container, cards) {
    if (!cards || !cards.length) {
      container.innerHTML = `<div class="card empty-state"><h3>暂无分析结果</h3></div>`;
      return;
    }
    container.innerHTML = cards.map((card) => {
      (card.charts || []).forEach((ch) => {
        state.chartsById[ch.uid] = ch;
      });
      const badgeCls = "badge badge--" + (card.badge_tone || "info");
      const bulletsHtml = card.details_zh && card.details_zh.length
        ? `<ul class="insight-bullets">${card.details_zh.map((d) => `<li>${escapeHtml(d)}</li>`).join("")}</ul>`
        : "";
      const apaHtml = card.apa_sentence
        ? `<div class="apa-box">
             <div>
               <div class="apa-box-label">可直接粘贴进论文的 APA 7th 汇报句</div>
               <div class="apa-box-text">${escapeHtml(card.apa_sentence)}</div>
             </div>
             <button type="button" class="btn btn--tinted btn--sm" data-copy-text="${escapeHtml(card.apa_sentence)}">复制句子</button>
           </div>`
        : "";

      const charts = card.charts || [];
      const galleryCls = charts.length === 1 ? "chart-gallery single" : "chart-gallery";
      const chartsHtml = charts.length
        ? `<div class="${galleryCls}">
            ${charts.map((ch) => `
              <div class="chart-tile">
                <div class="chart-img-frame" data-open-chart="${escapeHtml(ch.uid)}" title="点击高清放大或调用真 SPSS 27 原生重绘">
                  <img src="${escapeHtml(ch.png_url)}" alt="${escapeHtml(ch.title)}" loading="lazy">
                </div>
                <div class="chart-tile-footer">
                  <span class="chart-tile-title" title="${escapeHtml(ch.title)}">${escapeHtml(ch.title)}</span>
                  <button type="button" class="btn btn--plain btn--sm" data-open-chart="${escapeHtml(ch.uid)}">放大 / SPSS</button>
                </div>
              </div>
            `).join("")}
          </div>`
        : "";

      let tablesHtml = "";
      if (card.table && card.table.columns && card.table.columns.length) {
        let inner = `<div class="t-footnote t-secondary mt-3">${escapeHtml(card.table.title || "统计结果表")}</div>` +
          `<div class="table-scroll">${renderDataTableHtml(card.table.columns, card.table.rows)}</div>`;
        (card.extra_tables || []).forEach((et) => {
          if (et.columns && et.columns.length) {
            inner += `<div class="t-footnote t-secondary mt-4">${escapeHtml(et.title || "")}</div>` +
              `<div class="table-scroll">${renderDataTableHtml(et.columns, et.rows)}</div>`;
          }
        });
        tablesHtml = `
          <details class="apple-disclosure">
            <summary>
              <span>展开查看专业统计数值表（已同步收录到 Word 报告）</span>
              <span>查看数值表 ›</span>
            </summary>
            ${inner}
          </details>`;
      }

      return `
        <article class="insight-card">
          <div class="card-header">
            <h2 class="t-title-3">${escapeHtml(card.title)}</h2>
            <span class="${badgeCls}">${escapeHtml(card.badge_text)}</span>
          </div>
          <div class="insight-headline">${escapeHtml(card.headline_zh)}</div>
          ${card.method_reason_zh ? `<div class="method-callout">${escapeHtml(card.method_reason_zh)}</div>` : ""}
          ${bulletsHtml}
          ${apaHtml}
          ${chartsHtml}
          ${tablesHtml}
        </article>`;
    }).join("");

    container.querySelectorAll("[data-open-chart]").forEach((el) => {
      el.addEventListener("click", () => openLightbox(el.dataset.openChart));
    });
    container.querySelectorAll("[data-copy-text]").forEach((btn) => {
      btn.addEventListener("click", () => copyText(btn.dataset.copyText, "APA 论文汇报句已复制到剪贴板"));
    });
  }

  function copyText(text, successMsg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => showToast(successMsg)).catch(() => fallbackCopy(text, successMsg));
    } else {
      fallbackCopy(text, successMsg);
    }
  }

  function fallbackCopy(text, successMsg) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); showToast(successMsg); } catch (_) {}
    ta.remove();
  }

  /* ---------- Lightbox 图表放大与真 SPSS 27 双引擎 ---------- */
  function openLightbox(uid) {
    const ch = state.chartsById[uid];
    if (!ch) return;
    state.activeLightboxUid = uid;
    $("lightboxTitle").textContent = ch.title;
    $("lightboxSubtitle").textContent = ch.note_apa || ch.caption_apa || "";
    $("lightboxImgMain").src = ch.png_url + "?t=" + Date.now();
    $("lightboxSyntax").textContent = ch.spss_syntax || "* 无配套语法";
    $("dlPngLink").href = ch.png_url + "?download=1";
    $("dlPdfLink").href = ch.pdf_url;
    $("dlSvgLink").href = ch.svg_url;

    const hasNative = Boolean(ch.has_native_spss && ch.native_png_url);
    $("lightboxNativePane").classList.toggle("hidden", !hasNative);
    $("lightboxCompareGrid").classList.toggle("dual", hasNative);
    if (hasNative) {
      $("lightboxImgNative").src = ch.native_png_url + "?t=" + Date.now();
    }
    const spvLink = $("dlSpvLink");
    spvLink.classList.toggle("hidden", !ch.has_spv);
    if (ch.has_spv) spvLink.href = ch.spv_url;

    const spssAvail = state.app && state.app.spss_local && state.app.spss_local.available;
    const realBtn = $("btnRunRealSpss");
    realBtn.disabled = false;
    realBtn.textContent = hasNative
      ? "再次用本机真 SPSS 27 重绘"
      : (spssAvail ? "用本机真 SPSS 27 原生重绘此图" : "尝试调用本机真 SPSS 27");

    $("chartLightbox").classList.add("open");
  }

  function closeLightbox() {
    $("chartLightbox").classList.remove("open");
    state.activeLightboxUid = null;
  }

  async function triggerRealSpssForLightbox() {
    const uid = state.activeLightboxUid;
    if (!uid) return;
    const btn = $("btnRunRealSpss");
    btn.disabled = true;
    btn.textContent = "正在静默唤起本机 SPSS 27 绘图...";
    try {
      const res = await api("/api/chart/real_spss", { chart_uid: uid });
      state.chartsById[uid] = res.chart;
      openLightbox(uid);
      showToast("本机真 IBM SPSS 27 原生图与 .spv 已生成！");
    } finally {
      btn.disabled = false;
    }
  }

  /* ---------- 图形构建器 ---------- */
  function renderChartTemplates() {
    const tpls = (state.app && state.app.chart_templates) || {};
    const grid = $("chartTemplateGrid");
    grid.innerHTML = Object.entries(tpls).map(([key, info]) => {
      const pressed = state.chartTemplate === key;
      return `
        <button type="button" class="template-card" data-tpl="${escapeHtml(key)}" aria-pressed="${pressed}">
          ${TEMPLATE_SVGS[key] || TEMPLATE_SVGS.bar_simple}
          <span class="template-card-name">${escapeHtml(info.name_zh)}</span>
          <span class="template-card-cat">${escapeHtml(info.cat)}</span>
        </button>`;
    }).join("");
    grid.querySelectorAll(".template-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.chartTemplate = btn.dataset.tpl;
        grid.querySelectorAll(".template-card").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        updateChartBuilderFields();
      });
    });
  }

  function updateChartBuilderFields() {
    const tpls = (state.app && state.app.chart_templates) || {};
    const info = tpls[state.chartTemplate] || {};
    $("cbTemplateDesc").textContent = info.desc_zh || "选择主变量";
    const hideY = ["histogram", "pie"].includes(state.chartTemplate);
    $("cbYRow").classList.toggle("hidden", hideY);
    const showCluster = Boolean(info.needs_cluster) || state.chartTemplate === "boxplot";
    $("cbClusterRow").classList.toggle("hidden", !showCluster);
  }

  /* ---------- 业务动作调用 ---------- */
  async function loadDemoData() {
    const data = await api("/api/load_demo", {});
    state.app = data;
    state.autopilotCards = [];
    state.scaleSelected = new Set();
    state.scaleReverse = new Set();
    syncAllControlsFromApp();
    showToast("已载入内置心理学示例数据（180人 · 含完整中文标签）");
  }

  async function uploadFile(file) {
    if (!file) return;
    showToast(`正在智能读取并体检「${file.name}」...`);
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const resultStr = String(reader.result || "");
        const b64 = resultStr.includes(",") ? resultStr.split(",", 2)[1] : resultStr;
        const data = await api("/api/upload", {
          filename: file.name,
          content_b64: b64,
          auto_compute_scales: true,
        });
        state.app = data;
        state.autopilotCards = [];
        state.scaleSelected = new Set();
        state.scaleReverse = new Set();
        syncAllControlsFromApp();
        showToast(`导入成功！共识别 ${data.profile.n_rows} 份样本`);
      } catch (_) {}
    };
    reader.readAsDataURL(file);
  }

  async function runQuickClean(action) {
    const data = await api("/api/clean", { action });
    state.app = data;
    syncAllControlsFromApp();
    showToast(data.notice_zh || "数据整理完成");
  }

  async function runAutopilot() {
    if (!state.app || !state.app.has_data) {
      showToast("请先导入数据或点击体验内置示例数据", true);
      switchView("home");
      return;
    }
    $("autopilotResults").innerHTML = `<div class="card empty-state"><h3>正在进行全自动心理学数据体检...</h3><p class="t-subhead">自动完成正态性检验、量表信度、共同方法偏差、组间差异、相关热力图与 SPSS 风格出图，请稍候 2~3 秒。</p></div>`;
    const res = await api("/api/autopilot", {});
    state.autopilotCards = res.cards || [];
    updateHistoryUI(res.history);
    renderInsightCards($("autopilotResults"), state.autopilotCards);
    showToast(`全自动体检完成！共生成 ${state.autopilotCards.length} 份大白话分析结论与全套 SPSS 图`);
  }

  async function runCompare() {
    const body = {
      dv: $("cmpDvSelect").value,
      method: $("cmpMethodSelect").value,
    };
    if (state.compareMode === "paired") {
      body.paired_var = $("cmpPairedSelect").value;
    } else if (state.compareMode === "twoway") {
      body.group_var = $("cmpGroupSelect").value;
      body.factor_b = $("cmpFactorBSelect").value;
    } else {
      body.group_var = $("cmpGroupSelect").value;
    }
    const res = await api("/api/goal/compare", body);
    updateHistoryUI(res.history);
    renderInsightCards($("compareResults"), res.cards);
    showToast("组间差异对比完成并已加入报告");
  }

  async function runRelation() {
    const vars = Array.from(state.relSelected);
    const body = {
      variables: vars,
      mode: state.relMode,
      corr_method: $("relCorrMethod").value,
    };
    if (state.relMode === "regression") {
      body.target_y = $("relTargetSelect").value;
    }
    const res = await api("/api/goal/relation", body);
    updateHistoryUI(res.history);
    renderInsightCards($("relationResults"), res.cards);
    showToast("变量关系分析完成并已加入报告");
  }

  async function runScaleCheck() {
    const items = Array.from(state.scaleSelected);
    const revs = Array.from(state.scaleReverse);
    const res = await api("/api/goal/scale", {
      items,
      reverse_items: revs,
      scale_name: $("scaleNameInput").value.trim() || "心理量表",
      run_efa: $("swScaleEfa").getAttribute("aria-checked") === "true",
      run_harman: $("swScaleHarman").getAttribute("aria-checked") === "true",
    });
    updateHistoryUI(res.history);
    renderInsightCards($("scaleResults"), res.cards);
    showToast("问卷量表体检完成并已加入报告");
  }

  async function runChartBuilder() {
    const res = await api("/api/chart/custom", {
      chart_kind: state.chartTemplate,
      x_var: $("cbXSelect").value,
      y_var: $("cbYRow").classList.contains("hidden") ? "" : $("cbYSelect").value,
      cluster_var: $("cbClusterRow").classList.contains("hidden") ? "" : $("cbClusterSelect").value,
      error_bar: $("cbErrorBarSelect").value,
      show_data_labels: $("swCbLabels").getAttribute("aria-checked") === "true",
      custom_title: $("cbCustomTitle").value.trim(),
      add_to_report: true,
    });
    const ch = res.chart;
    state.chartsById[ch.uid] = ch;
    updateHistoryUI(res.history);

    $("chartBuilderPreview").innerHTML = `
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="t-title-3">${escapeHtml(ch.title)}</h2>
            <p class="t-footnote t-secondary">${escapeHtml(ch.caption_apa || "")}</p>
          </div>
          <div class="flex-row">
            <button type="button" class="btn btn--prominent btn--sm" id="btnCbOpenLightbox">高清放大 / 真 SPSS 27 重绘</button>
            <a class="btn btn--tinted btn--sm" href="${escapeHtml(ch.png_url)}?download=1" download>下载 PNG</a>
            <a class="btn btn--neutral btn--sm" href="${escapeHtml(ch.pdf_url)}" download>矢量 PDF</a>
          </div>
        </div>
        <div class="chart-img-frame" style="border:0.5px solid var(--separator);border-radius:14px;" id="cbImgFrame">
          <img src="${escapeHtml(ch.png_url)}?t=${Date.now()}" alt="${escapeHtml(ch.title)}" style="max-height:460px;">
        </div>
      </div>`;
    $("btnCbOpenLightbox").addEventListener("click", () => openLightbox(ch.uid));
    $("cbImgFrame").addEventListener("click", () => openLightbox(ch.uid));
    showToast("SPSS 图表生成成功并已自动加入 Word 报告");
  }

  async function runMechanism() {
    const res = await api("/api/goal/mechanism", {
      x_var: $("mechX").value,
      y_var: $("mechY").value,
      mediator: $("mechMRow").classList.contains("hidden") ? "" : $("mechM").value,
      moderator: $("mechWRow").classList.contains("hidden") ? "" : $("mechW").value,
      model_kind: state.mechKind,
      n_boot: parseInt($("mechBoot").value, 10) || 2000,
    });
    updateHistoryUI(res.history);
    renderInsightCards($("mechanismResults"), res.cards);
    showToast("Hayes PROCESS 模型分析完成");
  }

  async function runProTask() {
    const payload = { task: state.proTask };
    if (state.proTask === "ancova") {
      payload.dv = $("proAncovaDv").value;
      payload.group_var = $("proAncovaGrp").value;
      payload.covariates = [$("proAncovaCov").value];
    } else {
      payload.columns = Array.from(state.proSelected);
      const val = parseInt($("proParamNum").value, 10) || 3;
      if (state.proTask === "kmeans") payload.n_clusters = val;
      if (state.proTask === "sem_fit") payload.n_factors = val;
      if (state.proTask === "bootstrap") payload.n_iterations = Math.max(200, val);
    }
    const res = await api("/api/pro/run", payload);
    updateHistoryUI(res.history);
    renderInsightCards($("proResults"), res.cards);
    showToast("专业统计分析完成并已加入报告");
  }

  function renderExportView() {
    const hist = (state.app && state.app.history) || { count: 0, total_charts: 0, items: [] };
    $("exportSummaryHeading").textContent = `当前已收集 ${hist.count} 项分析结论 · ${hist.total_charts} 张高清 SPSS / APA 图表`;
    if (!hist.items || !hist.items.length) {
      $("exportHistoryList").innerHTML = `<div class="t-footnote t-secondary">暂无已记录模块。直接点击下方「一键保存」会自动帮您跑完一键全自动体检并生成 Word 报告。</div>`;
      return;
    }
    $("exportHistoryList").innerHTML = hist.items.map((it) => `
      <div class="flex-row" style="padding:7px 0;border-bottom:0.5px solid var(--hairline);">
        <span class="badge badge--info">${it.index}</span>
        <span class="t-subhead">${escapeHtml(it.title)}</span>
        <span class="spacer"></span>
        <span class="t-footnote t-secondary">${it.chart_count} 张配套图</span>
      </div>`).join("");
  }

  async function saveAllToFolder(chooseCustom) {
    if (!state.app || !state.app.has_data) {
      showToast("请先导入数据或点击体验内置示例数据", true);
      switchView("home");
      return;
    }
    let chosenDir = "";
    if (chooseCustom && window.pywebview && window.pywebview.api && window.pywebview.api.choose_export_folder) {
      try {
        chosenDir = (await window.pywebview.api.choose_export_folder()) || "";
        if (!chosenDir) return; // 用户取消了目录选择
      } catch (_) {}
    }
    const res = await api("/api/export/save_all", {
      parent_dir: chosenDir,
      report_title: $("exportTitleInput").value.trim(),
      report_author: $("exportAuthorInput").value.trim(),
      open_folder: true,
    });
    // 刷新状态以同步可能自动跑完的体检历史
    const st = await api("/api/status");
    state.app = st;
    updateHistoryUI(st.history);

    const notice = $("exportSavedNotice");
    notice.classList.remove("hidden");
    notice.innerHTML = `
      <div class="onboarding-banner" style="background:var(--green-soft);color:var(--green-text);">
        <strong>已成功保存全套成果并为您打开文件夹！</strong>
        <div>保存位置：<code>${escapeHtml(res.folder)}</code></div>
        <div>包含文件：${escapeHtml((res.files || []).join(" · "))}</div>
      </div>`;
    showToast("全套 Word 报告与 SPSS 图表已保存到电脑！");
  }

  function renderVariableView() {
    const wrap = $("varViewTableWrap");
    if (!state.app || !state.app.has_data) {
      wrap.innerHTML = `<div class="empty-state">请先导入数据后再管理变量标签。</div>`;
      return;
    }
    const rows = state.app.columns.map((c) => `
      <tr data-col="${escapeHtml(c.name)}">
        <td><strong>${escapeHtml(c.name)}</strong><div class="t-caption t-secondary">${escapeHtml(c.role_zh)}</div></td>
        <td><input type="text" class="apple-input vv-label" value="${escapeHtml(c.raw_label || c.label)}" style="min-width:150px;height:32px;"></td>
        <td>
          <select class="apple-select vv-measure" style="min-width:110px;height:32px;">
            <option value="scale" ${c.measure === "scale" ? "selected" : ""}>连续标度 (Scale)</option>
            <option value="ordinal" ${c.measure === "ordinal" ? "selected" : ""}>顺序等级 (Ordinal)</option>
            <option value="nominal" ${c.measure === "nominal" ? "selected" : ""}>名义分类 (Nominal)</option>
          </select>
        </td>
        <td><input type="text" class="apple-input vv-vlabels" value="${escapeHtml(c.value_labels_text || "")}" placeholder="如 1=男, 2=女" style="min-width:190px;height:32px;"></td>
        <td><button type="button" class="btn btn--tinted btn--sm vv-save">保存</button></td>
      </tr>`).join("");
    wrap.innerHTML = `
      <table class="apa-data-table">
        <thead><tr><th>变量名</th><th>中文展示标签</th><th>测量尺度</th><th>值标签（编码=中文）</th><th>操作</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    wrap.querySelectorAll(".vv-save").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const tr = btn.closest("tr");
        const col = tr.dataset.col;
        const data = await api("/api/meta/update", {
          column: col,
          label: tr.querySelector(".vv-label").value.trim(),
          measure: tr.querySelector(".vv-measure").value,
          value_labels_text: tr.querySelector(".vv-vlabels").value.trim(),
        });
        state.app = data;
        syncAllControlsFromApp();
        showToast(`已更新变量「${col}」的中文标签`);
      });
    });
  }

  /* ---------- 事件绑定与初始化 ---------- */
  function bindEvents() {
    // 侧边栏导航
    document.querySelectorAll(".sidebar-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    document.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.jump));
    });

    // 侧边栏折叠
    $("btnToggleSidebar").addEventListener("click", () => {
      $("appShell").classList.toggle("sidebar-collapsed");
    });

    // 小白 / 专业模式切换
    $("modeSegmented").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      setAppMode(btn.dataset.mode);
    });

    // 外观切换
    $("btnToggleAppearance").addEventListener("click", toggleAppearance);

    // 全局画风与 DPI
    $("globalThemeSelect").addEventListener("change", async (e) => {
      await api("/api/settings", { theme: e.target.value });
      showToast(`图表画风已切换为「${e.target.options[e.target.selectedIndex].text}」`);
    });
    $("globalDpiSelect").addEventListener("change", async (e) => {
      await api("/api/settings", { dpi: parseInt(e.target.value, 10) });
      showToast(`全局输出分辨率已设为 ${e.target.value} DPI`);
    });
    $("btnSaveSpssPath").addEventListener("click", async () => {
      const res = await api("/api/settings", { custom_spss_path: $("customSpssPathInput").value.trim() });
      renderSpssStatus(res.spss_local);
      showToast(res.spss_local.available ? "已成功检测到本机 IBM SPSS 27！" : "未在指定路径找到 SPSS，将继续使用内置 1:1 引擎");
    });

    // 顶栏一键导出按钮
    $("btnQuickExport").addEventListener("click", () => {
      if (!state.app || !state.app.has_data) {
        showToast("请先导入数据或体验示例数据", true);
        switchView("home");
        return;
      }
      switchView("export");
    });

    // 拖放 & 选择文件
    const dz = $("dropzone");
    const fi = $("fileInput");
    $("btnChooseFile").addEventListener("click", (e) => { e.stopPropagation(); fi.click(); });
    $("btnReupload").addEventListener("click", () => fi.click());
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag-over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
    });
    fi.addEventListener("change", () => {
      if (fi.files && fi.files[0]) uploadFile(fi.files[0]);
      fi.value = "";
    });
    $("btnLoadDemo").addEventListener("click", (e) => { e.stopPropagation(); loadDemoData(); });

    // 一键体检
    $("btnHeroAutopilot").addEventListener("click", () => {
      switchView("autopilot");
      runAutopilot();
    });
    $("btnRunAutopilot").addEventListener("click", runAutopilot);

    // 对比差异模式切换
    $("compareModeSeg").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.compareMode = btn.dataset.cmode;
      $("compareModeSeg").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      $("cmpGroupRow").classList.toggle("hidden", state.compareMode === "paired");
      $("cmpPairedRow").classList.toggle("hidden", state.compareMode !== "paired");
      $("cmpFactorBRow").classList.toggle("hidden", state.compareMode !== "twoway");
      $("cmpDvLabel").textContent = state.compareMode === "paired" ? "前测指标" : "想要比较的指标";
    });
    $("btnRunCompare").addEventListener("click", runCompare);

    // 关系探索模式切换
    $("relModeSeg").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.relMode = btn.dataset.rmode;
      $("relModeSeg").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      $("relTargetRow").classList.toggle("hidden", state.relMode !== "regression");
      $("relCorrMethodRow").classList.toggle("hidden", state.relMode === "regression");
      $("relChipTitle").textContent = state.relMode === "regression"
        ? "点选作为预测因素的变量（自变量 X）"
        : "点选要一起分析的变量（至少选 2 个）";
    });
    $("btnRelSelectTop").addEventListener("click", () => {
      if (!state.app || !state.app.has_data) return;
      const numCols = state.app.columns.filter((c) => c.is_numeric && c.role !== "skip");
      const cont = state.app.columns.filter((c) => c.role === "continuous");
      state.relSelected = new Set((cont.length >= 2 ? cont : numCols).slice(0, 6).map((c) => c.name));
      renderChipSelector($("relVarChips"), numCols, state.relSelected);
    });
    $("btnRelClear").addEventListener("click", () => {
      if (!state.app || !state.app.has_data) return;
      const numCols = state.app.columns.filter((c) => c.is_numeric && c.role !== "skip");
      state.relSelected.clear();
      renderChipSelector($("relVarChips"), numCols, state.relSelected);
    });
    $("btnRunRelation").addEventListener("click", runRelation);

    // 通用 Apple Switch 开关
    document.querySelectorAll('[role="switch"]').forEach((sw) => {
      sw.addEventListener("click", () => {
        sw.setAttribute("aria-checked", String(sw.getAttribute("aria-checked") !== "true"));
      });
    });

    // 量表体检 & 图形构建器
    $("btnRunScale").addEventListener("click", runScaleCheck);
    $("btnBuildChart").addEventListener("click", runChartBuilder);

    // 导出按钮
    $("btnSaveAllFolder").addEventListener("click", () => saveAllToFolder(false));
    $("btnChooseExportFolder").addEventListener("click", () => saveAllToFolder(true));
    window.addEventListener("pywebviewready", () => {
      $("btnChooseExportFolder").classList.remove("hidden");
    });
    if (window.pywebview) {
      $("btnChooseExportFolder").classList.remove("hidden");
    }
    $("btnClearHistory").addEventListener("click", async () => {
      const res = await api("/api/history/clear", {});
      updateHistoryUI(res.history);
      showToast("已清空本次报告记录");
    });
    document.querySelectorAll("[data-download]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!state.app || !state.app.has_data) {
          showToast("请先导入数据", true);
          return;
        }
        const kind = btn.dataset.download;
        const t = encodeURIComponent($("exportTitleInput").value.trim());
        const a = encodeURIComponent($("exportAuthorInput").value.trim());
        window.location.href = `/api/export/download/${kind}?title=${t}&author=${a}`;
      });
    });

    // 专业模式：PROCESS
    $("mechModelSeg").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.mechKind = btn.dataset.mkind;
      $("mechModelSeg").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      $("mechMRow").classList.toggle("hidden", state.mechKind === "moderation");
      $("mechWRow").classList.toggle("hidden", state.mechKind === "mediation");
    });
    $("btnRunMechanism").addEventListener("click", runMechanism);

    // 专业模式：高级工具箱
    $("proTaskSeg").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.proTask = btn.dataset.ptask;
      $("proTaskSeg").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      const isAncova = state.proTask === "ancova";
      $("proAncovaPanel").classList.toggle("hidden", !isAncova);
      $("proMultiVarPanel").classList.toggle("hidden", isAncova);
      const needsParam = ["kmeans", "sem_fit", "bootstrap"].includes(state.proTask);
      $("proExtraParamBox").classList.toggle("hidden", !needsParam);
      if (state.proTask === "kmeans") { $("proParamLabel").textContent = "聚类簇数 K"; $("proParamNum").value = "3"; }
      if (state.proTask === "sem_fit") { $("proParamLabel").textContent = "潜变量因子数"; $("proParamNum").value = "2"; }
      if (state.proTask === "bootstrap") { $("proParamLabel").textContent = "抽样次数"; $("proParamNum").value = "1000"; }
    });
    $("btnRunProTask").addEventListener("click", runProTask);

    // Lightbox 弹窗
    $("btnCloseLightbox").addEventListener("click", closeLightbox);
    $("chartLightbox").addEventListener("click", (e) => {
      if (e.target === $("chartLightbox")) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLightbox();
    });
    $("btnRunRealSpss").addEventListener("click", triggerRealSpssForLightbox);
    $("btnCopySyntax").addEventListener("click", () => {
      copyText($("lightboxSyntax").textContent, "IBM SPSS 语法 (.sps) 已复制到剪贴板");
    });
  }

  async function init() {
    bindEvents();
    try {
      const data = await api("/api/status");
      state.app = data;
      syncAllControlsFromApp();
    } catch (_) {}
  }

  document.addEventListener("DOMContentLoaded", init);
})();
