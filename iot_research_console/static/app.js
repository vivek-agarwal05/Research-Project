(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const SIDEBAR_STORAGE_KEYS = {
    left: "iot-audit.sidebar.left-folded",
    right: "iot-audit.sidebar.right-folded",
  };
  const mobileNavMedia = window.matchMedia("(width < 780px)");

  const SIDEBAR_PANE_META = {
    left: {
      stateKey: "leftFolded",
      gridClass: "is-left-folded",
      asideId: "left-sidebar",
      btnIds: ["toggle-left-btn", "left-fold-btn"],
      expandedGlyph: "‹",
      foldedGlyph: "›",
      expandedLabel: "Collapse navigation sidebar",
      foldedLabel: "Expand navigation sidebar",
      shortcut: "[",
    },
    right: {
      stateKey: "rightFolded",
      gridClass: "is-right-folded",
      asideId: "right-inspector",
      btnIds: ["toggle-right-btn", "inspector-fold-btn"],
      expandedGlyph: "›",
      foldedGlyph: "‹",
      expandedLabel: "Collapse inspector sidebar",
      foldedLabel: "Expand inspector sidebar",
      shortcut: "]",
    },
  };

  const state = {
    boot: null,
    view: "overview",
    overviewSplit: "stratified",
    resultsSplit: "stratified",
    resultsMetric: "Precision",
    overviewFilter: "",
    auditStatusFilter: "ALL",
    policyRoleFilter: "ALL",
    edaFilters: { device: "All", protocol: "All", activity: "All", flags: "All" },
    edaData: null,
    ablationHistory: [],
    lastAblation: null,
    lastPrediction: null,
    leftFolded: false,
    rightFolded: false,
    inspector: { mode: "provenance", payload: null },
  };

  function openDefaultInspector(bootData) {
    const key = bootData.dataset_meta && bootData.dataset_meta.dataset_key;
    if (key === "ton_iot" && bootData.confusion_matrix && Array.isArray(bootData.results && bootData.results.stratified)) {
      const topRow = bootData.results.stratified.find((r) => r.Model === bootData.confusion_matrix.model) || bootData.results.stratified[0];
      if (topRow) {
        openInspector("model", "BEST PRECISION MODEL", { row: topRow, cm: bootData.confusion_matrix, split: "stratified" }, { autoUnfold: false });
        return;
      }
    }
    openInspector("provenance", "PROVENANCE GATE", null, { autoUnfold: false });
  }

  function applyDatasetBootstrap(bootData) {
    state.boot = bootData;
    state.edaData = null;
    state.edaFilters = { device: "All", protocol: "All", activity: "All", flags: "All" };
    if (!(bootData.results && Array.isArray(bootData.results.temporal) && bootData.results.temporal.length)) {
      if (state.overviewSplit === "temporal") state.overviewSplit = "stratified";
      if (state.resultsSplit === "temporal") state.resultsSplit = "stratified";
    }
    state.lastAblation = null;
    state.ablationHistory = [];
    state.lastPrediction = null;
    renderSidebarHealth();
    renderCurrentView();
    openDefaultInspector(bootData);
  }

  async function switchDataset(nextKey) {
    const sel = document.getElementById("dataset-selector");
    if (sel) sel.disabled = true;
    try {
      const res = await fetch("/api/select-dataset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_key: nextKey }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to switch dataset");
      applyDatasetBootstrap(data);
    } catch (err) {
      alert(`Dataset switch failed: ${err.message || err}`);
    } finally {
      if (sel) sel.disabled = false;
    }
  }

  function esc(val) {
    return String(val ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function svgEl(tag, attrs = {}, text = "") {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text) node.textContent = text;
    return node;
  }

  const tooltip = document.getElementById("chart-tooltip");
  function attachTooltip(target, text) {
    target.style.cursor = "pointer";
    target.addEventListener("pointerenter", (e) => {
      tooltip.textContent = text;
      tooltip.hidden = false;
      moveTooltip(e);
    });
    target.addEventListener("pointermove", moveTooltip);
    target.addEventListener("pointerleave", () => {
      tooltip.hidden = true;
    });
  }

  function moveTooltip(e) {
    const x = Math.min(window.innerWidth - 260, e.clientX + 12);
    const y = Math.min(window.innerHeight - 50, e.clientY + 12);
    tooltip.style.left = `${Math.max(8, x)}px`;
    tooltip.style.top = `${Math.max(8, y)}px`;
  }

  function buildSparkline(values, strokeColor) {
    const w = 160;
    const h = 28;
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const pts = values
      .map((v, i) => {
        const x = values.length === 1 ? w / 2 : (i / (values.length - 1)) * (w - 6) + 3;
        const y = h - 4 - ((v - min) / span) * (h - 8);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    return `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline fill="none" stroke="${strokeColor}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="${pts}"/></svg>`;
  }

  function statusPill(status) {
    const s = String(status).toUpperCase();
    const cls = s === "PASS" || s === "VERIFIED" || s.startsWith("SIGNAL") ? "pill-pass" : s === "FAIL" || s === "CRITICAL" ? "pill-fail" : "pill-warn";
    return `<span class="pill ${cls}">${esc(status)}</span>`;
  }

  function classifySignal(rocAuc) {
    const v = Number(rocAuc) || 0;
    if (v >= 0.7) {
      return { label: "Signal", status: "PASS", deltaCls: "delta-good", color: "var(--green)", desc: "Strong signal" };
    }
    if (v >= 0.55) {
      return { label: "Weak", status: "WARN", deltaCls: "delta-warn", color: "var(--amber)", desc: "Weak signal" };
    }
    return { label: "Near Chance", status: "WARN", deltaCls: "delta-bad", color: "var(--red)", desc: "Near chance" };
  }

  function renderSidebarHealth() {
    const { verification, eda, results, findings_limitations } = state.boot;
    const total = Math.max(1, eda.total_rows);
    const hasFlags = eda.anomalies.flags_present !== false;
    const flagsOkPct = hasFlags ? ((total - eda.anomalies.flags_missing) / total) * 100 : 100;
    const lbl0Pct = (eda.label_balance.label0 / total) * 100;
    const passPct = (verification.summary.pass / Math.max(1, verification.summary.total)) * 100;
    const uniqueFlows = Math.max(0, total - eda.anomalies.duplicates);
    const uniquePct = (uniqueFlows / total) * 100;

    const bars = [
      { label: "Audit Pass", val: `${verification.summary.pass}/${verification.summary.total}`, pct: passPct, color: "var(--green)" },
      { label: "Flags Complete", val: hasFlags ? `${flagsOkPct.toFixed(1)}%` : "N/A", pct: hasFlags ? flagsOkPct : 100, color: !hasFlags ? "var(--text-dim)" : flagsOkPct >= 99 ? "var(--green)" : "var(--amber)" },
      { label: "Label 0 Share", val: `${lbl0Pct.toFixed(1)}%`, pct: lbl0Pct, color: "var(--blue)" },
      { label: "Unique Flows", val: `${uniquePct.toFixed(1)}%`, pct: uniquePct, color: uniquePct >= 99 ? "var(--green)" : "var(--blue)" },
    ];

    document.getElementById("sidebar-health-bars").innerHTML = bars
      .map(
        (b) => `
        <div class="health-row">
          <div class="health-meta"><span>${esc(b.label)}</span><span class="mono">${esc(b.val)}</span></div>
          <div class="health-track"><div class="health-fill" style="inline-size:${b.pct.toFixed(1)}%;background:${b.color};"></div></div>
        </div>`
      )
      .join("");

    document.getElementById("audit-count-badge").textContent = String(verification.summary.total);
    const splitBadge = document.getElementById("results-count-badge");
    if (splitBadge) {
      const nSplits = ["stratified", "cv5", "temporal"].filter((k) => Array.isArray(results[k]) && results[k].length).length;
      splitBadge.textContent = String(Math.max(1, nSplits));
    }
    const findingsBadge = document.getElementById("findings-count-badge");
    if (findingsBadge && findings_limitations && Array.isArray(findings_limitations.limitations)) {
      findingsBadge.textContent = String(findings_limitations.limitations.length);
    }

    const meta = state.boot.dataset_meta;
    const key = meta.dataset_key || "default_kaggle";
    const statusDot = document.querySelector("#env-status-pill .status-dot");
    const badgeEl = document.getElementById("dataset-badge-text");
    if (key.startsWith("ton_iot")) {
      badgeEl.textContent = key === "ton_iot" ? "UNSW TON_IoT · Precision Suite" : "UNSW TON_IoT · Raw Core";
      if (statusDot) statusDot.className = "status-dot dot-pass";
    } else if (key === "default_kaggle_precision") {
      badgeEl.textContent = "Kaggle 10k · Precision Suite";
      if (statusDot) statusDot.className = "status-dot dot-warn";
    } else if (meta.is_custom) {
      badgeEl.textContent = `Custom: ${meta.name}`;
      if (statusDot) statusDot.className = "status-dot dot-warn";
    } else {
      badgeEl.textContent = "Kaggle CSV · Labels Unverified";
      if (statusDot) statusDot.className = "status-dot dot-warn";
    }
    const selEl = document.getElementById("dataset-selector");
    if (selEl && ["default_kaggle", "default_kaggle_precision", "ton_iot", "ton_iot_raw"].includes(key)) {
      selEl.value = key;
    }
    document.getElementById("reset-csv-btn").hidden = !meta.is_custom;
  }

  function setView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      if (btn.dataset.view === viewName) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });
    document.getElementById("left-sidebar").classList.remove("is-open");
    renderCurrentView();
  }

  function readSidebarFoldPref(side) {
    try {
      return window.localStorage.getItem(SIDEBAR_STORAGE_KEYS[side]) === "true";
    } catch {
      return false;
    }
  }

  function saveSidebarFoldPref(side, folded) {
    try {
      window.localStorage.setItem(SIDEBAR_STORAGE_KEYS[side], String(folded));
    } catch {
      // Ignore storage restrictions
    }
  }

  function syncSidebarInert() {
    const leftAside = document.getElementById("left-sidebar");
    const rightAside = document.getElementById("right-inspector");
    const leftReopen = document.getElementById("toggle-left-btn");
    const rightReopen = document.getElementById("toggle-right-btn");
    if (leftAside) {
      leftAside.inert = !mobileNavMedia.matches && state.leftFolded;
    }
    if (rightAside) {
      rightAside.inert = state.rightFolded;
    }
    if (leftReopen) {
      leftReopen.inert = !state.leftFolded;
    }
    if (rightReopen) {
      rightReopen.inert = !state.rightFolded;
    }
  }

  function setSidebarFolded(side, folded, { persist = true, focusOnCollapse = false } = {}) {
    const cfg = SIDEBAR_PANE_META[side];
    const grid = document.getElementById("workspace-grid");
    if (!cfg || !grid) return;

    state[cfg.stateKey] = Boolean(folded);
    grid.classList.toggle(cfg.gridClass, state[cfg.stateKey]);
    syncSidebarInert();

    const isExpanded = !state[cfg.stateKey];
    const label = isExpanded ? cfg.expandedLabel : cfg.foldedLabel;

    cfg.btnIds.forEach((id) => {
      const btn = document.getElementById(id);
      if (!btn) return;
      btn.setAttribute("aria-expanded", String(isExpanded));
      btn.setAttribute("aria-label", label);
      btn.setAttribute("title", `${label} (${cfg.shortcut})`);
    });

    if (focusOnCollapse) {
      const targetId = state[cfg.stateKey] ? cfg.btnIds[0] : cfg.btnIds[1];
      const targetBtn = document.getElementById(targetId);
      if (targetBtn) targetBtn.focus();
    }

    if (persist) {
      saveSidebarFoldPref(side, state[cfg.stateKey]);
    }
  }

  function openInspector(mode, kicker, payload, { autoUnfold = true } = {}) {
    state.inspector = { mode, payload };
    document.getElementById("inspector-kicker").textContent = kicker;
    renderInspector();
    if (autoUnfold && state.rightFolded) {
      setSidebarFolded("right", false);
    }
  }

  function renderInspector() {
    const host = document.getElementById("inspector-host");
    const { mode, payload } = state.inspector;

    if (mode === "provenance") {
      const meta = state.boot.dataset_meta;
      const isTon = String(meta.dataset_key || "").startsWith("ton_iot");
      const splits = meta.split_summary || {};
      const diffHtml = state.boot.provenance_diff
        .map((d) => `<div class="diff-${esc(d.kind)}">${esc(d.text)}</div>`)
        .join("");
      const scopeDesc = isTon
        ? `Documented UNSW Sydney TON_IoT network testbed telemetry (<code>Label 0 = normal</code>, <code>Label 1 = 9 verified attack categories</code>). Direct IPs and <code>Attack_Type</code> are strictly excluded.`
        : meta.is_custom
          ? `Custom CSV <code>${esc(meta.name)}</code> loaded. Verify label semantics and capture provenance externally before making security claims.`
          : `Binary <code>Label</code> (0 / 1) definitions and capture provenance are not documented in <code>${esc(meta.name)}</code>. Do not frame baseline scores as intrusion detection.`;
      const stratVal = splits.stratified_train
        ? `${splits.stratified_train.toLocaleString()} / ${splits.stratified_test.toLocaleString()}`
        : "80% / 20%";
      const cvVal = splits.cv_fold_test
        ? `5 × ~${splits.cv_fold_test.toLocaleString()} (seed 42)`
        : "5 folds (seed 42)";
      const extraRows = [
        splits.has_temporal
          ? `<div class="kv-row"><span class="kv-key">Temporal Boundary</span><span class="kv-val">${esc(splits.temporal_boundary)}</span></div>`
          : "",
        state.boot.eda.anomalies.payload_gt_pkt > 0 || !isTon
          ? `<div class="kv-row"><span class="kv-key">Payload &gt; Pkt_Size</span><span class="kv-val">${state.boot.eda.anomalies.payload_gt_pkt.toLocaleString()} rows</span></div>`
          : "",
      ].join("");

      host.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h3 class="card-title">Provenance &amp; Scope Gate</h3>
            ${statusPill(isTon ? "PASS" : "WARN")}
          </div>
          <p class="view-sub">${scopeDesc}</p>
          <div class="diff-box">${diffHtml}</div>
          <div class="btn-row">
            <button type="button" class="btn-primary" id="insp-go-audit">Review Audit Checks</button>
            <button type="button" class="btn-secondary" id="insp-go-limits">Limitations</button>
          </div>
          <div class="kv-list">
            <div class="kv-row"><span class="kv-key">Stratified 80/20</span><span class="kv-val">${esc(stratVal)}</span></div>
            <div class="kv-row"><span class="kv-key">5-Fold CV</span><span class="kv-val">${esc(cvVal)}</span></div>
            ${extraRows}
          </div>
        </div>`;
      document.getElementById("insp-go-audit").addEventListener("click", () => setView("audit"));
      document.getElementById("insp-go-limits").addEventListener("click", () => setView("findings"));
      return;
    }

    if (mode === "model" && payload) {
      const { row, cm, split } = payload;
      const sig = classifySignal(row.ROC_AUC);
      const isTon = String((state.boot.dataset_meta && state.boot.dataset_meta.dataset_key) || "").startsWith("ton_iot");
      const splitLabel = split === "temporal" ? "Chronological 80/20" : split === "cv5" ? "5-Fold CV (Confusion from Stratified 80/20)" : "Stratified 80/20 Holdout";
      const cmFootnote = isTon
        ? "Verified UNSW TON_IoT split: Label = 0 (normal) vs Label = 1 (9 documented attack classes); thresholds calibrated inside training folds."
        : "FP/FN reflect errors against raw encoded <code>Label = 1</code>, not confirmed security events.";
      const cmHtml = cm
        ? `<div class="kv-list">
            <div class="kv-row"><span class="kv-key">True Negative (TN: 0→0)</span><span class="kv-val" style="color:var(--green)">${cm.tn.toLocaleString()}</span></div>
            <div class="kv-row"><span class="kv-key">False Positive (FP: 0→1)</span><span class="kv-val" style="color:var(--red)">${cm.fp.toLocaleString()}</span></div>
            <div class="kv-row"><span class="kv-key">False Negative (FN: 1→0)</span><span class="kv-val" style="color:var(--amber)">${cm.fn.toLocaleString()}</span></div>
            <div class="kv-row"><span class="kv-key">True Positive (TP: 1→1)</span><span class="kv-val" style="color:var(--blue)">${cm.tp.toLocaleString()}</span></div>
          </div>`
        : `<p class="view-sub">Loading confusion matrix...</p>`;

      host.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h3 class="card-title">${esc(row.Model)}</h3>
            ${statusPill(sig.label)}
          </div>
          <p class="view-sub">${esc(splitLabel)}</p>
          <div class="kv-list">
            <div class="kv-row"><span class="kv-key">Accuracy</span><span class="kv-val">${Number(row.Accuracy).toFixed(4)}</span></div>
            <div class="kv-row"><span class="kv-key">Precision</span><span class="kv-val">${Number(row.Precision).toFixed(4)}</span></div>
            <div class="kv-row"><span class="kv-key">Recall</span><span class="kv-val">${Number(row.Recall).toFixed(4)}</span></div>
            <div class="kv-row"><span class="kv-key">F1-Score</span><span class="kv-val">${Number(row.F1).toFixed(4)}</span></div>
            <div class="kv-row"><span class="kv-key">ROC-AUC</span><span class="kv-val">${Number(row.ROC_AUC).toFixed(4)}</span></div>
            <div class="kv-row"><span class="kv-key">PR-AUC</span><span class="kv-val">${Number(row.PR_AUC).toFixed(4)}</span></div>
            <div class="kv-row"><span class="kv-key">Threshold (τ)</span><span class="kv-val">${Number((cm && cm.threshold !== undefined ? cm.threshold : row.Threshold) ?? 0.5).toFixed(2)}</span></div>
          </div>
          <h4 class="card-title mt-md">2×2 Confusion Matrix (n = ${cm ? cm.n_test.toLocaleString() : "..."})</h4>
          ${cm && cm.source ? `<p class="view-sub" style="margin-block-end:0.35rem;">Source: <code>${esc(cm.source)}</code></p>` : ""}
          ${cmHtml}
          <p class="view-sub">${cmFootnote}</p>
        </div>`;
      return;
    }

    if (mode === "check" && payload) {
      host.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h3 class="card-title">${esc(payload.criterion)}</h3>
            ${statusPill(payload.status)}
          </div>
          <div class="kv-list">
            <div class="kv-row"><span class="kv-key">Check ID</span><span class="kv-val">${esc(payload.id)}</span></div>
            <div class="kv-row"><span class="kv-key">Category</span><span class="kv-val">${esc(payload.category)}</span></div>
            <div class="kv-row"><span class="kv-key">Observed</span><span class="kv-val">${esc(payload.observed)}</span></div>
            <div class="kv-row"><span class="kv-key">Expected</span><span class="kv-val">${esc(payload.expected)}</span></div>
          </div>
          <p class="view-sub">${esc(payload.detail)}</p>
        </div>`;
      return;
    }

    if (mode === "generic" && payload) {
      const items = (payload.pairs || [])
        .map(([k, v]) => `<div class="kv-row"><span class="kv-key">${esc(k)}</span><span class="kv-val">${esc(v)}</span></div>`)
        .join("");
      host.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h3 class="card-title">${esc(payload.title)}</h3>
            ${payload.badge ? statusPill(payload.badge) : ""}
          </div>
          <p class="view-sub">${esc(payload.body)}</p>
          ${items ? `<div class="kv-list">${items}</div>` : ""}
        </div>`;
    }
  }

  async function inspectModelRow(row, split) {
    openInspector("model", "MODEL DETAIL", { row, cm: null, split });
    const cmSplit = split === "temporal" ? "temporal" : "stratified";
    try {
      const res = await fetch(`/api/confusion-matrix?model=${encodeURIComponent(row.Model)}&split=${encodeURIComponent(cmSplit)}`);
      const cm = await res.json();
      openInspector("model", "MODEL DETAIL", { row, cm, split });
    } catch {
      // Keep metrics visible even if request fails
    }
  }

  function renderCurrentView() {
    const host = document.getElementById("view-host");
    switch (state.view) {
      case "overview":
        renderOverview(host);
        break;
      case "problem":
        renderProblem(host);
        break;
      case "methodology":
        renderMethodology(host);
        break;
      case "eda":
        renderEda(host);
        break;
      case "results":
        renderResults(host);
        break;
      case "audit":
        renderAudit(host);
        break;
      case "ablation":
        renderAblation(host);
        break;
      case "findings":
        renderFindings(host);
        break;
      case "references":
        renderReferences(host);
        break;
      default:
        renderOverview(host);
    }
  }

  function renderOverview(host) {
    const { paper, eda, results, audit_log, dataset_meta } = state.boot;
    const baseRows = results[state.overviewSplit] || [];
    const q = state.overviewFilter.trim().toLowerCase();
    const filteredRows = q ? baseRows.filter((r) => r.Model.toLowerCase().includes(q)) : baseRows;

    const bestBase = results.stratified.reduce((a, b) => (b.ROC_AUC > a.ROC_AUC ? b : a), results.stratified[0]);
    const bestPrec = results.stratified.reduce((a, b) => (b.Precision > a.Precision ? b : a), results.stratified[0]);
    const bestCv = results.cv5.reduce((a, b) => (b.Accuracy > a.Accuracy ? b : a), results.cv5[0]);
    const attackCount = (eda.attack_types || []).length;
    const devDelta =
      dataset_meta.device_count > 0
        ? dataset_meta.device_uniform
          ? `${dataset_meta.device_count} devices × ${dataset_meta.device_min.toLocaleString()} rows`
          : `${dataset_meta.device_count} devices (${dataset_meta.device_min.toLocaleString()}–${dataset_meta.device_max.toLocaleString()} rows)`
        : attackCount > 0
          ? `${attackCount} documented traffic classes`
          : "No Device_Type mapped";
    const baseSig = classifySignal(bestBase.ROC_AUC);
    const cvSig = classifySignal(bestCv.ROC_AUC);
    const sparkRecs = eda.devices.length
      ? eda.devices.map((d) => d.total)
      : (eda.attack_types || []).map((a) => a.count);

    const kpis = [
      {
        label: "DATASET RECORDS",
        val: eda.total_rows.toLocaleString(),
        spark: sparkRecs.length ? sparkRecs : [eda.label_balance.label0, eda.label_balance.label1],
        color: "var(--lime)",
        delta: devDelta,
        deltaCls: dataset_meta.device_uniform || attackCount > 0 ? "delta-good" : "delta-warn",
      },
      {
        label: "BEST HOLDOUT PRECISION",
        val: Number(bestPrec.Precision).toFixed(4),
        spark: results.stratified.map((r) => r.Precision),
        color: Number(bestPrec.Precision) >= 0.8 ? "var(--green)" : "var(--amber)",
        delta: `${bestPrec.Model} (τ=${Number(bestPrec.Threshold ?? 0.5).toFixed(2)})`,
        deltaCls: Number(bestPrec.Precision) >= 0.8 ? "delta-good" : "delta-warn",
      },
      {
        label: "BEST HOLDOUT ROC-AUC",
        val: Number(bestBase.ROC_AUC).toFixed(4),
        spark: results.stratified.map((r) => r.ROC_AUC),
        color: baseSig.color,
        delta: `${baseSig.desc} · ${bestBase.Model}`,
        deltaCls: baseSig.deltaCls,
      },
      {
        label: "5-FOLD CV ACCURACY",
        val: Number(bestCv.Accuracy).toFixed(4),
        spark: results.cv5.map((r) => r.Accuracy),
        color: cvSig.color,
        delta: `±${Number(bestCv.Accuracy_std).toFixed(4)} SD · ${bestCv.Model}`,
        deltaCls: cvSig.deltaCls,
      },
    ];

    const cs = state.boot.contrast_summary || {
      kaggle: { rows: 10000, sig_features: "0 / 8 (p < 0.05)", spearman_rho: -0.0043, best_model: "Random Forest", precision: 0.4919, roc_auc: 0.5015 },
      ton_iot: { rows: 20000, sig_features: "15 / 15 (p < 0.05)", spearman_rho: 0.6869, best_model: "Voting Ensemble (τ=0.80)", precision: 0.9993, roc_auc: 0.9999, pr_auc: 1.0 },
    };
    const activeKey = dataset_meta.dataset_key || "ton_iot";

    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">CONTRASTIVE IOT TRAFFIC AUDIT &amp; PRECISION ENGINE · UPES DEHRADUN</p>
          <h1 class="view-title">${esc(paper.title)}</h1>
          <p class="view-sub">${esc(paper.authors.join(" · "))}</p>
        </div>
      </div>

      <section class="contrast-banner" aria-label="Before and after Precision comparison">
        <article class="contrast-card ${activeKey.startsWith("default_kaggle") ? "is-active" : ""}">
          <div class="card-head">
            <h2 class="card-title">Before · Unverified Kaggle CSV</h2>
            ${statusPill("WARN")}
          </div>
          <div class="contrast-metric" style="color:var(--amber);">${Number(cs.kaggle.precision).toFixed(4)} Precision</div>
          <p class="contrast-sub">${cs.kaggle.rows.toLocaleString()} rows · ${esc(cs.kaggle.sig_features)} · Spearman ρ=${cs.kaggle.spearman_rho} · ROC-AUC ${Number(cs.kaggle.roc_auc).toFixed(4)} (${esc(cs.kaggle.best_model)}). Even with F0.5 tuning &amp; engineered ratios, Precision stays ~0.49.</p>
          <div class="btn-row">
            <button type="button" class="btn-secondary" data-qswitch="default_kaggle" ${activeKey === "default_kaggle" ? "disabled" : ""}>${activeKey === "default_kaggle" ? "Baseline Active ✓" : "Load Kaggle Baseline"}</button>
            <button type="button" class="btn-secondary" data-qswitch="default_kaggle_precision" ${activeKey === "default_kaggle_precision" ? "disabled" : ""}>${activeKey === "default_kaggle_precision" ? "Precision Suite Active ✓" : "Test + Precision Suite"}</button>
          </div>
        </article>
        <article class="contrast-card ${activeKey.startsWith("ton_iot") ? "is-active" : ""}">
          <div class="card-head">
            <h2 class="card-title">After · UNSW TON_IoT + Precision Suite</h2>
            ${statusPill("PASS")}
          </div>
          <div class="contrast-metric" style="color:var(--green);">${Number(cs.ton_iot.precision).toFixed(4)} Precision (+${((cs.ton_iot.precision - cs.kaggle.precision) * 100).toFixed(2)} pp)</div>
          <p class="contrast-sub">${cs.ton_iot.rows.toLocaleString()} stratified flows · ${esc(cs.ton_iot.sig_features)} · Spearman ρ=+${cs.ton_iot.spearman_rho} · ROC-AUC ${Number(cs.ton_iot.roc_auc).toFixed(4)} · ${esc(cs.ton_iot.best_model)} cuts FPs to 2/948 benign flows.</p>
          <div class="btn-row">
            <button type="button" class="btn-primary" data-qswitch="ton_iot" ${activeKey === "ton_iot" ? "disabled" : ""}>${activeKey === "ton_iot" ? "UNSW TON_IoT Active ✓" : "Use UNSW TON_IoT Suite"}</button>
            <button type="button" class="btn-secondary" id="jump-live-infer">Score Held-Out Flows →</button>
          </div>
        </article>
      </section>

      <section class="kpi-row" aria-label="Key project metrics">
        ${kpis
          .map(
            (k) => `
          <article class="kpi-card">
            <div class="kpi-label">${esc(k.label)}</div>
            <div class="kpi-val">${esc(k.val)}</div>
            <div class="kpi-spark">${buildSparkline(k.spark, k.color)}</div>
            <div class="kpi-delta ${k.deltaCls}">${esc(k.delta)}</div>
          </article>`
          )
          .join("")}
      </section>

      <div class="toolbar-row">
        <div class="tablist" role="tablist" aria-label="Overview split selector">
          <button type="button" role="tab" aria-selected="${state.overviewSplit === "stratified"}" data-osplit="stratified">Stratified 80/20</button>
          <button type="button" role="tab" aria-selected="${state.overviewSplit === "cv5"}" data-osplit="cv5">5-Fold CV</button>
          ${Array.isArray(results.temporal) && results.temporal.length ? `<button type="button" role="tab" aria-selected="${state.overviewSplit === "temporal"}" data-osplit="temporal">Chronological 80/20</button>` : ""}
        </div>
        <input type="search" class="inline-filter" id="overview-filter-input" placeholder="Filter by model name..." value="${esc(state.overviewFilter)}">
      </div>

      <div tabindex="0" role="region" aria-labelledby="ov-table-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="ov-table-cap">Classifier metrics for selected split — click a row to inspect confusion matrix</caption>
          <thead>
            <tr>
              <th scope="col">Classifier</th>
              <th scope="col" class="num">Accuracy</th>
              <th scope="col" class="num">Precision</th>
              <th scope="col" class="num">Recall</th>
              <th scope="col" class="num">F1</th>
              <th scope="col" class="num">ROC-AUC</th>
              <th scope="col" class="num">PR-AUC</th>
              <th scope="col">Audit Status</th>
            </tr>
          </thead>
          <tbody>
            ${filteredRows.length
              ? filteredRows
                  .map(
                    (r) => `
                  <tr data-model="${esc(r.Model)}">
                    <th scope="row">${esc(r.Model)}</th>
                    <td class="num" data-label="Accuracy">${Number(r.Accuracy).toFixed(4)}</td>
                    <td class="num" data-label="Precision">${Number(r.Precision).toFixed(4)}</td>
                    <td class="num" data-label="Recall">${Number(r.Recall).toFixed(4)}</td>
                    <td class="num" data-label="F1">${Number(r.F1).toFixed(4)}</td>
                    <td class="num" data-label="ROC-AUC">${Number(r.ROC_AUC).toFixed(4)}</td>
                    <td class="num" data-label="PR-AUC">${Number(r.PR_AUC).toFixed(4)}</td>
                    <td data-label="Status">${statusPill(classifySignal(r.ROC_AUC).label)}</td>
                  </tr>`
                  )
                  .join("")
              : `<tr><td colspan="8" class="view-sub">No results available for this split (e.g., Timestamp missing or model filter empty).</td></tr>`}
          </tbody>
        </table>
      </div>

      <section class="events-strip" aria-label="Recent audit events">
        <div class="nav-group-label" style="padding-inline:0;margin-block-end:0.4rem;">RECENT AUDIT EVENTS</div>
        ${audit_log
          .slice(0, 6)
          .map(
            (ev) => `
          <div class="event-row">
            <span style="color:var(--ink-dim)">${esc(ev.ts)}</span>
            <span style="color:${ev.level === "WARN" ? "var(--amber)" : "var(--green)"}">${esc(ev.level)}</span>
            <span>${esc(ev.msg)}</span>
          </div>`
          )
          .join("")}
      </section>`;

    host.querySelectorAll("[data-osplit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.overviewSplit = btn.dataset.osplit;
        renderOverview(host);
      });
    });

    document.getElementById("overview-filter-input").addEventListener("input", (e) => {
      state.overviewFilter = e.target.value;
      renderOverview(host);
      document.getElementById("overview-filter-input").focus();
    });

    host.querySelectorAll("tbody tr[data-model]").forEach((tr) => {
      tr.addEventListener("click", () => {
        host.querySelectorAll("tbody tr").forEach((x) => x.classList.remove("is-selected"));
        tr.classList.add("is-selected");
        const modelRow = filteredRows.find((x) => x.Model === tr.dataset.model);
        if (modelRow) inspectModelRow(modelRow, state.overviewSplit);
      });
    });

    host.querySelectorAll("[data-qswitch]").forEach((btn) => {
      btn.addEventListener("click", () => switchDataset(btn.dataset.qswitch));
    });
    const jumpInfer = document.getElementById("jump-live-infer");
    if (jumpInfer) {
      jumpInfer.addEventListener("click", () => setView("results"));
    }
  }

  function renderProblem(host) {
    const { problem_gap, paper } = state.boot;
    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">SECTION I · PROBLEM &amp; GAP</p>
          <h1 class="view-title">Problem Formulation &amp; Research Questions</h1>
          <p class="view-sub">${esc(paper.abstract)}</p>
        </div>
      </div>

      <div class="card-grid-2">
        <article class="card">
          <div class="card-head"><h2 class="card-title">Formal Task</h2>${statusPill("Baseline")}</div>
          <pre class="code-block"><code>${esc(problem_gap.formulation)}</code></pre>
          <p class="view-sub mt-md">${esc(problem_gap.central_risk)}</p>
        </article>
        <article class="card">
          <div class="card-head"><h2 class="card-title">Scope &amp; Assumptions</h2>${statusPill("WARN")}</div>
          <p class="view-sub">${esc(problem_gap.scope_assumptions)}</p>
        </article>
      </div>

      <h2 class="card-title mt-md" style="margin-block-end:0.65rem;">Research Questions (Click card to inspect)</h2>
      <div class="card-grid-3">
        ${problem_gap.research_questions
          .map(
            (rq) => `
          <button type="button" class="subgrid-card" data-rq="${esc(rq.id)}">
            <div class="card-head" style="margin:0;">
              <span class="mono" style="color:var(--lime);font-weight:700;">${esc(rq.id)}</span>
              ${statusPill(rq.status)}
            </div>
            <strong style="color:var(--ink);font-size:0.94rem;">${esc(rq.title)}</strong>
            <span class="view-sub" style="margin:0;">${esc(rq.question)}</span>
          </button>`
          )
          .join("")}
      </div>`;

    host.querySelectorAll("[data-rq]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rq = problem_gap.research_questions.find((r) => r.id === btn.dataset.rq);
        if (rq) {
          openInspector("generic", "RESEARCH QUESTION", {
            title: `${rq.id}: ${rq.title}`,
            badge: rq.status,
            body: rq.question,
            pairs: [["Observed Answer", rq.answer]],
          });
        }
      });
    });
  }

  function renderMethodology(host) {
    const { feature_policy, methodology, dataset_meta } = state.boot;
    const splits = dataset_meta.split_summary || {};
    const filteredPolicy =
      state.policyRoleFilter === "ALL"
        ? feature_policy
        : feature_policy.filter((p) => p.role.toUpperCase() === state.policyRoleFilter);

    const retainedCount = feature_policy.filter((p) => p.role === "Retained").length;
    const excludedCount = feature_policy.filter((p) => p.role === "Excluded").length;
    const activeSplits = [
      {
        name: "80/20 Stratified Holdout",
        summary: splits.stratified_train
          ? `${splits.stratified_train.toLocaleString()} / ${splits.stratified_test.toLocaleString()}`
          : "80% / 20%",
      },
      {
        name: "5-Fold Stratified Cross-Validation",
        summary: splits.cv_fold_test ? `5 × ~${splits.cv_fold_test.toLocaleString()} / fold` : "5 folds",
      },
    ];
    if (splits.has_temporal) {
      activeSplits.push({
        name: "Chronological 80/20 Holdout",
        summary: `${splits.temporal_train.toLocaleString()} / ${splits.temporal_test.toLocaleString()} (cut ${splits.temporal_boundary})`,
      });
    }

    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">SECTION II · DATASET &amp; METHODOLOGY</p>
          <h1 class="view-title">Leakage-Control Feature Policy &amp; Pipeline</h1>
          <p class="view-sub">${retainedCount} retained features · ${excludedCount} excluded leakage/identifier columns · 1 binary target · strict in-fold ColumnTransformer.</p>
        </div>
      </div>

      <div class="toolbar-row">
        <div class="tablist" role="tablist" aria-label="Feature policy filter">
          ${["ALL", "RETAINED", "EXCLUDED", "TARGET"]
            .map(
              (r) =>
                `<button type="button" role="tab" aria-selected="${state.policyRoleFilter === r}" data-prole="${r}">${r}</button>`
            )
            .join("")}
        </div>
      </div>

      <div tabindex="0" role="region" aria-labelledby="fp-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="fp-cap">${dataset_meta.cols}-column dataset schema and leakage policy</caption>
          <thead>
            <tr>
              <th scope="col">Column</th>
              <th scope="col">Role</th>
              <th scope="col">Kind</th>
              <th scope="col">In-Fold Preprocessing</th>
              <th scope="col">Audit Rationale</th>
            </tr>
          </thead>
          <tbody>
            ${filteredPolicy
              .map(
                (p) => `
              <tr data-col="${esc(p.column)}">
                <th scope="row"><code>${esc(p.column)}</code></th>
                <td data-label="Role">${statusPill(p.role === "Retained" ? "PASS" : p.role === "Excluded" ? "FAIL" : "WARN")}</td>
                <td data-label="Kind">${esc(p.kind)}</td>
                <td data-label="Preprocessing">${esc(p.preprocessing)}</td>
                <td data-label="Rationale">${esc(p.rationale)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>

      <div class="card-grid-2 mt-md">
        <article class="card">
          <div class="card-head"><h2 class="card-title">Evaluated Classifiers (${methodology.models.length} Families)</h2></div>
          <div class="kv-list">
            ${methodology.models
              .map(
                (m) => `<div class="kv-row"><span class="kv-key">${esc(m.name)} (${esc(m.family)})</span><span class="kv-val">${esc(m.holdout_cv_cfg)}</span></div>`
              )
              .join("")}
          </div>
        </article>
        <article class="card">
          <div class="card-head"><h2 class="card-title">Active Evaluation Splits (${activeSplits.length})</h2></div>
          <div class="kv-list">
            ${activeSplits
              .map(
                (s) => `<div class="kv-row"><span class="kv-key">${esc(s.name)}</span><span class="kv-val">${esc(s.summary)}</span></div>`
              )
              .join("")}
          </div>
        </article>
      </div>`;

    host.querySelectorAll("[data-prole]").forEach((b) => {
      b.addEventListener("click", () => {
        state.policyRoleFilter = b.dataset.prole;
        renderMethodology(host);
      });
    });

    host.querySelectorAll("tbody tr[data-col]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const entry = feature_policy.find((x) => x.column === tr.dataset.col);
        if (entry) {
          openInspector("generic", "COLUMN POLICY", {
            title: entry.column,
            badge: entry.role,
            body: entry.rationale,
            pairs: [
              ["Role", entry.role],
              ["Kind", entry.kind],
              ["Preprocessing", entry.preprocessing],
            ],
          });
        }
      });
    });
  }

  async function refreshEda() {
    const { device, protocol, activity, flags } = state.edaFilters;
    const qs = new URLSearchParams({ device, protocol, activity, flags });
    const res = await fetch(`/api/eda?${qs.toString()}`);
    state.edaData = await res.json();
    if (state.view === "eda") renderEda(document.getElementById("view-host"));
  }

  function renderEda(host) {
    const eda = state.edaData || state.boot.eda;
    const opts = eda.filter_options;
    const edaFields = [
      { id: "eda-dev", key: "device", label: "Device_Type", values: opts.devices || [] },
      { id: "eda-proto", key: "protocol", label: "Protocol", values: opts.protocols || [] },
      { id: "eda-act", key: "activity", label: "Activity", values: opts.activities || [] },
      { id: "eda-flags", key: "flags", label: "Flags", values: opts.flags || [] },
    ].filter((f) => f.values.length > 1);

    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">SECTION III · EXPLORATORY DATA ANALYSIS</p>
          <h1 class="view-title">Interactive Slice Audit (${eda.filtered_rows.toLocaleString()} / ${eda.total_rows.toLocaleString()} rows)</h1>
          <p class="view-sub">Live pandas slice filtering on <code>${esc(state.boot.dataset_meta.name)}</code>.</p>
        </div>
      </div>

      ${
        edaFields.length
          ? `<div class="card">
        <div class="form-grid">
          ${edaFields
            .map(
              (f) => `
          <div class="field-group">
            <label for="${f.id}">${esc(f.label)}</label>
            <select id="${f.id}">${f.values.map((v) => `<option ${v === state.edaFilters[f.key] ? "selected" : ""}>${esc(v)}</option>`).join("")}</select>
          </div>`
            )
            .join("")}
        </div>
      </div>`
          : ""
      }

      <div class="card-grid-2 mt-md">
        <article class="card">
          <div class="card-head"><h2 class="card-title">Label Balance &amp; Protocol Split</h2><span class="mono">${eda.filtered_rows.toLocaleString()} rows</span></div>
          <div id="eda-svg-bal" class="svg-host"></div>
        </article>
        <article class="card">
          <div class="card-head"><h2 class="card-title">${eda.devices.length ? "Device Category Label Counts" : "Traffic Attack Class Taxonomy"}</h2><span class="mono">${eda.devices.length ? `${eda.devices.length} devices` : `${(eda.attack_types || []).length} classes`}</span></div>
          <div id="eda-svg-dev" class="svg-host"></div>
        </article>
      </div>

      <article class="card mt-md">
        <div class="card-head">
          <h2 class="card-title">Numeric Summary &amp; Anomaly Counters</h2>
          <div style="display:flex;gap:0.4rem;flex-wrap:wrap;">
            <span class="pill ${eda.anomalies.udp_with_tcp_flags > 0 ? "pill-warn" : "pill-pass"}">UDP w/ TCP Flags: ${Number(eda.anomalies.udp_with_tcp_flags || 0).toLocaleString()}</span>
            <span class="pill ${eda.anomalies.payload_gt_pkt > 0 ? "pill-warn" : "pill-pass"}">Payload &gt; Packet_Size: ${eda.anomalies.payload_gt_pkt.toLocaleString()}</span>
          </div>
        </div>
        <div tabindex="0" role="region" aria-labelledby="eda-num-cap" class="table-wrapper">
          <table class="data-table">
            <caption id="eda-num-cap">Numeric summary statistics</caption>
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col" class="num">Count</th>
                <th scope="col" class="num">Mean</th>
                <th scope="col" class="num">Median</th>
                <th scope="col" class="num">Std</th>
                <th scope="col" class="num">Min</th>
                <th scope="col" class="num">Max</th>
              </tr>
            </thead>
            <tbody>
              ${eda.numeric_stats
                .map(
                  (s) => `
                <tr>
                  <th scope="row"><code>${esc(s.feature)}</code></th>
                  <td class="num" data-label="Count">${s.count.toLocaleString()}</td>
                  <td class="num" data-label="Mean">${s.mean.toFixed(2)}</td>
                  <td class="num" data-label="Median">${s.median.toFixed(2)}</td>
                  <td class="num" data-label="Std">${s.std.toFixed(2)}</td>
                  <td class="num" data-label="Min">${s.min.toLocaleString()}</td>
                  <td class="num" data-label="Max">${s.max.toLocaleString()}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </article>`;

    // Render SVG 1: Label & Protocol
    const balHost = document.getElementById("eda-svg-bal");
    const svg1 = svgEl("svg", { viewBox: "0 0 460 190" });
    const tot = Math.max(1, eda.filtered_rows);
    [
      { label: "Label 0", val: eda.label_balance.label0, color: "var(--green)", y: 20 },
      { label: "Label 1", val: eda.label_balance.label1, color: "var(--amber)", y: 54 },
    ].forEach((b) => {
      const w = (b.val / tot) * 260;
      svg1.appendChild(svgEl("text", { x: 8, y: b.y + 15, fill: "var(--ink-muted)", "font-size": 11.5 }, b.label));
      const rect = svgEl("rect", { x: 76, y: b.y, width: Math.max(2, w), height: 20, rx: 4, fill: b.color });
      attachTooltip(rect, `${b.label}: ${b.val.toLocaleString()} (${((b.val / tot) * 100).toFixed(2)}%)`);
      svg1.appendChild(rect);
      svg1.appendChild(svgEl("text", { x: 76 + w + 8, y: b.y + 14, fill: "var(--ink)", "font-size": 11, "font-family": "monospace" }, `${b.val.toLocaleString()}`));
    });
    eda.protocols.forEach((p, idx) => {
      const y = 110 + idx * 32;
      const w0 = (p.label0 / tot) * 260;
      const w1 = (p.label1 / tot) * 260;
      svg1.appendChild(svgEl("text", { x: 8, y: y + 15, fill: "var(--ink-muted)", "font-size": 11.5, "font-weight": 700 }, p.protocol));
      const r0 = svgEl("rect", { x: 76, y, width: Math.max(1, w0), height: 18, rx: 3, fill: "var(--green)" });
      attachTooltip(r0, `${p.protocol} Label 0: ${p.label0.toLocaleString()}`);
      const r1 = svgEl("rect", { x: 76 + w0 + 2, y, width: Math.max(1, w1), height: 18, rx: 3, fill: "var(--amber)" });
      attachTooltip(r1, `${p.protocol} Label 1: ${p.label1.toLocaleString()}`);
      svg1.appendChild(r0);
      svg1.appendChild(r1);
      svg1.appendChild(svgEl("text", { x: 76 + w0 + w1 + 10, y: y + 14, fill: "var(--ink)", "font-size": 11, "font-family": "monospace" }, `${p.total.toLocaleString()}`));
    });
    balHost.appendChild(svg1);

    // Render SVG 2: Device Breakdown or Attack Class Breakdown
    const devHost = document.getElementById("eda-svg-dev");
    if (eda.devices.length) {
      const svg2 = svgEl("svg", { viewBox: "0 0 480 265" });
      const maxDev = Math.max(1, ...eda.devices.map((d) => d.total));
      eda.devices.slice(0, 10).forEach((d, i) => {
        const y = 10 + i * 25;
        const w0 = (d.label0 / maxDev) * 220;
        const w1 = (d.label1 / maxDev) * 220;
        svg2.appendChild(svgEl("text", { x: 4, y: y + 13, fill: "var(--ink-muted)", "font-size": 10.5 }, d.device));
        const r0 = svgEl("rect", { x: 145, y, width: Math.max(1, w0), height: 16, rx: 3, fill: "var(--green)" });
        attachTooltip(r0, `${d.device} Label 0: ${d.label0}`);
        const r1 = svgEl("rect", { x: 145 + w0 + 1, y, width: Math.max(1, w1), height: 16, rx: 3, fill: "var(--amber)" });
        attachTooltip(r1, `${d.device} Label 1: ${d.label1}`);
        svg2.appendChild(r0);
        svg2.appendChild(r1);
        svg2.appendChild(svgEl("text", { x: 145 + w0 + w1 + 8, y: y + 12, fill: "var(--ink)", "font-size": 10, "font-family": "monospace" }, `${d.label0}/${d.label1}`));
      });
      devHost.appendChild(svg2);
    } else if (eda.attack_types && eda.attack_types.length) {
      const svg2 = svgEl("svg", { viewBox: "0 0 480 265" });
      const maxAtt = Math.max(1, ...eda.attack_types.map((a) => a.count));
      eda.attack_types.slice(0, 10).forEach((a, i) => {
        const y = 10 + i * 25;
        const w = (a.count / maxAtt) * 225;
        const fill = a.attack_type === "normal" ? "var(--green)" : "var(--amber)";
        svg2.appendChild(svgEl("text", { x: 4, y: y + 13, fill: "var(--ink-muted)", "font-size": 10.5 }, a.attack_type));
        const r = svgEl("rect", { x: 130, y, width: Math.max(2, w), height: 16, rx: 3, fill });
        attachTooltip(r, `${a.attack_type}: ${a.count.toLocaleString()} flows (excluded from model features)`);
        svg2.appendChild(r);
        svg2.appendChild(svgEl("text", { x: 130 + w + 8, y: y + 12, fill: "var(--ink)", "font-size": 10, "font-family": "monospace" }, a.count.toLocaleString()));
      });
      devHost.appendChild(svg2);
    } else {
      devHost.innerHTML = `<p class="view-sub">No <code>Device_Type</code> column mapped in current dataset.</p>`;
    }

    [
      { id: "eda-dev", key: "device" },
      { id: "eda-proto", key: "protocol" },
      { id: "eda-act", key: "activity" },
      { id: "eda-flags", key: "flags" },
    ].forEach(({ id, key }) => {
      const el = document.getElementById(id);
      if (el) {
        el.addEventListener("change", (e) => {
          state.edaFilters[key] = e.target.value;
          refreshEda();
        });
      }
    });
  }

  function renderResults(host) {
    const results = state.boot.results || {};
    const hasTemporal = Array.isArray(results.temporal) && results.temporal.length > 0;
    if (state.resultsSplit === "temporal" && !hasTemporal) {
      state.resultsSplit = "stratified";
    }
    const rows = results[state.resultsSplit] || [];
    const hasStd = state.resultsSplit === "cv5";
    const m = state.resultsMetric;

    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">SECTION IV · MODEL &amp; SPLIT RESULTS</p>
          <h1 class="view-title">Multi-Split Classifier Comparison</h1>
          <p class="view-sub">Click any row to compute &amp; inspect its 2×2 Confusion Matrix in the right inspector.</p>
        </div>
      </div>

      <div class="toolbar-row">
        <div class="tablist" role="tablist" aria-label="Evaluation strategy tabs">
          <button type="button" role="tab" aria-selected="${state.resultsSplit === "stratified"}" data-rsplit="stratified">Held-Out 80/20</button>
          <button type="button" role="tab" aria-selected="${state.resultsSplit === "cv5"}" data-rsplit="cv5">5-Fold Stratified CV</button>
          ${hasTemporal ? `<button type="button" role="tab" aria-selected="${state.resultsSplit === "temporal"}" data-rsplit="temporal">Chronological 80/20</button>` : ""}
        </div>
        <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center;">
          <select class="inline-filter" id="res-metric-select" aria-label="Select chart metric">
            ${["Precision", "ROC_AUC", "Accuracy", "PR_AUC", "F1", "Recall"]
              .map((k) => `<option value="${k}" ${m === k ? "selected" : ""}>Metric: ${k}</option>`)
              .join("")}
          </select>
          <a class="btn-secondary" href="/api/export-best-results?format=csv" download>Export CSV</a>
          <a class="btn-secondary" href="/api/export-best-results?format=json" download>Export JSON</a>
        </div>
      </div>

      <article class="card">
        <div id="results-svg-host" class="svg-host"></div>
      </article>

      <div tabindex="0" role="region" aria-labelledby="res-cap" class="table-wrapper mt-md">
        <table class="data-table">
          <caption id="res-cap">Classifier metrics for selected split</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col" class="num">τ</th>
              <th scope="col" class="num">Accuracy</th>
              <th scope="col" class="num">Precision</th>
              <th scope="col" class="num">Recall</th>
              <th scope="col" class="num">F1</th>
              <th scope="col" class="num">ROC-AUC</th>
              <th scope="col" class="num">PR-AUC</th>
            </tr>
          </thead>
          <tbody>
            ${rows.length
              ? rows
                  .map((r) => {
                    const fmt = (k) =>
                      hasStd && r[`${k}_std`] !== undefined
                        ? `${Number(r[k]).toFixed(4)} ± ${Number(r[`${k}_std`]).toFixed(4)}`
                        : Number(r[k]).toFixed(4);
                    const tauDisp = r.Threshold !== undefined ? Number(r.Threshold).toFixed(2) : "0.50";
                    return `
                      <tr data-rmodel="${esc(r.Model)}">
                        <th scope="row">${esc(r.Model)}</th>
                        <td class="num mono" data-label="Threshold">${tauDisp}</td>
                        <td class="num" data-label="Accuracy">${fmt("Accuracy")}</td>
                        <td class="num" data-label="Precision">${fmt("Precision")}</td>
                        <td class="num" data-label="Recall">${fmt("Recall")}</td>
                        <td class="num" data-label="F1">${fmt("F1")}</td>
                        <td class="num" data-label="ROC-AUC">${fmt("ROC_AUC")}</td>
                        <td class="num" data-label="PR-AUC">${fmt("PR_AUC")}</td>
                      </tr>`;
                  })
                  .join("")
              : `<tr><td colspan="8" class="view-sub">No results available for this split (chronological evaluation requires valid Timestamp values).</td></tr>`}
          </tbody>
        </table>
      </div>

      <article class="card mt-md">
        <div class="card-head">
          <div>
            <h2 class="card-title">Live Held-Out Test Inference &amp; Best Output Generator</h2>
            <p class="view-sub">Fit the active feature engineering + F0.5 threshold pipeline on training flows only and score unseen held-out test records.</p>
          </div>
          <a class="btn-secondary" href="/api/export-predictions" download>Download All Test Predictions CSV</a>
        </div>
        <form id="live-infer-form" class="form-grid mt-md">
          <div class="field-group">
            <label for="inf-model">Trained Model</label>
            <select id="inf-model">
              ${(rows.length ? rows.map((r) => r.Model) : ["Voting Ensemble", "Random Forest", "HistGradientBoosting", "MLP Neural Net", "Logistic Regression"])
                .map((name) => `<option value="${esc(name)}" ${name === "Voting Ensemble" ? "selected" : ""}>${esc(name)}</option>`)
                .join("")}
            </select>
          </div>
          <div class="field-group">
            <label for="inf-filter">Inspection Slice</label>
            <select id="inf-filter">
              <option value="mixed">Mixed Sample (TP + TN + Errors)</option>
              <option value="errors">Misclassifications Only (FP &amp; FN)</option>
              <option value="attacks">Confirmed Positive Flows (Actual 1)</option>
              <option value="benign">Confirmed Benign Flows (Actual 0)</option>
            </select>
          </div>
        </form>
        <div class="btn-row">
          <button type="button" class="btn-primary" id="run-infer-btn">Run Held-Out Test Inference</button>
        </div>
        <div id="infer-status" class="view-sub" role="status" aria-live="polite"></div>
        <div id="infer-results-host" class="mt-md"></div>
      </article>`;

    // SVG Bar chart with dynamic Y-axis scale, 0.50 chance baseline, and crisp short labels
    const svgHost = document.getElementById("results-svg-host");
    const shortNames = {
      "Logistic Regression": "LR",
      "Decision Tree": "DT",
      "Random Forest": "RF",
      "Extra Trees": "ET",
      "HistGradientBoosting": "HistGB",
      "MLP Neural Net": "MLP",
      "Voting Ensemble": "Voting",
      "RBF SVM": "SVM",
    };
    if (!rows.length) {
      svgHost.innerHTML = `<p class="view-sub">No model scores computed for this split.</p>`;
    } else {
      const width = 680;
      const height = 235;
      const margin = { top: 24, right: 20, bottom: 38, left: 48 };
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const peak = Math.max(
        0.55,
        ...rows.map((r) => Number(r[m]) + (hasStd ? Number(r[`${m}_std`] || 0) : 0))
      );
      const yMax = peak <= 0.62 ? 0.65 : peak <= 0.82 ? 0.85 : 1.08;
      const ticks =
        yMax <= 0.65
          ? [0, 0.2, 0.4, 0.5, 0.6]
          : yMax <= 0.85
            ? [0, 0.2, 0.4, 0.5, 0.6, 0.8]
            : [0, 0.25, 0.5, 0.75, 1.0];
      const yToPx = (val) => margin.top + plotH - (Math.min(yMax, Math.max(0, val)) / yMax) * plotH;

      const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}` });
      ticks.forEach((tick) => {
        const y = yToPx(tick);
        const isChance = tick === 0.5;
        svg.appendChild(
          svgEl("line", {
            x1: margin.left,
            y1: y,
            x2: width - margin.right,
            y2: y,
            stroke: isChance ? "var(--amber)" : "var(--border)",
            "stroke-dasharray": isChance ? "5 4" : "none",
            "stroke-width": isChance ? 1.5 : 1,
          })
        );
        svg.appendChild(
          svgEl("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: isChance ? "var(--amber)" : "var(--ink-muted)", "font-size": 10.5, "font-family": "monospace" }, tick.toFixed(tick % 0.25 === 0 && tick !== 0.5 && tick !== 0 ? 2 : 1))
        );
      });

      const slotW = plotW / Math.max(1, rows.length);
      const barW = Math.min(64, slotW * 0.55);
      rows.forEach((r, idx) => {
        const val = Number(r[m]);
        const std = hasStd ? Number(r[`${m}_std`] || 0) : 0;
        const cx = margin.left + idx * slotW + slotW / 2;
        const top = yToPx(val);
        const rect = svgEl("rect", {
          x: cx - barW / 2,
          y: top,
          width: barW,
          height: Math.max(2, yToPx(0) - top),
          rx: 4,
          fill: val >= 0.8 ? "var(--green)" : val >= 0.5 ? "var(--lime)" : "var(--blue)",
        });
        attachTooltip(rect, hasStd ? `${r.Model} · ${m}: ${val.toFixed(4)} ± ${std.toFixed(4)}` : `${r.Model} · ${m}: ${val.toFixed(4)}`);
        svg.appendChild(rect);

        if (hasStd && std > 0) {
          const yt = yToPx(Math.min(yMax, val + std));
          const yb = yToPx(Math.max(0, val - std));
          svg.appendChild(svgEl("line", { x1: cx, y1: yt, x2: cx, y2: yb, stroke: "var(--ink)", "stroke-width": 1.5 }));
        }

        svg.appendChild(svgEl("text", { x: cx, y: top - 6, "text-anchor": "middle", fill: "var(--ink)", "font-size": 10, "font-family": "monospace" }, val.toFixed(4)));
        svg.appendChild(svgEl("text", { x: cx, y: height - 14, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 10.5 }, shortNames[r.Model] || r.Model));
      });
      svgHost.appendChild(svg);
    }

    function renderPredictionTable(pred) {
      const predHost = document.getElementById("infer-results-host");
      if (!predHost || !pred) return;
      const mOut = pred.metrics || {};
      const cols = pred.sample_rows.length ? Object.keys(pred.sample_rows[0]) : [];
      predHost.innerHTML = `
        <p class="view-sub"><strong>${esc(pred.model)}</strong> on held-out <code>n = ${pred.n_test.toLocaleString()}</code>: Precision <strong>${Number(mOut.Precision || 0).toFixed(4)}</strong> | Recall ${Number(mOut.Recall || 0).toFixed(4)} | F1 ${Number(mOut.F1 || 0).toFixed(4)} | CM: <code>TN=${pred.tn}, FP=${pred.fp}, FN=${pred.fn}, TP=${pred.tp}</code> (τ=${Number(pred.threshold).toFixed(2)})</p>
        <div tabindex="0" role="region" aria-labelledby="inf-cap" class="table-wrapper mt-md">
          <table class="data-table">
            <caption id="inf-cap">Sample held-out test flow predictions</caption>
            <thead>
              <tr>${cols.map((c) => `<th scope="col">${esc(c)}</th>`).join("")}</tr>
            </thead>
            <tbody>
              ${pred.sample_rows
                .map(
                  (row) => `
                <tr>
                  ${cols
                    .map((c) => {
                      const val = row[c];
                      if (c === "Verdict") {
                        const cls = val === "TP" || val === "TN" ? "pill-pass" : "pill-warn";
                        return `<td data-label="${esc(c)}"><span class="pill ${cls}">${esc(val)}</span></td>`;
                      }
                      return `<td data-label="${esc(c)}">${esc(val)}</td>`;
                    })
                    .join("")}
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>`;
    }

    if (state.lastPrediction) {
      renderPredictionTable(state.lastPrediction);
    }

    document.getElementById("run-infer-btn").addEventListener("click", async () => {
      const btn = document.getElementById("run-infer-btn");
      const st = document.getElementById("infer-status");
      btn.disabled = true;
      st.textContent = "Training on 80% split and scoring held-out test flows...";
      try {
        const res = await fetch("/api/predict-sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_name: document.getElementById("inf-model").value,
            filter_mode: document.getElementById("inf-filter").value,
            split: "stratified",
            limit: 20,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Inference failed");
        state.lastPrediction = data;
        state.boot.audit_log = data.audit_log;
        st.textContent = `Scored n=${data.n_test.toLocaleString()} flows: Precision ${Number(data.metrics.Precision).toFixed(4)} (${data.fp} FP, ${data.fn} FN at τ=${Number(data.threshold).toFixed(2)})`;
        renderPredictionTable(data);
      } catch (err) {
        st.textContent = `Inference error: ${err.message || err}`;
      } finally {
        btn.disabled = false;
      }
    });

    host.querySelectorAll("[data-rsplit]").forEach((b) => {
      b.addEventListener("click", () => {
        state.resultsSplit = b.dataset.rsplit;
        renderResults(host);
      });
    });
    document.getElementById("res-metric-select").addEventListener("change", (e) => {
      state.resultsMetric = e.target.value;
      renderResults(host);
    });
    host.querySelectorAll("tbody tr[data-rmodel]").forEach((tr) => {
      tr.addEventListener("click", () => {
        host.querySelectorAll("tbody tr").forEach((x) => x.classList.remove("is-selected"));
        tr.classList.add("is-selected");
        const row = rows.find((x) => x.Model === tr.dataset.rmodel);
        if (row) inspectModelRow(row, state.resultsSplit);
      });
    });
  }

  function renderAudit(host) {
    const { summary, checks } = state.boot.verification;
    const sigAudit = state.boot.signal_audit || { feature_tests: [], udp_total: 0, udp_with_tcp_flags: 0, udp_with_tcp_flags_pct: 0, protocol_flags_p: 1, packet_payload_corr: 0, significant_count: 0, total_tested: 0, max_mutual_info: 0 };
    const list =
      state.auditStatusFilter === "ALL"
        ? checks
        : checks.filter((c) => c.status === state.auditStatusFilter);

    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">DATASET AUDIT &amp; VERIFICATION SUITE</p>
          <h1 class="view-title">${summary.pass} PASS · ${summary.warn} WARN · ${summary.fail} FAIL</h1>
          <p class="view-sub">Automated verification across schema, physical consistency, feature-target signal, balance, and split isolation.</p>
        </div>
        <button type="button" class="btn-secondary" id="download-audit-json">Export JSON Report</button>
      </div>

      <div class="toolbar-row">
        <div class="tablist" role="tablist" aria-label="Audit status filter">
          ${["ALL", "PASS", "WARN", "FAIL"]
            .map((s) => `<button type="button" role="tab" aria-selected="${state.auditStatusFilter === s}" data-astat="${s}">${s}</button>`)
            .join("")}
        </div>
      </div>

      <div tabindex="0" role="region" aria-labelledby="aud-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="aud-cap">Dataset verification scorecard</caption>
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">Category</th>
              <th scope="col">Criterion</th>
              <th scope="col">Status</th>
              <th scope="col">Observed</th>
            </tr>
          </thead>
          <tbody>
            ${list
              .map(
                (c) => `
              <tr data-chk="${esc(c.id)}">
                <th scope="row" class="mono">${esc(c.id)}</th>
                <td data-label="Category">${esc(c.category)}</td>
                <td data-label="Criterion">${esc(c.criterion)}</td>
                <td data-label="Status">${statusPill(c.status)}</td>
                <td data-label="Observed" class="mono">${esc(c.observed)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>

      <article class="card mt-md">
        <div class="card-head">
          <h2 class="card-title">Statistical Signal &amp; Physical Protocol Audit</h2>
          ${statusPill(sigAudit.significant_count > 0 ? "PASS" : "WARN")}
        </div>
        <p class="view-sub">
          Tests whether retained predictors carry statistical association with <code>Label</code> (χ² for categoricals, Mann-Whitney U for numerics, plus Mutual Information) and checks physical protocol integrity.
        </p>
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">UDP Rows Carrying TCP Flags</span><span class="kv-val">${sigAudit.proto_flags_present !== false ? `${sigAudit.udp_with_tcp_flags.toLocaleString()} / ${sigAudit.udp_total.toLocaleString()} (${sigAudit.udp_with_tcp_flags_pct.toFixed(2)}%) · Protocol–Flags χ² p = ${sigAudit.protocol_flags_p.toFixed(4)}` : "N/A (Protocol &amp; Flags not both mapped)"}</span></div>
          <div class="kv-row"><span class="kv-key">Packet_Size ↔ Payload Correlation</span><span class="kv-val">${sigAudit.pkt_payload_present !== false ? `r = ${sigAudit.packet_payload_corr >= 0 ? "+" : ""}${sigAudit.packet_payload_corr.toFixed(4)}` : "N/A (Packet_Size &amp; Payload not both mapped)"}</span></div>
          <div class="kv-row"><span class="kv-key">Predictors with p &lt; 0.05</span><span class="kv-val">${sigAudit.significant_count} / ${sigAudit.total_tested} · Max Mutual Info = ${sigAudit.max_mutual_info.toFixed(5)} nats</span></div>
        </div>
        <div tabindex="0" role="region" aria-labelledby="sig-cap" class="table-wrapper mt-md">
          <table class="data-table">
            <caption id="sig-cap">Feature-target statistical independence tests</caption>
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col">Kind</th>
                <th scope="col">Test</th>
                <th scope="col" class="num">Statistic</th>
                <th scope="col" class="num">p-value</th>
                <th scope="col" class="num">Mutual Info</th>
                <th scope="col">Verdict</th>
              </tr>
            </thead>
            <tbody>
              ${sigAudit.feature_tests
                .map(
                  (ft) => `
                <tr>
                  <th scope="row"><code>${esc(ft.feature)}</code></th>
                  <td data-label="Kind">${esc(ft.kind)}</td>
                  <td data-label="Test">${esc(ft.test)}</td>
                  <td class="num" data-label="Statistic">${Number(ft.statistic).toLocaleString()}</td>
                  <td class="num" data-label="p-value">${Number(ft.p_value).toFixed(4)}</td>
                  <td class="num" data-label="Mutual Info">${Number(ft.mutual_info).toFixed(5)}</td>
                  <td data-label="Verdict">${statusPill(ft.effect)}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </article>`;

    host.querySelectorAll("[data-astat]").forEach((b) => {
      b.addEventListener("click", () => {
        state.auditStatusFilter = b.dataset.astat;
        renderAudit(host);
      });
    });

    host.querySelectorAll("tbody tr[data-chk]").forEach((tr) => {
      tr.addEventListener("click", () => {
        host.querySelectorAll("tbody tr").forEach((x) => x.classList.remove("is-selected"));
        tr.classList.add("is-selected");
        const chk = checks.find((x) => x.id === tr.dataset.chk);
        if (chk) openInspector("check", "VERIFICATION DETAIL", chk);
      });
    });

    document.getElementById("download-audit-json").addEventListener("click", () => {
      const report = { ...state.boot.verification, signal_audit: sigAudit };
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "iot_verification_report.json";
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  function renderAblation(host) {
    const baselineRows = state.boot.results.stratified || [];
    const meta = state.boot.dataset_meta || {};
    const splitsMeta = meta.split_summary || {};
    const hasTemporal = Boolean(splitsMeta.has_temporal);
    const hasDevice = (meta.device_count || 0) > 0;
    const baseBestAuc = baselineRows.length
      ? Math.max(...baselineRows.map((r) => Number(r.ROC_AUC) || 0))
      : 0.5;
    const baseBestPrec = baselineRows.length
      ? Math.max(...baselineRows.map((r) => Number(r.Precision) || 0))
      : 0.5;

    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">INTERACTIVE ABLATION &amp; PRECISION LAB · SCIKIT-LEARN BACKEND</p>
          <h1 class="view-title">Feature Engineering, Classifier &amp; Precision Tuning Runner</h1>
          <p class="view-sub">Run live experiments in Python with strict in-fold preprocessing and compare against ${baseBestPrec.toFixed(4)} baseline Precision / ${baseBestAuc.toFixed(4)} ROC-AUC.</p>
        </div>
      </div>

      <article class="card">
        <form id="ablation-form" class="form-grid">
          <div class="field-group">
            <label for="ab-subset">Feature Subset</label>
            <select id="ab-subset">
              <option value="baseline">Baseline (All mapped features)</option>
              <option value="no_ports">Flow Dynamics Only (Ports Excluded)</option>
              <option value="numeric_only">Numeric Only (Ports, Size, Flow Telemetry)</option>
              <option value="categorical_only">Categorical Only (Proto, Flags, Service/Device)</option>
              <option value="packet_proto_device">Packet + Protocol + Device</option>
              <option value="leakage_ip_test">Leakage Stress Test (+ Src_IP, Dst_IP)</option>
            </select>
          </div>
          <div class="field-group">
            <label for="ab-port">Port Encoding</label>
            <select id="ab-port">
              <option value="numeric">Numeric + StandardScaler (Baseline)</option>
              <option value="buckets">Service-Port Buckets (OneHot)</option>
            </select>
          </div>
          <div class="field-group">
            <label for="ab-flags">Flags Strategy</label>
            <select id="ab-flags">
              <option value="mode">Mode Impute (Baseline)</option>
              <option value="indicator">Mode Impute + Missing Indicator</option>
              <option value="explicit_missing">Explicit 'MISSING' Category</option>
              <option value="drop">Drop Flags Column</option>
            </select>
          </div>
          <div class="field-group">
            <label for="ab-split">Split Strategy</label>
            <select id="ab-split">
              <option value="stratified">Stratified Holdout (80/20)</option>
              <option value="cv5">5-Fold Stratified CV</option>
              ${hasTemporal ? '<option value="temporal">Chronological Holdout (80/20)</option>' : '<option value="temporal" disabled>Chronological Holdout (No Timestamp)</option>'}
              ${hasDevice ? '<option value="device_group">Device-Grouped Split (GroupKFold)</option>' : '<option value="device_group" disabled>Device-Grouped Split (No Device_Type)</option>'}
            </select>
          </div>
          <div class="field-group">
            <label for="ab-precision">Precision Threshold</label>
            <select id="ab-precision">
              <option value="default">Standard Probability Cutoff (τ = 0.50)</option>
              <option value="f05_precision">OOF Validation F0.5 Tuning (Maximize Precision)</option>
            </select>
          </div>
        </form>
        <div class="toggle-grid">
          <label class="checkbox-inline" for="ab-eng">
            <input type="checkbox" id="ab-eng" checked>
            <span>Domain Feature Engineering (Header_Overhead, Payload_Ratio, Flow Rates, Log Transforms, Proto×Flags)</span>
          </label>
          <label class="checkbox-inline" for="ab-adv">
            <input type="checkbox" id="ab-adv" checked>
            <span>Include New Models (HistGradientBoosting, MLP Neural Net, Soft Voting Ensemble)</span>
          </label>
          <label class="checkbox-inline" for="ab-svm">
            <input type="checkbox" id="ab-svm">
            <span>Include RBF SVM (slower on &gt;10k rows or 5-fold CV)</span>
          </label>
        </div>
        <div class="btn-row">
          <button type="button" class="btn-primary" id="run-ablation-btn">Run Ablation Experiment</button>
        </div>
        <div id="ablation-status" class="view-sub" role="status" aria-live="polite"></div>
      </article>

      <div id="ablation-results-host" class="mt-md"></div>`;

    if (state.lastAblation || state.ablationHistory.length) renderAblationOutput();

    document.getElementById("run-ablation-btn").addEventListener("click", async () => {
      const btn = document.getElementById("run-ablation-btn");
      const statusEl = document.getElementById("ablation-status");
      btn.disabled = true;
      statusEl.textContent = "Running scikit-learn pipeline inside backend...";
      try {
        const body = {
          feature_subset: document.getElementById("ab-subset").value,
          port_encoding: document.getElementById("ab-port").value,
          flags_strategy: document.getElementById("ab-flags").value,
          split_strategy: document.getElementById("ab-split").value,
          precision_mode: document.getElementById("ab-precision").value,
          engineer_features: document.getElementById("ab-eng").checked,
          include_advanced: document.getElementById("ab-adv").checked,
          include_svm: document.getElementById("ab-svm").checked,
        };
        const res = await fetch("/api/ablation", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Ablation failed");
        }
        state.lastAblation = data;
        state.boot.audit_log = data.audit_log;
        const top = data.results.reduce((a, b) => (b.Precision > a.Precision || (b.Precision === a.Precision && b.ROC_AUC > a.ROC_AUC) ? b : a), data.results[0]);
        state.ablationHistory.unshift({
          run: state.ablationHistory.length + 1,
          ...body,
          top_model: top.Model,
          threshold: Number(top.Threshold ?? 0.5),
          accuracy: top.Accuracy,
          precision: top.Precision,
          roc_auc: top.ROC_AUC,
          delta_auc: Number((top.ROC_AUC - baseBestAuc).toFixed(4)),
          results: data.results,
        });
        statusEl.textContent = `Completed (${body.split_strategy}): Top Precision ${top.Precision.toFixed(4)} / ROC-AUC ${top.ROC_AUC.toFixed(4)} (${top.Model}, τ=${Number(top.Threshold ?? 0.5).toFixed(2)})`;
        renderAblationOutput();
      } catch (err) {
        statusEl.textContent = `Ablation error: ${err.message || err}`;
      } finally {
        btn.disabled = false;
      }
    });
  }

  function renderAblationOutput() {
    const outHost = document.getElementById("ablation-results-host");
    if (!outHost || (!state.lastAblation && !state.ablationHistory.length)) return;

    const baselineRows = state.boot.results.stratified || [];
    const baseByModel = Object.fromEntries(baselineRows.map((r) => [r.Model, Number(r.ROC_AUC) || 0]));
    const baseBestAuc = baselineRows.length ? Math.max(...Object.values(baseByModel)) : 0.5;

    const formatDelta = (d) => {
      const cls = d > 0.002 ? "delta-pos" : d < -0.002 ? "delta-neg" : "delta-flat";
      const sign = d > 0 ? "+" : "";
      return `<span class="${cls}">${sign}${d.toFixed(4)}</span>`;
    };

    let currentHtml = "";
    if (state.lastAblation) {
      const { config, results } = state.lastAblation;
      currentHtml = `
        <div tabindex="0" role="region" aria-labelledby="ab-cap" class="table-wrapper">
          <table class="data-table">
            <caption id="ab-cap">Live ablation experiment results</caption>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col" class="num">τ</th>
                <th scope="col" class="num">Accuracy</th>
                <th scope="col" class="num">Precision</th>
                <th scope="col" class="num">Recall</th>
                <th scope="col" class="num">F1</th>
                <th scope="col" class="num">ROC-AUC</th>
                <th scope="col" class="num">Δ Base AUC</th>
                <th scope="col" class="num">PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              ${results
                .map((r) => {
                  const baseVal = baseByModel[r.Model] ?? baseBestAuc;
                  const delta = Number(r.ROC_AUC) - baseVal;
                  return `
                  <tr>
                    <th scope="row">${esc(r.Model)}</th>
                    <td class="num mono" data-label="Threshold">${Number(r.Threshold ?? 0.5).toFixed(2)}</td>
                    <td class="num" data-label="Accuracy">${r.Accuracy.toFixed(4)}</td>
                    <td class="num" data-label="Precision">${r.Precision.toFixed(4)}</td>
                    <td class="num" data-label="Recall">${r.Recall.toFixed(4)}</td>
                    <td class="num" data-label="F1">${r.F1.toFixed(4)}</td>
                    <td class="num" data-label="ROC-AUC">${r.ROC_AUC.toFixed(4)}</td>
                    <td class="num" data-label="Δ Base AUC">${formatDelta(delta)}</td>
                    <td class="num" data-label="PR-AUC">${r.PR_AUC.toFixed(4)}</td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
        <p class="view-sub mt-md">Engineered: <code>${config.engineer_features ? "ON" : "OFF"}</code> · Precision Mode: <code>${esc(config.precision_mode || "default")}</code> · Active categoricals: <code>${esc(config.active_cat_cols.join(", ") || "none")}</code> · Active numerics: <code>${esc(config.active_num_cols.join(", ") || "none")}</code></p>`;
    }

    let historyHtml = "";
    if (state.ablationHistory.length) {
      historyHtml = `
        <article class="card mt-md">
          <div class="card-head">
            <h2 class="card-title">Ablation Run Comparison History (${state.ablationHistory.length})</h2>
            <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
              <button type="button" class="btn-secondary" id="ab-export-csv">Export CSV</button>
              <button type="button" class="btn-secondary" id="ab-export-json">Export JSON</button>
              <button type="button" class="btn-secondary" id="ab-clear-history">Clear</button>
            </div>
          </div>
          <div id="ablation-history-svg" class="svg-host"></div>
          <div tabindex="0" role="region" aria-labelledby="ab-hist-cap" class="table-wrapper mt-md">
            <table class="data-table">
              <caption id="ab-hist-cap">Side-by-side ablation run comparison</caption>
              <thead>
                <tr>
                  <th scope="col">#</th>
                  <th scope="col">Subset</th>
                  <th scope="col">Setup</th>
                  <th scope="col">Split</th>
                  <th scope="col">Top Model</th>
                  <th scope="col" class="num">τ</th>
                  <th scope="col" class="num">Precision</th>
                  <th scope="col" class="num">ROC-AUC</th>
                  <th scope="col" class="num">Δ Base AUC</th>
                </tr>
              </thead>
              <tbody>
                ${state.ablationHistory
                  .map(
                    (h) => `
                  <tr>
                    <th scope="row" class="mono">#${h.run}</th>
                    <td data-label="Subset"><code>${esc(h.feature_subset)}</code></td>
                    <td data-label="Setup">${h.engineer_features ? "Eng" : "Raw"} · ${h.precision_mode === "f05_precision" ? "F0.5" : "τ=0.5"}</td>
                    <td data-label="Split">${esc(h.split_strategy)}${h.include_svm ? " +SVM" : ""}</td>
                    <td data-label="Top Model">${esc(h.top_model)}</td>
                    <td class="num mono" data-label="Threshold">${Number(h.threshold ?? 0.5).toFixed(2)}</td>
                    <td class="num" data-label="Precision">${Number(h.precision ?? h.accuracy).toFixed(4)}</td>
                    <td class="num" data-label="ROC-AUC">${Number(h.roc_auc).toFixed(4)}</td>
                    <td class="num" data-label="Δ Base AUC">${formatDelta(Number(h.delta_auc))}</td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </article>`;
    }

    outHost.innerHTML = currentHtml + historyHtml;

    if (state.ablationHistory.length) {
      const histHost = document.getElementById("ablation-history-svg");
      const runs = [...state.ablationHistory].slice(0, 10).reverse();
      const width = 680;
      const height = 195;
      const margin = { top: 20, right: 20, bottom: 32, left: 48 };
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const peak = Math.max(0.58, baseBestAuc, ...runs.map((r) => Number(r.roc_auc)));
      const yMax = peak <= 0.62 ? 0.65 : peak <= 0.82 ? 0.85 : 1.05;
      const yToPx = (v) => margin.top + plotH - (Math.min(yMax, Math.max(0, v)) / yMax) * plotH;

      const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}` });
      [0, 0.5, baseBestAuc].forEach((tick, ti) => {
        const y = yToPx(tick);
        const isBase = ti === 2;
        svg.appendChild(
          svgEl("line", {
            x1: margin.left,
            y1: y,
            x2: width - margin.right,
            y2: y,
            stroke: isBase ? "var(--green)" : tick === 0.5 ? "var(--amber)" : "var(--border)",
            "stroke-dasharray": isBase || tick === 0.5 ? "5 4" : "none",
            "stroke-width": isBase ? 1.5 : 1,
          })
        );
        if (!isBase) {
          svg.appendChild(svgEl("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: "var(--ink-muted)", "font-size": 10, "font-family": "monospace" }, tick.toFixed(1)));
        }
      });

      const slotW = plotW / Math.max(1, runs.length);
      const barW = Math.min(48, slotW * 0.52);
      runs.forEach((h, idx) => {
        const cx = margin.left + idx * slotW + slotW / 2;
        const top = yToPx(h.roc_auc);
        const rect = svgEl("rect", {
          x: cx - barW / 2,
          y: top,
          width: barW,
          height: Math.max(2, yToPx(0) - top),
          rx: 4,
          fill: h.roc_auc > baseBestAuc + 0.002 ? "var(--green)" : "var(--blue)",
        });
        attachTooltip(rect, `Run #${h.run}: ${h.feature_subset} | ${h.port_encoding} | ${h.flags_strategy} | ${h.split_strategy} -> ${h.roc_auc.toFixed(4)} (${h.top_model})`);
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", { x: cx, y: top - 5, "text-anchor": "middle", fill: "var(--ink)", "font-size": 9.5, "font-family": "monospace" }, h.roc_auc.toFixed(4)));
        svg.appendChild(svgEl("text", { x: cx, y: height - 10, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 10, "font-family": "monospace" }, `#${h.run}`));
      });
      histHost.appendChild(svg);

      document.getElementById("ab-export-csv").addEventListener("click", () => {
        const header = "run,feature_subset,port_encoding,flags_strategy,split_strategy,engineer_features,precision_mode,include_advanced,include_svm,top_model,threshold,precision,accuracy,roc_auc,delta_base_auc";
        const lines = state.ablationHistory.map((h) =>
          [
            h.run,
            h.feature_subset,
            h.port_encoding,
            h.flags_strategy,
            h.split_strategy,
            Boolean(h.engineer_features),
            h.precision_mode || "default",
            Boolean(h.include_advanced),
            Boolean(h.include_svm),
            `"${h.top_model}"`,
            Number(h.threshold ?? 0.5).toFixed(2),
            Number(h.precision ?? h.accuracy).toFixed(4),
            h.accuracy,
            h.roc_auc,
            h.delta_auc,
          ].join(",")
        );
        const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "iot_ablation_history.csv";
        a.click();
        URL.revokeObjectURL(url);
      });

      document.getElementById("ab-export-json").addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(state.ablationHistory, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "iot_ablation_history.json";
        a.click();
        URL.revokeObjectURL(url);
      });

      document.getElementById("ab-clear-history").addEventListener("click", () => {
        state.ablationHistory = [];
        renderAblationOutput();
      });
    }
  }

  function renderFindings(host) {
    const { preliminary_findings, limitations, future_ablation_plan, transparency_checklist } = state.boot.findings_limitations;
    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">SECTION V · FINDINGS, LIMITATIONS &amp; TRACKER</p>
          <h1 class="view-title">Audit Interpretation, Validity Threats &amp; Completed Trackers</h1>
        </div>
      </div>

      <div class="card-grid-2">
        ${preliminary_findings
          .map(
            (f) => `
          <article class="card">
            <div class="card-head">
              <h2 class="card-title">${esc(f.id)}: ${esc(f.title)}</h2>
              ${statusPill(f.severity)}
            </div>
            <p class="view-sub">${esc(f.summary)}</p>
          </article>`
          )
          .join("")}
      </div>

      <div tabindex="0" role="region" aria-labelledby="lim-cap" class="table-wrapper mt-md">
        <table class="data-table">
          <caption id="lim-cap">Study limitations and validity gaps</caption>
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">Dimension</th>
              <th scope="col">Status</th>
              <th scope="col">Detail</th>
            </tr>
          </thead>
          <tbody>
            ${limitations
              .map(
                (l) => `
              <tr>
                <th scope="row" class="mono">${esc(l.id)}</th>
                <td data-label="Dimension">${esc(l.dimension)}</td>
                <td data-label="Status">${statusPill(l.status === "Information Required" ? "WARN" : "PASS")}</td>
                <td data-label="Detail">${esc(l.detail)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>

      <div class="card-grid-2 mt-md">
        <article class="card">
          <div class="card-head"><h2 class="card-title">Kaggle CSV Transparency Checklist (9 Items)</h2></div>
          <div class="kv-list">
            ${transparency_checklist
              .map(
                (t) => `<div class="kv-row"><span class="kv-key">${esc(t.item)}</span><span class="kv-val">${statusPill(t.status)}</span></div>`
              )
              .join("")}
          </div>
        </article>
        <article class="card">
          <div class="card-head"><h2 class="card-title">Ablation &amp; Validation Tracker</h2></div>
          <div class="kv-list">
            ${future_ablation_plan
              .map((step) => `<div class="kv-row"><span class="kv-key">${esc(step)}</span></div>`)
              .join("")}
          </div>
        </article>
      </div>`;
  }

  function renderReferences(host) {
    const { references, paper } = state.boot;
    host.innerHTML = `
      <div class="view-header">
        <div>
          <p class="view-kicker">SECTION VI · REFERENCES &amp; MANUSCRIPT METADATA</p>
          <h1 class="view-title">Bibliography &amp; Artifact Provenance</h1>
          <p class="view-sub">${esc(paper.affiliation)}</p>
        </div>
      </div>

      <div tabindex="0" role="region" aria-labelledby="ref-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="ref-cap">IEEE Manuscript References</caption>
          <thead>
            <tr>
              <th scope="col">Ref</th>
              <th scope="col">Type</th>
              <th scope="col">Citation</th>
            </tr>
          </thead>
          <tbody>
            ${references
              .map(
                (r) => `
              <tr>
                <th scope="row" class="mono">${esc(r.key)}</th>
                <td data-label="Type">${statusPill(r.type)}</td>
                <td data-label="Citation" style="white-space:normal;">${esc(r.citation)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  function setupGlobalChrome() {
    document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });

    document.getElementById("mobile-nav-btn").addEventListener("click", () => {
      const sb = document.getElementById("left-sidebar");
      const open = sb.classList.toggle("is-open");
      document.getElementById("mobile-nav-btn").setAttribute("aria-expanded", String(open));
    });

    setSidebarFolded("left", readSidebarFoldPref("left"), { persist: false });
    setSidebarFolded("right", readSidebarFoldPref("right"), { persist: false });

    Object.entries(SIDEBAR_PANE_META).forEach(([side, cfg]) => {
      cfg.btnIds.forEach((btnId) => {
        const btn = document.getElementById(btnId);
        if (!btn) return;
        btn.addEventListener("click", () => {
          setSidebarFolded(side, !state[cfg.stateKey], { focusOnCollapse: true });
        });
      });
    });

    if (mobileNavMedia.addEventListener) {
      mobileNavMedia.addEventListener("change", syncSidebarInert);
    } else if (mobileNavMedia.addListener) {
      mobileNavMedia.addListener(syncSidebarInert);
    }

    document.getElementById("inspector-reset-btn").addEventListener("click", () => {
      openInspector("provenance", "PROVENANCE GATE", null);
    });

    const themeBtn = document.getElementById("theme-toggle-btn");
    themeBtn.addEventListener("click", () => {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      const next = isLight ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      themeBtn.setAttribute("aria-pressed", String(next === "light"));
      themeBtn.textContent = next === "light" ? "☾ Dark" : "☀ Light";
    });

    // '/' search shortcut and '[' / ']' sidebar collapse shortcuts
    const searchInput = document.getElementById("global-search");
    document.addEventListener("keydown", (e) => {
      const active = document.activeElement;
      const tag = active ? active.tagName : "";
      const isTyping = ["INPUT", "SELECT", "TEXTAREA"].includes(tag) || Boolean(active && active.isContentEditable);
      if (isTyping || e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === "/" && active !== searchInput) {
        e.preventDefault();
        searchInput.focus();
      } else if (e.key === "[" && !mobileNavMedia.matches) {
        e.preventDefault();
        setSidebarFolded("left", !state.leftFolded);
      } else if (e.key === "]") {
        e.preventDefault();
        setSidebarFolded("right", !state.rightFolded);
      }
    });

    searchInput.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      const q = searchInput.value.trim().toLowerCase();
      if (!q) return;
      const routes = [
        { keys: ["overview", "home", "kpi"], view: "overview" },
        { keys: ["problem", "gap", "rq", "question"], view: "problem" },
        { keys: ["method", "feature", "policy", "column", "pipeline"], view: "methodology" },
        { keys: ["eda", "device", "protocol", "histogram", "payload"], view: "eda" },
        { keys: ["result", "roc", "f1", "accuracy", "split", "cv", "temporal", "confusion"], view: "results" },
        { keys: ["audit", "verify", "check", "pass", "warn"], view: "audit" },
        { keys: ["ablation", "port", "bucket"], view: "ablation" },
        { keys: ["finding", "limit", "checklist", "transparency"], view: "findings" },
        { keys: ["ref", "bib", "paper", "author"], view: "references" },
      ];
      const match = routes.find((r) => r.keys.some((k) => q.includes(k)));
      if (match) setView(match.view);
    });

    // CSV upload & flexible external schema mapping dialog
    const fileInput = document.getElementById("csv-file-input");
    const uploadBtn = document.getElementById("upload-csv-btn");
    const resetBtn = document.getElementById("reset-csv-btn");
    const mapDialog = document.getElementById("csv-map-dialog");
    const mapMeta = document.getElementById("csv-map-meta");
    const mapLabelSelect = document.getElementById("map-col-Label");
    const mapBenignWrap = document.getElementById("map-benign-wrap");
    const mapBenignSelect = document.getElementById("map-benign-value");
    const mapFieldsHost = document.getElementById("csv-map-fields");
    const mapError = document.getElementById("csv-map-error");
    const mapApplyBtn = document.getElementById("csv-map-apply");

    let pendingUploadFile = null;
    let pendingPreview = null;

    if (mapDialog && !("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = mapDialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      mapDialog.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e);
      });
      mapDialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e)) mapDialog.close();
      });
    }

    if (mapDialog) {
      mapDialog.addEventListener("close", () => {
        mapDialog.returnValue = "";
        pendingUploadFile = null;
        pendingPreview = null;
        mapError.hidden = true;
      });
    }

    function syncBenignSelector() {
      if (!pendingPreview) return;
      const tgtCol = mapLabelSelect.value;
      const vals = pendingPreview.target_candidates[tgtCol];
      if (!vals || vals.length < 2) {
        mapBenignWrap.hidden = true;
        mapBenignSelect.innerHTML = "";
        return;
      }
      const isAlreadyBinary = vals.length === 2 && vals.every((v) => v === "0" || v === "1" || v === "0.0" || v === "1.0");
      if (isAlreadyBinary) {
        mapBenignWrap.hidden = true;
        mapBenignSelect.innerHTML = "";
        return;
      }
      mapBenignWrap.hidden = false;
      const preferred = vals.find((v) => /^(benign|normal|0|false|legitimate)$/i.test(v)) || vals[0];
      mapBenignSelect.innerHTML = vals
        .map((v) => `<option value="${esc(v)}" ${v === preferred ? "selected" : ""}>${esc(v)}</option>`)
        .join("");
    }

    function openMappingDialog(file, preview) {
      pendingUploadFile = file;
      pendingPreview = preview;
      mapMeta.textContent = `${preview.filename} · ${preview.rows.toLocaleString()} rows × ${preview.cols} columns`;
      mapError.hidden = true;

      const sug = preview.suggested_mapping || {};
      const colOpts = preview.columns.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
      mapLabelSelect.innerHTML = `<option value="">— Select Target Column —</option>${colOpts}`;
      if (sug.Label) mapLabelSelect.value = sug.Label;
      syncBenignSelector();

      const featureFields = preview.canonical_fields.filter((f) => f !== "Label");
      mapFieldsHost.innerHTML = featureFields
        .map((f) => {
          const val = sug[f] || "";
          const opts = preview.columns
            .map((c) => `<option value="${esc(c)}" ${c === val ? "selected" : ""}>${esc(c)}</option>`)
            .join("");
          return `
            <div class="field-group">
              <label for="map-col-${esc(f)}">${esc(f)}</label>
              <select id="map-col-${esc(f)}" data-canonical="${esc(f)}">
                <option value="">— Not in CSV —</option>
                ${opts}
              </select>
            </div>`;
        })
        .join("");

      mapDialog.showModal();
    }

    mapLabelSelect.addEventListener("change", syncBenignSelector);

    async function performDatasetUpload(file, mapping = null, benignValue = null) {
      const fd = new FormData();
      fd.append("file", file);
      if (mapping) fd.append("mapping_json", JSON.stringify(mapping));
      if (benignValue) fd.append("benign_value", benignValue);
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Upload failed");
      }
      applyDatasetBootstrap(payload);
    }

    mapApplyBtn.addEventListener("click", async () => {
      if (!pendingUploadFile) return;
      if (!mapLabelSelect.value) {
        mapError.textContent = "Please select a target column for Label.";
        mapError.hidden = false;
        mapLabelSelect.focus();
        return;
      }
      const mapping = { Label: mapLabelSelect.value };
      mapFieldsHost.querySelectorAll("select[data-canonical]").forEach((sel) => {
        if (sel.value) mapping[sel.dataset.canonical] = sel.value;
      });
      const benignVal = !mapBenignWrap.hidden && mapBenignSelect.value ? mapBenignSelect.value : null;

      mapApplyBtn.disabled = true;
      mapApplyBtn.textContent = "Evaluating...";
      mapError.hidden = true;
      try {
        await performDatasetUpload(pendingUploadFile, mapping, benignVal);
        mapDialog.close("applied");
      } catch (err) {
        mapError.textContent = err.message || String(err);
        mapError.hidden = false;
      } finally {
        mapApplyBtn.disabled = false;
        mapApplyBtn.textContent = "Apply Mapping & Evaluate";
      }
    });

    uploadBtn.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", async () => {
      if (!fileInput.files.length) return;
      const selectedFile = fileInput.files[0];
      uploadBtn.disabled = true;
      uploadBtn.textContent = "Checking...";
      try {
        const fd = new FormData();
        fd.append("file", selectedFile);
        const prevRes = await fetch("/api/preview-columns", { method: "POST", body: fd });
        const preview = await prevRes.json();
        if (!prevRes.ok) {
          throw new Error(preview.detail || "Failed to read CSV columns");
        }
        if (preview.exact_schema_ready) {
          uploadBtn.textContent = "Evaluating...";
          await performDatasetUpload(selectedFile);
        } else {
          openMappingDialog(selectedFile, preview);
        }
      } catch (err) {
        alert(`Upload failed: ${err.message || err}`);
      } finally {
        fileInput.value = "";
        uploadBtn.disabled = false;
        uploadBtn.textContent = "Upload CSV";
      }
    });

    const datasetSelect = document.getElementById("dataset-selector");
    if (datasetSelect) {
      datasetSelect.addEventListener("change", () => switchDataset(datasetSelect.value));
    }

    resetBtn.addEventListener("click", async () => {
      resetBtn.disabled = true;
      try {
        await switchDataset("ton_iot");
      } finally {
        resetBtn.disabled = false;
      }
    });
  }

  async function init() {
    setupGlobalChrome();
    const res = await fetch("/api/bootstrap");
    state.boot = await res.json();
    renderSidebarHealth();
    renderCurrentView();
    openDefaultInspector(state.boot);
  }

  init();
})();
