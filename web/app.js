const state = {
  mode: "problem1",
  presets: { problem1: [], problem2: [] },
  history: [],
  activeRun: null,
  activeFilter: "ALL",
};

const P1_IMAGE_LABELS = {
  summary_side_by_side: "CAD vs Real (Side-by-Side)",
  "1_present_real": "Present on Real",
  "2_absent_real": "Absent / Review on Real",
  "3_status_cad": "Status on CAD",
};

const P2_IMAGE_LABELS = {
  cad_vs_measured: "CAD vs Measured",
  metrology_overlay: "Metrology Overlay",
  "1_cad_nominal": "CAD Nominal",
  rejected_quality: "Rejected Frame",
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ------------------------------------------------------------------ Mode Tabs
document.querySelectorAll(".mode-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.mode = btn.dataset.mode;
    document.querySelectorAll(".mode-tab").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".mode-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${state.mode}`);
    });
  });
});

// ------------------------------------------------------------------ Presets & File Status
async function loadPresets() {
  const res = await fetch("/api/presets");
  state.presets = await res.json();

  const p1Sel = $("p1-preset");
  p1Sel.innerHTML = '<option value="">-- Custom Upload Only (No Preset) --</option>';
  for (const item of state.presets.problem1) {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = item.ready ? item.label : `${item.label} (missing data)`;
    opt.disabled = !item.ready;
    p1Sel.appendChild(opt);
  }
  const firstP1 = state.presets.problem1.find((x) => x.ready);
  if (firstP1) p1Sel.value = firstP1.id;

  const p2Sel = $("p2-preset");
  p2Sel.innerHTML = '<option value="">-- Custom Upload Only (No Preset) --</option>';
  for (const item of state.presets.problem2) {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = item.ready ? item.label : `${item.label} (missing data)`;
    opt.disabled = !item.ready;
    p2Sel.appendChild(opt);
  }
  const firstP2 = state.presets.problem2.find((x) => x.ready);
  if (firstP2) p2Sel.value = firstP2.id;

  updateFileStatuses();
}

function updateFileStatuses() {
  const p1Id = $("p1-preset").value;
  const p1Preset = state.presets.problem1.find((x) => x.id === p1Id);
  const p1Map = [
    ["p1-cad", "p1-cad-status", p1Preset?.files?.cad],
    ["p1-mask", "p1-mask-status", p1Preset?.files?.mask],
    ["p1-json", "p1-json-status", p1Preset?.files?.json],
    ["p1-real", "p1-real-status", p1Preset?.files?.real],
  ];
  for (const [inpId, stId, fallback] of p1Map) {
    const f = $(inpId).files[0];
    const el = $(stId);
    if (f) {
      el.textContent = `Uploaded: ${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
      el.classList.add("uploaded");
    } else if (fallback) {
      el.textContent = `Preset fallback: ${fallback}`;
      el.classList.remove("uploaded");
    } else {
      el.textContent = "Required: choose a file";
      el.classList.remove("uploaded");
    }
  }

  const p2Id = $("p2-preset").value;
  const p2Preset = state.presets.problem2.find((x) => x.id === p2Id);
  const p2Map = [
    ["p2-cad-spec", "p2-cad-spec-status", p2Preset?.files?.cad_spec],
    ["p2-calib", "p2-calib-status", p2Preset?.files?.calib],
    ["p2-image", "p2-image-status", p2Preset?.files?.image],
  ];
  for (const [inpId, stId, fallback] of p2Map) {
    const f = $(inpId).files[0];
    const el = $(stId);
    if (f) {
      el.textContent = `Uploaded: ${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
      el.classList.add("uploaded");
    } else if (fallback) {
      el.textContent = `Preset fallback: ${fallback}`;
      el.classList.remove("uploaded");
    } else {
      el.textContent = "Required: choose a file";
      el.classList.remove("uploaded");
    }
  }
}

["p1-preset", "p2-preset", "p1-cad", "p1-mask", "p1-json", "p1-real", "p2-cad-spec", "p2-calib", "p2-image"].forEach(
  (id) => $(id).addEventListener("change", updateFileStatuses)
);

function assignToInput(inputEl, file) {
  const dt = new DataTransfer();
  dt.items.add(file);
  inputEl.files = dt.files;
}

function handleBatchFiles(files, mode) {
  for (const file of files) {
    const low = file.name.toLowerCase();
    if (mode === "problem1") {
      if (low.endsWith(".json")) {
        assignToInput($("p1-json"), file);
      } else if (low.includes("mask") || low.endsWith(".bmp")) {
        assignToInput($("p1-mask"), file);
      } else if (low.includes("cad")) {
        assignToInput($("p1-cad"), file);
      } else if (low.includes("real") || low.includes("test") || /\.(png|jpe?g|webp)$/i.test(low)) {
        assignToInput($("p1-real"), file);
      }
    } else {
      if (low.endsWith(".json")) {
        if (low.includes("calib")) assignToInput($("p2-calib"), file);
        else assignToInput($("p2-cad-spec"), file);
      } else if (/\.(png|jpe?g|bmp|webp)$/i.test(low)) {
        assignToInput($("p2-image"), file);
      }
    }
  }
  updateFileStatuses();
}

function setupDropzone(dropId, inputId, mode) {
  const drop = $(dropId);
  const input = $(inputId);
  drop.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    if (input.files.length) handleBatchFiles(input.files, mode);
    input.value = "";
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("dragover");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleBatchFiles(e.dataTransfer.files, mode);
  });
}

setupDropzone("p1-batch-drop", "p1-batch-input", "problem1");
setupDropzone("p2-batch-drop", "p2-batch-input", "problem2");

$("p1-clear").addEventListener("click", () => {
  ["p1-cad", "p1-mask", "p1-json", "p1-real"].forEach((id) => ($(id).value = ""));
  updateFileStatuses();
});
$("p2-clear").addEventListener("click", () => {
  ["p2-cad-spec", "p2-calib", "p2-image"].forEach((id) => ($(id).value = ""));
  updateFileStatuses();
});

// ------------------------------------------------------------------ Execution
function setBusy(busy) {
  $("loading-bar").classList.toggle("hidden", !busy);
  $("p1-run").disabled = busy;
  $("p2-run").disabled = busy;
}

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

async function submitRun(endpoint, formData, label) {
  showError("");
  setBusy(true);
  try {
    const res = await fetch(endpoint, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Server error (${res.status})`);
    }
    data.label = label;
    data.timestamp = new Date().toLocaleTimeString();
    state.history.unshift(data);
    renderHistory();
    displayRun(data);
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    setBusy(false);
  }
}

$("p1-run").addEventListener("click", () => {
  const fd = new FormData();
  const presetId = $("p1-preset").value;
  if (presetId) fd.append("preset_id", presetId);
  const fMap = [
    ["cad_file", "p1-cad"],
    ["mask_file", "p1-mask"],
    ["json_file", "p1-json"],
    ["real_file", "p1-real"],
  ];
  for (const [field, id] of fMap) {
    if ($(id).files[0]) fd.append(field, $(id).files[0]);
  }
  const realName = $("p1-real").files[0]?.name || presetId || "Custom P1";
  submitRun("/api/problem1/run", fd, `P1: ${realName}`);
});

$("p2-run").addEventListener("click", () => {
  const fd = new FormData();
  const presetId = $("p2-preset").value;
  if (presetId) fd.append("preset_id", presetId);
  const fMap = [
    ["cad_spec_file", "p2-cad-spec"],
    ["calib_file", "p2-calib"],
    ["image_file", "p2-image"],
  ];
  for (const [field, id] of fMap) {
    if ($(id).files[0]) fd.append(field, $(id).files[0]);
  }
  const imgName = $("p2-image").files[0]?.name || presetId || "Custom P2";
  submitRun("/api/problem2/run", fd, `P2: ${imgName}`);
});

// ------------------------------------------------------------------ Render Results
function renderHistory() {
  const box = $("run-history");
  if (!state.history.length) {
    box.innerHTML = '<p class="muted small">No runs yet.</p>';
    return;
  }
  box.innerHTML = "";
  for (const item of state.history) {
    const btn = document.createElement("button");
    btn.className = "history-item" + (state.activeRun?.run_id === item.run_id ? " active" : "");
    btn.innerHTML = `<strong>${escapeHtml(item.label)}</strong><div class="muted small">${escapeHtml(item.timestamp)} &bull; ${escapeHtml(item.run_id)}</div>`;
    btn.addEventListener("click", () => displayRun(item));
    box.appendChild(btn);
  }
}

function displayRun(run) {
  state.activeRun = run;
  state.activeFilter = "ALL";
  renderHistory();

  $("empty-state").classList.add("hidden");
  $("results-view").classList.remove("hidden");

  $("dl-csv").href = run.downloads.report_csv;
  $("dl-json").href = run.downloads.report_json;

  if (run.mode === "problem1") {
    renderProblem1(run);
  } else {
    renderProblem2(run);
  }
}

function renderKpis(kpis) {
  $("kpi-grid").innerHTML = kpis
    .map(
      (k) => `<div class="kpi">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-val ${k.cls || ""}">${escapeHtml(k.value)}</div>
      </div>`
    )
    .join("");
}

function renderImages(images, labelMap) {
  const tabsEl = $("image-tabs");
  const keys = Object.keys(images);
  if (!keys.length) {
    tabsEl.innerHTML = "";
    $("stage-img").src = "";
    return;
  }
  tabsEl.innerHTML = "";
  const selectImage = (key) => {
    document.querySelectorAll(".img-tab").forEach((t) => t.classList.toggle("active", t.dataset.key === key));
    $("stage-img").src = images[key];
  };
  for (const key of keys) {
    const btn = document.createElement("button");
    btn.className = "img-tab";
    btn.dataset.key = key;
    btn.textContent = labelMap[key] || key;
    btn.addEventListener("click", () => selectImage(key));
    tabsEl.appendChild(btn);
  }
  selectImage(keys[0]);
}

function renderProblem1(run) {
  const rep = run.report;
  const counts = rep.summary_counts || {};
  $("res-title").textContent = `Problem 1 Results — ${run.label}`;
  const diskInfo = run.disk_output_dir ? ` | Saved to disk: ${run.disk_output_dir}` : "";
  $("res-meta").textContent = `Alignment inliers: ${rep.alignment_inliers}/${rep.alignment_matches} | Run ID: ${run.run_id}${diskInfo}`;

  renderKpis([
    { label: "Alignment Inliers", value: `${rep.alignment_inliers}/${rep.alignment_matches}` },
    { label: "Present", value: counts.PRESENT ?? 0, cls: "green" },
    { label: "Absent", value: counts.ABSENT ?? 0, cls: (counts.ABSENT ?? 0) > 0 ? "red" : "" },
    { label: "Review", value: counts.REVIEW ?? 0, cls: (counts.REVIEW ?? 0) > 0 ? "amber" : "" },
    { label: "Not Visible", value: counts.NOT_VISIBLE ?? 0 },
  ]);

  renderImages(run.images, P1_IMAGE_LABELS);

  const filters = ["ALL", "ABSENT", "REVIEW", "PRESENT", "NOT_VISIBLE"];
  renderFilters(filters, () => renderP1Table(rep.parts));
  renderP1Table(rep.parts);
}

function renderP1Table(parts) {
  $("parts-thead").innerHTML = `<tr>
    <th>Part Name</th><th>Stencil</th><th>Status</th><th>Score</th>
    <th>Detail Ratio</th><th>Color Diff</th><th>Shift / Scale</th><th>Reason</th>
  </tr>`;

  const rows = parts.filter((p) => state.activeFilter === "ALL" || p.status === state.activeFilter);
  $("parts-tbody").innerHTML = rows
    .map((p) => {
      const shiftStr = p.shift ? `[${p.shift[0]}, ${p.shift[1]}] &times; ${p.scale}` : "—";
      return `<tr>
        <td><strong>${escapeHtml(p.name)}</strong></td>
        <td><code>${escapeHtml(p.value)}</code></td>
        <td><span class="status-pill pill-${escapeHtml(p.status)}">${escapeHtml(p.status)}</span></td>
        <td>${p.score === null ? "—" : p.score.toFixed(3)}</td>
        <td>${p.detail_ratio === null ? "—" : p.detail_ratio.toFixed(2)}</td>
        <td>${p.color_diff === null ? "—" : p.color_diff.toFixed(1)}</td>
        <td>${shiftStr}</td>
        <td>${escapeHtml(p.reason)}</td>
      </tr>`;
    })
    .join("");
}

function renderProblem2(run) {
  const rep = run.report;
  const counts = rep.summary_counts || {};
  const q = rep.quality || {};
  $("res-title").textContent = `Problem 2 Results — ${rep.assembly_name} (${rep.cad_revision})`;
  const diskInfo = run.disk_output_dir ? ` | Saved to disk: ${run.disk_output_dir}` : "";
  $("res-meta").textContent =
    `Calibration: ${rep.calibration_id} | Blur var: ${q.laplacian_var} | Mean luma: ${q.mean_luma}` +
    (rep.pose_reproj_error_px !== null ? ` | Reproj: ${rep.pose_reproj_error_px}px (${rep.mm_per_px} mm/px)` : "") +
    diskInfo;

  if (!q.passed) {
    renderKpis([
      { label: "Quality Gate", value: "REJECTED", cls: "red" },
      { label: "Laplacian Var", value: q.laplacian_var, cls: "red" },
      { label: "Mean Luma", value: q.mean_luma },
    ]);
    showError(`Rejected by Image Service quality gate: ${(q.reasons || []).join("; ")}`);
  } else {
    renderKpis([
      { label: "Quality / Reproj", value: `${rep.pose_reproj_error_px}px` },
      { label: "Pass", value: counts.PASS ?? 0, cls: "green" },
      { label: "Fail", value: counts.FAIL ?? 0, cls: (counts.FAIL ?? 0) > 0 ? "red" : "" },
      { label: "Review", value: counts.REVIEW ?? 0, cls: (counts.REVIEW ?? 0) > 0 ? "amber" : "" },
      { label: "Not Verified", value: counts.NOT_VERIFIED ?? 0 },
    ]);
  }

  renderImages(run.images, P2_IMAGE_LABELS);
  const filters = ["ALL", "FAIL", "REVIEW", "PASS", "NOT_VERIFIED"];
  renderFilters(filters, () => renderP2Table(rep.parts));
  renderP2Table(rep.parts);
}

function renderP2Table(parts) {
  $("parts-thead").innerHTML = `<tr>
    <th>Part</th><th>Presence</th><th>Decision</th><th>Location Err (mm)</th>
    <th>Measured Dims (mm)</th><th>Tolerance Checks (|d| &plusmn; U vs T)</th><th>Reason</th>
  </tr>`;

  const rows = parts.filter((p) => state.activeFilter === "ALL" || p.overall_decision === state.activeFilter);
  if (!rows.length) {
    $("parts-tbody").innerHTML = '<tr><td colspan="7" class="muted">No parts in this view.</td></tr>';
    return;
  }
  $("parts-tbody").innerHTML = rows
    .map((p) => {
      const locStr = p.location_error_mm
        ? `dx=${p.location_error_mm[0].toFixed(2)}, dy=${p.location_error_mm[1].toFixed(2)} (r=${p.radial_pos_error_mm.toFixed(2)})`
        : "—";
      const dimsStr = Object.entries(p.measured_dims_mm || {})
        .map(([k, v]) => `<div><code>${escapeHtml(k)}</code>: ${Number(v).toFixed(2)}</div>`)
        .join("") || "—";
      const checksHtml = (p.checks || [])
        .map(
          (c) =>
            `<span class="check-chip pill-${escapeHtml(c.decision)}">${escapeHtml(c.metric)}: |${Math.abs(c.deviation).toFixed(2)}| &plusmn; ${c.uncertainty.toFixed(2)} vs ${c.tolerance.toFixed(2)} (${escapeHtml(c.decision)})</span>`
        )
        .join("") || "—";

      return `<tr>
        <td><strong>${escapeHtml(p.name)}</strong>${p.is_datum ? ' <span class="badge-hint">DATUM</span>' : ""}<div class="muted small">${escapeHtml(p.part_type)}</div></td>
        <td><span class="status-pill pill-${escapeHtml(p.presence_status)}">${escapeHtml(p.presence_status)}</span></td>
        <td><span class="status-pill pill-${escapeHtml(p.overall_decision)}">${escapeHtml(p.overall_decision)}</span></td>
        <td>${locStr}</td>
        <td>${dimsStr}</td>
        <td>${checksHtml}</td>
        <td>${escapeHtml(p.reason)}</td>
      </tr>`;
    })
    .join("");
}

function renderFilters(filters, onChange) {
  const container = $("status-filters");
  container.innerHTML = "";
  for (const f of filters) {
    const btn = document.createElement("button");
    btn.className = "filter-pill" + (state.activeFilter === f ? " active" : "");
    btn.textContent = f;
    btn.addEventListener("click", () => {
      state.activeFilter = f;
      renderFilters(filters, onChange);
      onChange();
    });
    container.appendChild(btn);
  }
}

// ------------------------------------------------------------------ Lightbox
$("stage-img").addEventListener("click", () => {
  if (!$("stage-img").src) return;
  $("lightbox-img").src = $("stage-img").src;
  $("lightbox").classList.remove("hidden");
});
$("lightbox-close").addEventListener("click", () => $("lightbox").classList.add("hidden"));
$("lightbox").addEventListener("click", (e) => {
  if (e.target === $("lightbox")) $("lightbox").classList.add("hidden");
});

loadPresets();
