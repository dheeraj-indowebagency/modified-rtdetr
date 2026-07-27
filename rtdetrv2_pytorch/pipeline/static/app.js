"use strict";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const ct = res.headers.get("content-type") || "";
  const body = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = body && body.detail ? body.detail : (typeof body === "string" ? body : "Request failed");
    throw new Error(detail);
  }
  return body;
}

function setMsg(el, text, ok) {
  el.textContent = text;
  el.className = "msg " + (ok ? "ok" : "err");
}

// --------------------------------------------------------------------- tabs
$$(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab").forEach((b) => b.classList.remove("active"));
    $$(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("#" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "train") { loadDatasetsInto($("#tr-dataset")); loadRuns(); }
    if (btn.dataset.tab === "monitor") loadMonitorRuns();
    if (btn.dataset.tab === "inference") loadInferenceRuns();
    if (btn.dataset.tab === "datasets") loadDatasets();
  });
});

// ----------------------------------------------------------------- datasets
async function loadDatasets() {
  const list = $("#ds-list");
  list.innerHTML = "Loading…";
  try {
    const datasets = await api("/api/datasets");
    if (!datasets.length) { list.innerHTML = '<div class="sub">No datasets registered yet.</div>'; return; }
    list.innerHTML = "";
    datasets.forEach((d) => {
      const el = document.createElement("div");
      el.className = "item";
      el.innerHTML = `
        <div class="row">
          <span class="title">${d.name}</span>
          <button class="ghost small" data-del="${d.slug}">Delete</button>
        </div>
        <div class="sub">${d.num_classes} classes · ${d.num_train_images} train / ${d.num_val_images} val images · ${d.num_train_annotations} boxes</div>
        <div class="chips">${d.classes.slice(0, 30).map((c) => `<span class="chip">${c}</span>`).join("")}</div>`;
      list.appendChild(el);
    });
    $$("[data-del]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm("Delete dataset '" + b.dataset.del + "'?")) return;
      await api("/api/datasets/" + b.dataset.del, { method: "DELETE" });
      loadDatasets();
    }));
  } catch (e) { list.innerHTML = '<div class="sub">' + e.message + "</div>"; }
}

$("#ds-register").addEventListener("click", async () => {
  const body = {
    name: $("#ds-name").value.trim(),
    train_img_folder: $("#ds-train-img").value.trim(),
    train_ann_file: $("#ds-train-ann").value.trim(),
    val_img_folder: $("#ds-val-img").value.trim(),
    val_ann_file: $("#ds-val-ann").value.trim(),
    description: $("#ds-desc").value.trim(),
    overwrite: $("#ds-overwrite").checked,
  };
  try {
    const info = await api("/api/datasets", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    setMsg($("#ds-msg"), `Registered '${info.name}' with ${info.num_classes} classes.`, true);
    loadDatasets();
  } catch (e) { setMsg($("#ds-msg"), e.message, false); }
});
$("#ds-refresh").addEventListener("click", loadDatasets);

// -------------------------------------------------------------------- train
async function loadDatasetsInto(select) {
  const datasets = await api("/api/datasets");
  select.innerHTML = datasets.map((d) => `<option value="${d.slug}">${d.name} (${d.num_classes} cls)</option>`).join("");
}
async function loadVariants() {
  const variants = await api("/api/model-variants");
  $("#tr-variant").innerHTML = variants.map((v) => `<option value="${v}">${v}</option>`).join("");
}

function readParams() {
  return {
    epochs: +$("#tr-epochs").value,
    batch_size: +$("#tr-batch").value,
    learning_rate: +$("#tr-lr").value,
    image_size: +$("#tr-imgsz").value,
    num_workers: +$("#tr-workers").value,
    seed: +$("#tr-seed").value,
    checkpoint_freq: +$("#tr-ckptfreq").value,
    use_amp: $("#tr-amp").checked,
    use_ema: $("#tr-ema").checked,
    pretrained_checkpoint: $("#tr-pretrained").value.trim() || null,
  };
}

async function createRun(startAfter) {
  const body = {
    dataset_slug: $("#tr-dataset").value,
    variant: $("#tr-variant").value,
    name: $("#tr-name").value.trim() || null,
    params: readParams(),
  };
  try {
    const run = await api("/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (startAfter) await api(`/api/runs/${run.run_id}/start`, { method: "POST" });
    setMsg($("#tr-msg"), `Run ${run.run_id} ${startAfter ? "started" : "created"}.`, true);
    loadRuns();
  } catch (e) { setMsg($("#tr-msg"), e.message, false); }
}
$("#tr-create").addEventListener("click", () => createRun(true));
$("#tr-createonly").addEventListener("click", () => createRun(false));
$("#tr-refresh").addEventListener("click", loadRuns);

function statusBadge(s) { return `<span class="badge ${s}">${s}</span>`; }

async function loadRuns() {
  const list = $("#tr-list");
  list.innerHTML = "Loading…";
  try {
    const runs = await api("/api/runs");
    if (!runs.length) { list.innerHTML = '<div class="sub">No runs yet.</div>'; return; }
    list.innerHTML = "";
    runs.forEach((r) => {
      const el = document.createElement("div");
      el.className = "item";
      const ep = r.last_epoch >= 0 ? `epoch ${r.last_epoch + 1}/${r.total_epochs}` : `0/${r.total_epochs}`;
      el.innerHTML = `
        <div class="row"><span class="title">${r.name}</span>${statusBadge(r.status)}</div>
        <div class="sub">${r.variant} · ${r.num_classes} classes · ${ep} · ${r.run_id}</div>
        <div class="row" style="margin-top:10px">
          <div>
            <button class="ghost small" data-start="${r.run_id}">Start</button>
            <button class="ghost small" data-stop="${r.run_id}">Stop</button>
            <button class="ghost small" data-resume="${r.run_id}">Resume</button>
          </div>
          <button class="ghost small" data-delrun="${r.run_id}">Delete</button>
        </div>`;
      list.appendChild(el);
    });
    const act = async (attr, verb) => $$("[data-" + attr + "]").forEach((b) => b.addEventListener("click", async () => {
      try {
        if (verb === "DELETE") { if (!confirm("Delete run?")) return; await api("/api/runs/" + b.dataset[attr], { method: "DELETE" }); }
        else await api(`/api/runs/${b.dataset[attr]}/${verb}`, { method: "POST" });
        loadRuns();
      } catch (e) { setMsg($("#tr-msg"), e.message, false); }
    }));
    act("start", "start"); act("stop", "stop"); act("resume", "resume"); act("delrun", "DELETE");
  } catch (e) { list.innerHTML = '<div class="sub">' + e.message + "</div>"; }
}

// ------------------------------------------------------------------ monitor
let chart = null;
let monTimer = null;

async function loadMonitorRuns() {
  const sel = $("#mon-run");
  const prev = sel.value;
  const runs = await api("/api/runs");
  sel.innerHTML = runs.map((r) => `<option value="${r.run_id}">${r.name} — ${r.status}</option>`).join("");
  if (prev) sel.value = prev;
  refreshMonitor();
}

function ensureChart() {
  if (chart) return chart;
  const ctx = $("#mon-chart").getContext("2d");
  chart = new Chart(ctx, {
    type: "line",
    data: { labels: [], datasets: [
      { label: "train loss", data: [], borderColor: "#ff5d5d", yAxisID: "y", tension: 0.2 },
      { label: "mAP", data: [], borderColor: "#33d69f", yAxisID: "y1", tension: 0.2 },
      { label: "mAP@50", data: [], borderColor: "#4f8cff", yAxisID: "y1", tension: 0.2 },
    ]},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#e6ebf5" } } },
      scales: {
        x: { ticks: { color: "#8a97b3" }, grid: { color: "#2b3650" } },
        y: { position: "left", title: { display: true, text: "loss", color: "#8a97b3" }, ticks: { color: "#8a97b3" }, grid: { color: "#2b3650" } },
        y1: { position: "right", min: 0, max: 1, title: { display: true, text: "mAP", color: "#8a97b3" }, ticks: { color: "#8a97b3" }, grid: { drawOnChartArea: false } },
      },
    },
  });
  return chart;
}

async function refreshMonitor() {
  const runId = $("#mon-run").value;
  if (!runId) { $("#mon-status").textContent = "—"; return; }
  try {
    const run = await api("/api/runs/" + runId);
    const badge = $("#mon-status");
    badge.textContent = run.status;
    badge.className = "badge " + run.status;
    const p = run.params;
    $("#mon-meta").innerHTML = `
      <b>${run.name}</b> · ${run.variant} · ${run.num_classes} classes<br/>
      epochs ${p.epochs} · batch ${p.batch_size} · lr ${p.learning_rate} · imgsz ${p.image_size} · seed ${p.seed}<br/>
      progress: epoch ${run.last_epoch + 1}/${run.total_epochs} — ${run.message || ""}`;

    const { metrics } = await api(`/api/runs/${runId}/metrics`);
    const c = ensureChart();
    c.data.labels = metrics.map((m) => m.epoch);
    c.data.datasets[0].data = metrics.map((m) => m.train_loss);
    c.data.datasets[1].data = metrics.map((m) => m.map);
    c.data.datasets[2].data = metrics.map((m) => m.map50);
    c.update();

    const { log } = await api(`/api/runs/${runId}/log`);
    const pre = $("#mon-log");
    pre.textContent = log;
    pre.scrollTop = pre.scrollHeight;
  } catch (e) { $("#mon-meta").textContent = e.message; }
}

$("#mon-run").addEventListener("change", refreshMonitor);
["start", "stop", "resume"].forEach((verb) => $("#mon-" + verb).addEventListener("click", async () => {
  const runId = $("#mon-run").value; if (!runId) return;
  try { await api(`/api/runs/${runId}/${verb}`, { method: "POST" }); refreshMonitor(); }
  catch (e) { $("#mon-meta").textContent = e.message; }
}));

function tickMonitor() {
  clearInterval(monTimer);
  monTimer = setInterval(() => {
    if ($("#monitor").classList.contains("active") && $("#mon-live").checked) refreshMonitor();
  }, 3000);
}

// ---------------------------------------------------------------- inference
async function loadInferenceRuns() {
  const runs = await api("/api/runs");
  $("#inf-run").innerHTML = runs.map((r) => `<option value="${r.run_id}">${r.name} — ${r.status}</option>`).join("");
  loadCheckpoints();
}
async function loadCheckpoints() {
  const runId = $("#inf-run").value; if (!runId) return;
  const { checkpoints } = await api(`/api/runs/${runId}/checkpoints`);
  $("#inf-ckpt").innerHTML = (checkpoints.length ? checkpoints : ["best.pth", "last.pth"])
    .map((c) => `<option value="${c}">${c}</option>`).join("");
}
$("#inf-run").addEventListener("change", loadCheckpoints);

$("#inf-run-btn").addEventListener("click", async () => {
  const runId = $("#inf-run").value;
  const file = $("#inf-file").files[0];
  if (!runId || !file) { setMsg($("#inf-msg"), "Pick a run and an image.", false); return; }
  const fd = new FormData();
  fd.append("file", file);
  fd.append("threshold", $("#inf-thr").value);
  fd.append("device", $("#inf-device").value);
  const ckpt = $("#inf-ckpt").value; if (ckpt) fd.append("checkpoint", ckpt);
  setMsg($("#inf-msg"), "Running inference…", true);
  try {
    const res = await api(`/api/runs/${runId}/predict`, { method: "POST", body: fd });
    setMsg($("#inf-msg"), `${res.num_detections} detections.`, true);
    $("#inf-result").innerHTML = `<img src="${res.result_image}?t=${Date.now()}" />`;
    $("#inf-dets").innerHTML = res.detections.map((d) =>
      `<div class="item"><div class="row"><span class="title">${d.class_name}</span><span class="chip">${(d.score * 100).toFixed(1)}%</span></div></div>`).join("")
      || '<div class="sub">No detections above threshold.</div>';
  } catch (e) { setMsg($("#inf-msg"), e.message, false); $("#inf-result").innerHTML = '<div class="empty">—</div>'; }
});

// ----------------------------------------------------------------- startup
(async function init() {
  await loadVariants();
  await loadDatasets();
  tickMonitor();
})();
