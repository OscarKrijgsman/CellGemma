"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const state = {
  options: null, genes: [], runs: [], selected: null, results: {},
  kind: "drug", decoder: "tahoe", source: "sample", insp: null, where: {},
};

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : `HTTP ${r.status}`);
  return body;
}

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmtDur = (s) => (s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`);
const fmtNum = (n) => n.toLocaleString("en-US");
const fmtWhen = (t) => new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

/* ---------- scatter plot on canvas, shared by the MA plot and the comparison ---------- */

class Scatter {
  constructor(canvas, tip) {
    this.canvas = canvas;
    this.tip = tip;
    this.pad = { l: 56, r: 16, t: 12, b: 42 };
    canvas.addEventListener("mousemove", (e) => this.hover(e));
    canvas.addEventListener("mouseleave", () => (this.tip.hidden = true));
    new ResizeObserver(() => this.spec && this.draw()).observe(canvas);
  }

  // spec: {x, y, cat (0 rest / 1 up / 2 down per point), order (indices drawn last-on-top),
  //        xr, yr, xLabel, yLabel, zeroY, diag, labels: [idx], focus: idx|null, tipText(i)}
  set(spec) { this.spec = spec; this.draw(); }

  sx(v) { const { l, r } = this.pad; return l + ((v - this.spec.xr[0]) / (this.spec.xr[1] - this.spec.xr[0])) * (this.w - l - r); }
  sy(v) { const { t, b } = this.pad; return t + (1 - (v - this.spec.yr[0]) / (this.spec.yr[1] - this.spec.yr[0])) * (this.h - t - b); }

  draw() {
    const c = this.canvas, s = this.spec, dpr = window.devicePixelRatio || 1;
    this.w = c.clientWidth; this.h = c.clientHeight;
    c.width = this.w * dpr; c.height = this.h * dpr;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    const ink2 = css("--ink-2"), grid = css("--grid"), axis = css("--axis"), surface = css("--surface");
    const colors = [css("--rest"), css("--up"), css("--down")];

    g.font = "11px system-ui, sans-serif";
    g.fillStyle = ink2;
    g.lineWidth = 1;
    for (const v of ticks(s.yr)) {
      const y = Math.round(this.sy(v)) + 0.5;
      g.strokeStyle = v === 0 && s.zeroY ? axis : grid;
      g.beginPath(); g.moveTo(this.pad.l, y); g.lineTo(this.w - this.pad.r, y); g.stroke();
      g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(fmtTick(v), this.pad.l - 8, y);
    }
    for (const v of ticks(s.xr)) {
      const x = Math.round(this.sx(v)) + 0.5;
      g.strokeStyle = grid;
      g.beginPath(); g.moveTo(x, this.pad.t); g.lineTo(x, this.h - this.pad.b); g.stroke();
      g.textAlign = "center"; g.textBaseline = "top"; g.fillText(fmtTick(v), x, this.h - this.pad.b + 6);
    }
    if (s.diag) {
      const lo = Math.max(s.xr[0], s.yr[0]), hi = Math.min(s.xr[1], s.yr[1]);
      g.strokeStyle = axis; g.setLineDash([4, 4]);
      g.beginPath(); g.moveTo(this.sx(lo), this.sy(lo)); g.lineTo(this.sx(hi), this.sy(hi)); g.stroke();
      g.setLineDash([]);
    }
    g.textAlign = "center"; g.textBaseline = "bottom";
    g.fillText(s.xLabel, (this.pad.l + this.w - this.pad.r) / 2, this.h - 4);
    g.save(); g.translate(12, (this.pad.t + this.h - this.pad.b) / 2); g.rotate(-Math.PI / 2);
    g.textBaseline = "top"; g.fillText(s.yLabel, 0, 0); g.restore();

    g.save();
    g.beginPath(); g.rect(this.pad.l, this.pad.t, this.w - this.pad.l - this.pad.r, this.h - this.pad.t - this.pad.b); g.clip();
    g.globalAlpha = 0.7; g.fillStyle = colors[0];
    for (let i = 0; i < s.x.length; i++) {
      if (s.cat[i] !== 0) continue;
      g.fillRect(this.sx(s.x[i]) - 1.25, this.sy(s.y[i]) - 1.25, 2.5, 2.5);
    }
    g.globalAlpha = 1;
    for (const i of s.order) {
      const x = this.sx(s.x[i]), y = this.sy(s.y[i]);
      g.beginPath(); g.arc(x, y, 4, 0, 2 * Math.PI);
      g.fillStyle = colors[s.cat[i]]; g.fill();
      g.lineWidth = 1.5; g.strokeStyle = surface; g.stroke();
    }
    g.restore();

    // Focused gene first so it always gets a label; the rest in the order given
    // (best rank first) and skipped when they would overlap a placed label.
    const labelled = [...(s.focus != null ? [s.focus] : []), ...(s.labels || []).filter((i) => i !== s.focus)];
    g.font = "600 11px system-ui, sans-serif"; g.textBaseline = "middle";
    const placed = [];
    const hits = (bx) => placed.some((p) => bx.x0 < p.x1 && bx.x1 > p.x0 && bx.y0 < p.y1 && bx.y1 > p.y0);
    for (const i of labelled) {
      const x = this.sx(s.x[i]), y = this.sy(s.y[i]), tw = g.measureText(s.names[i]).width;
      if (i === s.focus) {
        g.beginPath(); g.arc(x, y, 8, 0, 2 * Math.PI); g.lineWidth = 2; g.strokeStyle = css("--ink"); g.stroke();
      }
      const boxes = [
        { x0: x + 9, x1: x + 9 + tw, y0: y - 7, y1: y + 7, align: "left", tx: x + 9 },
        { x0: x - 9 - tw, x1: x - 9, y0: y - 7, y1: y + 7, align: "right", tx: x - 9 },
      ].filter((bx) => bx.x0 >= this.pad.l && bx.x1 <= this.w - this.pad.r);
      const bx = boxes.find((b) => !hits(b)) ?? (i === s.focus ? boxes[0] : null);
      if (!bx) continue;
      placed.push(bx);
      g.textAlign = bx.align;
      g.lineWidth = 3; g.strokeStyle = surface; g.strokeText(s.names[i], bx.tx, y);
      g.fillStyle = css("--ink"); g.fillText(s.names[i], bx.tx, y);
    }
  }

  hover(e) {
    if (!this.spec) return;
    const rect = this.canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = -1, bestD = 100; // 10px radius, squared
    const s = this.spec;
    for (let i = 0; i < s.x.length; i++) {
      const dx = this.sx(s.x[i]) - mx, dy = this.sy(s.y[i]) - my;
      const d = dx * dx + dy * dy - (s.cat[i] ? 30 : 0); // prefer called genes when points overlap
      if (d < bestD) { bestD = d; best = i; }
    }
    if (best < 0) { this.tip.hidden = true; return; }
    this.tip.innerHTML = s.tipText(best);
    this.tip.hidden = false;
    const tx = this.sx(s.x[best]), ty = this.sy(s.y[best]);
    this.tip.style.left = `${Math.min(tx + 12, this.w - this.tip.offsetWidth - 4)}px`;
    this.tip.style.top = `${Math.max(ty - this.tip.offsetHeight - 10, 0)}px`;
  }
}

function ticks([lo, hi], n = 6) {
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-9 ? 0 : v);
  return out;
}
const fmtTick = (v) => (Math.abs(v) >= 10 || v === 0 ? String(Math.round(v * 10) / 10) : String(+v.toFixed(2)));

/* ---------- new-prediction form ---------- */

const decInfo = (n = state.decoder) => state.options.decoders.find((d) => d.name === n);
const sampleInfo = (n = state.decoder) => state.options.sample_cells[n];

const KIND_ASSAYS = { drug: ["drug"], knockdown: ["crispri", "crispra"], cytokine: ["cytokine"] };
const KIND_LABEL = { drug: "Drug", knockdown: "Knockdown", cytokine: "Cytokine" };

function formError(msg, cls = "error") {
  const el = $("#form-error");
  el.textContent = msg;
  el.className = msg ? cls : "error";
}

/* A run's baseline, as text and as an identity. Two runs are only "on the same
   cells" if every input to the baseline matches, not just the decoder. */
function baselineText(job) {
  if (job.source !== "h5ad") return `control cell ${(job.cell_idx ?? 0) + 1}`;
  const w = Object.entries(job.where || {}).map(([k, v]) => `${k}=${v}`).join(", ");
  return `${job.baseline_name}${w ? ` where ${w}` : ""}`;
}

function baselineKey(job) {
  return job.source === "h5ad"
    ? ["h5ad", job.dataset, job.h5ad, JSON.stringify(job.where || {}), job.layer || "", job.gene_column || ""].join("|")
    : ["sample", job.dataset, job.cell_idx].join("|");
}

function setKind(kind) {
  state.kind = kind;
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", b.dataset.kind === kind);
  for (const f of document.querySelectorAll("form[data-kind]")) f.hidden = !f.dataset.kind.split(" ").includes(kind);
  if (kind !== "drug") {
    $("#gene-label").firstChild.nodeValue = kind === "knockdown" ? "Genes to knock down" : "Cytokines, by gene name";
    $("#gene-hint").textContent = kind === "knockdown"
      ? "Two or more genes = combinatorial knockdown."
      : "A cytokine is named by its gene, e.g. IFNG. Several are sent together.";
  }
  renderNote();
}

function setDecoder(name) {
  state.decoder = name;
  $("#decoder").value = name;
  renderNote();
  setSource(state.source);
  if (state.insp) renderInsp();  // coverage is per decoder
}

function renderNote() {
  const d = decInfo(), fits = KIND_ASSAYS[state.kind].includes(d.assay);
  const bits = [`${d.what}.`];
  if (!fits && d.assay !== "clinical") {
    bits.push(`It was trained on ${d.assay} perturbations, so a ${state.kind} prompt is outside what it saw;`
      + ` decoders do not transfer across assays.`);
  }
  if (d.assay === "crispra" && state.kind === "knockdown") {
    bits.push(`This is an activation screen, but the prompt still says "Gene knockdown:" —`
      + ` the model card documents no activation wording, so that is a guess.`);
  }
  if (!d.has_sample_cells) bits.push(`No sample cells ship for it, so it needs your own .h5ad.`);
  $("#ctx-note").textContent = bits.join(" ");
  updateSubmitLabel();
}

function setSource(src) {
  const d = decInfo();
  if (src === "sample" && !d.has_sample_cells) src = "h5ad";
  state.source = src;
  for (const r of document.querySelectorAll("input[name=source]")) {
    r.checked = r.value === src;
    if (r.value === "sample") r.disabled = !d.has_sample_cells;
  }
  $("#src-sample").hidden = src !== "sample";
  $("#src-h5ad").hidden = src !== "h5ad";
  if (src === "sample") fillCells();
  updateSubmitLabel();
}

function fillCells() {
  const c = sampleInfo();
  if (!c) return;
  $("#cell").innerHTML = c.cells
    .map((id, i) => `<option value="${i}">Cell ${i + 1} of ${c.cells.length} (${esc(id)})</option>`).join("");
}

function updateSubmitLabel() {
  const btn = $("#submit");
  if (state.source !== "h5ad" || !$("#group-by").value) {
    btn.textContent = "Queue prediction";
    btn.disabled = false;
    return;
  }
  const n = groupCount();
  // Saying "Queue prediction" when no group qualifies would promise a run the
  // server is about to refuse.
  btn.disabled = n === 0;
  btn.textContent = n === 0
    ? `No ${$("#group-by").value} group has that many cells`
    : n === 1 ? "Queue prediction" : `Queue ${n} predictions`;
}

/* How many runs the current group-by would create, counted from the obs values the
   summary already carries, so the button can say so before anything is submitted. */
function groupCount() {
  const col = $("#group-by").value;
  if (!col || !state.insp) return 1;
  const entry = state.insp.obs.find((c) => c.name === col);
  if (!entry?.values.length || entry.truncated) return 1;
  const min = +$("#min-cells").value || 1;
  // A where filter on another column can only shrink each group, so this is a ceiling.
  return entry.values.filter((v) => v.count >= min).length;
}

async function loadFiles() {
  const r = await api("/api/files");
  state.folders = r.data_dirs;
  renderFolders(r.missing_dirs);
  const opts = r.files
    .map((f) => `<option value="${esc(f.path)}">${esc(f.name)} · ${f.size_mb} MB</option>`).join("");
  $("#h5ad-file").innerHTML =
    `<option value="">${r.files.length ? "choose a file…" : "nothing found"}</option>` + opts;
  $("#h5ad-hint").textContent = !r.data_dirs.length
    ? "Add a folder above to list files, or type a full path below."
    : `${r.files.length} .h5ad file${r.files.length === 1 ? "" : "s"} found`
      + (r.truncated ? `, stopped at the ${r.limit}-file limit` : "")
      + (r.missing_dirs.length ? `. Missing: ${r.missing_dirs.join(", ")}` : "") + ".";
}

function renderFolders(missing = []) {
  const gone = new Set(missing);
  $("#folder-chips").innerHTML = (state.folders || []).map((d) =>
    `<li class="${gone.has(d) ? "warn" : ""}" title="${esc(d)}">${esc(shortPath(d))}`
    + `<button type="button" data-folder="${esc(d)}" aria-label="Remove ${esc(d)}">&times;</button></li>`).join("");
}

/* Folder paths are long and the sidebar is narrow; the tail identifies one. */
function shortPath(d) {
  const parts = d.split("/").filter(Boolean);
  if (parts.length <= 2) return d;
  return (d.startsWith("/Users/") ? "~/…/" : "…/") + parts.slice(-2).join("/");
}

async function addFolder() {
  const path = $("#folder-path").value.trim();
  if (!path) { formError("Type a folder path to add."); return; }
  const btn = $("#add-folder");
  btn.disabled = true;
  try {
    const r = await api("/api/folders", { method: "POST", body: JSON.stringify({ path }) });
    $("#folder-path").value = "";
    // An empty folder is not an error, but saying nothing would look like one.
    formError(r.n_h5ad
      ? `${r.added}: ${r.n_h5ad} .h5ad file${r.n_h5ad === 1 ? "" : "s"}.`
      : `${r.added} holds no .h5ad files.`, r.n_h5ad ? "ok" : "error");
    await loadFiles();
  } catch (e) {
    formError(e.message);
  } finally {
    btn.disabled = false;
  }
}

async function removeFolder(path) {
  try {
    await api(`/api/folders?path=${encodeURIComponent(path)}`, { method: "DELETE" });
    formError("");
    await loadFiles();
  } catch (e) {
    formError(e.message);
  }
}

const chosenPath = () => $("#h5ad-path").value.trim() || $("#h5ad-file").value;

async function doInspect() {
  const path = chosenPath();
  if (!path) { formError("Pick a file or type a path first."); return; }
  const btn = $("#inspect");
  btn.disabled = true; btn.textContent = "Reading…";
  try {
    const q = new URLSearchParams({ path });
    if ($("#gene-column").value) q.set("gene_column", $("#gene-column").value);
    if ($("#layer").value) q.set("layer", $("#layer").value);
    const d = await api(`/api/inspect?${q}`);
    if (d.path !== state.insp?.path) state.where = {};  // filters belong to one file
    state.insp = d;
    renderInsp();
    formError("");
  } catch (e) {
    state.insp = null;
    $("#insp").hidden = true;
    $("#h5ad-opts").hidden = true;
    formError(e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Inspect";
  }
}

function renderInsp() {
  const d = state.insp;
  if (!d) { $("#insp").hidden = true; $("#h5ad-opts").hidden = true; return; }
  const cov = d.coverage.find((c) => c.decoder === state.decoder);
  const lines = [`<b>${fmtNum(d.n_obs)}</b> cells × <b>${fmtNum(d.n_vars)}</b> genes`];
  lines.push(d.symbols
    ? `gene symbols from <code>${esc(d.symbols.source)}</code>: ${esc(d.symbols.examples.slice(0, 3).join(", "))}…`
    : `<span class="warn">${esc(d.symbol_error)}</span>`);
  if (cov) {
    lines.push(`<b>${(cov.fraction * 100).toFixed(1)}%</b> of the ${esc(state.decoder)} decoder's `
      + `${fmtNum(cov.total)} genes are present`
      + (cov.fraction < 0.5 ? ` <span class="warn">— low. Check the species and the symbol column.</span>` : ""));
  }
  $("#insp").innerHTML = lines.map((l) => `<div>${l}</div>`).join("")
    + (d.warnings.length ? `<ul class="warns">${d.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : "");
  $("#insp").hidden = false;

  // Any non-constant column can be filtered on, high-cardinality ones included: the
  // value is typed, with the most frequent offered as suggestions.
  const filterable = d.obs.filter((c) => c.n_unique > 1);
  $("#where-col").innerHTML = filterable.length
    ? filterable.map((c) => `<option value="${esc(c.name)}">${esc(c.name)} (${fmtNum(c.n_unique)})</option>`).join("")
    : `<option value="">every column holds a single value</option>`;
  // Grouping makes one run per level, so it needs the complete, short value list.
  const groupable = filterable.filter((c) => !c.truncated && c.n_unique <= 24);
  $("#group-by").innerHTML = `<option value="">nothing: a single baseline</option>`
    + groupable.map((c) => `<option value="${esc(c.name)}">${esc(c.name)} — ${c.n_unique} groups</option>`).join("");
  $("#gene-column").innerHTML = `<option value="">detected automatically</option>`
    + d.var_columns.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  $("#layer").innerHTML = `<option value="">X</option>`
    + d.layers.map((l) => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
  $("#gene-column").value = d.gene_column_used || "";
  $("#h5ad-opts").hidden = false;
  fillWhereValues();
  renderWhere();
}

function fillWhereValues() {
  const col = state.insp?.obs.find((c) => c.name === $("#where-col").value);
  $("#where-vals").innerHTML = (col?.values || [])
    .map((v) => `<option value="${esc(v.value)}" label="${fmtNum(v.count)} cells"></option>`).join("");
  const w = $("#where-val");
  w.value = "";
  w.placeholder = col && col.truncated
    ? `one of ${fmtNum(col.n_unique)} values`
    : "value";
}

function renderWhere() {
  $("#where-chips").innerHTML = Object.entries(state.where).map(([k, v]) =>
    `<li>${esc(k)}=${esc(v)}<button type="button" data-w="${esc(k)}" aria-label="Remove ${esc(k)}">&times;</button></li>`).join("");
  $("#min-cells-wrap").hidden = !$("#group-by").value;
  updateSubmitLabel();
}

function renderChips() {
  $("#gene-chips").innerHTML = state.genes.map((g) =>
    `<li>${g}<button type="button" data-g="${g}" aria-label="Remove ${g}">&times;</button></li>`).join("");
}

function addGene() {
  const g = $("#gene-input").value.trim().toUpperCase();
  if (!g) return;
  if (!state.kgSet.has(g)) {
    formError(`${g} has no knowledge-graph entry, so the model cannot take it as a perturbation.`);
    return;
  }
  if (!state.genes.includes(g)) state.genes.push(g);
  $("#gene-input").value = "";
  formError("");
  renderChips();
}

async function lookupSmiles() {
  const name = $("#form-drug [name=drug_name]").value.trim();
  if (!name) { formError("Type a drug name first."); return; }
  const btn = $("#lookup");
  btn.disabled = true; btn.textContent = "Looking up…";
  try {
    const r = await api(`/api/smiles?name=${encodeURIComponent(name)}`);
    $("#form-drug [name=smiles]").value = r.smiles;
    formError("");
  } catch (e) {
    formError(e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Look up SMILES";
  }
}

async function submit() {
  const body = {
    dataset: state.decoder,
    kind: state.kind,
    source: state.source,
    max_new_tokens: +$("#max-tokens").value,
    label: $("#label").value,
  };
  if (state.kind === "drug") {
    const f = $("#form-drug");
    if (!f.reportValidity()) return;
    Object.assign(body, {
      drug_name: f.drug_name.value, smiles: f.smiles.value,
      concentration: +f.concentration.value, unit: f.unit.value,
    });
  } else {
    if ($("#gene-input").value.trim()) addGene();
    if (!state.genes.length) { formError("Add at least one gene."); return; }
    body.genes = state.genes;
  }
  if (state.source === "sample") {
    body.cell_idx = +$("#cell").value;
  } else {
    const path = chosenPath();
    if (!path) { formError("Pick an .h5ad file, or type a path."); return; }
    Object.assign(body, {
      h5ad: path,
      where: state.where,
      group_by: $("#group-by").value,
      min_cells: +$("#min-cells").value || 10,
      gene_column: $("#gene-column").value,
      layer: $("#layer").value,
      target_sum: $("#target-sum").value ? +$("#target-sum").value : null,
    });
  }
  $("#submit").disabled = true;
  try {
    const created = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
    $("#label").value = "";
    formError(created.length > 1 ? `Queued ${created.length} runs, one per ${body.group_by}.` : "", "ok");
    await refreshRuns();
    select(created[0].id);
  } catch (e) {
    formError(e.message);
  } finally {
    $("#submit").disabled = false;
    updateSubmitLabel();
  }
}

/* ---------- runs list ---------- */

const STATUS_TEXT = { queued: "Queued", running: "Running", done: "Done", failed: "Failed", cancelled: "Cancelled" };

async function refreshRuns() {
  state.runs = await api("/api/jobs");
  $("#runs-empty").hidden = state.runs.length > 0;
  $("#runs").innerHTML = state.runs.map((j) => `
    <li><button data-id="${j.id}" aria-current="${j.id === state.selected}">
      <span class="name">${esc(j.label)}</span>
      <span class="status ${j.status}">${j.status === "running" ? `${Math.round((100 * j.tokens) / j.max_new_tokens)}%` : STATUS_TEXT[j.status]}</span>
      <span class="when">${esc(j.dataset)} · ${esc(baselineText(j))} · ${fmtWhen(j.created)}</span>
    </button></li>`).join("");
  if (state.selected) updateDetail();
}

const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));

/* ---------- run detail ---------- */

function select(id) {
  state.selected = id;
  history.replaceState(null, "", `#${id}`);
  const main = $("#detail");
  main.replaceChildren($("#tpl-detail").content.cloneNode(true));
  const f = (name) => main.querySelector(`[data-f="${name}"]`);
  state.view = { id, f, main, rendered: false, sort: { up: ["rank", 1], down: ["rank", 1] }, focus: null };
  main.querySelector('[data-a="cancel"]').onclick = async () => {
    await api(`/api/jobs/${id}/cancel`, { method: "POST" }).catch((e) => alert(e.message));
    refreshRuns();
  };
  for (const b of document.querySelectorAll("#runs button")) b.setAttribute("aria-current", b.dataset.id === id);
  updateDetail();
}

function updateDetail() {
  const v = state.view, job = state.runs.find((j) => j.id === v?.id);
  if (!job) return;
  const { f, main } = v;
  f("label").textContent = job.label;
  const parts = [`${KIND_LABEL[job.kind] ?? job.kind} · ${job.dataset} decoder · ${baselineText(job)}`];
  if (job.source === "h5ad" && job.n_cells) {
    parts.push(`${fmtNum(job.n_cells)} cells pooled`
      + (job.coverage != null ? `, ${(job.coverage * 100).toFixed(1)}% of the decoder's genes present` : "")
      + (job.target_sum != null ? `, normalised to ${fmtNum(Math.round(job.target_sum))}` : ""));
  }
  parts.push(`token limit ${fmtNum(job.max_new_tokens)}`, fmtWhen(job.created));
  f("meta").textContent = parts.join(" · ");
  f("ptext").textContent = job.perturbation_text;
  main.querySelector('[data-a="cancel"]').hidden = !["queued", "running"].includes(job.status);
  f("error").textContent = job.status === "failed" ? job.error : job.status === "cancelled" ? "Cancelled." : "";

  const prog = f("progress");
  prog.hidden = !["queued", "running"].includes(job.status);
  if (job.status === "queued") {
    const ahead = state.runs.filter((j) => (j.status === "running" || j.status === "queued") && j.created < job.created).length;
    prog.querySelector(".fill").style.width = "0";
    f("progress-text").textContent = ahead ? `Waiting: ${ahead} run${ahead > 1 ? "s" : ""} ahead in the queue.` : "Starting…";
  } else if (job.status === "running") {
    const rate = job.gen_seconds > 5 ? job.tokens / job.gen_seconds : null;
    prog.querySelector(".fill").style.width = `${(100 * job.tokens) / job.max_new_tokens}%`;
    f("progress-text").textContent = job.tokens === 0
      ? "Reading the prompt (about 6 s)…"
      : `${fmtNum(job.tokens)} of up to ${fmtNum(job.max_new_tokens)} tokens · ${fmtDur(job.gen_seconds)}`
        + (rate ? ` · ${rate.toFixed(1)} tok/s · at most ${fmtDur((job.max_new_tokens - job.tokens) / rate)} left (the model may stop sooner)` : "");
  }

  if (job.status === "done" && !v.rendered) {
    v.rendered = true;
    renderResult(job);
  } else if (v.res) {
    setupCompare(job);
  }
}

async function renderResult(job) {
  const v = state.view, { f, main } = v;
  const res = state.results[job.id] ||= await api(`/api/jobs/${job.id}/result`);
  if (state.view !== v) return;
  for (const [a, kind] of [["csv", "csv"], ["txt", "txt"]]) {
    const el = main.querySelector(`[data-a="${a}"]`);
    el.href = `/api/jobs/${job.id}/download/${kind}`; el.hidden = false;
  }
  const dur = job.finished - job.started;
  f("stats").hidden = false;
  f("stats").innerHTML = [
    ["Genes called up", fmtNum(res.up.length)],
    ["Genes called down", fmtNum(res.down.length)],
    ["Tokens", fmtNum(job.tokens) + (job.tokens >= job.max_new_tokens ? " (hit limit)" : "")],
    ["Run time", fmtDur(dur)],
  ].map(([k, val]) => `<div><dt>${k}</dt><dd>${val}</dd></div>`).join("");

  v.res = res;
  v.idx = new Map(res.genes.map((g, i) => [g, i]));
  f("results").hidden = false;
  f("tables").hidden = false;
  f("n-up").textContent = fmtNum(res.up.length);
  f("n-down").textContent = fmtNum(res.down.length);
  v.ma = new Scatter(f("ma"), f("ma").nextElementSibling);
  f("topn").onchange = drawMA;
  drawMA();
  for (const dir of ["up", "down"]) {
    main.querySelector(`[data-filter="${dir}"]`).oninput = () => renderTable(dir);
    renderTable(dir);
  }
  setupCompare(job);
}

function drawMA() {
  const v = state.view, res = v.res, n = +v.f("topn").value;
  const cat = new Uint8Array(res.genes.length), order = [];
  res.up.slice(0, n).forEach((r) => { const i = v.idx.get(r.gene); cat[i] = 1; order.push(i); });
  res.down.slice(0, n).forEach((r) => { const i = v.idx.get(r.gene); cat[i] = 2; order.push(i); });
  const ymax = Math.max(0.05, ...res.lfc.map(Math.abs)) * 1.08;
  const callOf = new Map([...res.up.map((r) => [r.gene, `up, model rank ${r.rank}`]), ...res.down.map((r) => [r.gene, `down, model rank ${r.rank}`])]);
  v.ma.set({
    x: res.control, y: res.lfc, cat, order, names: res.genes,
    xr: [0, Math.max(...res.control) * 1.04], yr: [-ymax, ymax], zeroY: true,
    xLabel: "Control expression (log1p)", yLabel: "Predicted log-fold change",
    labels: res.up.slice(0, 8).flatMap((r, k) => [r, res.down[k]]).filter(Boolean).map((r) => v.idx.get(r.gene)),
    focus: v.focus,
    tipText: (i) => `<b>${res.genes[i]}</b>LFC ${res.lfc[i].toFixed(3)} · control ${res.control[i].toFixed(2)}<br>${callOf.get(res.genes[i]) ?? "not called by the model"}`,
  });
}

function renderTable(dir) {
  const v = state.view, rows = v.res[dir], [key, sign] = v.sort[dir];
  const q = v.main.querySelector(`[data-filter="${dir}"]`).value.trim().toUpperCase();
  const shown = rows.filter((r) => !q || r.gene.includes(q))
    .sort((a, b) => (key === "gene" ? a.gene.localeCompare(b.gene) : a[key] - b[key]) * sign);
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.lfc)), 1e-6);
  const arrow = (k) => (k === key ? (sign > 0 ? " ↑" : " ↓") : "");
  const t = v.main.querySelector(`[data-t="${dir}"]`);
  t.innerHTML = `<thead><tr><th data-k="rank" class="num">Rank${arrow("rank")}</th><th data-k="gene">Gene${arrow("gene")}</th><th data-k="lfc" class="num">Predicted LFC${arrow("lfc")}</th></tr></thead><tbody>`
    + shown.slice(0, 500).map((r) => `<tr data-g="${r.gene}"><td class="num">${r.rank}</td><td class="gene">${r.gene}</td><td class="num">${r.lfc.toFixed(3)}<span class="bar" style="width:${(40 * Math.abs(r.lfc)) / maxAbs}px;background:var(--${r.lfc >= 0 ? "up" : "down"})"></span></td></tr>`).join("")
    + (shown.length > 500 ? `<tr><td colspan="3" class="meta">${fmtNum(shown.length - 500)} more: filter or download the CSV.</td></tr>` : "")
    + "</tbody>";
  t.querySelectorAll("th").forEach((th) => (th.onclick = () => {
    const k = th.dataset.k;
    v.sort[dir] = [k, k === key ? -sign : k === "lfc" && dir === "up" ? -1 : 1];
    renderTable(dir);
  }));
  t.querySelectorAll("tbody tr[data-g]").forEach((tr) => (tr.onclick = () => {
    v.focus = v.focus === v.idx.get(tr.dataset.g) ? null : v.idx.get(tr.dataset.g);
    drawMA();
    v.f("ma").scrollIntoView({ behavior: "smooth", block: "center" });
  }));
}

/* ---------- comparison ---------- */

function setupCompare(job) {
  const v = state.view, sel = v.f("compare-with");
  const others = state.runs.filter((j) => j.status === "done" && j.dataset === job.dataset && j.id !== job.id);
  const key = others.map((j) => j.id).join();
  if (key === v.cmpKey) return; // called on every poll; rebuild only when the set of finished runs changes
  v.cmpKey = key;
  v.f("compare").hidden = false;
  if (!others.length) {
    sel.disabled = true;
    v.f("cmp-caption").textContent = `No other finished run on the ${job.dataset} decoder yet. Queue a second perturbation to compare.`;
    return;
  }
  const current = sel.value;
  sel.disabled = false;
  v.f("cmp-caption").textContent = current ? v.f("cmp-caption").textContent : "";
  sel.innerHTML = `<option value="">Choose a finished run on the same decoder…</option>`
    + others.map((j) => `<option value="${j.id}">${esc(j.label)}`
        + `${baselineKey(j) === baselineKey(job) ? "" : ` — ${esc(baselineText(j))}`}`
        + ` (${fmtWhen(j.created)})</option>`).join("");
  sel.value = current;
  sel.onchange = () => drawCompare(job, sel.value);
}

async function drawCompare(job, otherId) {
  const v = state.view;
  v.f("cmp-wrap").hidden = !otherId;
  if (!otherId) { v.f("cmp-caption").textContent = ""; return; }
  const other = state.runs.find((j) => j.id === otherId);
  const b = state.results[otherId] ||= await api(`/api/jobs/${otherId}/result`);
  if (state.view !== v) return;
  const a = v.res;
  const n = a.lfc.length;
  const upA = new Set(a.up.slice(0, 50).map((r) => r.gene)), downA = new Set(a.down.slice(0, 50).map((r) => r.gene));
  const cat = new Uint8Array(n), order = [];
  a.genes.forEach((g, i) => { if (upA.has(g)) { cat[i] = 1; order.push(i); } else if (downA.has(g)) { cat[i] = 2; order.push(i); } });
  const m = Math.max(0.05, ...a.lfc.map(Math.abs), ...b.lfc.map(Math.abs)) * 1.08;
  if (!v.cmp) v.cmp = new Scatter(v.f("cmp"), v.f("cmp").nextElementSibling);
  v.cmp.set({
    x: a.lfc, y: b.lfc, cat, order, names: a.genes, xr: [-m, m], yr: [-m, m], zeroY: true, diag: true,
    xLabel: `LFC: ${job.label}`, yLabel: `LFC: ${other.label}`, labels: [], focus: null,
    tipText: (i) => `<b>${a.genes[i]}</b>${esc(job.label)}: ${a.lfc[i].toFixed(3)}<br>${esc(other.label)}: ${b.lfc[i].toFixed(3)}`,
  });
  const sameCell = baselineKey(job) === baselineKey(other);
  v.f("cmp-caption").textContent = `Pearson r of predicted LFC across all ${fmtNum(n)} genes: ${pearson(a.lfc, b.lfc).toFixed(2)}`
    + (sameCell
        ? `, partly because both runs start from the same baseline and the same dataset-wide mean shift (the grey line along the diagonal)`
        : `. These two runs use different baselines, so some of the difference is the starting cells, not the perturbation`)
    + `. On the part the model predicts beyond that mean shift: r = ${pearson(a.residual, b.residual).toFixed(2)}. `
    + `Coloured dots are this run's top 50 calls in each direction. `
    + `Each run is one sample from the model (temperature 0.7). Measured on this setup, re-running one `
    + `identical input gave residual r = 0.30 and shared 36 of its top 50 upregulated genes, so treat that `
    + `as the ceiling rather than a floor.`;
}

function pearson(x, y) {
  const n = x.length;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
  mx /= n; my /= n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { const dx = x[i] - mx, dy = y[i] - my; sxy += dx * dy; sxx += dx * dx; syy += dy * dy; }
  return sxy / Math.sqrt(sxx * syy);
}

/* ---------- startup ---------- */

async function init() {
  state.options = await api("/api/options");
  state.kgSet = new Set(state.options.kg_genes);
  $("#device").textContent = state.options.device.startsWith("mps") ? "the Mac GPU" : state.options.device;
  $("#kg-genes").innerHTML = state.options.kg_genes.map((g) => `<option value="${g}">`).join("");
  $("#decoder").innerHTML = state.options.decoders
    .map((d) => `<option value="${d.name}">${d.name}${d.has_sample_cells ? " \u2014 sample cells included" : ""}</option>`)
    .join("");
  document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => setKind(b.dataset.kind)));
  $("#decoder").onchange = () => setDecoder($("#decoder").value);
  for (const r of document.querySelectorAll("input[name=source]")) r.onchange = () => setSource(r.value);
  $("#inspect").onclick = doInspect;
  $("#add-folder").onclick = addFolder;
  $("#folder-path").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); addFolder(); } };
  $("#folder-chips").onclick = (e) => {
    if (e.target.dataset.folder) removeFolder(e.target.dataset.folder);
  };
  $("#h5ad-file").onchange = () => { $("#h5ad-path").value = ""; if ($("#h5ad-file").value) doInspect(); };
  $("#h5ad-path").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); doInspect(); } };
  $("#where-col").onchange = fillWhereValues;
  const addWhere = () => {
    const col = $("#where-col").value, val = $("#where-val").value.trim();
    if (!col) return;
    if (!val) { formError("Type the value to keep, or pick one of the suggestions."); return; }
    const known = state.insp?.obs.find((c) => c.name === col);
    // A typo here surfaces as "no cells match" only once the run starts, so catch it now.
    if (known && !known.truncated && !known.values.some((v) => v.value === val)) {
      formError(`${col} has no value ${val}. It holds: `
        + known.values.slice(0, 6).map((v) => v.value).join(", ")
        + (known.n_unique > 6 ? "…" : ""));
      return;
    }
    state.where = { ...state.where, [col]: val };
    $("#where-val").value = "";
    formError("");
    renderWhere();
  };
  $("#add-where").onclick = addWhere;
  $("#where-val").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); addWhere(); } };
  $("#where-chips").onclick = (e) => {
    const k = e.target.dataset.w;
    if (!k) return;
    const { [k]: _gone, ...rest } = state.where;
    state.where = rest;
    renderWhere();
  };
  $("#group-by").onchange = renderWhere;
  $("#min-cells").oninput = updateSubmitLabel;
  // These change how the file is read, so the summary has to be rebuilt.
  $("#gene-column").onchange = doInspect;
  $("#layer").onchange = doInspect;
  $("#lookup").onclick = lookupSmiles;
  $("#add-gene").onclick = addGene;
  $("#gene-input").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); addGene(); } };
  $("#gene-chips").onclick = (e) => {
    if (e.target.dataset.g) { state.genes = state.genes.filter((g) => g !== e.target.dataset.g); renderChips(); }
  };
  $("#random-cell").onclick = () => ($("#cell").value = Math.floor(Math.random() * sampleInfo().cells.length));
  $("#submit").onclick = submit;
  $("#form-drug").onsubmit = (e) => { e.preventDefault(); submit(); };
  $("#runs").onclick = (e) => { const b = e.target.closest("button[data-id]"); if (b) select(b.dataset.id); };
  window.matchMedia("(prefers-color-scheme: dark)").onchange = () => { state.view?.ma?.draw(); state.view?.cmp?.draw(); };
  setDecoder("tahoe");
  setKind("drug");
  setSource("sample");
  await loadFiles().catch((e) => ($("#h5ad-hint").textContent = `Could not list files: ${e.message}`));
  await refreshRuns();
  const fromHash = location.hash.slice(1);
  if (state.runs.some((j) => j.id === fromHash)) select(fromHash);
  setInterval(() => refreshRuns()
    .then(() => ($("#conn").hidden = true))
    .catch(() => ($("#conn").hidden = false)), 2000);
}

init().catch((e) => {
  // Report the cause, don't bury it. This used to blame the server for every
  // failure, so a plain bug in this file read as "uvicorn is down".
  console.error("CellGemma UI failed to start:", e);
  const network = e instanceof TypeError || /Failed to fetch|NetworkError|HTTP \d/.test(e.message);
  $("#detail").innerHTML = `<div class="placeholder"><p class="error">`
    + (network
        ? `Could not reach the CellGemma server: ${esc(e.message)}. Is uvicorn still running?`
        : `The page failed to start: ${esc(e.message)}. See the browser console.`)
    + `</p></div>`;
});
