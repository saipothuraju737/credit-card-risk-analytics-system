/* Shared helpers: API client, formatting, chart defaults, form builder. No inline handlers (CSP-friendly). */
const App = (() => {
  const NAVY = "#0f1f3d", BLUE = "#1f5fd1", SKY = "#8fb3ee", GREY = "#b9c3d6";
  const RISK_COLORS = {Low: "#1b7f5c", Medium: "#d79a2b", High: "#c0392b"};
  Chart.defaults.font.family = '"IBM Plex Sans", system-ui, sans-serif';
  Chart.defaults.color = "#2b3a55";
  Chart.defaults.plugins.legend.labels.boxWidth = 12;

  async function api(path, opts = {}) {
    let res, body;
    const token = document.querySelector('meta[name="csrf-token"]');
    if (token) opts.headers = Object.assign({"X-CSRF-Token": token.content}, opts.headers || {});
    try { res = await fetch(path, opts); } catch (e) { throw {message: "Could not reach the server. Is it running?", status: 0}; }
    try { body = await res.json(); } catch (e) { throw {message: "Unexpected server response.", status: res.status}; }
    if (!res.ok || body.status !== "ok") {
      const er = body.error || {}; throw {message: er.message || "Request failed.", code: er.code, details: er.details, status: res.status};
    }
    return body.data;
  }
  const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
  const num = (x, d = 0) => Number(x).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d});
  const f3 = x => Number(x).toFixed(3);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

  const charts = {};
  function chart(id, config) {
    if (charts[id]) charts[id].destroy();
    const el = document.getElementById(id);
    const st = el.parentElement.querySelector(".chart-state"); if (st) st.remove();
    config.options = Object.assign({responsive: true, maintainAspectRatio: false}, config.options || {});
    charts[id] = new Chart(el, config);
    return charts[id];
  }
  function chartError(id, msg) {
    const box = document.getElementById(id).parentElement;
    let st = box.querySelector(".chart-state");
    if (!st) { st = document.createElement("div"); st.className = "chart-state"; box.appendChild(st); }
    st.textContent = msg;
  }
  const loadingStates = () => document.querySelectorAll(".chart-box").forEach(b => {
    if (!b.querySelector(".chart-state")) { const d = document.createElement("div"); d.className = "chart-state"; d.textContent = "Loading…"; b.appendChild(d); }
  });

  function banner(msg) { const b = document.getElementById("model-banner"); if (b) { b.textContent = msg; b.classList.remove("d-none"); } }
  async function checkModel() {
    try { const h = await api("/api/health"); if (!h.model_available) banner(h.message || "No trained model found. Run `python -m ml.train_model`."); return h; }
    catch (e) { banner(e.message); }
  }
  function alertBox(el, msg, kind = "danger") { el.className = `alert alert-${kind}`; el.textContent = msg; el.classList.remove("d-none"); el.setAttribute("role", "alert"); }

  /* Build form controls from /api/schema so the UI always matches the model's real inputs. */
  const GROUPS = [
    ["Customer profile", f => ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"].includes(f)],
    ["Repayment status (-2 … 9)", f => f.startsWith("PAY_") && !f.startsWith("PAY_AMT")],
    ["Bill statement amounts (NT$)", f => f.startsWith("BILL_AMT")],
    ["Payment amounts (NT$)", f => f.startsWith("PAY_AMT")],
  ];
  function buildForm(container, schema) {
    container.innerHTML = "";
    GROUPS.forEach(([title, test]) => {
      const fs = document.createElement("fieldset"); fs.className = "group";
      fs.innerHTML = `<legend>${esc(title)}</legend><div class="row g-3 mb-2"></div>`;
      const row = fs.querySelector(".row");
      schema.filter(s => test(s.name)).forEach(s => {
        const col = document.createElement("div"); col.className = "col-md-6 col-lg-4";
        const id = "f_" + s.name;
        let control;
        if (s.kind === "categorical") {
          control = `<select class="form-select" id="${id}" name="${s.name}" required><option value="">Select…</option>` +
            Object.entries(s.choices).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("") + `</select>`;
        } else {
          control = `<input class="form-control" id="${id}" name="${s.name}" type="number" inputmode="decimal" required min="${s.min}" max="${s.max}" step="${s.integer ? 1 : "any"}">`;
        }
        const hint = s.kind === "numeric" && s.observed_min !== undefined ? ` Observed in training data: ${num(s.observed_min)} to ${num(s.observed_max)}.` : "";
        col.innerHTML = `<label class="form-label" for="${id}">${esc(s.label)}</label>${control}
          <div class="form-text" id="${id}_h">${esc(s.description)}${hint}</div><div class="invalid-feedback" id="${id}_e"></div>`;
        row.appendChild(col);
      });
      container.appendChild(fs);
    });
  }
  function fillTypical(form, schema) {
    schema.forEach(s => { const el = form.elements[s.name]; if (el && s.typical !== undefined) el.value = s.typical; });
  }
  function readForm(form, schema) {
    const out = {};
    schema.forEach(s => { const v = form.elements[s.name].value; out[s.name] = v === "" ? null : Number(v); });
    return out;
  }
  function showFieldErrors(form, details) {
    form.querySelectorAll(".is-invalid").forEach(e => e.classList.remove("is-invalid"));
    Object.entries(details || {}).forEach(([f, m]) => {
      const el = form.elements[f]; if (!el) return;
      el.classList.add("is-invalid"); const e = document.getElementById(`f_${f}_e`); if (e) e.textContent = m;
    });
    const first = form.querySelector(".is-invalid"); if (first) first.focus();
  }
  function contributionRows(items, units) {
    const max = Math.max(...items.map(i => Math.abs(i.contribution)), 1e-9);
    return items.map(i => {
      const w = (Math.abs(i.contribution) / max) * 50;
      const bar = i.contribution > 0 ? `<div class="contrib-bar up" style="width:${w}%"></div>` : `<div class="contrib-bar down" style="width:${w}%"></div>`;
      const val = typeof i.value === "number" ? num(i.value, Number.isInteger(i.value) ? 0 : 2) : esc(i.value);
      return `<div class="contrib-row" title="${esc(i.direction)}"><span>${esc(i.label)} <span class="text-muted">= ${val}</span></span>
        <span class="contrib-track" role="img" aria-label="${esc(i.label)} ${esc(i.direction)}">${bar}</span>
        <span class="table-num">${i.contribution > 0 ? "+" : ""}${i.contribution.toFixed(3)}</span></div>`;
    }).join("");
  }
  document.addEventListener("DOMContentLoaded", () => { loadingStates(); if (!document.body.dataset.skipHealth) checkModel(); });
  return {api, pct, num, f3, esc, chart, chartError, banner, alertBox, buildForm, fillTypical, readForm, showFieldErrors, contributionRows, NAVY, BLUE, SKY, GREY, RISK_COLORS};
})();
