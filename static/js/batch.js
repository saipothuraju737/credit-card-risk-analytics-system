(async () => {
  const $ = id => document.getElementById(id);
  const input = $("file"), run = $("run"), msg = $("msg"), drop = $("drop");
  let results = [], model = null;
  App.api("/api/schema").then(s => $("cols").innerHTML = s.features.map(f => `<span class="code">${f.name}</span>`).join(" ")).catch(e => $("cols").textContent = e.message);
  const setFile = f => { $("fname").textContent = f ? `${f.name} (${(f.size / 1024).toFixed(1)} KB)` : ""; run.disabled = !f; };
  input.addEventListener("change", () => setFile(input.files[0]));
  ["dragover", "dragenter"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", ev => { if (ev.dataTransfer.files[0]) { input.files = ev.dataTransfer.files; setFile(input.files[0]); } });
  run.addEventListener("click", async () => {
    const f = input.files[0]; msg.classList.add("d-none");
    if (!f) return;
    if (!f.name.toLowerCase().endsWith(".csv")) return App.alertBox(msg, "Please choose a .csv file.");
    const fd = new FormData(); fd.append("file", f);
    $("spin").classList.remove("d-none"); run.disabled = true;
    try { show(await App.api("/api/predict/batch", {method: "POST", body: fd})); }
    catch (e) {
      let t = e.message;
      if (e.details && e.details.missing_columns) t += " Missing: " + e.details.missing_columns.join(", ") + ".";
      if (e.details && e.details.errors) t += " First problem: row " + e.details.errors[0].row + ", " + e.details.errors[0].field + " — " + e.details.errors[0].message + ".";
      App.alertBox(msg, t); $("out").classList.add("d-none");
    } finally { $("spin").classList.add("d-none"); run.disabled = false; }
  });
  function show(d) {
    const s = d.summary; results = d.results; model = d.model; $("out").classList.remove("d-none");
    const k = (v, l) => `<div class="col-6 col-md-3"><div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div></div>`;
    $("sum").innerHTML = k(App.num(s.rows_predicted), "Rows predicted") + k(App.num(s.rows_rejected), "Rows rejected") + k(App.num(s.predicted_default), "Predicted default") + k(App.pct(s.mean_probability), "Mean probability");
    if (s.target_column_ignored) App.alertBox(msg, "A target column was found in the file and was ignored; it was not used for prediction.", "info");
    App.chart("c-r", {type: "bar", data: {labels: ["Low", "Medium", "High"], datasets: [{label: "Rows", data: ["Low", "Medium", "High"].map(r => s.risk_counts[r]), backgroundColor: ["Low", "Medium", "High"].map(r => App.RISK_COLORS[r])}]}, options: {plugins: {legend: {display: false}}}});
    App.chart("c-p", {type: "bar", data: {labels: s.probability_histogram.map((_, i) => `${i * 10}–${i * 10 + 10}%`), datasets: [{label: "Rows", data: s.probability_histogram, backgroundColor: App.BLUE}]}, options: {plugins: {legend: {display: false}}, scales: {x: {title: {display: true, text: "Estimated probability of default"}}}}});
    $("errs").innerHTML = d.total_errors ? `<p class="small text-muted">${d.total_errors} problem(s); showing up to 200.</p><table class="table table-sm"><thead><tr><th>Row</th><th>Field</th><th>Problem</th></tr></thead><tbody>${d.errors.map(e => `<tr><td>${e.row}</td><td class="code">${App.esc(e.field)}</td><td>${App.esc(e.message)}</td></tr>`).join("")}</tbody></table>` : `<p class="text-muted mb-0">None. Every row passed validation.</p>`;
    const cols = Object.keys(results[0]);
    $("prev").innerHTML = `<table class="table table-sm"><thead><tr>${cols.map(c => `<th>${App.esc(c)}</th>`).join("")}</tr></thead><tbody>${results.slice(0, 50).map(r => `<tr>${cols.map(c => `<td>${c === "risk_category" ? `<span class="risk-pill risk-${r[c]}">${r[c]}</span>` : App.esc(r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }
  $("dl").addEventListener("click", () => {
    const cols = Object.keys(results[0]);
    const q = v => { v = String(v); return /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v; };
    const csv = [cols.join(",")].concat(results.map(r => cols.map(c => q(r[c])).join(","))).join("\n");
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
    a.download = `predictions_${model.version}.csv`; a.click(); URL.revokeObjectURL(a.href);
  });
})();
