(async () => {
  const {api, pct, num, f3, esc, chart, NAVY, BLUE, SKY, GREY} = App;
  const PAL = [NAVY, BLUE, "#6c8fd1", "#2e8b7a", "#c0792b", "#8a5fb3", "#7a8699"];
  let d;
  try { d = await api("/api/models"); } catch (e) { App.alertBox(document.getElementById("err"), e.message); ["c-roc", "c-pr", "c-cv", "c-time", "c-thr", "c-cal"].forEach(i => App.chartError(i, "Unavailable")); return; }
  const sel = d.selected, sm = d.selected_metrics_at_threshold, th = d.threshold;
  document.getElementById("selected").innerHTML = `<div class="row g-3"><div class="col-lg-7"><h3 class="h5">${esc(sel.name)} <span class="small text-muted">v${esc(sel.version)}</span></h3><p>${esc(sel.reason)}</p>
    <p class="small text-muted mb-0">Trained ${esc(sel.trained_at)} on ${num(d.split.n_train)} customers; evaluated on ${num(d.split.n_test)} held-out customers (seed ${d.split.random_seed}). Dataset SHA-256 ${esc(d.dataset.sha256.slice(0, 12))}…</p></div>
    <div class="col-lg-5"><dl class="row small mb-0"><dt class="col-7 fw-normal text-muted">Decision threshold</dt><dd class="col-5 text-end">${th.value.toFixed(2)}</dd>
    <dt class="col-7 fw-normal text-muted">Recall at threshold</dt><dd class="col-5 text-end">${pct(sm.recall)}</dd><dt class="col-7 fw-normal text-muted">Precision at threshold</dt><dd class="col-5 text-end">${pct(sm.precision)}</dd>
    <dt class="col-7 fw-normal text-muted">F1 at threshold</dt><dd class="col-5 text-end">${f3(sm.f1)}</dd><dt class="col-7 fw-normal text-muted">ROC-AUC</dt><dd class="col-5 text-end">${f3(sm.roc_auc)}</dd>
    <dt class="col-7 fw-normal text-muted">Average precision</dt><dd class="col-5 text-end">${f3(sm.average_precision)}</dd><dt class="col-7 fw-normal text-muted">Brier score</dt><dd class="col-5 text-end">${f3(sm.brier_score)}</dd></dl></div></div>`;
  const M = d.models;
  document.querySelector("#tbl tbody").innerHTML = M.map(m => `<tr class="${m.selected ? "selected-row" : ""}"><td>${esc(m.name)}${m.selected ? ' <span class="section-tag">deployed</span>' : ""}${m.supports_probability ? "" : ' <span class="small text-muted">(no probabilities)</span>'}</td>
    <td class="table-num">${f3(m.accuracy)}</td><td class="table-num">${f3(m.precision)}</td><td class="table-num">${f3(m.recall)}</td><td class="table-num">${f3(m.f1)}</td><td class="table-num">${f3(m.roc_auc)}</td>
    <td class="table-num">${f3(m.cv_roc_auc.mean)} ±${m.cv_roc_auc.std.toFixed(3)}</td><td class="table-num">${m.train_seconds.toFixed(1)}</td></tr>`).join("");
  const curve = (id, key, xk, yk, xt, yt) => chart(id, {type: "line", data: {datasets: M.map((m, i) => ({label: m.name, data: m[key][xk].map((x, j) => ({x, y: m[key][yk][j]})), borderColor: PAL[i % PAL.length], backgroundColor: PAL[i % PAL.length], borderWidth: m.selected ? 3 : 1.5, pointRadius: 0, tension: 0}))},
    options: {parsing: false, scales: {x: {type: "linear", min: 0, max: 1, title: {display: true, text: xt}}, y: {min: 0, max: 1, title: {display: true, text: yt}}}, plugins: {legend: {position: "bottom", labels: {font: {size: 10}}}}}});
  curve("c-roc", "roc_curve", "fpr", "tpr", "False-positive rate", "True-positive rate");
  curve("c-pr", "pr_curve", "recall", "precision", "Recall", "Precision");
  const short = n => n.replace(" (balanced weights)", " (bal.)").replace("Support Vector Machine (RBF)", "SVM (RBF)");
  chart("c-cv", {type: "bar", data: {labels: M.map(m => short(m.name)), datasets: [{label: "CV ROC-AUC", data: M.map(m => m.cv_roc_auc.mean), backgroundColor: M.map(m => m.selected ? NAVY : SKY)}]}, options: {indexAxis: "y", scales: {x: {min: 0.6, max: 0.85}}, plugins: {legend: {display: false}, tooltip: {callbacks: {afterLabel: c => `± ${M[c.dataIndex].cv_roc_auc.std.toFixed(3)} over ${M[c.dataIndex].cv_folds} folds`}}}}});
  chart("c-time", {type: "bar", data: {labels: M.map(m => short(m.name)), datasets: [{label: "Fit time (s)", data: M.map(m => m.train_seconds), backgroundColor: BLUE}]}, options: {indexAxis: "y", plugins: {legend: {display: false}}, scales: {x: {title: {display: true, text: "seconds (full training split)"}}}}});
  document.getElementById("cms").innerHTML = M.map(m => { const c = m.confusion_matrix; return `<div class="col-md-6 col-xl-4"><h3 class="h6">${esc(m.name)}</h3><div class="cm"><div class="h"></div><div class="h">Pred. no default</div><div class="h">Pred. default</div>
    <div class="h">Actual no default</div><div class="good"><b>${num(c.tn)}</b>true neg.</div><div class="bad"><b>${num(c.fp)}</b>false pos.</div>
    <div class="h">Actual default</div><div class="bad"><b>${num(c.fn)}</b>false neg.</div><div class="good"><b>${num(c.tp)}</b>true pos.</div></div></div>`; }).join("");
  const cv = th.curve;
  chart("c-thr", {type: "line", data: {labels: cv.map(r => r.threshold.toFixed(2)), datasets: [
    {label: "Recall", data: cv.map(r => r.recall), borderColor: BLUE, pointRadius: 0, yAxisID: "y"}, {label: "Precision", data: cv.map(r => r.precision), borderColor: GREY, pointRadius: 0, yAxisID: "y"},
    {label: "Expected cost per customer", data: cv.map(r => r.cost_per_customer), borderColor: NAVY, borderDash: [5, 4], pointRadius: 0, yAxisID: "y1"}]},
    options: {scales: {x: {title: {display: true, text: "Threshold"}, ticks: {maxTicksLimit: 12}}, y: {min: 0, max: 1}, y1: {position: "right", grid: {drawOnChartArea: false}, title: {display: true, text: "Cost"}}}, plugins: {legend: {position: "bottom"}}}});
  document.getElementById("thr-note").textContent = `Chosen threshold ${th.value.toFixed(2)} minimises expected cost with false-negative:false-positive cost = ${th.cost_false_negative}:${th.cost_false_positive}. ${th.rationale} (F1-optimal threshold for reference: ${th.f1_optimal_threshold_for_reference.toFixed(2)}.)`;
  const cal = d.calibration;
  chart("c-cal", {type: "line", data: {datasets: [{label: "Model (quantile bins)", data: cal.mean_predicted.map((x, i) => ({x, y: cal.fraction_positive[i]})), borderColor: NAVY, backgroundColor: NAVY, tension: 0}, {label: "Perfect calibration", data: [{x: 0, y: 0}, {x: 1, y: 1}], borderColor: GREY, borderDash: [4, 4], pointRadius: 0}]},
    options: {parsing: false, scales: {x: {type: "linear", min: 0, max: 1, title: {display: true, text: "Mean predicted probability"}}, y: {min: 0, max: 1, title: {display: true, text: "Observed default frequency"}}}, plugins: {legend: {position: "bottom"}}}});
  document.getElementById("cal-note").textContent = cal.note;

  /* retraining */
  const tm = document.getElementById("train-msg"), btn = document.getElementById("retrain");
  btn.addEventListener("click", async () => {
    tm.classList.add("d-none");
    try { await api("/api/train", {method: "POST", headers: {"X-Admin-Token": document.getElementById("tok").value}}); App.alertBox(tm, "Training started…", "info"); btn.disabled = true; poll(); }
    catch (e) { App.alertBox(tm, e.message); }
  });
  async function poll() {
    try {
      const s = await api("/api/train/status");
      if (s.status === "running") { App.alertBox(tm, "Training in progress: " + (s.log.slice(-1)[0] || "starting…"), "info"); return setTimeout(poll, 4000); }
      App.alertBox(tm, s.message || s.status, s.status === "succeeded" ? "success" : "danger"); btn.disabled = false;
      if (s.status === "succeeded") setTimeout(() => location.reload(), 1500);
    } catch (e) { App.alertBox(tm, e.message); btn.disabled = false; }
  }
})();
