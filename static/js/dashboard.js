(async () => {
  const {api, pct, num, chart, chartError, f3, NAVY, BLUE, SKY, GREY, RISK_COLORS} = App;
  const ids = ["c-target", "c-risk", "c-pay", "c-delay", "c-limit", "c-age", "c-ratio", "c-corr", "c-models"];
  let d, models;
  try { [d, models] = await Promise.all([api("/api/metrics"), api("/api/models")]); }
  catch (e) { const b = document.getElementById("dash-error"); App.alertBox(b, e.message); ids.forEach(i => chartError(i, "Unavailable")); return; }
  const m = d.model, t = m.test_metrics_at_threshold, a = d.analytics, tp = d.test_predictions;
  const k = (cls, v, l, s) => `<div class="col-6 col-lg-3"><div class="kpi ${cls}"><div class="v">${v}</div><div class="l">${l}</div><div class="s">${s || ""}</div></div></div>`;
  document.getElementById("kpis").innerHTML =
    k("k-actual", num(d.dataset.records), "Total dataset records", "Actual") +
    k("k-actual", pct(d.dataset.default_rate), "Historical default rate", `${num(d.dataset.defaults)} customers · Actual`) +
    k("k-actual", pct(d.dataset.non_default_rate), "Historical non-default rate", `${num(d.dataset.non_defaults)} customers · Actual`) +
    k("k-model", App.esc(m.name), "Selected model", `v${App.esc(m.version)}`) +
    k("k-model", `${num(tp.predicted_default)} / ${num(tp.predicted_no_default)}`, "Predicted default / no default", `Held-out test set, n=${num(tp.n)} · Model`) +
    k("k-model", f3(t.roc_auc), "ROC-AUC", "Test set · Model") +
    k("k-model", `${pct(t.recall)} / ${pct(t.precision)}`, "Recall / precision (defaults)", `At threshold ${m.threshold.toFixed(2)} · Model`) +
    k("k-model", f3(t.f1), "F1-score", `Accuracy ${pct(t.accuracy)} · Model`);

  chart("c-target", {type: "doughnut", data: {labels: ["No default", "Default"], datasets: [{data: [d.dataset.non_defaults, d.dataset.defaults], backgroundColor: [SKY, NAVY]}]},
    options: {plugins: {legend: {position: "bottom"}, tooltip: {callbacks: {label: c => `${c.label}: ${num(c.raw)} (${pct(c.raw / d.dataset.records)})`}}}}});
  chart("c-risk", {type: "bar", data: {labels: ["Low", "Medium", "High"], datasets: [{label: "Customers (test set)", data: ["Low", "Medium", "High"].map(r => tp.risk_counts[r]), backgroundColor: ["Low", "Medium", "High"].map(r => RISK_COLORS[r])}]},
    options: {plugins: {legend: {display: false}}, scales: {y: {title: {display: true, text: "Customers"}}}}});
  document.getElementById("risk-note").textContent = `Predictions on ${num(tp.n)} held-out customers; mean estimated probability ${pct(tp.mean_probability)}. Bands: High ≥ ${models.risk_bands.high_min.toFixed(2)}, Medium ≥ ${models.risk_bands.medium_min.toFixed(2)}.`;

  const rateChart = (id, rows, xlabel, barLabel) => chart(id, {data: {labels: rows.map(r => r.label), datasets: [
      {type: "bar", label: barLabel || "Accounts", data: rows.map(r => r.count), backgroundColor: SKY, yAxisID: "y"},
      {type: "line", label: "Default rate", data: rows.map(r => r.default_rate), borderColor: NAVY, backgroundColor: NAVY, yAxisID: "y1", tension: .2}]},
    options: {scales: {x: {title: {display: !!xlabel, text: xlabel}}, y: {title: {display: true, text: "Accounts"}}, y1: {position: "right", min: 0, grid: {drawOnChartArea: false}, ticks: {callback: v => pct(v, 0)}, title: {display: true, text: "Default rate"}}},
      plugins: {tooltip: {callbacks: {label: c => c.dataset.type === "line" ? `Default rate: ${pct(c.raw)}` : `Accounts: ${num(c.raw)}`}}}}});
  rateChart("c-pay", a.pay_status_latest, "PAY_0 status");
  rateChart("c-delay", a.delayed_months, "Months delayed (0–6)");
  rateChart("c-limit", a.credit_limit_bins, "Credit limit (NT$)");
  rateChart("c-age", a.age_groups, "Age");
  rateChart("c-ratio", a.payment_ratio_bins, "Share of bill paid");
  const corr = a.target_association_spearman.slice(0, 12);
  chart("c-corr", {type: "bar", data: {labels: corr.map(r => r.feature), datasets: [{label: "Spearman ρ with default", data: corr.map(r => r.rho), backgroundColor: corr.map(r => r.rho >= 0 ? NAVY : BLUE)}]},
    options: {indexAxis: "y", plugins: {legend: {display: false}}, scales: {x: {title: {display: true, text: "ρ"}}}}});
  const ms = models.models.filter(x => x.supports_probability || true);
  chart("c-models", {type: "bar", data: {labels: ms.map(x => x.name.replace(" (balanced weights)", " (bal.)").replace("Support Vector Machine (RBF)", "SVM (RBF)")), datasets: [
      {label: "ROC-AUC", data: ms.map(x => x.roc_auc), backgroundColor: NAVY}, {label: "Recall", data: ms.map(x => x.recall), backgroundColor: BLUE},
      {label: "Precision", data: ms.map(x => x.precision), backgroundColor: SKY}, {label: "F1", data: ms.map(x => x.f1), backgroundColor: GREY}]},
    options: {scales: {y: {min: 0, max: 1}}, plugins: {legend: {position: "bottom"}}}});
})();
