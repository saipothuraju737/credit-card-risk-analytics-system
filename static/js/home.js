(async () => {
  const card = document.getElementById("home-card"), note = document.getElementById("home-note");
  try {
    const d = await App.api("/api/metrics"); const m = d.model, t = m.test_metrics_at_threshold;
    card.innerHTML = `<dt>Algorithm</dt><dd>${App.esc(m.name)}</dd><dt>Version</dt><dd>${App.esc(m.version)}</dd>
      <dt>ROC-AUC</dt><dd>${App.f3(t.roc_auc)}</dd><dt>Recall (defaulters found)</dt><dd>${App.pct(t.recall)}</dd>
      <dt>Precision (flags correct)</dt><dd>${App.pct(t.precision)}</dd><dt>Test customers</dt><dd>${App.num(d.split.n_test)}</dd>`;
    note.textContent = `Decision threshold ${m.threshold.toFixed(2)}. Historical default rate in the data: ${App.pct(d.dataset.default_rate)}.`;
  } catch (e) { card.innerHTML = `<dt>Status</dt><dd>Model not available</dd>`; note.textContent = e.message; }
})();
