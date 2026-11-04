(async () => {
  const form = document.getElementById("pred-form"), box = document.getElementById("form-fields"), res = document.getElementById("result");
  const err = document.getElementById("form-error"), spin = document.getElementById("spin"), btn = document.getElementById("submit-btn");
  let schema;
  try { schema = (await App.api("/api/schema")).features; App.buildForm(box, schema); }
  catch (e) { box.innerHTML = ""; App.alertBox(err, e.message); btn.disabled = true; return; }
  document.getElementById("fill-btn").addEventListener("click", () => App.fillTypical(form, schema));
  form.addEventListener("submit", async ev => {
    ev.preventDefault(); err.classList.add("d-none"); App.showFieldErrors(form, {});
    if (!form.checkValidity()) {
      form.querySelectorAll(":invalid").forEach(el => { el.classList.add("is-invalid"); const e = document.getElementById(el.id + "_e"); if (e) e.textContent = el.validity.valueMissing ? "Required." : "Value is outside the allowed range or not a whole number."; });
      form.querySelector(":invalid").focus(); return;
    }
    spin.classList.remove("d-none"); btn.disabled = true;
    try {
      const r = await App.api("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(App.readForm(form, schema))});
      render(r);
    } catch (e) {
      App.alertBox(err, e.message); if (e.details) App.showFieldErrors(form, e.details);
    } finally { spin.classList.add("d-none"); btn.disabled = false; }
  });
  function render(r) {
    const thr = r.threshold, pin = Math.min(100, r.probability * 100);
    const ex = r.explanation && r.explanation.available
      ? `<h3 class="h6 mt-4">Main factors in this estimate</h3><p class="small text-muted">Red bars push the estimate up, green bars pull it down (${App.esc(r.explanation.units)}).</p>${App.contributionRows(r.explanation.top_features, r.explanation.units)}<p class="small text-muted mt-2">${App.esc(r.explanation.limitations)}</p>`
      : `<p class="small text-muted mt-3">Explanation unavailable for this model.</p>`;
    res.innerHTML = `<h2>Result</h2>
      <div class="prob-big">${App.pct(r.probability)}</div><div class="text-muted small mb-2">estimated probability of default next month</div>
      <span class="risk-pill risk-${r.risk_category}">${r.risk_category} risk</span>
      <div class="position-relative my-4" role="img" aria-label="Probability ${App.pct(r.probability)} on a 0 to 100 percent scale; decision threshold at ${App.pct(thr, 0)}"><div class="meter"></div><div class="meter-thr" style="left:${thr * 100}%"></div><div class="meter-pin" style="left:${pin}%"></div></div>
      <dl class="row small mb-0"><dt class="col-6 fw-normal text-muted">Predicted class</dt><dd class="col-6 text-end mb-1">${r.predicted_class} — ${r.predicted_class ? "default" : "no default"}</dd>
        <dt class="col-6 fw-normal text-muted">Decision threshold</dt><dd class="col-6 text-end mb-1">${App.pct(thr, 0)}</dd>
        <dt class="col-6 fw-normal text-muted">Model</dt><dd class="col-6 text-end mb-1">${App.esc(r.model.name)}</dd>
        <dt class="col-6 fw-normal text-muted">Version</dt><dd class="col-6 text-end mb-1">${App.esc(r.model.version)}</dd>
        <dt class="col-6 fw-normal text-muted">Record ID</dt><dd class="col-6 text-end mb-1">${App.esc(r.prediction_id)}</dd></dl>
      ${ex}
      <div class="alert alert-warning small mt-3 mb-0">${App.esc(r.disclaimer)} This model was trained on historical Taiwanese data and is not validated for other populations.</div>`;
    res.scrollIntoView({behavior: "smooth", block: "nearest"});
  }
})();
