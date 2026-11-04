(async () => {
  const {api, chart, esc, NAVY, BLUE} = App;
  try {
    const [fi, sc] = await Promise.all([api("/api/feature-importance"), api("/api/schema")]);
    const schema = sc.features, L = fi.labels || {};
    const bar = (id, rows, key, color, xt) => chart(id, {type: "bar", data: {labels: rows.map(r => r.feature), datasets: [{label: xt, data: rows.map(r => r[key]), backgroundColor: color}]},
      options: {indexAxis: "y", plugins: {legend: {display: false}, tooltip: {callbacks: {title: c => L[c[0].label] || c[0].label}}}, scales: {x: {title: {display: true, text: xt}}}}});
    bar("c-shap", fi.shap_mean_abs.slice(0, 15), "mean_abs_contribution", NAVY, `Mean |SHAP| (${fi.shap_units})`);
    bar("c-perm", fi.permutation_roc_auc_drop.slice(0, 15), "importance", BLUE, "ROC-AUC drop");
    document.getElementById("shap-note").textContent = `${fi.shap_method}. Mean absolute contribution over 1,000 held-out rows; model: ${fi.model}.`;
    document.getElementById("lims").innerHTML = fi.limitations.map(l => `<li>${esc(l)}</li>`).join("");
    const form = document.getElementById("pred-form"); App.buildForm(document.getElementById("form-fields"), schema);
    document.getElementById("fill-btn").addEventListener("click", () => App.fillTypical(form, schema));
    form.addEventListener("submit", async ev => {
      ev.preventDefault(); const er = document.getElementById("form-error"); er.classList.add("d-none"); App.showFieldErrors(form, {});
      if (!form.checkValidity()) { form.querySelectorAll(":invalid").forEach(el => el.classList.add("is-invalid")); form.querySelector(":invalid").focus(); return; }
      try {
        const r = await api("/api/explain", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(App.readForm(form, schema))});
        const w = document.getElementById("local-wrap"); w.classList.remove("d-none");
        const ex = r.explanation;
        document.getElementById("local").innerHTML = `<h2>Drivers of this estimate</h2><p>Estimated probability <strong>${App.pct(r.probability)}</strong> <span class="risk-pill risk-${r.risk_category}">${r.risk_category}</span></p>` +
          (ex.available ? `<p class="small text-muted">Red = pushes estimate up; green = pulls it down. Units: ${esc(ex.units)} (${esc(ex.method)}).</p>${App.contributionRows(ex.top_features, ex.units)}<p class="small text-muted mt-3 mb-0">${esc(ex.limitations)}</p>` : `<p>${esc(ex.reason)}</p>`);
        w.scrollIntoView({behavior: "smooth"});
      } catch (e) { App.alertBox(er, e.message); App.showFieldErrors(form, e.details); }
    });
  } catch (e) { App.alertBox(document.getElementById("err"), e.message); ["c-shap", "c-perm"].forEach(i => App.chartError(i, "Unavailable")); }
})();
