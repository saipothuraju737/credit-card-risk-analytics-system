(() => {
  const $ = id => document.getElementById(id); let page = 1, pages = 1;
  async function load() {
    const q = new URLSearchParams({page, per_page: 15});
    [["risk", "f-risk"], ["predicted_class", "f-class"], ["source", "f-src"], ["date_from", "f-from"], ["date_to", "f-to"]].forEach(([k, id]) => { if ($(id).value) q.set(k, $(id).value); });
    try {
      const d = await App.api("/api/predictions?" + q); pages = d.pages; $("err").classList.add("d-none");
      $("rows").innerHTML = d.items.length ? d.items.map(r => `<tr><td>${App.esc(r.created_at.replace("T", " "))}</td><td class="code">${App.esc(r.prediction_id)}</td><td>${r.source}${r.batch_id ? ` <span class="small text-muted">${App.esc(r.batch_id)}</span>` : ""}</td>
        <td>${App.esc(r.model_version)}</td><td>${r.predicted_class}</td><td class="table-num">${App.pct(r.probability)}</td><td><span class="risk-pill risk-${r.risk_category}">${r.risk_category}</span></td></tr>`).join("")
        : `<tr><td colspan="7" class="text-muted p-3">No predictions match. Make a prediction on the Predict or Bulk CSV page.</td></tr>`;
      $("info").textContent = `${App.num(d.total)} record(s) · page ${d.page} of ${d.pages}`;
      $("prev").disabled = d.page <= 1; $("next").disabled = d.page >= d.pages;
    } catch (e) { App.alertBox($("err"), e.message); $("rows").innerHTML = ""; }
  }
  $("filters").addEventListener("submit", e => { e.preventDefault(); page = 1; load(); });
  $("filters").addEventListener("reset", () => setTimeout(() => { page = 1; load(); }));
  $("prev").addEventListener("click", () => { if (page > 1) { page--; load(); } });
  $("next").addEventListener("click", () => { if (page < pages) { page++; load(); } });
  load();
})();
