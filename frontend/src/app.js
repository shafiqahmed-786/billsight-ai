/* BillSight AI front end. No framework, no inline scripts (CSP-friendly).
   All data is inserted with textContent / createElement, never innerHTML, because extracted
   text comes from untrusted documents. Validation is ALWAYS computed by the server: after any
   edit the invoice is sent to /api/validate and the checks shown here are the server's. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);

  function h(tag, props = {}, ...children) {
    const el = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value == null || value === false) continue;
      if (key === "class") el.className = value;
      else if (key === "text") el.textContent = value;
      else if (key === "style") Object.assign(el.style, value); // CSSOM: allowed under a strict CSP
      else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
      else el.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child == null || child === false) continue;
      el.append(child.nodeType ? child : document.createTextNode(String(child)));
    }
    return el;
  }

  const inr = new Intl.NumberFormat("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const money = (n) => (n == null || Number.isNaN(n) ? "n/a" : inr.format(n));
  const signed = (n) => (n == null ? "n/a" : (n > 0 ? "+" : "") + inr.format(n));

  const state = { invoice: null, sourceText: "", doc: null, page: 0, zoom: 100, tab: "overview",
                  edited: false, seq: 0, timer: null, coercion: [], health: null };

  // ------------------------------------------------------------------ setup
  async function init() {
    try {
      const health = await (await fetch("/api/health")).json();
      state.health = health;
      $("limitMb").textContent = health.limits.max_file_size_mb;
      renderEngine(health);
    } catch { renderEngine(null); }
    try {
      const samples = await (await fetch("/api/samples")).json();
      const select = $("sampleSelect");
      select.replaceChildren(h("option", { value: "", text: samples.length ? "Choose a sample…" : "No samples found" }));
      for (const s of samples) {
        const label = `${s.kind === "pdf" ? "PDF" : "Photo"} · ${s.name.replace(/\.[^.]+$/, "")}`;
        select.append(h("option", { value: s.name, text: label }));
      }
    } catch { /* samples are optional */ }
    $("sampleSelect").addEventListener("change", () => { $("sampleBtn").disabled = !$("sampleSelect").value; });
    $("sampleBtn").addEventListener("click", () => {
      const fd = new FormData(); fd.append("sample", $("sampleSelect").value); submit(fd, $("sampleSelect").value);
    });
    $("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) handleFile(e.target.files[0]); e.target.value = ""; });
    const dz = $("dropzone");
    ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) handleFile(f); });
    $("prevPage").addEventListener("click", () => setPage(state.page - 1));
    $("nextPage").addEventListener("click", () => setPage(state.page + 1));
    $("zoomIn").addEventListener("click", () => setZoom(state.zoom + 25));
    $("zoomOut").addEventListener("click", () => setZoom(state.zoom - 25));
    $("resetBtn").addEventListener("click", reset);
    $("errorReset").addEventListener("click", reset);
    $("exportJson").addEventListener("click", () => download("json"));
    $("exportCsv").addEventListener("click", () => download("csv"));
    $("exportXlsx").addEventListener("click", () => download("xlsx"));
  }

  const PROVIDER_LABELS = { groq: "Groq", gemini: "Gemini", openrouter: "OpenRouter", openai: "OpenAI", ollama: "Ollama" };
  const formatProvider = (name) => PROVIDER_LABELS[String(name || "").toLowerCase()] || (name || "LLM");

  function renderEngine(health) {
    const box = $("engineChips");
    box.replaceChildren();
    if (!health) { box.append(h("span", { class: "chip off" }, h("i"), "Server status unavailable")); return; }
    const ocr = health.ocr;
    box.append(h("span", { class: "chip" + (ocr.available ? "" : " off") }, h("i"),
      ocr.available ? `OCR: Tesseract ${ocr.version}` : "OCR not installed (photos and scans unavailable)"));
    const e = health.engine;
    const providerLabel = formatProvider(e.llm_provider);
    box.append(h("span", { class: "chip" + (e.llm_configured ? "" : " off") }, h("i"),
      e.llm_configured ? `LLM: ${providerLabel} | ${e.llm_model}` : "LLM not configured: rules fallback active"));
    box.append(h("span", { class: "chip" }, h("i"), `Tolerance ±₹${health.limits.amount_tolerance_inr.toFixed(2)}`));
    const llmOption = $("modeSelect").querySelector('option[value="llm"]');
    llmOption.disabled = !e.llm_configured;
    llmOption.textContent = e.llm_configured
      ? `LLM only (${providerLabel}: ${e.llm_model})`
      : "LLM only (needs API key)";
    $("modeSelect").value = e.llm_configured ? "auto" : "rules";
    $("modeHint").textContent = e.llm_configured
      ? `Auto will use ${providerLabel} (${e.llm_model}) and fall back to the rules engine (clearly labelled) if the call fails.`
      : "No LLM key is configured, so the deterministic rules engine runs. It is clearly labelled as a fallback and is less capable than LLM extraction. Add a key in .env to enable the LLM.";
  }

  // ------------------------------------------------------------------ upload
  function handleFile(file) {
    const limit = (state.health?.limits.max_file_size_mb ?? 15) * 1024 * 1024;
    if (!/\.(pdf|png|jpe?g)$/i.test(file.name)) return showError("Unsupported file type. Upload a PDF, PNG, JPG or JPEG file.");
    if (file.size > limit) return showError(`File is ${(file.size / 1048576).toFixed(1)} MB; the limit is ${state.health?.limits.max_file_size_mb ?? 15} MB.`);
    const fd = new FormData(); fd.append("file", file); submit(fd, file.name);
  }

  async function submit(fd, label) {
    fd.append("mode", $("modeSelect").value);
    showOnly("loading");
    $("loadingTitle").textContent = `Processing ${label}…`;
    const isImg = /\.(png|jpe?g)$/i.test(label);
    const stages = isImg
      ? ["Validating image and applying EXIF orientation…",
         "Preprocessing (perspective fix, shadow removal, deskew) & running Tesseract OCR…",
         "Extracting invoice structure and validating GSTIN & arithmetic…"]
      : ["Validating PDF and checking embedded text layer per page…",
         "Running OCR on any scanned pages & extracting invoice structure…",
         "Validating GSTIN format, grounding & arithmetic reconciliation…"];
    let stageIndex = 0;
    $("loadingStep").textContent = stages[0];
    const progressTimer = setInterval(() => {
      stageIndex = Math.min(stages.length - 1, stageIndex + 1);
      $("loadingStep").textContent = stages[stageIndex];
    }, 1400);
    try {
      const response = await fetch("/api/extract", { method: "POST", body: fd });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) return showError(data.error?.message || `Request failed (HTTP ${response.status}).`);
      state.invoice = data.invoice; state.doc = data.document; state.sourceText = data.document.text;
      state.page = 0; state.zoom = 100; state.tab = "overview"; state.edited = false; state.coercion = [];
      showResult();
    } catch {
      showError("Could not reach the server. Check that the app is still running.");
    } finally {
      clearInterval(progressTimer);
    }
  }

  function showOnly(which) {
    for (const id of ["empty", "loading", "errorBox", "result"]) $(id).hidden = id !== which;
  }
  function showError(message) {
    $("errorText").textContent = message;
    showOnly("errorBox");
  }
  function reset() {
    clearTimeout(state.timer); state.seq++;
    state.invoice = null; state.doc = null; state.edited = false;
    $("intake").hidden = false; $("viewer").hidden = true; $("docMeta").textContent = "";
    showOnly("empty");
  }

  // ------------------------------------------------------------------ viewer
  function showViewer() {
    const d = state.doc;
    $("intake").hidden = true; $("viewer").hidden = false;
    $("docMeta").textContent = `${d.filename} · ${d.kind === "pdf" ? "PDF" : "Image"} · ${d.pages} page${d.pages > 1 ? "s" : ""} · ${(d.size_bytes / 1024).toFixed(0)} KB`;
    setPage(0); setZoom(100);
  }
  function setPage(n) {
    const previews = state.doc.previews;
    state.page = Math.max(0, Math.min(previews.length - 1, n));
    $("pageImg").src = previews[state.page];
    $("pageLabel").textContent = `Page ${state.page + 1} / ${previews.length}`;
    $("prevPage").disabled = state.page === 0; $("nextPage").disabled = state.page >= previews.length - 1;
  }
  function setZoom(z) {
    state.zoom = Math.max(50, Math.min(250, z));
    $("pageImg").style.width = state.zoom + "%";
    $("zoomLabel").textContent = state.zoom + "%";
  }

  // ------------------------------------------------------------------ result
  const TABS = [["overview", "Overview"], ["items", "Line items"], ["totals", "Taxes & totals"],
                ["checks", "Checks"], ["json", "JSON"], ["text", "Document text"]];

  function showResult() {
    showViewer(); showOnly("result");
    renderVerdict(); renderTabs(); renderBody();
  }

  function failCount() {
    const v = state.invoice.validation, s = v.summary;
    return (s.arithmetic_failed || 0) + (s.gstin_invalid || 0);
  }

  function renderVerdict() {
    const inv = state.invoice, v = inv.validation, s = v.summary, meta = inv.extraction_metadata;
    const fails = failCount();
    let cls, word, headline;
    if (fails > 0) {
      cls = "bad"; word = "Mismatch";
      const parts = [];
      if (s.arithmetic_failed) parts.push(`${s.arithmetic_failed} arithmetic check${s.arithmetic_failed > 1 ? "s" : ""} failed`);
      if (s.gstin_invalid) parts.push(`${s.gstin_invalid} GSTIN${s.gstin_invalid > 1 ? "s" : ""} failed format checks`);
      headline = parts.join(" · ");
    } else if (v.needs_review) {
      cls = "warn"; word = "Review";
      headline = "No failed checks, but some values need a human look";
    } else {
      cls = "ok"; word = "Reconciled";
      headline = "Line items, taxes and total reconcile; GSTINs are well-formed";
    }
    const conf = meta.confidence ?? 0;
    const engine = meta.method === "llm"
      ? h("span", { class: "badge llm", title: `Prompt ${meta.prompt_version || ""}` }, `LLM · ${formatProvider(meta.provider)} | ${meta.model || ""}`)
      : h("span", { class: "badge " + (meta.is_fallback ? "fallback" : "llm"), title: meta.fallback_reason || "Deterministic extraction" },
          meta.is_fallback ? "Rules fallback (not LLM)" : "Rules engine");
    const usageNote = meta.method === "llm" && meta.input_tokens != null
      ? ` · ${meta.total_tokens ?? (meta.input_tokens + (meta.output_tokens || 0))} tokens`
        + (meta.estimated_cost_inr != null ? ` (₹${meta.estimated_cost_inr.toFixed(4)})` : "")
      : "";
    const sub = [
      engine, " ",
      meta.edited_by_user ? h("span", { class: "badge warn" }, "edited by you") : null, " ",
      h("span", {}, `${meta.text_source === "ocr" ? "OCR" : meta.text_source === "mixed" ? "Text + OCR" : "PDF text layer"}`
        + (meta.ocr_mean_confidence != null ? ` (${meta.ocr_mean_confidence}% word confidence)` : "")
        + (meta.processing_time_seconds != null ? ` · ${meta.processing_time_seconds.toFixed(1)}s` : "")
        + usageNote),
    ];
    $("verdict").replaceChildren(
      h("div", { class: `stamp ${cls}`, role: "img", "aria-label": word }, word,
        h("small", {}, `${s.arithmetic_passed || 0} passed · ${s.arithmetic_failed || 0} failed`)),
      h("div", { class: "verdict-text" }, h("strong", { text: headline }), h("span", {}, sub)),
      h("div", { class: "meter", title: meta.confidence_basis || "" },
        `Completeness-based confidence ${conf.toFixed(2)}`,
        h("div", { class: "bar" }, h("b", { style: { width: `${Math.round(conf * 100)}%` } })),
        "Heuristic, not a probability"));
  }

  function renderTabs() {
    const issues = (state.invoice.validation.summary.arithmetic_failed || 0) + (state.invoice.validation.summary.arithmetic_warnings || 0)
      + (state.invoice.validation.summary.gstin_invalid || 0);
    $("tabs").replaceChildren(...TABS.map(([id, label]) =>
      h("button", { class: "tab", role: "tab", "aria-selected": String(state.tab === id), type: "button",
                    onclick: () => { state.tab = id; renderTabs(); renderBody(); } },
        label, id === "checks" && issues ? h("span", { class: "count", text: issues }) : null)));
  }

  function renderBody() {
    const body = $("tabBody");
    const view = { overview: viewOverview, items: viewItems, totals: viewTotals, checks: viewChecks,
                   json: viewJson, text: viewText }[state.tab];
    body.replaceChildren(view());
  }

  // ---- editable bindings
  function setPath(path, value) {
    const keys = path.split("."); let o = state.invoice;
    for (const k of keys.slice(0, -1)) o = o[k];
    o[keys.at(-1)] = value;
  }
  function getPath(path) { return path.split(".").reduce((o, k) => o?.[k], state.invoice); }
  function edited() { state.edited = true; scheduleValidate(); }

  function field(label, path, opts = {}) {
    const v = getPath(path) ?? (opts.fallbackPath ? getPath(opts.fallbackPath) : null);
    const input = h("input", { type: "text", id: "f-" + path, value: v == null ? "" : String(v), autocomplete: "off",
      class: (opts.mono ? "mono " : "") + (opts.num ? "num" : ""), inputmode: opts.num ? "decimal" : null,
      spellcheck: "false",
      oninput: (e) => { setPath(path, e.target.value); if (opts.mirrorTo) setPath(opts.mirrorTo, e.target.value); edited(); } });
    return h("div", { class: "field" }, h("label", { for: "f-" + path, text: label }), input, opts.extra || null);
  }

  function gstinNote(role) {
    const c = state.invoice.validation.gstin_checks.find((g) => g.role === role);
    if (!c) return null;
    const text = c.status === "valid" ? `Valid format${c.state_name ? ` · ${c.state_name}` : ""}`
      : c.status === "missing" ? (role === "buyer" ? "No buyer GSTIN (normal for B2C sales)" : "No GSTIN found")
      : c.message.replace("Invalid GSTIN format: ", "");
    return h("div", { class: "gstin-note " + c.status, "data-gstin-note": role }, h("span", { class: "badge " + c.status, text: c.status }), " ", text);
  }

  function viewOverview() {
    const inv = state.invoice;
    const party = (title, key, role) => h("div", { class: "card" }, h("h3", { text: title }),
      field("Name", `${key}.name`),
      field("GSTIN", `${key}.gstin`, { mono: true, extra: gstinNote(role) }),
      field("Address", `${key}.address`));
    return h("div", {},
      h("div", { class: "grid3" },
        party("Seller", "seller", "seller"), party("Buyer", "buyer", "buyer"),
        h("div", { class: "card" }, h("h3", { text: "Invoice" }),
          field("Invoice number", "invoice_number"),
          field("Invoice date (ISO)", "invoice_date", { mirrorTo: "invoice_date_raw", fallbackPath: "invoice_date_raw",
            extra: inv.invoice_date_raw && inv.invoice_date_raw !== inv.invoice_date
              ? h("div", { class: "raw", text: inv.invoice_date ? `As printed: ${inv.invoice_date_raw}`
                  : `Could not be read as a date; kept as printed: ${inv.invoice_date_raw}` }) : null }),
          field("Currency", "currency"))),
      inv.extraction_warnings?.length ? h("div", {},
        h("h3", { class: "section-title", text: "Extraction notes" }),
        h("ul", { class: "notes" }, inv.extraction_warnings.map((w) => h("li", { text: w })))) : null);
  }

  const ITEM_FIELDS = [["description", "Description", false], ["hsn_code", "HSN/SAC", false], ["quantity", "Qty", true],
                       ["unit", "Unit", false], ["rate", "Rate", true], ["tax_rate", "GST %", true], ["amount", "Amount", true]];

  function viewItems() {
    const inv = state.invoice;
    const rows = inv.line_items.map((item, i) => {
      const flag = h("td", { class: "row-flag", "data-row-flag": i });
      const tr = h("tr", { "data-row": i }, flag, h("td", { class: "tabular muted", text: i + 1 }),
        ...ITEM_FIELDS.map(([key, , num]) => {
          const v = item[key] ?? (key === "amount" ? item.taxable_amount : null);
          return h("td", { class: num ? "r" : "" }, h("input", { type: "text", value: v == null ? "" : String(v),
            class: (num ? "num " : "") + (key === "description" ? "col-desc" : key === "hsn_code" ? "col-hsn" : "col-num"), "aria-label": `Line ${i + 1} ${key}`, spellcheck: "false",
            oninput: (e) => { item[key] = e.target.value; if (key === "amount") item.taxable_amount = null; edited(); } }));
        }),
        h("td", {}, h("button", { class: "del", type: "button", "aria-label": `Delete line ${i + 1}`, title: "Delete line",
          onclick: () => { inv.line_items.splice(i, 1); edited(); renderBody(); } }, "×")));
      return tr;
    });
    const wrap = h("div", {},
      inv.line_items.length ? h("div", { class: "table-wrap" }, h("table", { class: "items" },
        h("thead", {}, h("tr", {}, h("th", {}), h("th", { text: "#" }),
          ...ITEM_FIELDS.map(([, label, num]) => h("th", { class: num ? "r" : "", text: label })), h("th"))),
        h("tbody", {}, rows)))
        : h("p", { class: "muted", text: "No line items were extracted. Add them manually or check the Checks tab." }),
      h("button", { class: "btn ghost add-row", type: "button", text: "+ Add line",
        onclick: () => { inv.line_items.push({ description: "", hsn_code: "", quantity: "", unit: "", rate: "", tax_rate: "", amount: "", taxable_amount: null }); edited(); renderBody(); } }),
      h("p", { class: "hint mt", text: "A ! marks a line whose quantity × rate does not match its amount. Edits re-run all checks on the server." }));
    queueMicrotask(updateRowFlags);
    return wrap;
  }

  function updateRowFlags() {
    const checks = state.invoice.validation.arithmetic_checks;
    document.querySelectorAll("[data-row-flag]").forEach((td) => {
      const i = Number(td.dataset.rowFlag);
      const c = checks.find((x) => x.line_index === i && x.check === "line_qty_x_rate");
      const status = c ? c.status : "skipped";
      td.className = "row-flag " + status;
      td.textContent = status === "fail" ? "!" : status === "pass" ? "✓" : "–";
      td.title = c ? c.message : "";
      td.parentElement.classList.toggle("bad", status === "fail");
    });
  }

  const TOTAL_FIELDS = [["subtotal", "Subtotal (taxable value)"], ["discount", "Discount"], ["other_charges", "Other charges (freight etc.)"],
    ["taxes.cgst", "CGST"], ["taxes.sgst", "SGST / UTGST"], ["taxes.igst", "IGST"], ["taxes.cess", "Cess"],
    ["taxes.total_tax", "Total tax (as printed)"], ["round_off", "Round off"], ["grand_total", "Grand total"]];

  function viewTotals() {
    return h("div", {},
      h("div", { class: "totals" }, TOTAL_FIELDS.map(([path, label]) => field(label, path, { num: true }))),
      h("div", { class: "recon", id: "recon" }),
      h("p", { class: "hint mt", text: "Empty means not printed on the document. Missing values are never silently treated as zero in checks that would hide an incomplete extraction." }));
  }

  function updateRecon() {
    const box = $("recon"); if (!box) return;
    const c = state.invoice.validation.arithmetic_checks.find((x) => x.check === "grand_total_reconciliation");
    if (!c) return box.replaceChildren();
    const diffBad = c.status === "fail";
    box.replaceChildren(
      h("div", { class: "line" }, h("span", { text: "Reported grand total" }), h("span", { class: "num", text: money(c.reported) })),
      h("div", { class: "line" }, h("span", { text: "Calculated: subtotal − discount + tax + other + round-off" }), h("span", { class: "num", text: money(c.calculated) })),
      h("div", { class: "line total" }, h("span", { text: "Difference" }), h("span", { class: "num diff" + (diffBad ? " bad" : ""), text: c.difference == null ? "n/a" : signed(c.difference) })),
      h("div", { class: "hint mt-s", text: c.message }));
  }

  function checkCard(c) {
    const nums = (c.reported != null || c.calculated != null) ? h("div", { class: "check-nums" },
      h("span", {}, h("b", { text: "Reported" }), money(c.reported)),
      h("span", {}, h("b", { text: "Calculated" }), money(c.calculated)),
      h("span", {}, h("b", { text: "Difference" }), c.difference == null ? "n/a" : signed(c.difference))) : null;
    return h("div", { class: "check " + c.status },
      h("div", {}, h("span", { class: "badge " + c.status, text: c.status === "skipped" ? "skipped" : c.status })),
      h("div", { class: "check-title", text: c.label }), h("div", { class: "check-msg", text: c.message }), nums);
  }

  function viewChecks() {
    const v = state.invoice.validation, meta = state.invoice.extraction_metadata;
    const order = { fail: 0, warn: 1, pass: 2, skipped: 3 };
    const sorted = [...v.arithmetic_checks].sort((a, b) => order[a.status] - order[b.status]);
    const gstin = v.gstin_checks.map((g) => h("div", { class: "check " + (g.status === "valid" ? "pass" : g.status === "invalid" ? "fail" : "warn") },
      h("div", {}, h("span", { class: "badge " + g.status, text: g.status })),
      h("div", { class: "check-title" }, `${g.role[0].toUpperCase() + g.role.slice(1)} GSTIN `, h("span", { class: "mono", text: g.normalized || "not found" })),
      h("div", { class: "check-msg", text: g.message }),
      g.rule_results?.length ? h("details", { class: "check-details" }, h("summary", { class: "hint", text: "Rule-by-rule" }),
        h("ul", { class: "notes" }, g.rule_results.map((r) => h("li", { text: `${r.passed ? "✓" : "✗"} ${r.message}` })))) : null));
    const grounding = v.grounding_checks.filter((c) => c.status !== "skipped");
    const notes = [...new Set([...(state.invoice.extraction_warnings || []), ...state.coercion])];
    const costLine = meta.estimated_cost_inr != null
      ? `Estimated API cost for this document: ₹${meta.estimated_cost_inr.toFixed(4)} ($${(meta.estimated_cost_usd ?? 0).toFixed(6)}). ${meta.cost_note || ""}`
      : (meta.cost_note || "Cost not available.");
    return h("div", {},
      h("h3", { class: "section-title", text: "GSTIN format checks" }), gstin,
      h("h3", { class: "section-title", text: "Arithmetic reconciliation" }), sorted.map(checkCard),
      h("h3", { class: "section-title", text: "Values found in the document text" }),
      grounding.length ? grounding.map(checkCard) : h("p", { class: "muted", text: "Not available." }),
      notes.length ? h("div", {}, h("h3", { class: "section-title", text: "Extraction notes" }),
        h("ul", { class: "notes" }, notes.map((n) => h("li", { text: n })))) : null,
      h("h3", { class: "section-title", text: "Processing" }),
      h("ul", { class: "notes" },
        h("li", { text: `Method: ${meta.method}${meta.is_fallback ? " (fallback)" : ""}${meta.provider ? ` · Provider: ${formatProvider(meta.provider)}` : ""}${meta.model ? ` · Model: ${meta.model}` : ""}` }),
        meta.processing_time_seconds != null ? h("li", { text: `Processing time: ${meta.processing_time_seconds.toFixed(2)}s` }) : null,
        meta.input_tokens != null ? h("li", { text: `Tokens: ${meta.input_tokens} in / ${meta.output_tokens} out` + (meta.total_tokens != null ? ` (${meta.total_tokens} total)` : "") }) : null,
        h("li", { text: costLine }),
        ...(meta.notes || []).map((n) => h("li", { text: n }))));
  }

  function serialize() {
    const copy = JSON.parse(JSON.stringify(state.invoice));
    const nums = ["quantity", "rate", "tax_rate", "amount", "taxable_amount"];
    for (const item of copy.line_items) for (const k of Object.keys(item)) if (item[k] === "") item[k] = null;
    for (const k of ["subtotal", "discount", "other_charges", "round_off", "grand_total"]) if (copy[k] === "") copy[k] = null;
    for (const k of Object.keys(copy.taxes)) if (copy.taxes[k] === "") copy.taxes[k] = null;
    for (const k of ["invoice_number", "invoice_date", "invoice_date_raw"]) if (copy[k] === "") copy[k] = null;
    for (const p of ["seller", "buyer"]) for (const k of Object.keys(copy[p])) if (copy[p][k] === "") copy[p][k] = null;
    void nums;
    return copy;
  }

  function viewJson() {
    const text = JSON.stringify(serialize(), null, 2);
    const btn = h("button", { class: "btn ghost", type: "button", text: "Copy JSON", onclick: async () => {
      try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; setTimeout(() => (btn.textContent = "Copy JSON"), 1500); } catch { btn.textContent = "Copy failed"; } } });
    return h("div", {}, h("div", { class: "copy-row" }, btn), h("pre", { class: "code", text }));
  }

  function viewText() {
    const meta = state.invoice.extraction_metadata;
    return h("div", {},
      h("p", { class: "hint mb",
        text: meta.text_source === "embedded" ? "Text read directly from the PDF text layer." :
          `Text read by OCR (mean word confidence ${meta.ocr_mean_confidence ?? "n/a"}%). OCR can confuse characters such as 0/O and 1/I.` }),
      h("pre", { class: "code", text: state.sourceText || "(no text)" }));
  }

  // ------------------------------------------------------------------ re-validation after edits
  function scheduleValidate() {
    clearTimeout(state.timer);
    state.timer = setTimeout(runValidate, 450);
  }
  async function runValidate() {
    const seq = ++state.seq;
    try {
      const response = await fetch("/api/validate", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ invoice: serialize(), source_text: state.sourceText, edited: true }) });
      const data = await response.json();
      if (seq !== state.seq) return; // a newer edit is already in flight
      if (!response.ok) return;
      const fresh = data.invoice;
      state.invoice.validation = fresh.validation;
      state.invoice.extraction_metadata = fresh.extraction_metadata;
      state.coercion = data.coercion_warnings || [];
      renderVerdict(); renderTabs();
      updateRowFlags(); updateRecon();
      for (const role of ["seller", "buyer"]) {
        const old = document.querySelector(`[data-gstin-note="${role}"]`);
        const fresh_note = gstinNote(role);
        if (old && fresh_note) old.replaceWith(fresh_note);
      }
      if (state.tab === "checks" || state.tab === "json") renderBody();
    } catch { /* offline: keep the last known validation */ }
  }

  // ------------------------------------------------------------------ export
  async function download(fmt) {
    const btn = $("export" + fmt[0].toUpperCase() + fmt.slice(1));
    const label = btn.textContent; btn.disabled = true; btn.textContent = "…";
    try {
      const response = await fetch(`/api/export/${fmt}`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ invoice: serialize(), source_text: state.sourceText, filename: state.doc.filename, edited: state.edited }) });
      if (!response.ok) { const e = await response.json().catch(() => ({})); throw new Error(e.error?.message || "Export failed"); }
      const blob = await response.blob();
      const name = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") || "")?.[1] || `invoice.${fmt}`;
      const url = URL.createObjectURL(blob);
      const a = h("a", { href: url, download: name }); document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (err) { showToast(err.message); }
    finally { btn.disabled = false; btn.textContent = label; }
  }
  function showToast(message) {
    const old = $("verdict").querySelector(".toast"); if (old) old.remove();
    $("verdict").append(h("div", { class: "badge fail toast", role: "alert", text: message }));
  }

  init();
})();
