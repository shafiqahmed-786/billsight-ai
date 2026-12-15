# BillSight AI: Intelligent Indian Invoice & Bill Extractor

> **Turn invoices into structured, validated business data.**

An independent take-home project (task *AI-B: Invoice and Bill Data Extractor*). Upload a PDF or a phone photo of an
Indian GST invoice; get clean JSON for seller, buyer, GSTINs, invoice number/date, line items (description, HSN, quantity,
rate), tax split and totals, with GSTIN checks and a full arithmetic reconciliation. **Every mismatch is flagged; nothing is
silently corrected.** The original document is shown next to the extracted fields.

*Synthetic data only. Not affiliated with any company.*

---

## Status at a glance (read this first)

| | |
|---|---|
| **LLM used** | Any OpenAI-compatible API through one interface: **Groq** (`openai/gpt-oss-20b`, live-evaluated on all 24 documents), Gemini, OpenRouter, OpenAI, or local Ollama. Deterministic rules fallback remains available when no key is set or in `rules` mode. |
| **What was measured** | Both **Groq (`openai/gpt-oss-20b`) + local Tesseract OCR (`v5.5.0.20241111`)** and the deterministic **rules fallback + local Tesseract OCR** across all 24 synthetic documents. |
| **Held-out result** | On the unseen `boxed` layout: **50.0% (2/4)** exact match with Groq `openai/gpt-oss-20b` (**100% on both digital PDFs**, vs **0.0% [0/4]** for rules fallback). |
| **Tests** | 207 automated tests, all passing (`python scripts/run_tests.py`). |
| **Stack choice** | Flask + hand-built UI instead of Streamlit, dataclasses instead of Pydantic ([why](docs/architecture.md#why-flask-dataclasses-and-unittest-and-not-streamlit-pydantic-pymupdf-pytest)). |

## Features: done and not done

| Done | Not done / out of scope |
|---|---|
| PDF (digital + scanned, multi-page) and PNG/JPG/JPEG upload | Multiple invoices in one file |
| Seller/buyer, GSTIN extraction + format/checksum validation | GST-portal lookup (deliberately not done) |
| Invoice number/date (Indian formats → ISO) | Non-Latin scripts, non-INR currencies |
| Line items (name, HSN, qty, unit, rate, amount) | HSN-wise tax summary tables, per-line discount columns |
| CGST/SGST/IGST/cess, subtotal, discount, other charges, round-off, grand total | Handwriting |
| Arithmetic reconciliation, per-mismatch reporting, tax-regime checks | Auto-correction of values (by design) |
| Side-by-side UI, editing with server-side re-validation | Auth, persistence, multi-user (stateless demo server) |
| JSON, CSV, Excel export (+ batch CLI & engine comparison) | Real phone photos / real invoices |
| 24 synthetic samples + ground truth (12 PDFs, 12 images) | Auth, persistence, multi-user (stateless demo server) |
| Evaluation framework, cost methodology, 207 tests, live Groq eval | A hosted live demo (see "Live link" below) |

**Live link / demo:** none. Run it locally (below) or follow `docs/walkthrough_script.md` for the video.

---

## Problem

Invoices arrive as PDFs and phone photos in dozens of layouts. Re-keying them is slow and error-prone, and wrong numbers
cost money: a mistyped GSTIN loses input-tax credit; a total that does not match the lines is a dispute. A useful extractor
must therefore be both *accurate* and *suspicious of itself*: it should catch its own and the invoice's mistakes.

## Architecture

```
upload → file validation → PDF text layer │ OCR (photos/scans) → layout model → extraction (LLM or rules)
       → schema gate → GSTIN + arithmetic + grounding validation → confidence/cost metadata → JSON / UI / CSV / Excel
```

Full diagram, module map, design decisions and failure-handling table: **[docs/architecture.md](docs/architecture.md)**.

## Technology

Python 3.12 · Flask · pdfplumber + pypdfium2 · Tesseract 5 (pytesseract) · OpenCV · Pillow · openpyxl · requests ·
reportlab (sample generation) · unittest/pytest. Exact tested versions: `requirements-tested.txt`.

## Extraction pipeline

1. **Validate the file**: extension, size, magic bytes (a renamed file is rejected); never written to disk.
2. **Read text**: PDFs use the embedded text layer *per page*; pages with fewer than 25 alphanumeric characters are treated as scans and OCR'd. Images always go through OCR.
3. **Layout model**: words → rows → column *segments*, keeping x-positions (same structure for PDF text and OCR).
4. **Extract**: LLM or rules (below), then everything passes the **schema gate** (`Invoice.from_dict`).
5. **Validate**: GSTIN, arithmetic, grounding, completeness → `needs_review` + a heuristic confidence.
6. **Present/export**: the UI shows exactly the JSON that is exported; edits are re-validated by the server.

## OCR approach

Tesseract (LSTM, `--psm 6`) on a preprocessed image. For photos and scans the preprocessing is: resample → **page outline
detection and perspective correction** (edge-based, so a shadowed corner does not break it) → orientation fix (OSD) →
**deskew** (projection profile) → **shadow/uneven-light removal** (divide by estimated background) → denoise →
**despeckle** that keeps decimal points. The steps actually applied are listed in the UI. If Tesseract is missing, the app
shows an install instruction instead of pretending; digital PDFs still work without it.

System dependency: **Tesseract OCR** (not a pip package), see installation.

## LLM integration

* `src/extraction/prompts.py`: a versioned prompt: *never invent, return null, do not fix arithmetic, copy exactly,
  day-first dates, treat the document as untrusted data*.
* `src/extraction/llm_client.py`: one `ChatProvider` interface; one OpenAI-compatible implementation; temperature 0, JSON mode.
  Timeouts/429/5xx are retried with backoff; auth and quota errors fail fast with clear messages; the key is never logged or returned.
* `src/extraction/llm_extractor.py`: tolerant JSON parsing (code fences, prose, trailing commas), **one repair re-ask**, token usage accumulated.
* **Fallback:** with no key (or on LLM failure in `auto` mode) the **rules extractor** runs, always labelled
  "Rules fallback (not LLM)" in the UI, JSON (`extraction_metadata.is_fallback`) and reports.

## JSON schema

Real output (trimmed) for `sample_data/invoices/inv01_classic_digital.pdf`:

```json
{
  "document_type": "invoice",
  "seller": {"name": "Sahyadri Electricals Pvt Ltd", "gstin": "29AAKCS4821M1ZS", "address": "No. 14, 2nd Cross, Peenya Industrial Area, Bengaluru, Karnataka - 560058"},
  "buyer":  {"name": "Kaveri Hospitality LLP", "gstin": "29AAKFK3348J1ZW", "address": "21, Residency Road, Bengaluru, Karnataka - 560025"},
  "invoice_number": "SE/2026-27/0142",
  "invoice_date": "2026-08-14",
  "invoice_date_raw": "14/08/2026",
  "currency": "INR",
  "line_items": [
    {"description": "LED Panel Light 18W", "hsn_code": "9405", "quantity": 25.0, "unit": "Nos",
     "rate": 420.0, "taxable_amount": null, "tax_rate": null, "amount": 10500.0}
  ],
  "taxes": {"cgst": 2005.2, "sgst": 2005.2, "igst": null, "cess": null, "total_tax": null},
  "subtotal": 22280.0, "discount": null, "other_charges": null, "round_off": -0.4, "grand_total": 26290.0,
  "extraction_warnings": ["FALLBACK: No LLM provider configured; ..."],
  "validation": {
    "gstin_checks": [{"role": "seller", "normalized": "29AAKCS4821M1ZS", "status": "valid", "state_name": "Karnataka", "...": "..."}],
    "arithmetic_checks": [{"check": "grand_total_reconciliation", "status": "pass", "reported": 26290.0, "calculated": 26290.0,
                           "difference": 0.0, "message": "22,280.00 - discount 0.00 + tax 4,010.40 + other 0.00 + round-off -0.40 = 26,290.00 matches."}],
    "grounding_checks": [], "warnings": [], "is_valid": true, "needs_review": false,
    "summary": {"arithmetic_passed": 7, "arithmetic_failed": 0, "gstin_invalid": 0, "...": "..."}
  },
  "extraction_metadata": {"method": "rules", "is_fallback": true, "text_source": "embedded", "confidence": 1.0,
                          "processing_time_seconds": 0.029, "input_tokens": null, "output_tokens": null,
                          "estimated_cost_inr": 0.0}
}
```

`null` means *not printed / not readable*; the extractor never fills gaps. Dates are ISO with the printed text kept in
`invoice_date_raw`. Taxes are rupee amounts. `confidence` is a heuristic, not a probability.

## GSTIN validation

`src/validation/gstin_validator.py` is independent of extraction. After normalising case/spaces it checks: 15 characters;
characters A-Z/0-9; **state code** 01-38, 97, 99; **PAN pattern** `AAAAA9999A` with a known holder-type 4th letter; **entity
code** 1-9/A-Z; 14th character `Z`; **mod-36 checksum** over the first 14 characters. Missing, malformed and valid are three
different outcomes (a missing buyer GSTIN is normal for B2C). The checksum implementation matches published GSTINs.
**A passing result means "well-formed", not "registered or genuine"**; the portal is deliberately not called, and a random
error passes the checksum about 1 time in 36 (one such case appears in the evaluation).

## Arithmetic validation

`src/validation/arithmetic_validator.py` recomputes from the extracted values and never modifies them:

| Check | Rule |
|---|---|
| Each line | quantity × rate ≈ line amount |
| Subtotal | Σ line amounts ≈ subtotal |
| Total tax | CGST + SGST + IGST + cess ≈ printed total tax |
| **Grand total** | subtotal − discount + taxes + other charges + round-off ≈ grand total |
| CGST = SGST | intra-state tax is split equally |
| Tax type | IGST *and* CGST/SGST together = fail; type vs GSTIN state codes = warning |
| Line GST rates | tax ≈ Σ line value × line rate (when printed per line) |

Each result carries **reported / calculated / difference / pass-fail / explanation**, every mismatch is its own result, the
tolerance is configurable (default ₹0.50), and a check with missing inputs is `skipped` with the reason (never "zero").
Additionally, **grounding checks** verify that GSTINs, invoice number, grand total and line amounts literally appear in the
document text (catches hallucinated values).

---

## Installation

Requires **Python 3.11+** and the **Tesseract OCR** program.

**Linux (Ubuntu/Debian)**
```bash
sudo apt install tesseract-ocr
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: only needed to enable an LLM
```

**macOS**
```bash
brew install tesseract
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**
```powershell
# 1) install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki  (tick "English")
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# 2) in .env set:  TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

> The development sandbox had no network, so `pip install -r requirements.txt` itself could not be run there. The code was
> developed and tested against the exact versions in `requirements-tested.txt` (Python 3.12.3, Tesseract 5.3.4); the
> `requirements.txt` bounds are conservative minimums.

## Environment configuration

Copy `.env.example` → `.env`. **Everything is optional**; with no `.env` the app runs on the rules fallback. To enable the LLM:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=<your key>          # free tier: https://aistudio.google.com/
EXTRACTION_MODE=auto
```
Other providers: `groq`, `openrouter`, `openai`, `ollama` (local, no key). Override `LLM_MODEL` / `LLM_BASE_URL` as needed.
Never commit `.env` (it is git-ignored); only `.env.example` with placeholders is tracked.

## Launch

```bash
python app.py                    # http://127.0.0.1:5000
python cli.py invoice.pdf photo.jpg --csv out.csv --xlsx out.xlsx --json out.json    # batch, no UI
python evaluation/compare_engines.py sample_data/invoices/heldout01_boxed_digital.pdf  # rules vs LLM comparison
```

## Using the sample invoices

`sample_data/invoices/` has 24 synthetic documents (9 digital PDFs, 3 scanned PDFs, 12 phone-style photos) with matching
`sample_data/ground_truth/*.json`. In the UI pick one under *"Or try a synthetic sample"*. Good ones to start with:

| File | Shows |
|---|---|
| `inv01_classic_digital.pdf` | clean CGST+SGST invoice → *Reconciled* |
| `img16_modern_photo_wrong_total_tax.jpg` | photo; wrong total tax flagged with reported/calculated/difference |
| `inv06_modern_digital_multipage.pdf` | 2 pages, 20 items, page navigation |
| `inv08_classic_scanned_bad_seller_gstin.pdf` | scanned PDF; invalid seller GSTIN (state code 40) |
| `inv07_compact_digital_b2c.pdf` | no buyer GSTIN (B2C) |
| `img15_classic_photo_short_buyer_gstin.jpg` | 14-character buyer GSTIN |

Regenerate everything (deterministic, seed `20261211`): `python scripts/generate_sample_invoices.py`.

## Running the tests

```bash
python scripts/run_tests.py        # 207 tests, ~11 s, no API key, no network
python -m pytest                   # equivalent, if pytest is installed (pip install -r requirements-dev.txt)
```
Covers file validation, digital-PDF text, OCR handling (incl. Tesseract missing), schema gate, JSON parsing, GSTIN, arithmetic
(CGST/SGST, IGST, discount, round-off, missing data, multiple lines), mock-LLM extraction and provider errors, pipeline, API,
exports, evaluation metrics and cost. An optional browser test is in `tests/ui/ui_smoke.js`.

## Running the evaluation

```bash
python evaluation/run_evaluation.py                # rules fallback + real OCR (~80 s, no key needed)
python evaluation/run_evaluation.py --mode llm     # the LLM path (needs a key); writes llm_* results
```
Outputs: `evaluation/evaluation_report.md` (readable), `evaluation/results/*_results.json`, `*_per_document.csv`,
`*_failures.csv`. The report is generated from the run; nothing in it is typed by hand except the error-analysis notes,
which name documents and causes only.

## Actual evaluation results

Both configurations were measured across all **24 synthetic documents** (20 *development* + 4 *held-out*) with local **Tesseract OCR (`v5.5.0.20241111`)**.
Sources: `evaluation/evaluation_report.md` + `evaluation/results/llm_results.json` (Groq LLM) and `evaluation/rules_evaluation_report.md` + `evaluation/results/rules_results.json` (Rules baseline).

| Metric | Groq (`openai/gpt-oss-20b`) | Rules fallback baseline |
|---|---|---|
| Processed without error | 100.0 % (24/24) | 100.0 % (24/24) |
| Seller name / Buyer name | 91.7 % (22/24) / 100.0 % (24/24) | 91.7 % (22/24) / 100.0 % (24/24) |
| GSTIN extraction (48 slots) / format-check status | 77.1 % (37/48) / 79.2 % (38/48) | 93.8 % (45/48) / 93.8 % (45/48) |
| Invoice number / date | 100.0 % (24/24) / 95.8 % (23/24) | 83.3 % (20/24) / 95.8 % (23/24) |
| Line items: recall / precision / F1 | 95.5 % (84/88) / 100.0 % / 97.7 % | 94.3 % (83/88) / 98.8 % / 96.5 % |
| Line-item HSN / quantity / rate / amount | 93.2 % / 95.5 % / 95.5 % / 95.5 % | 93.2 % / 94.3 % / 94.3 % / 94.3 % |
| Line items fully correct | 90.9 % (80/88) | 83.0 % (73/88) |
| Tax components (120 cells) | 97.5 % (117/120) | 100.0 % (120/120) |
| Subtotal / grand total | 100.0 % (24/24) / 100.0 % (24/24) | 95.8 % (23/24) / 100.0 % (24/24) |
| **Document-level exact match** | **54.2 % (13/24)** (dev 55.0% [11/20], held-out **50.0% [2/4]**) | **62.5 % (15/24)** (dev 75.0% [15/20], held-out **0.0% [0/4]**) |
| Arithmetic-mismatch detection (6 real mismatches) | recall **100.0 %**, precision **85.7 %**, accuracy **95.8 %** | recall **100.0 %**, precision **85.7 %**, accuracy **95.8 %** |
| Designed check actually fired | 100.0 % (8/8) | 100.0 % (8/8) |
| Validators on ground-truth input (no extraction) | 100.0 % (24/24) | 100.0 % (24/24) |
| Mean time per document | 13.45 s (includes Groq 8k TPM pacing) | 2.4 s (0.07 s digital PDF, 3.8 s photo/scan) |

**How to read this honestly:**
- **Held-out layout (`boxed`):** Groq (`openai/gpt-oss-20b`) got `100%` exact match on both held-out digital PDFs (`heldout01`, `heldout02` — extracting `Inv. No.` and clean descriptions without row numbers), whereas the rules fallback scored `0/4`.
- **Why Groq raw GSTIN exact match was `77.1%` vs rules `93.8%`:** By design (`prompts.py`), the LLM copies OCR text verbatim (keeping `O7...` / `OS...` / `08...0O` when Tesseract misreads `0` as `O`), and `validate_gstin()` flags those for review rather than silently altering them; the rules extractor explicitly applies positional `repair_ocr_gstin()` on OCR output.
- **Total tax field (`87.5%`):** On 3 invoices without a printed "Total Tax" line (`inv01`, `inv08`, `heldout03`), the LLM computed `cgst + sgst` into `total_tax` instead of leaving it `null`.
- Every deliberate arithmetic error (`6/6`) and invalid GSTIN (`3/3`) was caught by both pipelines.

## Cost per 100 requests

- **Measured (Groq `openai/gpt-oss-20b` + local Tesseract OCR):** Mean **1,385 input / 677 output tokens** per document → **₹4.55 / 100 requests** at Groq list prices (`$0.17`/M in, `$0.36`/M out, `USD_TO_INR=95`; ₹0 within Groq's free tier rate limits).
- **Measured (Rules fallback + local Tesseract OCR):** **₹0 API cost per 100 requests** (mean `2.4 s`/document CPU time).

**Projected LLM cost (from prompt size ~1,591 input / ~386 output tokens, NOT including reasoning tokens):**

| Model | $ / 100 requests | ₹ / 100 requests |
|---|---|---|
| `gemini-2.5-flash-lite` | $0.0313 | ₹2.98 |
| `openai/gpt-oss-20b` on Groq | $0.0409 | ₹3.89 |
| `gemini-3.1-flash-lite` | $0.0977 | ₹9.28 |
| `gemini-2.5-flash` | $0.1442 | ₹13.70 |

Assumes **paid-tier list prices** (a provider's free tier would be ₹0 within its rate limits), no thinking tokens, and one call per
document (a malformed-JSON repair retry roughly doubles that request's cost). Prices were read from the providers' pricing pages
on 14 Dec 2026 (Gemini: official page, footer "last updated 2026-06-02"; Groq: search snippet of its pricing page, which did not
load, so verify) and **must be re-checked** before you rely on them; the source URL and confidence for each price are in
`config/pricing.json`. A model with no configured price shows *"pricing not configured"*. Run `--mode llm` to replace the projection
with a measured figure. Hosting is not estimated: `cost_per_100 = 100 × seconds_per_doc × (instance_price_per_hour / 3600)`.

## Assumptions and known limitations

Full list: **[docs/assumptions.md](docs/assumptions.md)**. The important ones: numeric dates are day-first; amounts are INR;
a line's amount is its pre-tax value; discount is deducted before tax and "other charges" added after, as the identity states;
tolerance ₹0.50; GST rates in samples are illustrative. Limitations: synthetic data, simulated photos, five layouts, Latin
script, one invoice per file, rules fallback is narrow, GSTIN check is format-only, confidence is a heuristic.

## Future improvements

Run and publish the LLM evaluation; grid-line/fill removal before OCR for gridded tables; a second digits-only OCR pass with
agreement checks; arithmetic-based *suggested* corrections that a human accepts; HSN-wise tax tables; multi-invoice PDFs;
real consented samples; auth, persistence and a queue for production use.

## Security and data privacy

* Uploads are **processed in memory and never stored**; the server keeps no database or session.
* Files are validated by **content signature**, size and page limits; images have a pixel-bomb guard; filenames are sanitised; sample access blocks path traversal.
* **Document text is treated as untrusted**: wrapped and declared as data in the prompt, output schema-checked and grounding-checked; the UI renders it with `textContent` (no HTML injection); CSV/Excel cells that start with `= + - @` are neutralised.
* **Secrets** live only in the environment/`.env` (git-ignored). They are never logged (redaction filter), returned by the API (`/api/health` shows only `llm_configured: true/false`), or included in error messages.
* Strict **CSP**, `nosniff`, no-referrer, frame-deny headers; API responses are `no-store`.
* If an LLM is configured, the extracted document text is sent to that provider; use a provider and terms appropriate for your data. Use synthetic or consented data only.
* The built-in Flask server is for local use; a deployment needs a WSGI server, HTTPS, authentication and rate limiting.

## Repository layout

```
app.py  cli.py  requirements*.txt  .env.example  config/pricing.json
src/{config,pipeline,cost}.py  src/{ingestion,ocr,extraction,schemas,validation,evaluation,export,utils}/
templates/  static/                (UI)
scripts/{generate_sample_invoices,run_tests}.py
sample_data/{invoices,ground_truth}/     tests/     evaluation/{run_evaluation.py,evaluation_report.md,results/}
docs/{architecture,assumptions,walkthrough_script}.md
```

## License

MIT (`Copyright (c) 2026 Shafiq Ahmed` in `LICENSE`).
