# Architecture

BillSight AI is a small document-processing service: **a file goes in, validated structured data comes out**, and every
step that could be wrong leaves evidence the reviewer can see.

```
 PDF / invoice photo (upload or sample)
          │
          ▼
 ┌──────────────────┐   extension + size + magic-byte signature; filename sanitised; nothing written to disk
 │ 1 File validation│   src/ingestion/file_handler.py
 └────────┬─────────┘
          ▼
 ┌──────────────────┐   PDF  → text layer (pdfplumber) per page; pages with <25 alphanumerics → "scanned"
 │ 2 Ingestion      │   Image→ safe decode, EXIF rotation, pixel-bomb guard
 └────────┬─────────┘   src/ingestion/pdf_processor.py, image_processor.py
          ▼
 ┌──────────────────┐   scanned pages and photos only:
 │ 3 OCR            │   resample → page outline + perspective fix → orientation (OSD) → deskew →
 │                  │   shadow removal → denoise → despeckle → Tesseract (word boxes + confidence)
 └────────┬─────────┘   src/ocr/preprocessing.py, ocr_engine.py
          ▼
 ┌──────────────────┐   words → rows → column segments, with x-positions kept (shared by PDF text and OCR)
 │ 4 Layout model   │   src/ingestion/layout.py        → DocumentText (page-aware)
 └────────┬─────────┘
          ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ 5 Extraction (src/extraction/extractor.py)                   │
 │    LLM  : strict prompt → JSON → robust parse → 1 repair retry│
 │    Rules: label + column-position matching (labelled FALLBACK)│
 │    auto : LLM if configured, else/after failure → rules       │
 └────────┬─────────────────────────────────────────────────────┘
          ▼
 ┌──────────────────┐   the single gate every result passes (LLM, rules, or a user edit):
 │ 6 Schema gate    │   wrong container types are rejected; "1,234.50", "18%", "10 Nos" are coerced;
 │                  │   unreadable values become null + a warning; nothing is invented
 └────────┬─────────┘   src/schemas/invoice.py  (Invoice.from_dict)
          ▼
 ┌──────────────────┐   GSTIN: length, state code, PAN pattern, entity code, 'Z', checksum
 │ 7 Validation     │   Arithmetic: qty×rate, Σlines=subtotal, Σtaxes=total tax, grand-total identity,
 │  (never edits)   │               CGST=SGST, IGST-vs-CGST/SGST, state-code consistency, line GST rates
 └────────┬─────────┘   Grounding: key values must literally appear in the source text
          ▼              src/validation/*
 ┌──────────────────┐   heuristic confidence, needs_review flag, timings, token usage, cost
 │ 8 Metadata       │   src/pipeline.py, src/cost.py
 └────────┬─────────┘
          ▼
   Invoice JSON  ──►  UI (side-by-side review, edit → re-validate)  ──►  JSON / CSV / Excel
```

## Modules

| Area | Files | Responsibility |
|---|---|---|
| Web | `app.py`, `templates/`, `static/` | Flask app: `/api/extract`, `/api/validate`, `/api/export/<fmt>`, `/api/health`, `/api/samples`; single-page UI |
| Pipeline | `src/pipeline.py` | Orchestrates read → extract → validate → metadata, in memory only |
| Ingestion | `src/ingestion/` | File checks, PDF text layer, image loading, the shared layout model |
| OCR | `src/ocr/` | OpenCV preprocessing and Tesseract wrapper (clear error if Tesseract is missing) |
| Extraction | `src/extraction/` | `prompts.py` (versioned prompt), `llm_client.py` (provider interface), `llm_extractor.py`, `rules_extractor.py`, `extractor.py` (mode selection) |
| Schema | `src/schemas/` | `Invoice` dataclasses, coercion gate, validation result types |
| Validation | `src/validation/` | GSTIN, arithmetic, grounding/completeness, confidence |
| Evaluation | `src/evaluation/`, `evaluation/run_evaluation.py` | Metrics, runner, report generator |
| Export | `src/export/` | JSON, CSV, Excel (with formula-injection protection) |
| Cost | `src/cost.py`, `config/pricing.json` | Token usage → cost, configurable prices |
| Data | `scripts/generate_sample_invoices.py`, `sample_data/` | Reproducible synthetic invoices + ground truth |

## Key design decisions

**1. Validation is independent of extraction and never edits values.** The validators take the extracted numbers
*as given*, recompute from them, and report `reported / calculated / difference`. A wrong total is flagged; it is never
"fixed" to make the arithmetic pass. Each mismatch is its own result, so three bad lines give three failures.
They are tested separately from extraction: on ground-truth input the validators agree with the construction of
every synthetic invoice.

**2. One schema gate for everything.** LLM output, rules output and user edits all go through `Invoice.from_dict`.
After an edit in the UI the whole invoice is sent to `/api/validate`, so the browser can never show a "valid" state the
server did not compute, and exports re-run validation before writing the file.

**3. The LLM is replaceable and optional.** `ChatProvider` is a one-method interface. The shipped implementation speaks the
OpenAI `/chat/completions` format, which Gemini, Groq, OpenRouter, OpenAI and Ollama all expose, so changing provider
is configuration, not code. No key is needed to launch.

**4. The rules fallback is honest about what it is.** It is deterministic and cheap, but tuned to a handful of layouts.
Its output is tagged `method: rules`, `is_fallback: true`, shown as "Rules fallback (not LLM)" in the UI and reported
separately in the evaluation. The evaluation includes a layout it was never tuned on, to show how it degrades.

**5. Grounding checks catch plausible inventions.** Seller/buyer GSTIN, invoice number, grand total and line amounts
must literally appear in the source text. A hallucinated value (or an OCR-"corrected" one) raises a warning even if its
own arithmetic is fine. A user-edited value that is not in the document also warns.

**6. Missing is not zero.** A check with missing inputs is `skipped` with the reason. The only values treated as zero are
those that are legitimately optional (discount, other charges, round-off, tax components not printed), and the grand-total
check says so in its message when it does.

**7. Stateless and private by default.** Uploads are read into memory, processed, and dropped. The server keeps no
session or database; the client sends the invoice back for re-validation and export. Logs contain sizes, timings and
outcomes only, with key redaction.

## Real-world failure handling

| Problem | Handling |
|---|---|
| Phone photo: skew, perspective, shadow, uneven light | Page outline detection + perspective warp, deskew, background-division shadow removal |
| Photo rotated 90/180° | Tesseract OSD orientation fix |
| Speckle noise creating junk text | Despeckle that keeps decimal points (a bug here once deleted them; see evaluation notes) |
| OCR confuses 0/O, 1/I | Positional GSTIN repair accepted only if the *checksum* then passes, and always reported; numbers parsed tolerantly but never guessed |
| Scanned PDF or mixed PDF | Decided per page: text layer when present, OCR when not |
| Multi-page invoice | Page-aware text; repeated headers and "continued" lines skipped; items merged in order |
| Malformed LLM JSON | Fence/prose stripping, trailing-comma repair, one repair re-ask, then a clear error |
| LLM timeout / 429 / 5xx | Bounded retries with backoff; auth and quota errors fail fast with a clear message |
| LLM unavailable | `auto` mode falls back to rules and says so; `llm` mode errors |
| Prompt injection in the document | Text wrapped in `<document>` tags and declared untrusted; output schema-checked and grounding-checked |
| Spreadsheet formula injection | Cells starting with `= + - @` are prefixed with `'` in CSV/Excel |
| Corrupt / spoofed / oversized / password-protected files | Signature check, size and page limits, clear messages |
| Tesseract missing | Actionable install error; extraction is never faked |
| Ambiguous dates | Numeric dates read day-first; an informational note is recorded when MM/DD would differ |

## Why Flask, dataclasses and unittest (and not Streamlit, Pydantic, PyMuPDF, pytest)

The brief lets the candidate choose the stack and names Flask. The sandbox this project was built and verified in had no
network and none of Streamlit, Pydantic, PyMuPDF or pytest installed, and the project's rule was that every claim be
checked by actually running it. So it uses what could be exercised end to end: Flask + a hand-built UI (driven in a real
headless browser during development), `pdfplumber`/`pypdfium2` for PDFs, standard-library dataclasses with an explicit
coercion gate in place of Pydantic models, and `unittest`-style tests (which `pytest` also collects). Swapping the schema to Pydantic would
touch only `src/schemas/invoice.py`.

## Extending it

* **New provider** — add a class with `complete(system, user, history) -> LLMResponse` (see `llm_client.py`).
* **New layout for the rules** — add label patterns in `rules_extractor.py`, add a template + specs to the generator, rerun the evaluation.
* **New check** — add a function returning `CheckResult` in `arithmetic_validator.py`; it appears in the UI, JSON and exports automatically.
* **Persistence / batch API** — the pipeline is a pure function of bytes → result; wrap it in a queue and a store.
