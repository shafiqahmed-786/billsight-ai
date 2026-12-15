# Walkthrough script (target 4:30, hard limit 5:00)

**You must record this yourself** (Loom, or a screen recorder + Google Drive set to "anyone with the link"; open the link in a
private window before submitting). Everything below uses features that exist in this build. Rehearse once so the
timings hold. Speak in your own words: you will be asked to explain every part in the interview.

## Before you press record (2 minutes)

* `python app.py`, open <http://127.0.0.1:5000>, zoom the browser to ~110 % so text is readable on video.
* Decide which engine you will show. With no key the header chip says **"LLM not configured: rules fallback active"**
  (honest, and fine to show). If you add a key to `.env` first, show an LLM run as well and say which model you used.
* Have `evaluation/evaluation_report.md` open in another tab and the repo open in your editor.

## Script

**0:00 – 0:25 · What it is**
> "This is BillSight AI. You give it a PDF or a phone photo of an Indian GST invoice and it returns structured JSON:
> seller and buyer, GSTINs, invoice number and date, line items with HSN, quantity and rate, the tax split and the total,
> and it checks the GSTINs and whether the arithmetic reconciles. Every mismatch is flagged; nothing is silently corrected."

Show the empty state. Point at the chips: Tesseract OCR ready, engine status, tolerance.

**0:25 – 1:25 · A photo with a real error**
Choose sample **`img16_modern_photo_wrong_total_tax.jpg`** → *Extract sample*.
> "This is a synthetic phone photo: skewed, shadowed, with perspective. It goes through perspective correction, shadow
> removal and OCR."

* Show the document **next to** the extracted fields (Overview tab: seller, buyer, GSTIN badges, invoice number/date).
* Click **Line items**: the ✓ marks per line (quantity × rate).
* Click **Checks**: the red *Total tax* and *Grand total* cards, each with **reported / calculated / difference**.
> "The invoice prints total tax as 7,270.20 but CGST plus SGST is 7,225.20. It reports both numbers and does not fix
> either. The stamp says Mismatch, 6 passed, 2 failed."
* Open the *Rule-by-rule* detail under a GSTIN, then say: "Format and checksum only, not proof of registration."
* Scroll to *Extraction notes*: GSTIN characters OCR confused (O vs 0) were repaired **only because the checksum then
  passes**, and the change is listed.

**1:25 – 2:05 · Edit and re-validate**
Go to **Taxes & totals** and change **only** *Total tax* from `7270.20` to `7225.20` (what CGST + SGST add up to).
> "Edits are sent back to the server and every check is recomputed, so the page can't show a result the server didn't
> compute. Both red checks turn green: the printed grand total was right all along, only the printed total tax was wrong."

Point at the stamp: it goes from red *Mismatch* to amber **Review**, not green, and the header now says *edited by you*.
> "It stays amber on purpose: the two GSTINs were corrected by the OCR repair, so they aren't verbatim in the document text.
> The fix is only accepted because the checksum passes, but a human should still look."
(Optional: type a nonsense invoice number and show the 'not found in the document text' warning appear.)

**2:05 – 2:35 · Export**
Click **JSON**, **CSV**, **Excel** (show one file opening). Mention: same data as on screen, re-validated before export,
CSV/Excel cells are protected against formula injection.

**2:35 – 3:05 · Digital PDF and multi-page**
*New document* → **`inv01_classic_digital.pdf`**: green *Reconciled* stamp, text layer used (no OCR).
Then **`inv06_modern_digital_multipage.pdf`**: use the page arrows, 20 line items from two pages in order.

**3:05 – 3:25 · Unsafe input**
Drop a text file renamed `.pdf`: clear error from the signature check. (One sentence: size/page limits, corrupt and
password-protected PDFs, missing Tesseract all give specific messages.)

**3:25 – 4:15 · How it works (editor, quickly)**
Show `src/pipeline.py` and the diagram in `docs/architecture.md`:
> "Read, extract, schema gate, validate. Extraction is an LLM through one OpenAI-compatible interface (Gemini, Groq,
> OpenRouter, Ollama), with a strict prompt that says never invent and never fix arithmetic, JSON parsing with one repair
> retry, and retries only for transient errors. With no key it uses a deterministic rules extractor, always labelled as a
> fallback. Validation lives in its own modules, tested on ground truth separately from extraction."

**4:15 – 4:50 · Evaluation and cost (report tab)**
Open `evaluation/evaluation_report.md`:
> "24 synthetic documents: PDFs, scans and photos, five layouts. This run used the rules fallback because I had no LLM
> key in this environment, and the report says so; I haven't measured the LLM. On the four layouts I developed against,
> the rules get most documents exactly right; on the held-out layout I didn't tune on, they drop, which is why the LLM path
> exists. Every deliberate arithmetic error was caught. Failures and their causes are listed. Cost: local OCR and rules
> cost nothing per call; an LLM run is projected at roughly ₹3 to ₹13 per 100 requests depending on model, clearly marked as a
> projection from the actual prompt size."

(Read the **current** numbers from your report; do not quote numbers from this script.)

**4:50 – 5:00 · Close**
> "Limits: synthetic data, GSTIN checks are format-only, and the rules fallback is narrow. Next step is running the LLM
> evaluation and adding real, consented samples."

## Things only you can do

1. (Optional but recommended) Add your own API key (e.g. `GEMINI_API_KEY` or `GROQ_API_KEY`) in `.env` with `LLM_PROVIDER=gemini` (or `groq`), run `python evaluation/run_evaluation.py --mode llm`, and quote *those* numbers; keep the report generated by that run. You can also compare rules vs LLM on a single invoice with `python evaluation/compare_engines.py <invoice>`.
2. Record the video, set sharing to "anyone with the link", test it in a private window.
3. Create the GitHub repository (public, or share access), push (check `git status` shows no `.env`), and test the repo link in a private window.
4. Submit through the Task Submission Form before the deadline stated in your task email.
