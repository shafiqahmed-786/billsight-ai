Written by hand after reading the failure table in section 5. It names documents and causes only; the numbers live in the tables above.

### What worked
* **Totals and tax were never the problem.** Every grand total, subtotal and CGST/SGST/IGST/cess figure was extracted correctly, including on photos and scans. Digits that sit in clean, right-aligned columns survive OCR well.
* **No deliberate arithmetic error was missed**, and in every one of those documents the *specific* check designed to fail (line, subtotal, total tax, CGST≠SGST or grand total) did fail. On ground-truth input the validators were exact, so any remaining error is an extraction error, not a validation error.
* **Extraction mistakes were surfaced rather than hidden.** An unreadable date (`img12`) became a "missing required field" warning; unreadable line items (`heldout03`, `heldout04`) failed the line-items check and set `needs_review`; a misread buyer GSTIN (`inv09`) failed the format/checksum test. In each case a human is pointed at the right field.

### Where it struggled, and why

| Cause | Documents | What happened |
|---|---|---|
| **Layout the rules were not written for** (held-out "boxed" layout) | all 4 `heldout*` | The label `Inv. No.` is not matched, so the invoice number is null every time. The serial-number header `No.` is not recognised as a column, so the row number leaks into the description (`1 Black Pepper ...`) on both digital PDFs. These are rule gaps, not OCR errors, and they are exactly what an LLM (which reads the page rather than matching labels) is meant to cover. |
| **OCR of a shaded, fully-gridded table header** | `heldout03`, `heldout04` | Tesseract turned the grey header row and cell borders into junk, so the table header was never found and **no line items** were returned. The totals block and header fields, which have no grid, read fine. |
| **Segmentation of a large all-caps title** | `heldout03`, `heldout04` | The seller name is split into several segments and only the first is taken (`MALABAR`, `ILGIRI`). The segment-gap threshold is tuned for body text. |
| **Single-character OCR misreads in otherwise good text** | `img12` (date `12-Jan` read as `42-Jan`), `img16` (`3 m` read as `3m`), `img18` (`1` read as `I` in a GSTIN), `inv08` (unit `Btl` read as `Bt`), `inv09` (`C` read as `G` in a GSTIN; an HSN `7217` read as `PANE`) | Digits and capitals are the weak point: 1/I, 0/O, C/G, and a dropped space. The rules never "fix" these silently. The unreadable date is kept as printed and flagged; the damaged HSN is left empty and flagged; the misread GSTINs are caught by the checksum. |
| **Checksum collision** | `img18` | This GSTIN had a deliberately wrong check character *and* the OCR misread `1`→`I`. By chance the misread string's checksum equals the printed check character (`X`), so it is reported `valid`. A mod-36 check character catches ~35 of 36 random errors, not all of them. It is a format check, not proof of registration. |

### One bug found and fixed during development (documented for honesty)
An early despeckling step removed decimal points from amounts (`20,480.00` became `20,480 00`) because a period is also a tiny isolated blob. It now removes a speck only if no other ink lies within a few pixels, which keeps decimal points and commas. This is why the OCR text is examined, not just the final JSON.

### What would improve it, in priority order
1. **Run the LLM path** (`--mode llm`) and compare per layout. The rules fallback is intentionally narrow; the held-out result shows how brittle label matching is, and layout-agnostic reading is the main reason to use an LLM. This evaluation did **not** run it (no API key), so the LLM's accuracy is unknown.
2. **Remove table grid lines and shaded fills before OCR** (morphological line removal) so gridded, shaded tables read like plain ones.
3. **Second OCR pass on numeric regions** (digit-only whitelist, different page-segmentation mode) and agreement checks between passes, to cut 0/O, 1/I and dropped-space errors.
4. **Use arithmetic as a repair *suggestion*, never a silent fix**: when exactly one number would make a check pass, show it as a suggested correction for a human to accept.
5. **More layouts and real documents.** Five synthetic layouts say little about real invoices; a few dozen real, consented samples would be the next test.
