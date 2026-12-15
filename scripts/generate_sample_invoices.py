"""Generate the synthetic evaluation set: 24 Indian GST invoices + ground-truth JSON.

    python scripts/generate_sample_invoices.py

* 9 digital PDFs (text layer), 3 scanned-style PDFs (image only, no text layer) and 12
  phone-photo-style images (perspective, rotation, shadow, uneven light, noise, JPEG).
* 5 layouts (the 5th, "boxed", is a held-out layout used only for evaluation), CGST+SGST and IGST invoices, cess, discounts, freight, round-off,
  multi-page, missing optional fields, invalid GSTINs and deliberately wrong totals.
* All names, addresses and GSTINs are invented. GSTINs are generated with a valid checksum
  unless a case deliberately breaks them. Tax rates are illustrative, not tax advice.
* Fixed random seed -> identical output on every run.

Ground truth records what is PRINTED on each invoice (including deliberate errors) plus the
validation outcome the error was designed to trigger. It is computed here from the invoice
specification, independently of the project's validators.
"""
from __future__ import annotations

import io
import json
import random
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.validation.gstin_validator import STATE_CODES, gstin_checksum  # noqa: E402

SEED = 20261211
OUT_INV = ROOT / "sample_data" / "invoices"
OUT_GT = ROOT / "sample_data" / "ground_truth"
W, H = A4
FOOTER = "Synthetic sample generated for software testing. Not a real invoice."

RUPEE_FONT = "Helvetica"
for candidate in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
    if Path(candidate).exists():
        pdfmetrics.registerFont(TTFont("RupeeSans", candidate))
        RUPEE_FONT = "RupeeSans"
        break


def money(x) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"), ROUND_HALF_UP)


def gstin(state: str, pan: str, entity: str = "1") -> str:
    base = f"{state}{pan}{entity}Z"
    return base + gstin_checksum(base)


# ------------------------------------------------------------------ fictional parties
SELLERS = {
    "sahyadri": ("Sahyadri Electricals Pvt Ltd", "29", "AAKCS4821M",
                 ["No. 14, 2nd Cross, Peenya Industrial Area", "Bengaluru, Karnataka - 560058"]),
    "konkan": ("Konkan Spice Traders", "27", "AAQFK7310B",
               ["Shop 7, Market Yard, Gokhale Road", "Ratnagiri, Maharashtra - 415612"]),
    "nilgiri": ("Nilgiri Textile Mills LLP", "33", "AAJFN2268K",
                ["SF No. 212, Avinashi Road", "Coimbatore, Tamil Nadu - 641014"]),
    "deccan": ("Deccan Office Supplies", "36", "BRKPD5512L",
               ["Plot 9, Ashok Nagar Main Road", "Hyderabad, Telangana - 500020"]),
    "gangotri": ("Gangotri Pharma Distributors", "05", "AAHFG8841Q",
                 ["12 Rajpur Road", "Dehradun, Uttarakhand - 248001"]),
    "marudhar": ("Marudhar Handicrafts", "08", "CXLPM3307N",
                 ["Near Sardar Market, Girdikot", "Jodhpur, Rajasthan - 342001"]),
    "sabarmati": ("Sabarmati Steel Works Pvt Ltd", "24", "AAMCS6624R",
                  ["Survey No. 88, Phase II, GIDC Vatva", "Ahmedabad, Gujarat - 382445"]),
    "malabar": ("Malabar Coir Products", "32", "AAPFM4410D",
                ["Coir Board Road, Kalavoor", "Alappuzha, Kerala - 688522"]),
    "indraprastha": ("Indraprastha Cloud Services Pvt Ltd", "07", "AAFCI9035H",
                     ["Unit 402, Okhla Industrial Estate Phase III", "New Delhi, Delhi - 110020"]),
    "brahmaputra": ("Brahmaputra Tea Company", "18", "AAGFB1179C",
                    ["Tea Auction Centre Road, Dispur", "Guwahati, Assam - 781006"]),
}
BUYERS = {
    "kaveri": ("Kaveri Hospitality LLP", "29", "AAKFK3348J", ["21, Residency Road", "Bengaluru, Karnataka - 560025"]),
    "hampi": ("Hampi Interiors", "29", "DMRPH6120A", ["88, 4th Main, Jayanagar", "Bengaluru, Karnataka - 560041"]),
    "vrindavan": ("Vrindavan Retail Pvt Ltd", "27", "AAHCV5590E",
                  ["Office 3B, Laxmi Industrial Estate, Andheri West", "Mumbai, Maharashtra - 400053"]),
    "arunodaya": ("Arunodaya Schools Trust", "33", "AABTA6612F", ["45, Gandhipuram 3rd Street", "Coimbatore, Tamil Nadu - 641012"]),
    "lotus": ("Lotus Kitchenware", "33", "AAEFL2091M", ["7, Big Bazaar Street", "Tiruppur, Tamil Nadu - 641604"]),
    "narmada": ("Narmada Foods Pvt Ltd", "23", "AAJCN7782P", ["Plot 17, Sector F, Sanwer Road", "Indore, Madhya Pradesh - 452015"]),
    "charminar": ("Charminar Medicals", "36", "AFUPC4471K", ["5-9-22, Abids Road", "Hyderabad, Telangana - 500001"]),
    "thar": ("Thar Desert Resorts", "08", "AAKFT5521G", ["Sam Sand Dunes Road", "Jaisalmer, Rajasthan - 345001"]),
    "ganga": ("Ganga Logistics Pvt Ltd", "09", "AACCG3318N", ["B-12, Transport Nagar", "Lucknow, Uttar Pradesh - 226012"]),
    "yamuna": ("Yamuna Software Labs Pvt Ltd", "07", "AAECY6604B", ["3rd Floor, Nehru Place", "New Delhi, Delhi - 110019"]),
    "meera": ("Meera Iyer", None, None, ["Flat 2A, Sea View Apartments", "Kochi, Kerala - 682011"]),
    "arjun": ("Arjun Nair", None, None, ["TC 15/432, Vazhuthacaud", "Thiruvananthapuram, Kerala - 695014"]),
}

CATALOG = {
    "sahyadri": [("LED Panel Light 18W", "9405", "Nos", 420.00), ("Copper Wire 1.5 sq mm (90 m)", "8544", "Roll", 1850.00),
                 ("MCB 32A Double Pole", "8536", "Nos", 365.00), ("Modular Switch 6A", "8536", "Nos", 48.50),
                 ("Ceiling Fan 1200 mm", "8414", "Nos", 2390.00)],
    "konkan": [("Black Pepper Malabar Garbled", "0904", "Kg", 640.00), ("Turmeric Powder", "0910", "Kg", 185.00),
               ("Green Cardamom 8 mm", "0908", "Kg", 2450.00), ("Kokum Dried", "0813", "Kg", 320.00),
               ("Cloves Whole", "0907", "Kg", 1120.00)],
    "nilgiri": [("Cotton Bedsheet Double", "6304", "Pcs", 799.00, 5), ("Terry Towel 500 GSM", "6302", "Pcs", 345.00, 5),
                ("Polyester Curtain 7 ft", "6303", "Pcs", 1240.00, 18), ("Pillow Cover Set", "6304", "Set", 260.00, 5)],
    "deccan": [("A4 Copier Paper 75 GSM", "4802", "Ream", 289.00), ("Ball Pen Blue (Box of 50)", "9608", "Box", 240.00),
               ("Office Chair Mesh Back", "9401", "Nos", 4850.00), ("Stapler Heavy Duty", "8472", "Nos", 615.00),
               ("Whiteboard Marker Set", "9608", "Set", 180.00)],
    "gangotri": [("Paracetamol 500 mg (Strip of 10)", "3004", "Strip", 18.75), ("Hand Sanitizer 500 ml", "3808", "Btl", 145.00),
                 ("Surgical Gloves (Box of 100)", "4015", "Box", 410.00), ("ORS Sachet 21 g", "3004", "Pkt", 22.50)],
    "marudhar": [("Sheesham Wood Side Table", "9403", "Nos", 3650.00), ("Block Print Cushion Cover", "6304", "Pcs", 290.00),
                 ("Brass Diya Set", "7418", "Set", 840.00), ("Camel Leather Mojari", "6403", "Pair", 1150.00)],
    "sabarmati": [("TMT Bar 12 mm Fe500", "7214", "MT", 54500.00), ("MS Angle 50x50x5", "7216", "Kg", 62.40),
                  ("MS Plate 6 mm", "7208", "Kg", 68.75), ("Binding Wire 18 G", "7217", "Kg", 84.00),
                  ("GI Pipe 1 inch", "7306", "Mtr", 212.00), ("MS Channel 100x50", "7216", "Kg", 64.10)],
    "malabar": [("Coir Door Mat 60x90 cm", "5702", "Pcs", 425.00, 5), ("Coir Rope 10 mm (50 m)", "5607", "Roll", 690.00, 5),
                ("Rubberised Coir Mattress", "9404", "Nos", 7800.00, 18)],
    "indraprastha": [("Cloud Hosting Standard Plan (Monthly)", "998315", "Month", 12500.00),
                     ("Annual Software Support", "998314", "Yr", 45000.00), ("Laptop 14 inch i5 16GB", "8471", "Nos", 58900.00),
                     ("Wireless Mouse", "8471", "Nos", 699.00), ("USB-C Docking Station", "8473", "Nos", 8450.00),
                     ("Network Switch 24 Port", "8517", "Nos", 15600.00), ("Cat6 Patch Cord 2 m", "8544", "Nos", 145.00),
                     ("SSL Certificate (1 Year)", "998315", "Nos", 3200.00), ("Monitor 24 inch IPS", "8528", "Nos", 11200.00),
                     ("USB Keyboard", "8471", "Nos", 849.00), ("UPS 1 kVA Line Interactive", "8504", "Nos", 6350.00),
                     ("HDMI Cable 3 m", "8544", "Nos", 390.00), ("Webcam 1080p", "8525", "Nos", 2750.00),
                     ("Laptop Backpack", "4202", "Nos", 1490.00), ("Firewall Licence (Annual)", "998315", "Nos", 28500.00),
                     ("Managed Backup Service 1 TB", "998315", "Month", 4200.00), ("Printer Toner Cartridge", "8443", "Nos", 3150.00),
                     ("Email Seat Business (Annual)", "998315", "Nos", 2100.00), ("Rack Installation Service", "998713", "Job", 9500.00),
                     ("Wi-Fi Access Point", "8517", "Nos", 7400.00)],
    "brahmaputra": [("Assam CTC Tea 1 kg", "0902", "Kg", 310.00), ("Orthodox Leaf Tea 250 g", "0902", "Pkt", 145.00),
                    ("Green Tea Bags (100)", "0902", "Box", 265.00), ("Packaged Iced Tea 24 x 250 ml", "2202", "Case", 480.00)],
}


# ------------------------------------------------------------------ specification of the 20 cases
def item(seller: str, index: int, qty: float, *, hsn_missing: bool = False):
    entry = CATALOG[seller][index]
    desc, hsn, unit, rate = entry[:4]
    rate_pct = entry[4] if len(entry) > 4 else None
    return {"description": desc, "hsn_code": None if hsn_missing else hsn, "quantity": qty, "unit": unit,
            "rate": rate, "tax_rate": rate_pct}


SPECS = [
    dict(id="inv01_classic_digital", output="pdf", template="classic", seller="sahyadri", buyer="kaveri",
         number="SE/2026-27/0142", date="14/08/2026", iso="2026-08-14", gst=18, round_off=True,
         items=[item("sahyadri", 0, 25), item("sahyadri", 1, 4), item("sahyadri", 2, 12)]),
    dict(id="inv02_modern_digital", output="pdf", template="modern", seller="konkan", buyer="kaveri",
         number="KST-1043", date="05-Mar-2026", iso="2026-03-05", gst=5, discount=500,
         items=[item("konkan", 0, 15), item("konkan", 1, 40), item("konkan", 2, 3.5), item("konkan", 4, 6)]),
    dict(id="inv03_compact_digital", output="pdf", template="compact", seller="nilgiri", buyer="arunodaya",
         number="NTM/TN/311", date="21st July 2026", iso="2026-07-21", per_line=True, round_off=True,
         other=("Freight Charges", 250), rupee=True,
         items=[item("nilgiri", 0, 30), item("nilgiri", 1, 60), item("nilgiri", 2, 8)]),
    dict(id="inv04_ledger_digital", output="pdf", template="ledger", seller="brahmaputra", buyer="narmada",
         number="BTC/25-26/7781", date="2026-01-19", iso="2026-01-19", gst=18, cess=12,
         items=[item("brahmaputra", 0, 120), item("brahmaputra", 3, 40), item("brahmaputra", 2, 24)]),
    dict(id="inv05_classic_digital_wrong_total", output="pdf", template="classic", seller="deccan", buyer="charminar",
         number="DOS/0921/26", date="02/02/2026", iso="2026-02-02", gst=18, round_off=True,
         items=[item("deccan", 0, 50), item("deccan", 1, 10), item("deccan", 3, 4), item("deccan", 4, 12)],
         error=dict(kind="grand_total", delta=100)),
    dict(id="inv06_modern_digital_multipage", output="pdf", template="modern", seller="indraprastha", buyer="yamuna",
         number="ICS-2026-0451", date="30-Sep-2026", iso="2026-09-30", gst=18, rows_per_page=13,
         items=[item("indraprastha", i, q) for i, q in enumerate([3, 1, 4, 10, 4, 2, 25, 2, 6, 10, 3, 12, 5, 8, 1, 3, 6, 15, 1, 5])]),
    dict(id="inv07_compact_digital_b2c", output="pdf", template="compact", seller="malabar", buyer="meera",
         number="26-27/KL/0045", date="11.11.2026", iso="2026-11-11", per_line=True, round_off=True,
         items=[item("malabar", 0, 4), item("malabar", 1, 2), item("malabar", 2, 1)]),
    dict(id="inv08_classic_scanned_bad_seller_gstin", output="scan_pdf", template="classic", seller="gangotri", buyer="ganga",
         number="GPD/2026/118", date="17/04/2026", iso="2026-04-17", gst=5, round_off=True,
         seller_gstin_override=lambda: gstin("40", "AAHFG8841Q"),
         items=[item("gangotri", 0, 400), item("gangotri", 1, 48), item("gangotri", 2, 20)]),
    dict(id="inv09_ledger_scanned_line_error", output="scan_pdf", template="ledger", seller="sabarmati", buyer="vrindavan",
         number="SSW/GJ/26-27/078", date="09-06-2026", iso="2026-06-09", gst=18,
         items=[item("sabarmati", 0, 2.35), item("sabarmati", 1, 850), item("sabarmati", 3, 120)],
         error=dict(kind="line_amount", line=1, delta=50)),
    dict(id="inv10_modern_scanned_missing_hsn", output="scan_pdf", template="modern", seller="marudhar", buyer="thar",
         number="MH/1187", date="Oct 3, 2026", iso="2026-10-03", gst=5, round_off=True,
         items=[item("marudhar", 0, 4), item("marudhar", 1, 20, hsn_missing=True), item("marudhar", 2, 6)]),
    dict(id="img11_classic_photo", output="photo_jpg", template="classic", seller="sahyadri", buyer="hampi",
         number="SE/2026-27/0310", date="22/05/2026", iso="2026-05-22", gst=18, round_off=True,
         items=[item("sahyadri", 4, 6), item("sahyadri", 3, 40), item("sahyadri", 0, 10)]),
    dict(id="img12_modern_photo_igst", output="photo_jpg", template="modern", seller="konkan", buyer="arunodaya",
         number="KST-1188", date="12-Jan-2026", iso="2026-01-12", gst=5, discount=250,
         items=[item("konkan", 3, 25), item("konkan", 2, 2), item("konkan", 1, 18)]),
    dict(id="img13_compact_photo_wrong_subtotal", output="photo_png", template="compact", seller="nilgiri", buyer="lotus",
         number="NTM/TN/402", date="3rd June 2026", iso="2026-06-03", per_line=True, round_off=True,
         items=[item("nilgiri", 3, 40), item("nilgiri", 1, 24)], error=dict(kind="subtotal", delta=200)),
    dict(id="img14_ledger_photo_cess", output="photo_jpeg", template="ledger", seller="brahmaputra", buyer="vrindavan",
         number="BTC/26-27/0193", date="2026-08-28", iso="2026-08-28", gst=18, cess=12,
         items=[item("brahmaputra", 3, 60), item("brahmaputra", 1, 80)]),
    dict(id="img15_classic_photo_short_buyer_gstin", output="photo_jpg", template="classic", seller="deccan", buyer="charminar",
         number="DOS/1102/26", date="15/09/2026", iso="2026-09-15", gst=18, round_off=True,
         buyer_gstin_override=lambda: gstin("36", "AFUPC4471K")[:14],
         items=[item("deccan", 2, 2), item("deccan", 0, 20)]),
    dict(id="img16_modern_photo_wrong_total_tax", output="photo_jpg", template="modern", seller="indraprastha", buyer="yamuna",
         number="ICS-2026-0533", date="19-Nov-2026", iso="2026-11-19", gst=18,
         items=[item("indraprastha", 0, 2), item("indraprastha", 7, 4), item("indraprastha", 11, 6)],
         error=dict(kind="total_tax", delta=45)),
    dict(id="img17_compact_photo_b2c", output="photo_png", template="compact", seller="malabar", buyer="arjun",
         number="26-27/KL/0061", date="07.12.2026", iso="2026-12-07", per_line=True, round_off=True,
         items=[item("malabar", 1, 3), item("malabar", 0, 2)]),
    dict(id="img18_ledger_photo_bad_buyer_checksum", output="photo_jpg", template="ledger", seller="gangotri", buyer="ganga",
         number="GPD/2026/141", date="2026-03-14", iso="2026-03-14", gst=5,
         buyer_gstin_override=lambda: gstin("09", "AACCG3318N")[:14] + "X",
         items=[item("gangotri", 3, 300), item("gangotri", 1, 36)]),
    dict(id="img19_classic_photo_sgst_mismatch", output="photo_jpeg", template="classic", seller="marudhar", buyer="thar",
         number="MH/1203", date="26/10/2026", iso="2026-10-26", gst=5, round_off=True,
         items=[item("marudhar", 3, 8), item("marudhar", 2, 5)], error=dict(kind="sgst", delta=15)),
    dict(id="img20_modern_photo_igst", output="photo_jpg", template="modern", seller="sabarmati", buyer="narmada",
         number="SSW/GJ/26-27/112", date="04-Dec-2026", iso="2026-12-04", gst=18,
         items=[item("sabarmati", 1, 420), item("sabarmati", 2, 260), item("sabarmati", 3, 75),
                item("sabarmati", 4, 120), item("sabarmati", 5, 310), item("sabarmati", 0, 1.2)]),
]

# Held-out layout ("boxed"): added AFTER the rules extractor was developed and never used to tune it.
SPECS += [
    dict(id="heldout01_boxed_digital", output="pdf", template="boxed", split="heldout", seller="konkan", buyer="vrindavan",
         number="KST/26/2207", date="18-08-2026", iso="2026-08-18", gst=5, round_off=True,
         items=[item("konkan", 0, 22), item("konkan", 3, 12), item("konkan", 4, 3.5), item("konkan", 1, 30)]),
    dict(id="heldout02_boxed_digital_igst", output="pdf", template="boxed", split="heldout", seller="deccan", buyer="kaveri",
         number="DOS/2026/0457", date="03-12-2026", iso="2026-12-03", gst=18, discount=300,
         items=[item("deccan", 2, 3), item("deccan", 3, 5), item("deccan", 0, 40)]),
    dict(id="heldout03_boxed_photo", output="photo_jpg", template="boxed", split="heldout", seller="malabar", buyer="lotus",
         number="MCP/0912", date="27-09-2026", iso="2026-09-27", gst=5, round_off=True,
         items=[item("malabar", 0, 10), item("malabar", 1, 6)]),
    dict(id="heldout04_boxed_photo_wrong_total", output="photo_png", template="boxed", split="heldout", seller="nilgiri", buyer="arunodaya",
         number="NTM/TN/518", date="11-10-2026", iso="2026-10-11", gst=5,
         items=[item("nilgiri", 0, 25), item("nilgiri", 1, 18), item("nilgiri", 3, 30)],
         error=dict(kind="grand_total", delta=75)),
]

EXPECTED_FAILS = {
    "grand_total": ["grand_total_reconciliation"],
    "line_amount": ["line_qty_x_rate"],
    "subtotal": ["subtotal_vs_lines", "grand_total_reconciliation"],
    "total_tax": ["total_tax_vs_components", "grand_total_reconciliation"],
    "sgst": ["cgst_equals_sgst"],
}


# ------------------------------------------------------------------ invoice arithmetic
def compute(spec: dict) -> dict:
    s_name, s_state, s_pan, s_addr = SELLERS[spec["seller"]]
    b_name, b_state, b_pan, b_addr = BUYERS[spec["buyer"]]
    seller_gstin = spec["seller_gstin_override"]() if "seller_gstin_override" in spec else gstin(s_state, s_pan)
    buyer_gstin = (spec["buyer_gstin_override"]() if "buyer_gstin_override" in spec
                   else (gstin(b_state, b_pan) if b_pan else None))
    intra = b_state is None or s_state == b_state
    error = spec.get("error") or {}

    lines = []
    for idx, it in enumerate(spec["items"]):
        amount = money(Decimal(str(it["quantity"])) * Decimal(str(it["rate"])))
        if error.get("kind") == "line_amount" and error["line"] == idx:
            amount += money(error["delta"])
        lines.append({**it, "amount": amount,
                      "tax_rate": it["tax_rate"] if spec.get("per_line") else None})
    subtotal = sum((ln["amount"] for ln in lines), Decimal("0"))
    discount = money(spec.get("discount", 0))
    taxable = subtotal - discount
    cgst = sgst = igst = Decimal("0")
    if spec.get("per_line"):
        for ln in lines:
            if intra:
                half = money(ln["amount"] * Decimal(str(ln["tax_rate"])) / 200)
                cgst += half
                sgst += half
            else:
                igst += money(ln["amount"] * Decimal(str(ln["tax_rate"])) / 100)
    elif intra:
        cgst = sgst = money(taxable * Decimal(spec["gst"]) / 200)
    else:
        igst = money(taxable * Decimal(spec["gst"]) / 100)
    if error.get("kind") == "sgst":
        sgst += money(error["delta"])
    cess = money(taxable * Decimal(spec["cess"]) / 100) if spec.get("cess") else Decimal("0")
    total_tax = cgst + sgst + igst + cess
    other_label, other_amt = spec.get("other", (None, 0))
    other = money(other_amt)
    pre_round = taxable + total_tax + other
    grand = pre_round.quantize(Decimal("1"), ROUND_HALF_UP) if spec.get("round_off") else pre_round
    round_off = grand - pre_round

    printed_subtotal = subtotal + (money(error["delta"]) if error.get("kind") == "subtotal" else 0)
    printed_total_tax = total_tax + (money(error["delta"]) if error.get("kind") == "total_tax" else 0)
    printed_grand = grand + (money(error["delta"]) if error.get("kind") == "grand_total" else 0)
    return dict(
        seller=dict(name=s_name, gstin=seller_gstin, address=", ".join(s_addr), state=s_state, addr_lines=s_addr),
        buyer=dict(name=b_name, gstin=buyer_gstin, address=", ".join(b_addr), state=b_state, addr_lines=b_addr),
        intra=intra, lines=lines, subtotal=printed_subtotal, discount=discount, cgst=cgst, sgst=sgst,
        igst=igst, cess=cess, total_tax=printed_total_tax, other_label=other_label, other=other,
        round_off=round_off, grand_total=printed_grand, rate=spec.get("gst"), cess_rate=spec.get("cess"),
    )


# ------------------------------------------------------------------ number formatting
def fmt_indian(x: Decimal) -> str:
    sign = "-" if x < 0 else ""
    whole, frac = f"{abs(x):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{sign}{whole}.{frac}"


def fmt_plain(x: Decimal) -> str:
    return f"{x:.2f}"


def fmt_qty(q: float) -> str:
    return f"{q:g}"


ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
        "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def words_below_100(n: int) -> str:
    return ONES[n] if n < 20 else (TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else ""))


def rupees_in_words(x: Decimal) -> str:
    n = int(x)
    parts = []
    for div, name in ((10_000_000, "Crore"), (100_000, "Lakh"), (1000, "Thousand"), (100, "Hundred")):
        if n >= div:
            parts.append(f"{words_below_100(n // div)} {name}")
            n %= div
    if n:
        parts.append(words_below_100(n))
    paise = int((x - int(x)) * 100)
    text = "Rupees " + " ".join(parts or ["Zero"])
    if paise:
        text += f" and {words_below_100(paise)} Paise"
    return text + " Only"


# ------------------------------------------------------------------ PDF templates
class Pen:
    def __init__(self, c, font="Helvetica"):
        self.c, self.font = c, font

    def text(self, x, y, s, size=9, bold=False, align="left", font=None, color="#1d1d1d"):
        name = font or (self.font + "-Bold" if bold and self.font == "Helvetica" else self.font)
        self.c.setFont(name, size)
        self.c.setFillColor(HexColor(color))
        {"left": self.c.drawString, "right": self.c.drawRightString, "center": self.c.drawCentredString}[align](x, y, s)

    def rule(self, x1, y, x2, width=0.6, color="#444444", dash=None):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(*(dash or [1, 0]))
        self.c.line(x1, y, x2, y)
        self.c.setDash(1, 0)


def footer(pen: Pen, page: int, pages: int):
    pen.text(W / 2, 22, FOOTER, size=6.5, align="center", color="#666666")
    if pages > 1:
        pen.text(W - 40, 22, f"Page {page} of {pages}", size=7, align="right")


def totals_rows(d: dict, fmt, labels: dict, rupee_prefix: str = "") -> list[tuple[str, str, bool]]:
    rows = [(labels["subtotal"], fmt(d["subtotal"]), False)]
    if d["discount"]:
        rows.append((labels["discount"], "-" + fmt(d["discount"]), False))
    if d["cgst"] or d["sgst"]:
        half = f"{d['rate'] / 2:g}%" if d["rate"] else ""
        rows.append((labels["cgst"].format(half), fmt(d["cgst"]), False))
        rows.append((labels["sgst"].format(half), fmt(d["sgst"]), False))
    if d["igst"]:
        rows.append((labels["igst"].format(f"{d['rate']:g}%" if d["rate"] else ""), fmt(d["igst"]), False))
    if d["cess"]:
        rows.append((labels["cess"].format(f"{d['cess_rate']:g}%"), fmt(d["cess"]), False))
    if labels.get("total_tax"):
        rows.append((labels["total_tax"], fmt(d["total_tax"]), False))
    if d["other"]:
        rows.append((d["other_label"], fmt(d["other"]), False))
    if d["round_off"]:
        rows.append((labels["round_off"], ("+" if d["round_off"] > 0 else "") + fmt(d["round_off"]), False))
    rows.append((labels["grand"], rupee_prefix + fmt(d["grand_total"]), True))
    return rows


def render_classic(c, spec, d):
    pen, fmt = Pen(c), fmt_indian
    pen.text(W / 2, 805, "TAX INVOICE", 14, bold=True, align="center")
    pen.text(W - 40, 805, "Original for Recipient", 7.5, align="right", color="#555555")
    y = 778
    pen.text(40, y, d["seller"]["name"], 13, bold=True)
    for line in d["seller"]["addr_lines"]:
        y -= 13
        pen.text(40, y, line, 9)
    y -= 13
    pen.text(40, y, f"GSTIN: {d['seller']['gstin']}", 9)
    pen.text(300, y, f"State: {STATE_CODES.get(d['seller']['state'], '')}, Code: {d['seller']['state']}", 9)
    y -= 13
    pen.text(40, y, "Phone: +91 90000 0" + spec["id"][3:5] + "11", 9)
    y -= 10
    pen.rule(40, y, W - 40)
    y -= 16
    pen.text(40, y, f"Invoice No: {spec['number']}", 10, bold=True)
    pen.text(360, y, f"Invoice Date: {spec['date']}", 10, bold=True)
    y -= 10
    pen.rule(40, y, W - 40)
    y -= 16
    pen.text(40, y, "Bill To:", 10, bold=True)
    y -= 14
    pen.text(40, y, d["buyer"]["name"], 10, bold=True)
    for line in d["buyer"]["addr_lines"]:
        y -= 13
        pen.text(40, y, line, 9)
    if d["buyer"]["gstin"]:
        y -= 13
        pen.text(40, y, f"GSTIN: {d['buyer']['gstin']}", 9)
    y -= 18
    cols = [(45, "S.No", "left"), (75, "Description of Goods", "left"), (305, "HSN/SAC", "left"),
            (395, "Qty", "right"), (405, "Unit", "left"), (480, "Rate", "right"), (W - 42, "Amount", "right")]
    pen.rule(40, y + 12, W - 40, 1)
    for x, title, align in cols:
        pen.text(x, y, title, 9, bold=True, align=align)
    pen.rule(40, y - 5, W - 40, 0.8)
    for i, ln in enumerate(d["lines"], 1):
        y -= 18
        vals = [str(i), ln["description"], ln["hsn_code"] or "", fmt_qty(ln["quantity"]), ln["unit"],
                fmt(money(ln["rate"])), fmt(ln["amount"])]
        for (x, _, align), v in zip(cols, vals):
            pen.text(x, y, v, 9, align=align)
    y -= 9
    pen.rule(40, y, W - 40, 0.8)
    labels = dict(subtotal="Sub Total", discount="Less: Discount", cgst="CGST @ {}", sgst="SGST @ {}",
                  igst="IGST @ {}", cess="Cess @ {}", round_off="Round Off", grand="Grand Total")
    for label, value, bold in totals_rows(d, fmt, labels):
        y -= 16
        pen.text(360, y, label, 10 if bold else 9, bold=bold)
        pen.text(W - 42, y, value, 10 if bold else 9, bold=bold, align="right")
    y -= 24
    pen.text(40, y, "Amount in words: " + rupees_in_words(d["grand_total"]), 8.5)
    y -= 28
    pen.text(40, y, "Bank: Example Co-operative Bank, A/c 000123456789, IFSC EXMP0000123", 8)
    pen.text(W - 40, y - 30, f"For {d['seller']['name']}", 9, bold=True, align="right")
    pen.text(W - 40, y - 60, "Authorised Signatory", 8.5, align="right")
    footer(pen, 1, 1)


def render_modern(c, spec, d):
    pen, fmt = Pen(c), fmt_plain
    rows_per_page = spec.get("rows_per_page", 30)
    chunks = [d["lines"][i:i + rows_per_page] for i in range(0, len(d["lines"]), rows_per_page)]
    pages = len(chunks)
    serial = 0
    for page_no, chunk in enumerate(chunks, 1):
        if page_no == 1:
            pen.text(40, 800, d["seller"]["name"], 15, bold=True, color="#24305e")
            pen.text(W - 40, 798, "INVOICE", 20, bold=True, align="right", color="#24305e")
            y = 784
            for line in d["seller"]["addr_lines"]:
                pen.text(40, y, line, 9)
                y -= 12
            pen.text(40, y, f"GSTIN {d['seller']['gstin']}", 9)
            meta = [("Invoice #", spec["number"]), ("Date", spec["date"]), ("Due Date", "Within 30 days")]
            my = 770
            for k, v in meta:
                pen.text(395, my, k, 9, color="#555555")
                pen.text(W - 40, my, v, 9, bold=True, align="right")
                my -= 14
            y -= 30
            pen.text(40, y, "Billed To", 10, bold=True, color="#24305e")
            y -= 14
            pen.text(40, y, d["buyer"]["name"], 10, bold=True)
            for line in d["buyer"]["addr_lines"]:
                y -= 12
                pen.text(40, y, line, 9)
            if d["buyer"]["gstin"]:
                y -= 12
                pen.text(40, y, f"GSTIN: {d['buyer']['gstin']}", 9)
            y -= 26
        else:
            pen.text(40, 800, f"Invoice {spec['number']} (continued)", 10, bold=True, color="#24305e")
            y = 770
        cols = [(48, "#", "left"), (70, "Item", "left"), (320, "HSN", "left"), (405, "Qty", "right"),
                (480, "Price", "right"), (W - 48, "Amount", "right")]
        c.setFillColor(HexColor("#e9ecf5"))
        c.rect(40, y - 6, W - 80, 20, stroke=0, fill=1)
        for x, title, align in cols:
            pen.text(x, y, title, 9, bold=True, align=align, color="#24305e")
        for ln in chunk:
            serial += 1
            y -= 19
            vals = [str(serial), ln["description"], ln["hsn_code"] or "", f"{fmt_qty(ln['quantity'])} {ln['unit']}",
                    fmt(money(ln["rate"])), fmt(ln["amount"])]
            for (x, _, align), v in zip(cols, vals):
                pen.text(x, y, v, 9, align=align)
            pen.rule(40, y - 6, W - 40, 0.3, "#c9cde0")
        if page_no == pages:
            labels = dict(subtotal="Subtotal", discount="Discount", cgst="CGST {}", sgst="SGST {}", igst="IGST {}",
                          cess="Cess {}", total_tax="Total GST", round_off="Round Off", grand="Total (INR)")
            y -= 10
            for label, value, bold in totals_rows(d, fmt, labels):
                y -= 17
                pen.text(380, y, label, 10.5 if bold else 9, bold=bold)
                pen.text(W - 48, y, value, 10.5 if bold else 9, bold=bold, align="right")
            y -= 34
            pen.text(40, y, "Thank you for your business. Payment by bank transfer only.", 8.5, color="#555555")
        else:
            pen.text(W - 48, y - 24, "Continued on next page", 8.5, align="right", color="#555555")
        footer(pen, page_no, pages)
        if page_no < pages:
            c.showPage()


def render_compact(c, spec, d, use_rupee: bool):
    pen, fmt = Pen(c), fmt_indian
    cx, left, right = W / 2, 110, W - 110
    y = 800
    pen.text(cx, y, d["seller"]["name"], 14, bold=True, align="center")
    for line in d["seller"]["addr_lines"]:
        y -= 13
        pen.text(cx, y, line, 9, align="center")
    y -= 13
    pen.text(cx, y, f"GSTIN No.: {d['seller']['gstin']}", 9, align="center")
    y -= 22
    pen.text(cx, y, "TAX INVOICE", 11, bold=True, align="center")
    y -= 20
    pen.text(left, y, f"Bill No.: {spec['number']}", 9.5)
    pen.text(right, y, f"Dated: {spec['date']}", 9.5, align="right")
    y -= 15
    pen.text(left, y, f"Customer: {d['buyer']['name']}", 9.5)
    y -= 13
    pen.text(left, y, d["buyer"]["address"], 8.5)
    if d["buyer"]["gstin"]:
        y -= 13
        pen.text(left, y, f"Customer GSTIN: {d['buyer']['gstin']}", 9)
    else:
        y -= 13
        pen.text(left, y, "Customer Mobile: 90000 00000", 9)
    y -= 12
    pen.rule(left, y, right, 0.7, dash=[3, 2])
    y -= 14
    cols = [(left, "Particulars", "left"), (262, "HSN", "left"), (330, "Qty", "right"), (388, "Rate", "right"),
            (425, "GST%", "right"), (right, "Value", "right")]
    for x, title, align in cols:
        pen.text(x, y, title, 9, bold=True, align=align)
    y -= 6
    pen.rule(left, y, right, 0.7, dash=[3, 2])
    for ln in d["lines"]:
        y -= 15
        vals = [ln["description"], ln["hsn_code"] or "", fmt_qty(ln["quantity"]), fmt(money(ln["rate"])),
                f"{ln['tax_rate']:g}%", fmt(ln["amount"])]
        for (x, _, align), v in zip(cols, vals):
            pen.text(x, y, v, 9, align=align)
    y -= 8
    pen.rule(left, y, right, 0.7, dash=[3, 2])
    labels = dict(subtotal="Total Taxable Value", discount="Discount", cgst="CGST", sgst="SGST", igst="IGST",
                  cess="Cess", total_tax="Total GST", round_off="Round Off", grand="Net Amount Payable")
    rupee = "\u20b9 " if use_rupee else "Rs. "
    for label, value, bold in totals_rows(d, fmt, labels, rupee_prefix=rupee):
        y -= 15
        pen.text(270, y, label, 10 if bold else 9, bold=bold)
        pen.text(right, y, value, 10 if bold else 9, bold=bold, align="right",
                 font=(RUPEE_FONT if bold and use_rupee else None))
    y -= 22
    pen.text(left, y, rupees_in_words(d["grand_total"]), 8)
    y -= 18
    pen.text(cx, y, "Goods once sold will be exchanged within 7 days with bill.", 8, align="center", color="#555555")
    footer(pen, 1, 1)


def render_ledger(c, spec, d):
    pen, fmt = Pen(c), fmt_indian
    pen.text(40, 805, "TAX INVOICE", 15, bold=True)
    pen.text(W - 40, 808, f"Invoice No.: {spec['number']}", 9.5, align="right")
    pen.text(W - 40, 794, f"Invoice Date: {spec['date']}", 9.5, align="right")
    pen.rule(40, 784, W - 40, 1)
    lx, rx, y = 40, 315, 768
    pen.text(lx, y, "Supplier:", 9, bold=True, color="#444444")
    pen.text(rx, y, "Details of Receiver (Billed to):", 9, bold=True, color="#444444")
    y -= 14
    pen.text(lx, y, d["seller"]["name"], 10.5, bold=True)
    pen.text(rx, y, d["buyer"]["name"], 10.5, bold=True)
    for sl, bl in zip(d["seller"]["addr_lines"], d["buyer"]["addr_lines"]):
        y -= 13
        pen.text(lx, y, sl, 8.5)
        pen.text(rx, y, bl, 8.5)
    y -= 13
    pen.text(lx, y, f"GSTIN/UIN: {d['seller']['gstin']}", 9)
    if d["buyer"]["gstin"]:
        pen.text(rx, y, f"GSTIN/UIN: {d['buyer']['gstin']}", 9)
    y -= 13
    pen.text(lx, y, f"State Code: {d['seller']['state']}", 9)
    pen.text(rx, y, f"Place of Supply: {STATE_CODES.get(d['buyer']['state'] or d['seller']['state'])}", 9)
    y -= 22
    cols = [(46, "Sr", "left"), (72, "Item Description", "left"), (290, "HSN Code", "left"),
            (410, "Quantity", "right"), (480, "Rate (Rs.)", "right"), (W - 46, "Taxable Value", "right")]
    top = y + 14
    pen.rule(40, top, W - 40, 0.8)
    for x, title, align in cols:
        pen.text(x, y, title, 9, bold=True, align=align)
    pen.rule(40, y - 6, W - 40, 0.8)
    for i, ln in enumerate(d["lines"], 1):
        y -= 18
        vals = [str(i), ln["description"], ln["hsn_code"] or "", f"{fmt_qty(ln['quantity'])} {ln['unit']}",
                fmt(money(ln["rate"])), fmt(ln["amount"])]
        for (x, _, align), v in zip(cols, vals):
            pen.text(x, y, v, 9, align=align)
    y -= 8
    pen.rule(40, y, W - 40, 0.8)
    labels = dict(subtotal="Total Taxable Value", discount="Discount", cgst="CGST @ {}", sgst="SGST @ {}",
                  igst="IGST @ {}", cess="Cess @ {}", total_tax="Total Tax", round_off="Rounding Off",
                  grand="Invoice Total (Rs.)")
    for label, value, bold in totals_rows(d, fmt, labels, rupee_prefix="Rs. "):
        y -= 16
        pen.text(330, y, label, 10 if bold else 9, bold=bold)
        pen.text(W - 46, y, value, 10 if bold else 9, bold=bold, align="right")
    y -= 26
    pen.text(40, y, "Total Invoice Value (in words): " + rupees_in_words(d["grand_total"]), 8.5)
    y -= 16
    pen.text(40, y, "Whether tax is payable on reverse charge: No", 8.5)
    pen.text(W - 40, y - 40, "Authorised Signatory", 9, align="right")
    footer(pen, 1, 1)


def render_boxed(c, spec, d):
    pen, fmt = Pen(c), fmt_indian
    c.setStrokeColor(HexColor("#333333"))
    c.setLineWidth(0.9)
    c.rect(30, 30, W - 60, H - 60)
    pen.text(W / 2, 800, d["seller"]["name"].upper(), 15, bold=True, align="center")
    pen.text(W / 2, 785, ", ".join(d["seller"]["addr_lines"]), 8.5, align="center")
    pen.text(W / 2, 772, f"GST No: {d['seller']['gstin']}", 9, align="center")
    pen.text(W / 2, 750, "TAX INVOICE", 12, bold=True, align="center")
    c.rect(40, 708, W - 80, 28)
    pen.text(48, 719, f"Inv. No.: {spec['number']}", 9.5, bold=True)
    pen.text(W - 48, 719, f"Inv. Date: {spec['date']}", 9.5, bold=True, align="right")
    y = 690
    pen.text(40, y, "Sold To:", 9.5, bold=True)
    y -= 14
    pen.text(40, y, d["buyer"]["name"], 10, bold=True)
    for line in d["buyer"]["addr_lines"]:
        y -= 12
        pen.text(40, y, line, 9)
    if d["buyer"]["gstin"]:
        y -= 12
        pen.text(40, y, f"GST No: {d['buyer']['gstin']}", 9)
    y -= 22
    edges = [40, 68, 280, 345, 400, 475, W - 40]
    titles = [("No.", "center"), ("Product", "left"), ("HSN", "left"), ("Qty", "right"),
              ("Unit Price", "right"), ("Line Total", "right")]

    def row(y_top, values, bold=False, shade=False):
        if shade:
            c.setFillColor(HexColor("#ececec"))
            c.rect(edges[0], y_top - 20, edges[-1] - edges[0], 20, stroke=0, fill=1)
        c.setStrokeColor(HexColor("#333333"))
        c.rect(edges[0], y_top - 20, edges[-1] - edges[0], 20)
        for x in edges[1:-1]:
            c.line(x, y_top, x, y_top - 20)
        for i, ((_, align), v) in enumerate(zip(titles, values)):
            x0, x1 = edges[i], edges[i + 1]
            if align == "left":
                pen.text(x0 + 5, y_top - 14, v, 9, bold=bold)
            elif align == "right":
                pen.text(x1 - 5, y_top - 14, v, 9, bold=bold, align="right")
            else:
                pen.text((x0 + x1) / 2, y_top - 14, v, 9, bold=bold, align="center")

    row(y, [t for t, _ in titles], bold=True, shade=True)
    for i, ln in enumerate(d["lines"], 1):
        y -= 20
        row(y, [str(i), ln["description"], ln["hsn_code"] or "", fmt_qty(ln["quantity"]),
                fmt(money(ln["rate"])), fmt(ln["amount"])])
    y -= 16
    labels = dict(subtotal="Taxable Amount", discount="Discount", cgst="CGST ({})", sgst="SGST ({})",
                  igst="IGST ({})", cess="Cess ({})", round_off="Round Off", grand="TOTAL AMOUNT DUE")
    for label, value, bold in totals_rows(d, fmt, labels):
        y -= 16
        pen.text(370, y, label, 10 if bold else 9, bold=bold)
        pen.text(W - 46, y, value, 10 if bold else 9, bold=bold, align="right")
    y -= 30
    pen.text(40, y, "Amount chargeable (in words): " + rupees_in_words(d["grand_total"]), 8.5)
    pen.text(W - 46, y - 40, "Authorised Signatory", 9, align="right")
    footer(pen, 1, 1)


def build_pdf(spec: dict, d: dict) -> bytes:
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=A4, invariant=1)
    c.setTitle(f"Synthetic invoice {spec['number']}")
    c.setAuthor("BillSight AI synthetic data generator")
    t = spec["template"]
    if t == "classic":
        render_classic(c, spec, d)
    elif t == "modern":
        render_modern(c, spec, d)
    elif t == "compact":
        render_compact(c, spec, d, use_rupee=spec.get("rupee", False) and spec["output"] == "pdf")
    elif t == "boxed":
        render_boxed(c, spec, d)
    else:
        render_ledger(c, spec, d)
    c.showPage()
    c.save()
    return buf.getvalue()


# ------------------------------------------------------------------ degradations
def render_pages(pdf_bytes: bytes, dpi: int) -> list[Image.Image]:
    doc = pdfium.PdfDocument(pdf_bytes)
    images = [doc[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(len(doc))]
    doc.close()
    return images


def scan_effect(img: Image.Image, rng: random.Random) -> Image.Image:
    gray = np.array(img.convert("L")).astype(np.float32)
    ink, paper = 52.0, 238.0  # dark-grey ink on slightly off-white paper, like a flatbed scan
    gray = ink + (gray / 255.0) * (paper - ink)
    h, w = gray.shape
    angle = rng.uniform(-0.9, 0.9)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    gray = cv2.warpAffine(gray, m, (w, h), borderValue=245)
    nprng = np.random.default_rng(rng.randint(0, 10 ** 6))
    gray += nprng.normal(0, 4, gray.shape)
    speckle = nprng.random(gray.shape) < 0.0006
    gray[speckle] = 40
    return Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))


def photo_effect(img: Image.Image, rng: random.Random) -> Image.Image:
    nprng = np.random.default_rng(rng.randint(0, 10 ** 6))
    page = np.array(img.convert("RGB")).astype(np.float32)
    page *= np.array([1.0, 0.985, 0.95])  # warm paper tint
    h, w = page.shape[:2]
    pad_x, pad_y = int(w * 0.09), int(h * 0.07)
    big_h, big_w = h + 2 * pad_y, w + 2 * pad_x
    tone = np.array(rng.choice([(96, 72, 52), (58, 60, 66), (150, 140, 128), (110, 104, 98)]), dtype=np.float32)
    texture = cv2.GaussianBlur(nprng.normal(0, 14, (big_h, big_w)).astype(np.float32), (0, 0), 6)
    canvas = np.clip(tone[None, None, :] + texture[..., None], 0, 255)
    j = lambda: rng.uniform(0.005, 0.035) * w  # noqa: E731
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[pad_x + j(), pad_y + j()], [pad_x + w - j(), pad_y + j()],
                      [pad_x + w - j(), pad_y + h - j()], [pad_x + j(), pad_y + h - j()]])
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, m, (big_w, big_h))
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), m, (big_w, big_h))[..., None]
    canvas = canvas * (1 - mask) + warped * mask
    angle = rng.choice([-1, 1]) * rng.uniform(0.8, 3.0)
    rot = cv2.getRotationMatrix2D((big_w / 2, big_h / 2), angle, 1.0)
    canvas = cv2.warpAffine(canvas, rot, (big_w, big_h), borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:big_h, 0:big_w].astype(np.float32)
    theta = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(theta) * xx / big_w + np.sin(theta) * yy / big_h)
    grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
    light = 0.80 + 0.25 * grad
    shadow = np.ones((big_h, big_w), np.float32)
    corner = rng.choice([(0, 0), (big_w, 0), (0, big_h), (big_w, big_h)])
    radius = rng.uniform(0.35, 0.55) * big_w
    cv2.circle(shadow, (int(corner[0]), int(corner[1])), int(radius), rng.uniform(0.62, 0.75), -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), big_w * 0.06)
    canvas = canvas * (light * shadow)[..., None]
    canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 0.8))
    canvas += nprng.normal(0, 4.5, canvas.shape)
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ ground truth
def ground_truth(spec: dict, d: dict, filename: str) -> dict:
    f = lambda x: float(x)  # noqa: E731
    error = spec.get("error")
    return {
        "_meta": {
            "synthetic": True,
            "file": filename,
            "source_kind": {"pdf": "digital_pdf", "scan_pdf": "scanned_pdf"}.get(spec["output"], "photo"),
            "template": spec["template"],
            "split": spec.get("split", "development"),
            "pages": -(-len(d["lines"]) // spec.get("rows_per_page", 30)) if spec["template"] == "modern" else 1,
            "notes": "Values are exactly as printed on the document, including deliberate errors.",
        },
        "document_type": "invoice",
        "seller": {"name": d["seller"]["name"], "gstin": d["seller"]["gstin"], "address": d["seller"]["address"]},
        "buyer": {"name": d["buyer"]["name"], "gstin": d["buyer"]["gstin"], "address": d["buyer"]["address"]},
        "invoice_number": spec["number"],
        "invoice_date": spec["iso"],
        "invoice_date_raw": spec["date"],
        "currency": "INR",
        "line_items": [{"description": ln["description"], "hsn_code": ln["hsn_code"], "quantity": ln["quantity"],
                        "unit": None if spec["template"] in ("compact", "boxed") else ln["unit"],
                        "rate": ln["rate"], "taxable_amount": None, "tax_rate": ln["tax_rate"],
                        "amount": f(ln["amount"])} for ln in d["lines"]],
        "taxes": {"cgst": f(d["cgst"]), "sgst": f(d["sgst"]), "igst": f(d["igst"]), "cess": f(d["cess"]),
                  "total_tax": f(d["total_tax"]) if spec["template"] in ("modern", "compact", "ledger") else None},
        "subtotal": f(d["subtotal"]),
        "discount": f(d["discount"]),
        "other_charges": f(d["other"]),
        "round_off": f(d["round_off"]),
        "grand_total": f(d["grand_total"]),
        "expected_validation": {
            "seller_gstin_status": _gstin_status(d["seller"]["gstin"]),
            "buyer_gstin_status": _gstin_status(d["buyer"]["gstin"]),
            "arithmetic_consistent": error is None,
            "expected_failed_checks": EXPECTED_FAILS[error["kind"]] if error else [],
            "error_description": (f"Deliberate error: {error['kind']} off by {error['delta']}" if error else None),
        },
    }


def _gstin_status(value):
    from src.validation.gstin_validator import validate_gstin
    return validate_gstin(value).status if value else "missing"


def main() -> None:
    rng = random.Random(SEED)
    OUT_INV.mkdir(parents=True, exist_ok=True)
    OUT_GT.mkdir(parents=True, exist_ok=True)
    for old in list(OUT_INV.glob("*")) + list(OUT_GT.glob("*.json")):
        old.unlink()
    for spec in SPECS:
        d = compute(spec)
        pdf_bytes = build_pdf(spec, d)
        out = spec["output"]
        if out == "pdf":
            filename = f"{spec['id']}.pdf"
            (OUT_INV / filename).write_bytes(pdf_bytes)
        elif out == "scan_pdf":
            filename = f"{spec['id']}.pdf"
            buf = io.BytesIO()
            c = rl_canvas.Canvas(buf, pagesize=A4, invariant=1)
            for page in render_pages(pdf_bytes, 200):
                scanned = scan_effect(page, rng)
                jpg = io.BytesIO()
                scanned.save(jpg, "JPEG", quality=80)
                jpg.seek(0)
                c.drawImage(ImageReader(jpg), 0, 0, width=W, height=H)
                c.showPage()
            c.save()
            (OUT_INV / filename).write_bytes(buf.getvalue())
        else:
            ext = out.split("_")[1]
            filename = f"{spec['id']}.{ext}"
            photo = photo_effect(render_pages(pdf_bytes, 190)[0], rng)
            if ext == "png":
                photo = photo.resize((int(photo.width * 0.85), int(photo.height * 0.85)), Image.LANCZOS)
                photo.quantize(colors=192, dither=Image.Dither.NONE).save(OUT_INV / filename, "PNG", optimize=True)
            else:
                photo.save(OUT_INV / filename, "JPEG", quality=rng.randint(78, 88))
        gt = ground_truth(spec, d, filename)
        (OUT_GT / f"{spec['id']}.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {filename:48s} {spec['template']:8s} grand_total={gt['grand_total']:>12,.2f}")
    print(f"Generated {len(SPECS)} invoices in {OUT_INV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
