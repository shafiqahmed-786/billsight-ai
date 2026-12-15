"""GSTIN format validation.

A GSTIN has 15 characters:
  1-2   state code (01-38, plus 97 'Other Territory' and 99 'Centre Jurisdiction')
  3-12  PAN of the taxpayer (5 letters, 4 digits, 1 letter; 4th letter = holder type)
  13    entity number for the same PAN in the state (1-9, then A-Z)
  14    'Z' by default
  15    check character (mod-36 checksum over the first 14 characters)

IMPORTANT: passing these checks only means the identifier is *well formed*. It does not prove
that the GSTIN is registered, active, or belongs to the named business. That needs the GST
portal, which this project deliberately does not call.
"""
from __future__ import annotations

import re

from src.schemas.validation import GSTINCheck

GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh",
    "24": "Gujarat", "25": "Daman and Diu (legacy)", "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra", "28": "Andhra Pradesh (legacy)", "29": "Karnataka", "30": "Goa",
    "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry",
    "35": "Andaman and Nicobar Islands", "36": "Telangana", "37": "Andhra Pradesh",
    "38": "Ladakh", "97": "Other Territory", "99": "Centre Jurisdiction",
}

# 4th character of a PAN: holder type.
PAN_HOLDER_TYPES = {
    "P": "Individual", "C": "Company", "H": "Hindu Undivided Family", "F": "Firm / LLP",
    "A": "Association of Persons", "T": "Trust", "B": "Body of Individuals",
    "L": "Local Authority", "J": "Artificial Juridical Person", "G": "Government",
}

# Loose pattern used to *find* GSTIN candidates in text before validating them.
GSTIN_CANDIDATE_RE = re.compile(r"\b[0-9OIlSB]{2}[A-Z0-9]{10}[A-Z0-9]{2,3}\b")


def normalize_gstin(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = re.sub(r"[\s\-.]", "", str(raw)).upper()
    return cleaned or None


def gstin_checksum(first14: str) -> str:
    """Compute the 15th (check) character for the first 14 characters of a GSTIN."""
    total = 0
    for index, char in enumerate(first14):
        value = GSTIN_CHARSET.index(char)
        product = value * (1 if index % 2 == 0 else 2)
        total += product // 36 + product % 36
    return GSTIN_CHARSET[(36 - total % 36) % 36]


def validate_gstin(raw: str | None, role: str = "seller") -> GSTINCheck:
    gstin = normalize_gstin(raw)
    if not gstin:
        return GSTINCheck(role=role, raw=raw, normalized=None, status="missing",
                          message=f"No {role} GSTIN found on the document.")

    rules: list[dict] = []

    def rule(name: str, passed: bool, message: str) -> None:
        rules.append({"rule": name, "passed": passed, "message": message})

    length_ok = len(gstin) == 15
    rule("length", length_ok, f"Has {len(gstin)} characters (expected 15).")
    charset_ok = all(c in GSTIN_CHARSET for c in gstin)
    rule("characters", charset_ok, "Only letters A-Z and digits 0-9." if charset_ok
         else "Contains characters other than A-Z / 0-9.")

    state_code = gstin[:2]
    state_ok = state_code in STATE_CODES
    rule("state_code", state_ok, f"State code '{state_code}'" +
         (f" = {STATE_CODES[state_code]}." if state_ok else " is not a valid GST state code."))

    pan = gstin[2:12] if len(gstin) >= 12 else None
    pan_ok = bool(pan) and re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", pan or "") is not None
    rule("pan_pattern", pan_ok, f"Characters 3-12 '{pan or ''}' " +
         ("match the PAN pattern (AAAAA9999A)." if pan_ok else "do not match the PAN pattern (AAAAA9999A)."))
    if pan_ok:
        holder = PAN_HOLDER_TYPES.get(pan[3])
        rule("pan_holder_type", holder is not None,
             f"PAN 4th character '{pan[3]}' = {holder}." if holder
             else f"PAN 4th character '{pan[3]}' is not a known holder type.")

    if length_ok:
        entity_ok = re.fullmatch(r"[1-9A-Z]", gstin[12]) is not None
        rule("entity_code", entity_ok, f"Entity code '{gstin[12]}' " +
             ("is valid (1-9 or A-Z)." if entity_ok else "must be 1-9 or A-Z (not 0)."))
        z_ok = gstin[13] == "Z"
        rule("default_z", z_ok, "14th character is 'Z'." if z_ok
             else f"14th character is '{gstin[13]}' (expected 'Z').")
        if charset_ok:
            expected = gstin_checksum(gstin[:14])
            checksum_ok = gstin[14] == expected
            rule("checksum", checksum_ok, "Check character matches." if checksum_ok
                 else f"Check character '{gstin[14]}' does not match computed '{expected}' "
                      "(typo or OCR error likely).")

    failed = [r for r in rules if not r["passed"]]
    if failed:
        message = "Invalid GSTIN format: " + "; ".join(r["message"] for r in failed)
        status = "invalid"
    else:
        message = ("Format, state code and checksum are valid. "
                   "(Format check only - not proof of registration.)")
        status = "valid"
    return GSTINCheck(role=role, raw=raw, normalized=gstin, status=status, message=message,
                      state_code=state_code if state_ok else None,
                      state_name=STATE_CODES.get(state_code), pan=pan if pan_ok else None,
                      rule_results=rules)


# Positional OCR repair: digits are expected at positions 0-1 and 7-10, letters at 2-6 and 11.
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}
_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}
_DIGIT_POS = {0, 1, 7, 8, 9, 10}
_LETTER_POS = {2, 3, 4, 5, 6, 11}


_AMBIGUOUS = {"O": "0", "0": "O", "I": "1", "1": "I", "S": "5", "5": "S", "B": "8", "8": "B", "Z": "2", "2": "Z"}


def repair_ocr_gstin(candidate: str) -> tuple[str, bool]:
    """Fix common OCR confusions, accepting a repair only if it passes the FULL validation.

    * positions whose character class is fixed by the GSTIN structure (digits at 1-2 and 8-11,
      letters at 3-7 and 12) are mapped to that class;
    * the entity code, 'Z' and check character (positions 13-15) may be either, so letter/digit
      look-alikes there are tried one at a time.
    Because the checksum must also pass, an accidental 'fix' of a genuinely wrong GSTIN is very
    unlikely. Returns (value, changed); the caller must record a warning when changed is True.
    """
    gstin = normalize_gstin(candidate) or ""
    if len(gstin) == 16:  # OCR inserted a stray character: accept only if exactly one deletion validates
        fixes = {gstin[:i] + gstin[i + 1:] for i in range(16)
                 if validate_gstin(gstin[:i] + gstin[i + 1:]).status == "valid"}
        if len(fixes) == 1:
            return fixes.pop(), True
        return gstin, False
    if len(gstin) != 15 or validate_gstin(gstin).status == "valid":
        return gstin, False
    chars = list(gstin)
    for pos in _DIGIT_POS:
        chars[pos] = _TO_DIGIT.get(chars[pos], chars[pos])
    for pos in _LETTER_POS:
        chars[pos] = _TO_LETTER.get(chars[pos], chars[pos])
    base = "".join(chars)
    if validate_gstin(base).status == "valid":
        return base, base != gstin
    for pos in (12, 13, 14):
        alt = _AMBIGUOUS.get(base[pos])
        if alt:
            trial = base[:pos] + alt + base[pos + 1:]
            if validate_gstin(trial).status == "valid":
                return trial, True
    return gstin, False
