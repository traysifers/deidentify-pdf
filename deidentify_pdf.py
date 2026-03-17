#!/usr/bin/env python3
"""
deidentify_pdf.py — De-identify patient PII in PDF documents
=============================================================
Two-pass approach:
  1. Extract patient identity from labeled fields + build provider/facility protection sets
  2. Targeted redaction using extracted values, replacing with bracketed placeholders

Redacts:   Patient last name → [LAST NAME], DOB day → [DAY], address → [ADDRESS],
           phone → [PHONE], email → [EMAIL]
Preserves: First names, provider names (with credentials), clinic/facility info

Usage:
    python3 deidentify_pdf.py <file.pdf>
    python3 deidentify_pdf.py <folder/>
    python3 deidentify_pdf.py <folder/> --recursive
    python3 deidentify_pdf.py <file.pdf> --dry-run
"""

import sys
import os
import re
import shutil
import argparse
import tempfile
from pathlib import Path

try:
    import pymupdf
except ImportError:
    try:
        import fitz as pymupdf
    except ImportError:
        print("Error: pymupdf not installed. Run: pip3 install pymupdf")
        sys.exit(1)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CREDENTIALS = [
    'MD', 'DO', 'NP', 'RN', 'APRN', 'PA-C', 'PA', 'LPC', 'LCPC', 'NCC',
    'LCSW', 'PhD', 'PharmD', 'DDS', 'DMD', 'OD', 'DPM', 'DC', 'CMA', 'LPN', 'MA',
]
CREDENTIALS_RE = r'\b(?:' + '|'.join(re.escape(c) for c in CREDENTIALS) + r')\b'

FACILITY_KEYWORDS = [
    'Saint Luke', 'St. Luke', 'St Luke', 'North Kansas City Hospital',
    'NKC Health', 'NKC', 'KU Health', 'Truman Medical', "Children's Mercy",
    'Research Medical', 'AdventHealth', 'Overland Park Regional',
    'Menorah Medical', 'HCA', 'Centerpoint Medical', 'Liberty Hospital',
    'Kansas City Physician Partners', 'KCPP', 'Center for Allergy',
    'The Center for Allergy', 'Cancer Specialists', 'Ear Nose & Throat',
]

PROVIDER_CONTEXT_KEYWORDS = [
    'Via In Basket', 'Electronically signed', 'Sincerely', 'Dear ',
    'Referring provider', 'Referring Physician', 'Primary Physician',
    'Physicans Name',  # typo in actual forms
    'CC:', 'cc:', 'Cosigned by', 'Modified by',
    'Perform Information', 'Authentication Information',
]

MIN_TEXT_LENGTH = 50  # Minimum chars to consider page as having extractable text

# Check for Tesseract (OCR support for scanned PDFs)
# Also check common Homebrew paths not always on PATH
def _find_tesseract():
    t = shutil.which("tesseract")
    if t:
        return True
    for p in ["/opt/homebrew/bin", "/usr/local/bin"]:
        if os.path.isfile(os.path.join(p, "tesseract")):
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
            return True
    return False

TESSERACT_AVAILABLE = _find_tesseract()


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------
def mask(text, show=3):
    """Mask text for log output, showing only first few chars."""
    if not text:
        return '?'
    if len(text) <= show:
        return '*' * len(text)
    return text[:show] + '*' * (len(text) - show)


def normalize_phone(phone):
    """Extract digits only from a phone string."""
    return re.sub(r'\D', '', phone)


def extract_phone(text):
    """Extract a phone number pattern from text."""
    m = re.search(r'\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}', text)
    return m.group() if m else None


# ---------------------------------------------------------------------------
# First Pass: Extract Patient Info
# ---------------------------------------------------------------------------
def extract_patient_info(full_text, filename=None):
    """
    FIRST PASS: Extract patient identity from labeled fields and document
    structure. Build sets of provider names and facility phones to protect.
    """
    info = {
        'last_name': None,
        'first_name': None,
        'dob': None,           # (month, day, year) as strings
        'dob_raw': None,       # raw date string as found in text
        'addresses': [],
        'phones': [],
        'emails': [],
        'provider_names': set(),
        'facility_phones': set(),
    }

    lines = full_text.split('\n')

    # ---- Labeled field extraction (intake forms) ----
    for i, line in enumerate(lines):
        s = line.strip()

        # First Name / Last Name fields
        for label, key in [('First Name', 'first_name'), ('Last Name', 'last_name')]:
            m = re.match(rf'^{label}\s*:\s*(.*)', s, re.IGNORECASE)
            if m:
                val = m.group(1).strip()
                if not val and i + 1 < len(lines):
                    val = lines[i + 1].strip()
                if val and len(val) > 0:
                    # Clean trailing whitespace artifacts
                    val = val.strip().rstrip('.')
                    if val:
                        info[key] = val

        # "Patient:", "Patient Name:", "Name:", "PATIENT NAME:" inline label
        m = re.match(r'^(?:Patient\s+Name|Patient|Name)\s*:\s*(.+)', s, re.IGNORECASE)
        if m and not info['last_name']:
            name_val = m.group(1).strip()
            # Remove middle initial and trailing suffixes like "R."
            name_val = re.sub(r'\s+[A-Z]\.?\s*$', '', name_val).strip()
            # "Last, First" format
            cm = re.match(r'([A-Za-z\-\']+)\s*,\s*([A-Za-z\-\']+)', name_val)
            if cm:
                info['last_name'] = info['last_name'] or cm.group(1)
                info['first_name'] = info['first_name'] or cm.group(2)
            else:
                parts = name_val.split()
                if len(parts) >= 2:
                    info['first_name'] = info['first_name'] or parts[0]
                    info['last_name'] = info['last_name'] or parts[-1]

        # DOB fields (including "Patient DOB:" variant)
        dob_m = re.match(
            r'^(?:Patient\s+)?(?:Date\s+of\s+Birth|Birth\s*[Dd]ate|DOB|D\.O\.B\.?)\s*:?\s*(.*)',
            s, re.IGNORECASE
        )
        if dob_m and not info['dob']:
            dob_str = dob_m.group(1).strip()
            if not dob_str and i + 1 < len(lines):
                dob_str = lines[i + 1].strip()
            dm = re.match(r'(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})', dob_str)
            if dm:
                year_val = int(dm.group(3))
                # Validate year is reasonable (handle 2-digit and 4-digit years)
                if len(dm.group(3)) == 4 and 1900 <= year_val <= 2030:
                    info['dob'] = (dm.group(1), dm.group(2), dm.group(3))
                    info['dob_raw'] = dm.group(0)
                elif len(dm.group(3)) == 2:
                    info['dob'] = (dm.group(1), dm.group(2), dm.group(3))
                    info['dob_raw'] = dm.group(0)

        # Address (only from patient-labeled fields)
        if re.match(r'^Address\s*:', s, re.IGNORECASE):
            val = re.sub(r'^Address\s*:\s*', '', s, flags=re.IGNORECASE).strip()
            if not val and i + 1 < len(lines):
                val = lines[i + 1].strip()
            if val and len(val) > 3:
                # Skip facility addresses
                is_facility = any(fk.lower() in val.lower() for fk in FACILITY_KEYWORDS)
                if not is_facility:
                    info['addresses'].append(val)

        # Phone fields (patient-specific)
        phone_m = re.match(
            r'^(Mobile Phone|Home Phone|Work Phone|Phone)\s*:\s*(.*)',
            s, re.IGNORECASE
        )
        if phone_m:
            val = phone_m.group(2).strip()
            if not val and i + 1 < len(lines):
                val = lines[i + 1].strip()
            phone = extract_phone(val) if val else None
            if phone:
                # Check if facility line (Phone + Fax on same or adjacent line)
                context = s
                if i + 1 < len(lines):
                    context += ' ' + lines[i + 1]
                if i > 0:
                    context = lines[i - 1] + ' ' + context
                if re.search(r'Fax', context, re.IGNORECASE):
                    info['facility_phones'].add(normalize_phone(phone))
                else:
                    info['phones'].append(phone)

        # Email field
        if re.match(r'^Email\s*:', s, re.IGNORECASE):
            val = re.sub(r'^Email\s*:\s*', '', s, flags=re.IGNORECASE).strip()
            if not val and i + 1 < len(lines):
                val = lines[i + 1].strip()
            if val and '@' in val:
                info['emails'].append(val.strip())

    # ---- Header format: "LASTNAME, FIRSTNAME [MI]" (EHR clinic notes) ----
    header_re = re.compile(
        r'^([A-Z][A-Z\-\']{1,})\s*,\s*([A-Z][A-Za-z\-\']+)(?:\s+([A-Z]))?\s*$',
        re.MULTILINE
    )
    for m in header_re.finditer(full_text):
        candidate_last = m.group(1).strip()
        candidate_first = m.group(2).strip()
        # Check if followed by credentials (would make it a provider)
        after_text = full_text[m.end():m.end() + 100]
        if re.search(CREDENTIALS_RE, after_text[:60]):
            info['provider_names'].add(candidate_last.title())
            info['provider_names'].add(candidate_first)
        elif not info['last_name']:
            info['last_name'] = candidate_last.title()
            info['first_name'] = candidate_first

    # ---- DOB from inline text (if not found in labeled fields) ----
    if not info['dob']:
        for m in re.finditer(r'DOB:?\s*(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})', full_text):
            year_val = int(m.group(3))
            if len(m.group(3)) == 4 and not (1900 <= year_val <= 2030):
                continue  # Skip garbled OCR years
            info['dob'] = (m.group(1), m.group(2), m.group(3))
            info['dob_raw'] = f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
            break

    # ---- Build provider names set (names with credentials) ----
    # "Name Name, CRED" pattern — use [, ] (no newlines) and limit to 3 name parts
    cred_re = re.compile(
        r'(\b[A-Z][a-zA-Z\-\']+(?:[, ]+[A-Z][a-zA-Z\-\']*){0,3})[, ]*(' + CREDENTIALS_RE + r')'
    )
    for m in cred_re.finditer(full_text):
        name_text = m.group(1).strip()
        for part in re.split(r'[, ]+', name_text):
            part = part.strip()
            if len(part) > 1 and part[0].isupper():
                info['provider_names'].add(part)

    # "DR"/"Dr." prefix names — use [ ]+ (no newlines) to avoid spanning lines
    dr_re = re.compile(
        r'\b(?:DR\.?|Dr\.?)[ ]+([A-Z][a-zA-Z\-\']+(?:[ ]+[A-Z][a-zA-Z\-\']+)*)',
    )
    for m in dr_re.finditer(full_text):
        for part in m.group(1).split():
            if len(part) > 1:
                info['provider_names'].add(part)

    # ---- Facility phone numbers (lines with both Phone and Fax) ----
    for line in lines:
        if re.search(r'Phone', line, re.IGNORECASE) and re.search(r'Fax', line, re.IGNORECASE):
            for pm in re.finditer(r'\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}', line):
                info['facility_phones'].add(normalize_phone(pm.group()))

    # ---- Extract standalone phone from header (facility context) ----
    # Phone numbers appearing alone in header blocks near facility keywords
    for line in lines:
        line_s = line.strip()
        if re.match(r'^\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\s*$', line_s):
            # Standalone phone - check surrounding lines for facility context
            idx = lines.index(line)
            context_lines = lines[max(0, idx - 5):idx + 5]
            context = ' '.join(context_lines)
            if any(fk.lower() in context.lower() for fk in FACILITY_KEYWORDS):
                info['facility_phones'].add(normalize_phone(line_s))

    # ---- Catch emails from full text (stricter validation) ----
    for em in re.finditer(r'[a-zA-Z][\w.\-+]*@[a-zA-Z][\w.\-]+\.[a-zA-Z]{2,}', full_text):
        email = em.group()
        # Must have reasonable length and a real-looking domain
        if email not in info['emails'] and len(email) >= 6:
            info['emails'].append(email)

    # ---- Filename fallback ----
    if filename and (not info['last_name'] or not info['first_name']):
        parsed = parse_filename(filename)
        if parsed:
            fn_first, fn_last = parsed
            if not info['first_name'] and fn_first:
                info['first_name'] = fn_first
            if not info['last_name'] and fn_last:
                info['last_name'] = fn_last

    # ---- Post-processing: clean up extraction results ----
    # Remove patient's own name from provider set (critical for OCR docs)
    if info['first_name']:
        info['provider_names'].discard(info['first_name'])
        info['provider_names'].discard(info['first_name'].upper())
        info['provider_names'].discard(info['first_name'].title())
    if info['last_name']:
        info['provider_names'].discard(info['last_name'])
        info['provider_names'].discard(info['last_name'].upper())
        info['provider_names'].discard(info['last_name'].title())

    # Deduplicate addresses
    seen = set()
    deduped = []
    for addr in info['addresses']:
        key = addr.lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(addr)
    info['addresses'] = deduped

    # Deduplicate phones
    seen_phones = set()
    deduped_phones = []
    for ph in info['phones']:
        key = normalize_phone(ph)
        if key not in seen_phones:
            seen_phones.add(key)
            deduped_phones.append(ph)
    info['phones'] = deduped_phones

    return info


def parse_filename(filename):
    """Parse patient first/last name from filename. Returns (first, last) or None."""
    stem = Path(filename).stem

    # Remove common doc-type suffixes
    suffixes_re = (
        r'[\s_\-]+(?:'
        r'Allergy New Patient Form'
        r'|referral\s*doc\d*'
        r'|NPPW'
        r'|KCPP[\s_]*(?:DM\s+)?files?'
        r'|SLH[\s_]*files?'
        r'|rsi[\s_]*(?:act|spiro|fu|ros)?[\s_]*\w*'
        r'|ros[\s_]*\w*'
        r'|spiro[\s_]*\w*'
        r'|ofc[\s_]*flowsheet'
        r'|fu[\s_]*\w*'
        r'|Spiros?'
        r'|Attachment\s+\d+.*'
        r'|transcript'
        r'|_backup'
        r')$'
    )
    remaining = re.sub(suffixes_re, '', stem, flags=re.IGNORECASE).strip()
    remaining = remaining.strip(' _-')

    # Handle "Name - Suffix" pattern (intake forms)
    remaining = re.sub(r'\s*-\s*$', '', remaining).strip()

    parts = re.split(r'[\s_]+', remaining)
    parts = [p.strip(' _-()') for p in parts if p.strip(' _-()')]

    if len(parts) >= 2:
        return parts[0], parts[-1]
    elif len(parts) == 1:
        return None, parts[0]
    return None


# ---------------------------------------------------------------------------
# Second Pass: Redact
# ---------------------------------------------------------------------------
def is_in_provider_context(line_text, provider_names):
    """Check if a line is in a provider/facility context."""
    # Credentials on the same line
    if re.search(CREDENTIALS_RE, line_text):
        return True

    # Provider context keywords
    for kw in PROVIDER_CONTEXT_KEYWORDS:
        if kw.lower() in line_text.lower():
            return True

    # Facility keywords
    for fk in FACILITY_KEYWORDS:
        if fk.lower() in line_text.lower():
            return True

    # Check if line starts with "Dear"
    if re.match(r'\s*Dear\b', line_text, re.IGNORECASE):
        return True

    # CC block
    if re.match(r'\s*CC\s*:', line_text, re.IGNORECASE):
        return True

    return False


def get_line_text_at_rect(page, rect, textpage=None):
    """Get the full line of text at the vertical position of a rect."""
    center_y = (rect.y0 + rect.y1) / 2
    blocks = page.get_text("dict", textpage=textpage).get("blocks", [])
    for block in blocks:
        if block.get("type") != 0:  # text block only
            continue
        for line in block.get("lines", []):
            bbox = line["bbox"]
            if bbox[1] - 2 <= center_y <= bbox[3] + 2:
                return " ".join(span["text"] for span in line["spans"])
    return ""


def is_provider_name_match(word, provider_names):
    """Check if a word matches any known provider name."""
    word_lower = word.lower()
    for pn in provider_names:
        if word_lower == pn.lower():
            return True
    return False


def redact_page(page, patient_info, textpage=None):
    """
    SECOND PASS: Apply targeted redactions on a single page.
    Returns list of log entries describing what was redacted.
    """
    log = []
    last_name = patient_info['last_name']
    provider_names = patient_info['provider_names']

    # ---- Redact patient last name ----
    # Use search_for() (substring match) instead of word-level matching
    # so we catch "ROUSH,MISTY", "ROUSH;MISTY", "ROUSHMISTY", etc.
    if last_name:
        # Search for all case variants
        search_variants = {last_name, last_name.upper(), last_name.lower(),
                           last_name.title()}
        for variant in search_variants:
            rects = page.search_for(variant, textpage=textpage)
            for rect in rects:
                # Context check: get the line text at this position
                line_text = get_line_text_at_rect(page, rect, textpage=textpage)

                # Skip if in provider/facility context
                if is_in_provider_context(line_text, provider_names):
                    continue

                rect += (-1, -1, 1, 1)  # Small padding
                page.add_redact_annot(
                    rect, text="[LAST NAME]", fontsize=0,
                    fontname="helv", fill=(1, 1, 1), text_color=(0, 0, 0),
                    cross_out=False,
                )
                log.append(f"    Last name: '{mask(variant)}' → [LAST NAME]")

    # ---- Redact DOB day ----
    if patient_info['dob'] and patient_info['dob_raw']:
        month, day, year = patient_info['dob']

        # Generate ALL format variants to catch OCR variations:
        # - With/without leading zeros on month and day
        # - 4-digit and 2-digit year
        # - All common separators (/ - .)
        month_variants = {month}
        if len(month) == 1:
            month_variants.add(month.zfill(2))   # "1" → also try "01"
        elif month.startswith('0'):
            month_variants.add(month.lstrip('0')) # "01" → also try "1"

        day_variants = {day}
        if len(day) == 1:
            day_variants.add(day.zfill(2))
        elif day.startswith('0'):
            day_variants.add(day.lstrip('0'))

        year_variants = {year}
        if len(year) == 4:
            year_variants.add(year[2:])   # "1980" → also try "80"
        elif len(year) == 2:
            # Try common century prefixes
            year_variants.add('19' + year)
            year_variants.add('20' + year)

        seps = ['/', '-', '.']

        # Build all combinations and search for each
        searched = set()
        for sep in seps:
            for mv in month_variants:
                for dv in day_variants:
                    for yv in year_variants:
                        date_str = f"{mv}{sep}{dv}{sep}{yv}"
                        if date_str in searched:
                            continue
                        searched.add(date_str)

                        rects = page.search_for(date_str, textpage=textpage)
                        if rects:
                            replacement = f"{mv}{sep}[DAY]{sep}{yv}"
                            for rect in rects:
                                rect += (-1, -1, 1, 1)
                                page.add_redact_annot(
                                    rect, text=replacement, fontsize=0,
                                    fontname="helv", fill=(1, 1, 1),
                                    text_color=(0, 0, 0), cross_out=False,
                                )
                                log.append(f"    DOB: '{date_str}' → {replacement}")

    # ---- Redact patient address ----
    for addr in patient_info['addresses']:
        rects = page.search_for(addr, textpage=textpage)
        for rect in rects:
            rect += (-1, -1, 1, 1)
            page.add_redact_annot(
                rect, text="[ADDRESS]", fontsize=0,
                fontname="helv", fill=(1, 1, 1), text_color=(0, 0, 0),
                cross_out=False,
            )
            log.append(f"    Address: '{mask(addr)}' → [ADDRESS]")

    # ---- Redact patient phone ----
    for phone in patient_info['phones']:
        # Skip if this is a facility phone
        if normalize_phone(phone) in patient_info['facility_phones']:
            continue
        rects = page.search_for(phone, textpage=textpage)
        for rect in rects:
            # Verify this isn't on a facility line (Phone + Fax)
            line_text = get_line_text_at_rect(page, rect, textpage=textpage)
            if re.search(r'Fax', line_text, re.IGNORECASE):
                continue
            rect += (-1, -1, 1, 1)
            page.add_redact_annot(
                rect, text="[PHONE]", fontsize=0,
                fontname="helv", fill=(1, 1, 1), text_color=(0, 0, 0),
                cross_out=False,
            )
            log.append(f"    Phone: '{mask(phone)}' → [PHONE]")

    # ---- Redact patient email ----
    for email in patient_info['emails']:
        rects = page.search_for(email, textpage=textpage)
        for rect in rects:
            rect += (-1, -1, 1, 1)
            page.add_redact_annot(
                rect, text="[EMAIL]", fontsize=0,
                fontname="helv", fill=(1, 1, 1), text_color=(0, 0, 0),
                cross_out=False,
            )
            log.append(f"    Email: '{mask(email)}' → [EMAIL]")

    # Apply all redactions for this page
    page.apply_redactions()
    return log


# ---------------------------------------------------------------------------
# Main Processing
# ---------------------------------------------------------------------------
def process_pdf(pdf_path, dry_run=False):
    """Process a single PDF file: extract patient info, then redact."""
    print(f"\n{'=' * 60}")
    print(f"Processing: {pdf_path.name}")
    print(f"{'=' * 60}")

    doc = pymupdf.open(str(pdf_path))
    num_pages = len(doc)

    # Extract text from all pages (check for native text layer)
    full_text = ""
    for i in range(num_pages):
        full_text += doc[i].get_text() + "\n"

    has_text = len(full_text.strip()) >= MIN_TEXT_LENGTH
    has_ocr = False

    # Try OCR for scanned PDFs
    if not has_text and TESSERACT_AVAILABLE:
        print(f"  No text layer detected. Running OCR on {num_pages} pages...")
        full_text = ""
        for i in range(num_pages):
            try:
                page = doc[i]
                tp = page.get_textpage_ocr(dpi=300, full=True, language="eng")
                full_text += page.get_text(textpage=tp) + "\n"
            except Exception as e:
                print(f"  OCR failed on page {i + 1}: {e}")
            if (i + 1) % 25 == 0:
                print(f"    ...OCR progress: {i + 1}/{num_pages} pages")
        has_text = len(full_text.strip()) >= MIN_TEXT_LENGTH
        if has_text:
            has_ocr = True
            print(f"  OCR complete.")

    if not has_text:
        msg = "No extractable text (scanned image)."
        if not TESSERACT_AVAILABLE:
            msg += " Install Tesseract for OCR support: brew install tesseract"
        print(f"  SKIP: {msg}")
        doc.close()
        return None

    # ---- FIRST PASS: Extract patient info ----
    patient_info = extract_patient_info(full_text, pdf_path.name)

    # Print extracted summary (masked)
    ln = patient_info['last_name']
    fn = patient_info['first_name']
    print(f"  Patient: {fn or '?'} {mask(ln) if ln else '?'}")
    if patient_info['dob']:
        m, d, y = patient_info['dob']
        print(f"  DOB: {m}/[DAY]/{y}")
    if patient_info['addresses']:
        for a in patient_info['addresses']:
            print(f"  Address: {mask(a, 5)}")
    if patient_info['phones']:
        for p in patient_info['phones']:
            print(f"  Phone: {mask(p, 4)}")
    if patient_info['emails']:
        for e in patient_info['emails']:
            print(f"  Email: {mask(e, 4)}")
    if patient_info['provider_names']:
        print(f"  Providers (protected): {', '.join(sorted(patient_info['provider_names']))}")
    if patient_info['facility_phones']:
        print(f"  Facility phones (protected): {len(patient_info['facility_phones'])}")

    if not ln:
        print("  SKIP: Could not identify patient last name.")
        doc.close()
        return None

    if dry_run:
        print("  [DRY RUN — no changes made]")
        doc.close()
        return patient_info

    # Create backup
    backup_path = pdf_path.with_name(pdf_path.stem + "_backup.pdf")
    shutil.copy2(str(pdf_path), str(backup_path))
    print(f"  Backup: {backup_path.name}")

    # ---- SECOND PASS: Redact ----
    all_log = []
    if has_ocr:
        print(f"  Redacting {num_pages} pages (OCR per page)...")
    for i in range(num_pages):
        page = doc[i]
        tp = None
        if has_ocr:
            try:
                tp = page.get_textpage_ocr(dpi=300, full=True, language="eng")
            except Exception:
                pass
            if (i + 1) % 25 == 0:
                print(f"    ...redaction progress: {i + 1}/{num_pages} pages")
        page_log = redact_page(page, patient_info, textpage=tp)
        if page_log:
            all_log.append(f"  Page {i + 1}:")
            all_log.extend(page_log)

    # Save modified PDF
    tmp_path = str(pdf_path) + '.tmp'
    try:
        doc.save(tmp_path, garbage=3, deflate=True)
        doc.close()
        os.replace(tmp_path, str(pdf_path))
    except Exception as e:
        doc.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"  ERROR saving: {e}")
        return None

    if all_log:
        print("  Redactions applied:")
        for entry in all_log:
            print(entry)
    else:
        print("  No redactable PII found on any page.")

    return patient_info


def main():
    parser = argparse.ArgumentParser(
        description="De-identify patient PII in PDF documents"
    )
    parser.add_argument('path', help='PDF file or folder to process')
    parser.add_argument(
        '--recursive', '-r', action='store_true',
        help='Process folder recursively'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Preview extraction without modifying files'
    )
    args = parser.parse_args()

    target = Path(args.path)
    if not target.exists():
        print(f"Error: '{target}' not found.")
        sys.exit(1)

    if target.is_file():
        if target.suffix.lower() != '.pdf':
            print("Error: Not a PDF file.")
            sys.exit(1)
        pdf_files = [target]
    elif target.is_dir():
        pattern = '*.pdf'
        if args.recursive:
            pdf_files = sorted(target.rglob(pattern))
        else:
            pdf_files = sorted(target.glob(pattern))
    else:
        print(f"Error: '{target}' is not a file or directory.")
        sys.exit(1)

    # Filter out backups and the script's own deidentified output
    pdf_files = [
        f for f in pdf_files
        if not f.stem.endswith('_backup') and 'deidentified' not in str(f)
    ]

    if not pdf_files:
        print("No PDF files found.")
        sys.exit(0)

    print(f"Found {len(pdf_files)} PDF(s) to process.")
    if args.dry_run:
        print("=== DRY RUN MODE ===")
    if not TESSERACT_AVAILABLE:
        print("Note: Tesseract not found. Scanned PDFs will be skipped.")
        print("  Install with: brew install tesseract")

    results = {'processed': 0, 'skipped': 0, 'errors': 0}

    for pdf_path in pdf_files:
        try:
            result = process_pdf(pdf_path, dry_run=args.dry_run)
            if result:
                results['processed'] += 1
            else:
                results['skipped'] += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results['errors'] += 1

    print(f"\n{'=' * 60}")
    print(f"Done. Processed: {results['processed']}, "
          f"Skipped: {results['skipped']}, Errors: {results['errors']}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
