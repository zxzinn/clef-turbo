"""Deterministic pixel QC, CPU RapidOCR numeric/field extraction, and Taiwan B2B claim prechecks."""

from __future__ import annotations

import re
import time
from typing import Any


def detect_black_occlusion_box(pil_img: Any) -> dict[str, Any]:
    """Detect solid contiguous dark redaction blocks inside document margins (ignores thin font strokes)."""
    import numpy as np

    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    inner = arr[34:-34, 34:-34]
    dark = (inner[:, :, 0] < 32) & (inner[:, :, 1] < 32) & (inner[:, :, 2] < 32)
    win_h, win_w = 16, 48
    if dark.shape[0] < win_h or dark.shape[1] < win_w:
        return {"detected": False, "max_dark_fill_ratio": 0.0}

    integral = dark.astype(np.int32).cumsum(axis=0).cumsum(axis=1)
    padded = np.pad(integral, ((1, 0), (1, 0)), mode="constant")
    box_sums = (
        padded[win_h:, win_w:]
        - padded[:-win_h, win_w:]
        - padded[win_h:, :-win_w]
        + padded[:-win_h, :-win_w]
    )
    max_ratio = float(box_sums.max()) / float(win_h * win_w)
    return {
        "detected": max_ratio >= 0.90,
        "max_dark_fill_ratio": round(max_ratio, 4),
    }


def compute_image_sharpness(pil_img: Any) -> dict[str, Any]:
    """Measure edge sharpness via discrete Laplacian variance and dynamic range on inner canvas."""
    import numpy as np

    gray = np.asarray(pil_img.convert("L"), dtype=np.float32)[36:-36, 36:-36]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    contrast = float(np.percentile(gray, 99.5) - np.percentile(gray, 0.5))
    blurry_or_washed = (lap_var < 25.0) or (contrast < 35.0)
    return {
        "laplacian_var": round(lap_var, 2),
        "contrast_p995_p005": round(contrast, 2),
        "visually_blurry_or_washed_out": blurry_or_washed,
    }


def run_rapidocr_on_image(ocr_engine: Any, pil_img: Any) -> dict[str, Any]:
    """Execute CPU RapidOCR on one PIL image and normalize recognized text lines and confidences."""
    t0 = time.perf_counter()
    res = ocr_engine(pil_img)
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    lines: list[str] = []
    scores: list[float] = []
    if hasattr(res, "txts"):
        txts = res.txts
        raw_scores = getattr(res, "scores", None)
        if txts is not None:
            for idx, txt in enumerate(txts):
                lines.append(str(txt))
                sc = float(raw_scores[idx]) if (raw_scores is not None and idx < len(raw_scores)) else 0.0
                scores.append(sc)
    elif isinstance(res, tuple) and res and isinstance(res[0], list):
        for item in res[0]:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                txt = str(item[1])
                sc = float(item[2]) if len(item) >= 3 else 0.0
                lines.append(txt)
                scores.append(sc)

    mean_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
    return {
        "latency_ms": lat_ms,
        "lines": lines,
        "scores": [round(s, 4) for s in scores],
        "mean_confidence": mean_conf,
        "line_count": len(lines),
    }


def _norm_ocr_text(text: str) -> str:
    s = (text or "").replace("：", ":").replace("（", "(").replace("）", ")")
    s = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ",", s)
    s = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", s)
    s = re.sub(r"(?<=[A-Za-z])\s*-\s*(?=[0-9A-Za-z])", "-", s)
    return s.strip()


def _parse_amount_after_colon_or_currency(text: str) -> float | None:
    norm = _norm_ocr_text(text)
    tail = norm.split(":", 1)[1] if ":" in norm else norm
    m = re.search(r"(?:TWD|USD|EUR|JPY|NT\$|\$)\s*([0-9][0-9,]*(?:\.[0-9]+)?)", tail, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", ""))
    cleaned = re.sub(r"\([^)]*%\)", " ", tail)
    m2 = re.search(r"(?<![A-Za-z0-9\-])([0-9][0-9,]*(?:\.[0-9]+)?)\b", cleaned)
    if m2:
        return float(m2.group(1).replace(",", ""))
    return None


def extract_invoice_fields_from_ocr(lines: list[str], scores: list[float] | None = None) -> dict[str, Any]:
    """Case-agnostic parser extracting labeled invoice numbers, amounts, VAT, tax ID, and quality cues."""
    del scores  # kept in signature for caller symmetry / future per-line confidence weighting
    norm_lines = [_norm_ocr_text(x) for x in lines if str(x).strip()]
    joined = "\n".join(norm_lines)

    has_contract_cues = bool(
        re.search(r"\b(?:MSA|AMENDMENT|LIABILITY\s+CAP|PAYMENT\s+TERMS|SECTION\s+\d+)\b|合約修訂|賠償責任上限", joined, re.IGNORECASE)
    )
    has_invoice_cues = bool(
        re.search(r"發票號碼|買受人|統一編號|統編|銷售額|營業稅|總計|請款金額|BILLING\s+RECEIPT|INVOICE\s*#|SUBTOTAL|\bVAT\b", joined, re.IGNORECASE)
    )
    doc_kind = "non_invoice_or_contract" if (has_contract_cues and not has_invoice_cues) else "invoice_or_receipt"

    currency: str | None = None
    for cur in ("USD", "EUR", "JPY", "TWD"):
        if re.search(rf"(?<![A-Za-z]){cur}(?=[^A-Za-z]|$)", joined, re.IGNORECASE):
            currency = cur
            break

    vendor_country = "TW"
    mc = re.search(r"Vendor\s*Country\s*:\s*([A-Z]{2,})", joined, re.IGNORECASE)
    if mc:
        vendor_country = mc.group(1).upper()
    elif currency in ("USD", "EUR", "JPY"):
        vendor_country = "US" if currency == "USD" else "FOREIGN"

    tax_treatment = ""
    if re.search(r"reverse\s*charge|0\s*%\s*VAT|VAT\s*\(\s*0\s*%", joined, re.IGNORECASE):
        tax_treatment = "reverse_charge_foreign_ebusiness" if vendor_country != "TW" else "zero_rated_export"

    invoice_no: str | None = None
    buyer_tax_id: str | None = None
    has_tax_id_label_without_digits = False
    line_item_amounts: list[float] = []
    subtotal: float | None = None
    vat: float | None = None
    total: float | None = None
    single_total: float | None = None
    has_total_label_without_number = False

    def next_val_line(idx: int) -> str:
        if idx + 1 >= len(norm_lines):
            return ""
        nxt = norm_lines[idx + 1]
        if ":" in nxt and not re.match(r"^(?:TWD|USD|EUR|JPY|\$|\d)", nxt, re.IGNORECASE):
            return ""
        return nxt

    for i, line in enumerate(norm_lines):
        mi = re.search(r"(?:發票號碼|INVOICE\s*#?|RECEIPT\s*#?)\s*:\s*([A-Za-z0-9\-\?\*]+)", line, re.IGNORECASE)
        if mi:
            invoice_no = mi.group(1).strip()
        elif invoice_no is None and re.search(r"#\s*(\d{3,}[A-Za-z0-9\-]*)", line) and re.search(r"RECEIPT|INVOICE", line, re.IGNORECASE):
            m_hdr = re.search(r"#\s*(\d{3,}[A-Za-z0-9\-]*)", line)
            if m_hdr:
                invoice_no = m_hdr.group(1)

        if re.search(r"買受人統編|Buyer\s*Tax\s*ID|統一編號|統編|Tax\s*ID", line, re.IGNORECASE):
            mt = re.search(r"(?:買受人統編|Buyer\s*Tax\s*ID|統一編號|統編|Tax\s*ID)\s*:\s*([A-Za-z0-9\-]+)", line, re.IGNORECASE)
            if mt:
                candidate = mt.group(1).strip()
                if re.search(r"[0-9A-Za-z]{4,}", candidate):
                    buyer_tax_id = candidate
                else:
                    has_tax_id_label_without_digits = True
            else:
                has_tax_id_label_without_digits = True

        if re.match(r"^(?:項目|明細|Item|Line)\s*\d*\s*:", line, re.IGNORECASE):
            amt = _parse_amount_after_colon_or_currency(line)
            if amt is not None:
                line_item_amounts.append(amt)
            continue

        if re.match(r"^(?:銷售額合計|未稅銷售額|銷售額|Subtotal|Net\s*Amount)\b", line, re.IGNORECASE):
            amt = _parse_amount_after_colon_or_currency(line)
            if amt is None:
                amt = _parse_amount_after_colon_or_currency(next_val_line(i))
            if amt is not None and subtotal is None:
                subtotal = amt
            continue

        if re.match(r"^(?:營業稅|稅額|VAT)\b", line, re.IGNORECASE):
            amt = _parse_amount_after_colon_or_currency(line)
            if amt is None:
                amt = _parse_amount_after_colon_or_currency(next_val_line(i))
            if amt is not None and vat is None:
                vat = amt
            continue

        if re.match(r"^(?:含稅總計|應付總計|總計金額|總計|Grand\s*Total|Total\s*Claimed|Total\s*Amount|Total)\b", line, re.IGNORECASE):
            amt = _parse_amount_after_colon_or_currency(line)
            if amt is None:
                amt = _parse_amount_after_colon_or_currency(next_val_line(i))
            if amt is not None:
                total = amt
            else:
                has_total_label_without_number = True
            continue

        if re.match(r"^(?:請款金額|實付金額|Amount\s*Due)\b", line, re.IGNORECASE):
            amt = _parse_amount_after_colon_or_currency(line)
            if amt is None:
                amt = _parse_amount_after_colon_or_currency(next_val_line(i))
            if amt is not None and single_total is None:
                single_total = amt

    if buyer_tax_id is None and tax_treatment != "reverse_charge_foreign_ebusiness" and not has_tax_id_label_without_digits:
        m_any = re.search(r"買受人.*?([0-9]{7,9})", joined)
        if m_any:
            buyer_tax_id = m_any.group(1)

    has_question_placeholders = bool(re.search(r"\?\?+", joined))

    claim_state: dict[str, Any] = {
        "vendor_country": vendor_country,
        "tax_treatment": tax_treatment,
        "previous_claims_with_invoice": [],
    }
    if buyer_tax_id is not None:
        claim_state["buyer_tax_id"] = buyer_tax_id
    if invoice_no is not None:
        claim_state["invoice_no"] = invoice_no
    if line_item_amounts:
        claim_state["line_item_amounts"] = line_item_amounts
    if subtotal is not None:
        claim_state["subtotal"] = subtotal
    if vat is not None:
        claim_state["vat"] = vat
    effective_total = total if total is not None else single_total
    if effective_total is not None:
        claim_state["total"] = effective_total

    return {
        "doc_kind_detected": doc_kind,
        "currency": currency,
        "invoice_no": invoice_no,
        "buyer_tax_id": buyer_tax_id,
        "vendor_country": vendor_country,
        "tax_treatment": tax_treatment,
        "line_item_amounts": line_item_amounts,
        "subtotal": subtotal,
        "vat": vat,
        "total": total,
        "single_total": single_total,
        "has_total_label_without_number": has_total_label_without_number,
        "has_tax_id_label_without_digits": has_tax_id_label_without_digits,
        "has_placeholder_question_marks": has_question_placeholders,
        "claim_state": claim_state,
    }


def _parse_date_ym(date_str: Any) -> tuple[int, int] | None:
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", str(date_str or "").strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def precheck_claim_json(state: dict[str, Any]) -> dict[str, Any]:
    """Case-agnostic deterministic validator for Taiwan B2B invoices, line items, and expense claims."""
    out: dict[str, Any] = {}

    same_day = state.get("submitted_claims_same_day")
    if isinstance(same_day, list) and same_day:
        sub_math_ok = True
        tax_statuses: list[str] = []
        total_sum = 0.0
        vendors: set[str] = set()
        dates: set[str] = set()
        for item in same_day:
            if not isinstance(item, dict):
                continue
            v = item.get("vendor") or item.get("vendor_name")
            if v:
                vendors.add(str(v))
            d = item.get("invoice_date")
            if d:
                dates.add(str(d))
            sub = item.get("subtotal_twd", item.get("subtotal"))
            vat = item.get("vat_5pct_twd", item.get("vat", 0.0))
            tot = item.get("total_twd", item.get("total"))
            if isinstance(tot, (int, float)) and not isinstance(tot, bool):
                total_sum += float(tot)
            if (
                isinstance(sub, (int, float))
                and isinstance(vat, (int, float))
                and isinstance(tot, (int, float))
                and not any(isinstance(x, bool) for x in (sub, vat, tot))
            ):
                if abs((float(sub) + float(vat)) - float(tot)) > 0.01:
                    sub_math_ok = False
            tid = item.get("buyer_tax_id")
            tax_statuses.append(
                "valid_8_digit" if (isinstance(tid, str) and tid.isdigit() and len(tid) == 8) else "invalid_or_missing"
            )
        threshold = state.get("single_po_vp_approval_threshold_twd")
        vp_ok = bool(state.get("vp_approval_attached", False))
        split_detected = (
            len(same_day) >= 2
            and len(vendors) == 1
            and len(dates) == 1
            and isinstance(threshold, (int, float))
            and not isinstance(threshold, bool)
            and total_sum > float(threshold)
            and not vp_ok
        )
        out["math_valid"] = sub_math_ok
        out["sub_claim_tax_id_statuses"] = tax_statuses
        out["combined_same_day_total_twd"] = round(total_sum, 2)
        out["split_purchase_detected"] = split_detected
        out["vp_approval_missing"] = bool(isinstance(threshold, (int, float)) and total_sum > float(threshold) and not vp_ok)
        out["duplicate_claim_detected"] = bool(state.get("previous_claims_with_invoice"))
        out["prior_period_filing_expired"] = False
        return out

    line_items = state.get("line_item_amounts")
    sub = state.get("subtotal_twd", state.get("subtotal"))
    vat = state.get("vat_5pct_twd", state.get("vat", 0.0))
    tot = state.get("total_twd", state.get("total"))

    line_items_valid: bool | None = None
    if isinstance(line_items, list) and len(line_items) >= 2 and isinstance(sub, (int, float)) and not isinstance(sub, bool):
        items_sum = round(sum(float(x) for x in line_items), 2)
        line_items_valid = abs(items_sum - float(sub)) <= 0.01
        out["computed_line_items_sum"] = items_sum
        out["line_items_math_valid"] = line_items_valid

    sub_vat_valid: bool | None = None
    if (
        isinstance(sub, (int, float))
        and isinstance(vat, (int, float))
        and isinstance(tot, (int, float))
        and not any(isinstance(x, bool) for x in (sub, vat, tot))
    ):
        computed = round(float(sub) + float(vat), 2)
        stated = round(float(tot), 2)
        sub_vat_valid = abs(computed - stated) <= 0.01
        out["computed_subtotal_plus_vat"] = computed
        out["stated_total"] = stated

    if sub_vat_valid is not None or line_items_valid is not None:
        out["math_valid"] = (sub_vat_valid is not False) and (line_items_valid is not False)

    vendor_country = str(state.get("vendor_country") or "TW").upper()
    tax_treatment = str(state.get("tax_treatment") or "").lower()
    is_foreign_rc = (vendor_country != "TW") or ("reverse_charge" in tax_treatment)
    out["foreign_reverse_charge"] = is_foreign_rc
    out["zero_rated_export"] = tax_treatment == "zero_rated_export"
    if is_foreign_rc:
        out["tax_id_status"] = "exempt_foreign_reverse_charge"
    else:
        tid = state.get("buyer_tax_id")
        if tid is None or str(tid).strip() == "":
            out["tax_id_status"] = "missing"
        elif isinstance(tid, str) and tid.isdigit() and len(tid) == 8:
            out["tax_id_status"] = "valid_8_digit"
        else:
            out["tax_id_status"] = "invalid_not_8_digits"

    prev = list(state.get("previous_claims_with_invoice") or [])
    out["duplicate_claim_detected"] = len(prev) > 0

    expired = False
    period_str = str(state.get("current_vat_filing_period") or "").strip()
    cutoff_str = str(state.get("prior_period_cutoff_date") or "").strip()
    inv_date = str(state.get("invoice_date") or "").strip()
    claim_date = str(state.get("claim_date") or "").strip()
    inv_ym = _parse_date_ym(inv_date)
    pm = re.match(r"^(\d{4})-(\d{2})/(\d{2})$", period_str)
    if inv_ym and pm:
        p_year, m1, m2 = int(pm.group(1)), int(pm.group(2)), int(pm.group(3))
        in_current_period = (inv_ym[0] == p_year) and (m1 <= inv_ym[1] <= m2)
        if not in_current_period and cutoff_str and claim_date and claim_date > cutoff_str:
            expired = True
    out["prior_period_filing_expired"] = expired
    return out


def build_ocr_precheck_payload(pil_img: Any, ocr_result: dict[str, Any]) -> dict[str, Any]:
    """Combine pixel QC + CPU OCR extraction + deterministic precheck_claim_json into structured state metadata."""
    occ = detect_black_occlusion_box(pil_img)
    sharp = compute_image_sharpness(pil_img)
    lines = list(ocr_result.get("lines") or [])
    scores = list(ocr_result.get("scores") or [])
    extracted = extract_invoice_fields_from_ocr(lines, scores)

    doc_kind = extracted["doc_kind_detected"]
    mean_conf = ocr_result.get("mean_confidence")
    ocr_low_legibility = bool(
        sharp["visually_blurry_or_washed_out"]
        or len(lines) == 0
        or (isinstance(mean_conf, (int, float)) and mean_conf < 0.65)
        or extracted["has_placeholder_question_marks"]
    )
    missing_key_amount = bool(
        doc_kind == "invoice_or_receipt"
        and (
            extracted["has_total_label_without_number"]
            or (extracted["total"] is None and extracted["single_total"] is None)
        )
    )
    missing_or_occluded_tax_id = bool(
        doc_kind == "invoice_or_receipt"
        and extracted["vendor_country"] == "TW"
        and extracted["tax_treatment"] != "reverse_charge_foreign_ebusiness"
        and (extracted["has_tax_id_label_without_digits"] or extracted["buyer_tax_id"] is None)
    )

    claim_precheck: dict[str, Any] | None = None
    if doc_kind != "invoice_or_receipt":
        math_check_status = "not_applicable_contract"
    elif extracted["subtotal"] is not None and extracted["total"] is not None:
        math_check_status = "checked"
        claim_precheck = precheck_claim_json(extracted["claim_state"])
    elif missing_key_amount:
        math_check_status = "missing_total_amount"
        claim_precheck = precheck_claim_json(extracted["claim_state"])
    elif extracted["single_total"] is not None or (extracted["subtotal"] is None and extracted["total"] is not None):
        math_check_status = "single_amount_no_breakdown"
        claim_precheck = precheck_claim_json(extracted["claim_state"])
    else:
        math_check_status = "incomplete_fields"

    return {
        "doc_kind_detected": doc_kind,
        "ocr_line_count": len(lines),
        "ocr_mean_confidence": mean_conf,
        "ocr_low_legibility": ocr_low_legibility,
        "image_laplacian_var": sharp["laplacian_var"],
        "image_contrast": sharp["contrast_p995_p005"],
        "dark_occlusion_box_detected": occ["detected"],
        "missing_key_amount": missing_key_amount,
        "missing_or_occluded_tax_id": missing_or_occluded_tax_id,
        "math_check_status": math_check_status,
        "extracted_fields": {
            "currency": extracted["currency"],
            "invoice_no": extracted["invoice_no"],
            "buyer_tax_id": extracted["buyer_tax_id"],
            "line_item_amounts": extracted["line_item_amounts"],
            "subtotal": extracted["subtotal"],
            "vat": extracted["vat"],
            "total": extracted["total"],
            "single_total": extracted["single_total"],
        },
        "claim_precheck": claim_precheck,
    }
