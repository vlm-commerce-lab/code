"""Utilities shared by the three extraction pipelines and the evaluation."""
import json
import re
from pathlib import Path

import pandas as pd

PRICE_REGEX = re.compile(r"(?i)\brp\s*[:.]?\s*([0-9][0-9.,]*)")
STANDALONE_RP_REGEX = re.compile(r"(?i)^\s*rp\s*[:.]?\s*$")
LEADING_FORMATTED_PRICE_REGEX = re.compile(
    r"^\s*([0-9]{1,3}(?:[.,][0-9]{3})+)(?![0-9])"
)
# "Rp" prices containing OCR misreadings, e.g. "Rpzoo.0oo", "Rp3-588.000"
GARBLED_RP_PRICE_REGEX = re.compile(
    r"(?i)\brp\s*[:.]?\s*(?=[0-9oOiIlLsSzZ.,-]*[0-9.,])[0-9oOiIlLsSzZ][0-9oOiIlLsSzZ.,-]*"
)
OCR_DIGIT_TRANS = str.maketrans({
    "o": "0", "O": "0",
    "i": "1", "I": "1", "l": "1",
    "s": "5", "S": "5",
    "z": "2", "Z": "2",
})


def normalize_product_name(text):
    """Collapse extra whitespace and strip trailing punctuation."""
    if text is None or pd.isna(text):
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return re.sub(r"[\s._…\-–—|,;:!?~]+$", "", cleaned).strip()


def is_price_like_text(text):
    """True for price text, including a lone "Rp" and OCR-garbled prices."""
    if text is None or pd.isna(text):
        return False
    raw = str(text).strip()
    if not raw:
        return False
    return bool(
        STANDALONE_RP_REGEX.fullmatch(raw)
        or PRICE_REGEX.search(raw)
        or GARBLED_RP_PRICE_REGEX.search(raw)
    )


def _digits_to_int(num_text):
    cleaned = re.sub(r"[.,-]+$", "", num_text.strip())
    cleaned = re.sub(r"[.,]00$", "", cleaned)  # keep ",00" from multiplying by 100
    digits = re.sub(r"\D", "", cleaned)
    return int(digits) if digits else None


def parse_rupiah(text, repair_ocr=False):
    """Convert Rupiah price text to an integer, or None.

    repair_ocr=True (OCR Baseline) maps misread letters to digits and falls back
    to a leading thousands-formatted number.
    """
    if text is None or pd.isna(text):
        return None
    raw = str(text).strip()
    if not raw:
        return None

    value = None
    if repair_ocr:
        match = GARBLED_RP_PRICE_REGEX.search(raw)
        if match:
            number = re.sub(r"(?i)^rp\s*[:.]?\s*", "", match.group(0))
            value = _digits_to_int(number.translate(OCR_DIGIT_TRANS))
    if value is None:
        match = PRICE_REGEX.search(raw)
        if match:
            value = _digits_to_int(match.group(1))
    if value is None and repair_ocr:
        match = LEADING_FORMATTED_PRICE_REGEX.match(raw)
        if match:
            value = _digits_to_int(match.group(1))
    return value


def parse_llm_json(content):
    """Parse the model response and return its "products" list."""
    if not content:
        raise ValueError("The model response has no content.")
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    data = json.loads(text)
    if "products" not in data or not isinstance(data["products"], list):
        raise ValueError("JSON must contain a 'products' list.")
    return data["products"]


def load_ground_truth(json_path):
    """Read one ground-truth JSON file into (metadata, DataFrame)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    missing = {"image_id", "filename", "products"} - set(data)
    if missing:
        raise ValueError(f"{json_path}: missing fields {missing}")

    gt = pd.DataFrame(data["products"])
    required = {"card_position", "product_name", "price_text", "normalized_price"}
    missing = required - set(gt.columns)
    if missing:
        raise ValueError(f"{json_path}: missing product fields {missing}")

    gt["card_position"] = pd.to_numeric(gt["card_position"], errors="raise").astype(int)
    gt["normalized_price"] = pd.to_numeric(gt["normalized_price"], errors="coerce")
    return data, gt


def list_dataset(data_dir, marketplace):
    """List (image_id, image_path, json_path) for one marketplace."""
    root = Path(data_dir) / marketplace
    json_files = sorted((root / "ground_truth").glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No ground truth found in {root / 'ground_truth'}")
    items = []
    for json_path in json_files:
        data, _ = load_ground_truth(json_path)
        items.append((data["image_id"], root / "images" / data["filename"], json_path))
    return items
