"""OCR Baseline: EasyOCR + regex price detection + spatial grouping."""
import re
import time

import numpy as np
from PIL import Image

from .common import (GARBLED_RP_PRICE_REGEX, PRICE_REGEX, is_price_like_text,
                     normalize_product_name, parse_rupiah)

SEARCH_HEIGHT_RATIO = 0.08     # name search window above the price (rho)
STRIKETHROUGH_GAP_RATIO = 0.02  # horizontal de-duplication, fraction of image width
GAP_HEIGHT_MULT = 0.6           # horizontal de-duplication, multiple of box height

SPLIT_RP_PREFIX_REGEX = re.compile(r"(?i)\brp\s*[:.]?\s*[0-9]{1,3}\s*[.,]?\s*$")
SPLIT_THOUSANDS_CONT_REGEX = re.compile(r"^[0-9]{1,3}[.,][0-9]{3}\b")


def _box(text, confidence, x_min, y_min, x_max, y_max):
    return {
        "text": text, "confidence": confidence,
        "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max,
        "x_center": (x_min + x_max) / 2.0, "y_center": (y_min + y_max) / 2.0,
        "box_height": max(y_max - y_min, 0.0),
    }


def convert_ocr_results(ocr_results):
    """EasyOCR polygons -> list of axis-aligned box dicts."""
    boxes = []
    for bbox, text, confidence in ocr_results:
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        boxes.append(_box(str(text), float(confidence), min(xs), min(ys), max(xs), max(ys)))
    return boxes


def merge_split_price_boxes(boxes):
    """Join price fragments that EasyOCR split horizontally.

    "Rp 1" + "42.500" is joined; "Rp 4" + "249" is not (no thousands group).
    """
    items = sorted((dict(b) for b in boxes), key=lambda b: (b["y_center"], b["x_min"]))
    used, output = set(), []

    for i, left in enumerate(items):
        if i in used:
            continue
        left_text = str(left["text"]).strip()
        if not SPLIT_RP_PREFIX_REGEX.search(left_text):
            output.append(left)
            continue

        best_j = best_gap = None
        for j in range(i + 1, len(items)):
            if j in used:
                continue
            right = items[j]
            ref_h = max(left["box_height"], right["box_height"], 1.0)
            if abs(right["y_center"] - left["y_center"]) > 0.8 * ref_h:
                continue
            x_gap = right["x_min"] - left["x_max"]
            if x_gap < -0.25 * ref_h or x_gap > 2.0 * ref_h:
                continue
            if not SPLIT_THOUSANDS_CONT_REGEX.match(str(right["text"]).strip()):
                continue
            if best_gap is None or abs(x_gap) < best_gap:
                best_gap, best_j = abs(x_gap), j

        if best_j is None:
            output.append(left)
            continue

        right = items[best_j]
        used.add(best_j)
        right_text = str(right["text"]).lstrip()
        if re.search(r"[.,]\s*$", left_text):
            joined = re.sub(r"\s*([.,])\s*$", r"\1", left_text) + right_text
        else:
            joined = left_text.rstrip() + right_text
        output.append(_box(
            joined, float(min(left["confidence"], right["confidence"])),
            min(left["x_min"], right["x_min"]), min(left["y_min"], right["y_min"]),
            max(left["x_max"], right["x_max"]), max(left["y_max"], right["y_max"]),
        ))
    return output


def detect_price_candidates(boxes):
    """Boxes containing an "Rp" pattern (so "20.000 mAh" is not a price)."""
    candidates = []
    for box in boxes:
        text = str(box["text"])
        if PRICE_REGEX.search(text) or GARBLED_RP_PRICE_REGEX.search(text):
            candidates.append({**box, "parsed_price": parse_rupiah(text, repair_ocr=True)})
    return candidates


def group_price_rows(candidates, image_height):
    """Group price anchors into rows: tau = max(2 * median(h), 0.015 * H)."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda b: (b["y_center"], b["x_center"]))
    median_h = float(np.median([max(b["box_height"], 1.0) for b in ordered]))
    tolerance = max(2.0 * median_h, float(image_height) * 0.015)

    rows = []
    for price in ordered:
        for row in rows:
            if abs(price["y_center"] - np.mean([b["y_center"] for b in row])) <= tolerance:
                row.append(price)
                break
        else:
            rows.append([price])
    for row in rows:
        row.sort(key=lambda b: b["x_center"])
    return rows


def deduplicate_same_row_prices(rows, image_width):
    """Drop struck-through prices to the right of the active price."""
    cleaned, dropped = [], []
    for row in rows:
        ordered = sorted(row, key=lambda b: b["x_min"])
        kept = [ordered[0]]
        for cand in ordered[1:]:
            prev = kept[-1]
            gap = float(cand["x_min"]) - float(prev["x_max"])
            ref_h = max(float(prev["box_height"]), float(cand["box_height"]), 1.0)
            max_gap = max(float(image_width) * STRIKETHROUGH_GAP_RATIO, ref_h * GAP_HEIGHT_MULT)
            if gap <= max_gap:
                dropped.append({"kept_text": prev["text"], "dropped_text": cand["text"],
                                "gap_x": round(gap, 1), "max_gap": round(max_gap, 1)})
                continue
            kept.append(cand)
        cleaned.append(kept)
    return cleaned, dropped


def build_products(boxes, rows, image_width, image_height):
    """Attach the text above each price anchor, bounded by column midlines."""
    products = []
    search_height = int(float(image_height) * SEARCH_HEIGHT_RATIO)

    for row in rows:
        ordered = sorted(row, key=lambda b: b["x_center"])
        for col, price in enumerate(ordered):
            x_left = 0.0 if col == 0 else (ordered[col - 1]["x_center"] + price["x_center"]) / 2.0
            x_right = (float(image_width) if col == len(ordered) - 1
                       else (price["x_center"] + ordered[col + 1]["x_center"]) / 2.0)
            y_top = max(0, int(price["y_min"] - search_height))
            y_bottom = int(price["y_min"])

            tokens = [b for b in boxes
                      if x_left <= b["x_center"] <= x_right
                      and y_top <= b["y_center"] <= y_bottom
                      and not is_price_like_text(b["text"])]
            tokens.sort(key=lambda b: (b["y_min"], b["x_min"]))
            name = " ".join(str(b["text"]).strip() for b in tokens).strip()

            products.append({
                "card_position": len(products) + 1,
                "predicted_name": name,
                "predicted_name_normalized": normalize_product_name(name),
                "raw_price": price["text"],
                "predicted_price": price["parsed_price"],
            })
    return products


def extract_products(boxes, image_width, image_height):
    """All rule-based steps after OCR."""
    boxes = merge_split_price_boxes(boxes)
    rows = group_price_rows(detect_price_candidates(boxes), image_height)
    rows, dropped = deduplicate_same_row_prices(rows, image_width)
    return build_products(boxes, rows, image_width, image_height), dropped


def run_ocr_baseline(image_path, reader):
    start = time.perf_counter()
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    ocr_start = time.perf_counter()
    ocr_results = reader.readtext(np.array(image), detail=1, paragraph=False)
    ocr_latency = time.perf_counter() - ocr_start

    boxes = convert_ocr_results(ocr_results)
    products, dropped = extract_products(boxes, *image.size)
    return {
        "predictions": products,
        "dropped_prices": dropped,
        "raw_ocr_boxes": boxes,
        "ocr_latency_seconds": ocr_latency,
        "latency_seconds": time.perf_counter() - start,
    }
