"""OCR+LLM: EasyOCR output as spatial text, structured by an LLM."""
import re
import time

from .common import parse_llm_json, parse_rupiah
from .llm_client import chat, load_prompt, usage_dict

MAX_COLS = 110


def make_spatial_text(ocr_results):
    """Render OCR boxes as text that keeps the 2D layout (LATIN-Prompt / LAPDoc)."""
    items = []
    for bbox, text, _ in ocr_results:
        clean = re.sub(r"\s+", " ", str(text)).strip()
        if not clean:
            continue
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        y1, y2 = min(ys), max(ys)
        items.append({"x1": min(xs), "x2": max(xs), "y1": y1,
                      "cy": (y1 + y2) / 2.0, "h": max(y2 - y1, 1.0), "text": clean})
    if not items:
        return ""
    items.sort(key=lambda d: (d["y1"], d["x1"]))

    heights = sorted(it["h"] for it in items)
    row_tol = max(0.6 * heights[len(heights) // 2], 4.0)
    rows = []
    for it in sorted(items, key=lambda d: (d["cy"], d["x1"])):
        if rows and abs(it["cy"] - sum(x["cy"] for x in rows[-1]) / len(rows[-1])) <= row_tol:
            rows[-1].append(it)
        else:
            rows.append([it])

    col_unit = max(max(it["x2"] for it in items), 1.0) / float(MAX_COLS)
    lines = []
    for row in rows:
        row.sort(key=lambda d: d["x1"])
        line, prev_x2 = "", None
        for it in row:
            target = int(round(it["x1"] / col_unit))
            if prev_x2 is None:
                line = " " * max(0, min(target, MAX_COLS)) + it["text"]
            else:
                close = it["x1"] - prev_x2 <= 0.8 * col_unit
                spaces = 1 if close else max(target - len(line), 2)
                line += " " * spaces + it["text"]
            prev_x2 = it["x2"]
        lines.append(line.rstrip())
    return "\n".join(lines)


def to_predictions(extracted):
    predictions = []
    for position, product in enumerate(extracted, start=1):
        price = product.get("price")
        if isinstance(price, str):
            price = parse_rupiah(price)
        elif price is not None:
            try:
                # Same result as the experiment code: non-integers become None.
                price = int(str(price))
            except Exception:
                price = None
        predictions.append({"card_position": position,
                            "predicted_name": product.get("product_name") or "",
                            "predicted_price": price})
    return predictions


def run_ocr_llm(image_path, reader, client):
    start = time.perf_counter()
    ocr_results = reader.readtext(str(image_path), detail=1, paragraph=False)
    raw_text = make_spatial_text(ocr_results)
    prompt = load_prompt("ocr_llm_prompt.txt").replace("{raw_ocr_text}", raw_text)

    response = chat(client, [
        {"role": "system", "content": load_prompt("ocr_llm_system.txt")},
        {"role": "user", "content": prompt},
    ])
    latency = time.perf_counter() - start

    message = response.choices[0].message
    if message.tool_calls:
        raise RuntimeError("The model returned tool_calls instead of an extraction.")
    return {
        "predictions": to_predictions(parse_llm_json(message.content)),
        "raw_ocr_text": raw_text,
        "raw_response": message.content,
        "latency_seconds": latency,
        "usage": usage_dict(response),
    }
