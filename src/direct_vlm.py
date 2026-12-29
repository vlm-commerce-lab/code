"""Direct VLM: the screenshot is sent straight to a vision-language model."""
import base64
import mimetypes
import re
import time

from .common import parse_llm_json
from .llm_client import chat, load_prompt, usage_dict


def to_predictions(extracted):
    predictions = []
    for product in extracted:
        position = product.get("card_position")
        if position is None:
            raise ValueError("The VLM did not return card_position.")
        price = product.get("predicted_price")
        if isinstance(price, str):
            digits = re.sub(r"\D", "", price)
            price = int(digits) if digits else None
        elif price is not None:
            price = int(price)
        predictions.append({"card_position": int(position),
                            "predicted_name": product.get("predicted_name") or "",
                            "predicted_price": price})
    positions = [p["card_position"] for p in predictions]
    if len(positions) != len(set(positions)):
        raise ValueError("The VLM returned duplicate card_position values.")
    return predictions


def run_direct_vlm(image_path, marketplace, client):
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")
    prompt = load_prompt("vlm_prompt.txt").replace("{MARKETPLACE}", marketplace)

    start = time.perf_counter()
    response = chat(client, [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
    ]}])
    latency = time.perf_counter() - start

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Empty VLM response.")
    return {
        "predictions": to_predictions(parse_llm_json(content)),
        "raw_response": content,
        "latency_seconds": latency,
        "usage": usage_dict(response),
    }
