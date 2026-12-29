"""Run one method (or all) on one marketplace and save per-image results.

Example:
    python run_experiment.py --marketplace Shopee --method all
    python run_experiment.py --marketplace Shopee --method vlm --provider gemini
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

from src.common import list_dataset, load_ground_truth
from src.evaluation import evaluate_predictions

METHODS = {
    "baseline": ("ocr_baseline", "OCR_Baseline_Grouping_v5"),
    "ocr_llm": ("ocr_llm", "OCR_LLM_No_Grouping"),
    "vlm": ("direct_vlm", "Direct_VLM"),
}


def save_csv(rows_or_df, path):
    pd.DataFrame(rows_or_df).to_csv(path, index=False, encoding="utf-8-sig")


def run_method(key, args, reader, client):
    prefix, method_name = METHODS[key]
    out_dir = Path(args.output_dir) / args.marketplace
    out_dir.mkdir(parents=True, exist_ok=True)
    details, per_image, raw, errors = [], [], [], []

    for image_id, image_path, json_path in list_dataset(args.data_dir, args.marketplace):
        try:
            _, gt = load_ground_truth(json_path)
            if key == "baseline":
                from src.ocr_baseline import run_ocr_baseline
                result = run_ocr_baseline(image_path, reader)
            elif key == "ocr_llm":
                from src.ocr_llm import run_ocr_llm
                result = run_ocr_llm(image_path, reader, client)
            else:
                from src.direct_vlm import run_direct_vlm
                result = run_direct_vlm(image_path, args.marketplace, client)

            # "hungarian" is the reported mode; "positional" only analyses index shifts.
            for mode in ("hungarian", "positional"):
                detail, metrics = evaluate_predictions(
                    gt, result["predictions"], method_name, image_id, matching_mode=mode)
                detail.insert(0, "image_id", image_id)
                detail.insert(1, "matching_mode", mode)
                metrics["latency_seconds"] = result["latency_seconds"]
                metrics.update(result.get("usage", {}))
                details.append(detail)
                per_image.append(metrics)

            raw.append({"image_id": image_id, **{
                k: result[k] for k in ("raw_ocr_boxes", "raw_ocr_text", "raw_response",
                                       "dropped_prices", "predictions") if k in result}})
            print(f"{method_name} | {image_id} | OK")
        except Exception as exc:  # keep going, but record every failure
            errors.append({"image_id": image_id, "error": repr(exc)})
            print(f"{method_name} | {image_id} | ERROR {exc!r}")

    if details:
        save_csv(pd.concat(details, ignore_index=True), out_dir / f"{prefix}_detail.csv")
    save_csv(per_image, out_dir / f"{prefix}_per_image.csv")
    with open(out_dir / f"{prefix}_raw.jsonl", "w", encoding="utf-8") as f:
        for row in raw:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    errors_path = out_dir / f"{prefix}_errors.csv"
    errors_path.unlink(missing_ok=True)
    if errors:
        save_csv(errors, errors_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--marketplace", required=True, choices=["Lazada", "Shopee", "Tokopedia"])
    parser.add_argument("--method", default="all", choices=[*METHODS, "all"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--gpu", action="store_true", help="run EasyOCR on GPU (paper: CPU)")
    parser.add_argument("--provider", choices=["openai", "gemini", "custom"],
                        help="overrides LLM_PROVIDER (default: openai)")
    parser.add_argument("--model", help="overrides LLM_MODEL")
    args = parser.parse_args()
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model

    keys = list(METHODS) if args.method == "all" else [args.method]
    reader = client = None
    if {"baseline", "ocr_llm"} & set(keys):
        import easyocr
        reader = easyocr.Reader(["id", "en"], gpu=args.gpu)
    if {"ocr_llm", "vlm"} & set(keys):
        from src.llm_client import make_client, settings
        client = make_client()
        config_path = Path(args.output_dir) / args.marketplace / "llm_config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(settings(), indent=2), encoding="utf-8")

    for key in keys:
        run_method(key, args, reader, client)


if __name__ == "__main__":
    main()
