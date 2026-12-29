"""Build Tables 3-6 of the paper from the CSV files written by run_experiment.py."""
import argparse
from pathlib import Path

import pandas as pd

from src.common import normalize_product_name
from src.evaluation import levenshtein_distance

MARKETPLACES = ["Lazada", "Shopee", "Tokopedia"]
FILES = {"Direct VLM": "direct_vlm", "OCR+LLM": "ocr_llm", "OCR Baseline": "ocr_baseline"}
ACCURACY = {
    "name_exact_match_pct": "Name EM", "overall_CER_pct": "CER", "token_f1_pct": "Token F1",
    "price_accuracy_pct": "Price Acc.", "strict_pairing_accuracy_pct": "Strict Pairing",
    "joint_name_price_score_pct": "Joint Score",
}
CARD = {"card_precision_pct": "Card Precision", "card_recall_pct": "Card Recall",
        "card_f1_pct": "Card F1"}


def read_hungarian(results, marketplace, prefix, kind):
    df = pd.read_csv(Path(results) / marketplace / f"{prefix}_{kind}.csv", encoding="utf-8-sig")
    return df[df["matching_mode"] == "hungarian"]


def mean_sd(series):
    return f"{series.mean():.2f} (±{series.std():.2f})"


def product_level(detail, ignore_case):
    """Aggregate over all products; optionally case-insensitive (Table 6)."""
    def norm(value):
        text = "" if pd.isna(value) else str(value)
        return normalize_product_name(text.lower() if ignore_case else text)

    gt = detail["gt_name_normalized"].map(norm)
    pred = detail["pred_name_normalized"].map(norm)
    matched = detail["match_status"] == "matched"
    exact = (gt == pred) & matched
    price = detail["price_match"].astype(bool)
    distance = sum(levenshtein_distance(g, p) for g, p in zip(gt, pred))
    return {
        "Name EM": exact.mean() * 100,
        "CER": distance / gt.str.len().sum() * 100,
        "Token F1": detail["token_f1"].mean() * 100,
        "Price Acc.": price.mean() * 100,
        "Strict Pairing": (exact & price).mean() * 100,
        "Joint Score": detail["joint_name_price_score"].mean() * 100,
    }


def add_macro_average(rows):
    """Macro-average of the three marketplaces (Equation 17)."""
    df = pd.DataFrame(rows)
    average = df.groupby("Method", sort=False).mean(numeric_only=True).reset_index()
    average.insert(0, "Marketplace", "Average")
    return pd.concat([df, average], ignore_index=True).round(2)


def build_tables(results):
    t3, t3_avg, t4, t4_avg, t5, t6, t6_cs = [], [], [], [], [], [], []
    for mkt in MARKETPLACES:
        for method, prefix in FILES.items():
            img = read_hungarian(results, mkt, prefix, "per_image")
            detail = read_hungarian(results, mkt, prefix, "detail")
            key = {"Marketplace": mkt, "Method": method}

            t3.append({**key, **{n: mean_sd(img[c]) for c, n in ACCURACY.items()}})
            t3_avg.append({**key, **{n: img[c].mean() for c, n in ACCURACY.items()}})
            errors = {"Missed": int(img["unmatched_gt_count"].sum()),
                      "Extra": int(img["unmatched_pred_count"].sum())}
            t4.append({**key, **{n: mean_sd(img[c]) for c, n in CARD.items()}, **errors})
            t4_avg.append({**key, **{n: img[c].mean() for c, n in CARD.items()}, **errors})

            row = {**key, "Latency (s)": img["latency_seconds"].mean(),
                   "Latency SD": img["latency_seconds"].std()}
            if "total_tokens" in img:
                row["Tokens"] = img["total_tokens"].mean()
            t5.append(row)
            t6.append({**key, **product_level(detail, ignore_case=True)})
            t6_cs.append({**key, **product_level(detail, ignore_case=False)})

    def with_average(per_mkt, numeric, sum_cols=()):
        average = add_macro_average(numeric)
        average = average[average["Marketplace"] == "Average"].copy()
        for col in sum_cols:
            total = pd.DataFrame(numeric).groupby("Method", sort=False)[col].sum()
            average[col] = average["Method"].map(total)
        return pd.concat([pd.DataFrame(per_mkt), average], ignore_index=True)

    return {
        "table3_accuracy": with_average(t3, t3_avg),
        "table4_card_detection": with_average(t4, t4_avg, sum_cols=("Missed", "Extra")),
        "table5_latency_tokens": add_macro_average(t5),
        "table6_case_insensitive": add_macro_average(t6),
        "table6_case_sensitive_reference": add_macro_average(t6_cs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    out = Path(args.results_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in build_tables(args.results_dir).items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"\n== {name} ==\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
