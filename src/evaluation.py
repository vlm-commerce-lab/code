"""Evaluation: Hungarian matching and the metrics of Equations (2)-(14)."""
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .common import normalize_product_name


def levenshtein_distance(a, b):
    """Menghitung jarak edit Levenshtein antara dua string."""
    s1, s2 = str(a), str(b)
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)

    if len(s1) < len(s2):
        s1, s2 = s2, s1

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _to_int_price(value):
    if value is None or isinstance(value, bool):
        return None
    if pd.isna(value):
        return None
    try:
        num = float(value)
        if not np.isfinite(num):
            return None
        return int(round(num))
    except (TypeError, ValueError):
        return None


def _tokenize_for_eval(text):
    return [t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t]


def _token_prf(gt_text, pred_text):
    gt_tokens = _tokenize_for_eval(gt_text)
    pred_tokens = _tokenize_for_eval(pred_text)

    if not gt_tokens and not pred_tokens:
        return 1.0, 1.0, 1.0
    if not gt_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0

    overlap = sum((Counter(gt_tokens) & Counter(pred_tokens)).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gt_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def evaluate_predictions(
    gt_df,
    predictions,
    method_name="OCR_Baseline_Grouping",
    image_id=None,
    matching_mode="hungarian",  # "hungarian" (utama) atau "positional" (khusus analisis shift error)
    min_match_score=0.35,
    min_name_f1=0.0,
    name_weight=0.70,
    price_weight=0.30,
):
    """Evaluasi prediksi terhadap ground truth.

    Catatan penting:
    - Pada mode 'hungarian', pasangan ditolak bila tidak ada tumpang tindih nama
      (f1 <= min_name_f1) atau skor gabungan < min_match_score, sehingga harga
      yang kebetulan sama tidak memicu pencocokan palsu.
    - Pada mode 'positional', matched_count selalu min(n_gt, n_pred); jangan
      sajikan card_f1_pct mode ini sebagai akurasi deteksi kartu.
    """
    gt_reset = gt_df.reset_index(drop=True)
    n_gt = len(gt_reset)
    n_pred = len(predictions)

    gt_items = []
    for idx, row in gt_reset.iterrows():
        raw_name = "" if pd.isna(row["product_name"]) else str(row["product_name"])
        gt_pos = (
            int(row["card_position"])
            if "card_position" in row and pd.notna(row["card_position"])
            else idx + 1
        )
        gt_items.append({
            "idx": idx,
            "card_position": gt_pos,
            "product_name": raw_name,
            "gt_name_normalized": normalize_product_name(raw_name),
            "normalized_price": _to_int_price(row["normalized_price"]),
        })

    pred_items = []
    for idx, pred in enumerate(predictions):
        raw_pred_name = "" if pred.get("predicted_name") is None else str(pred.get("predicted_name"))
        pred_items.append({
            "idx": idx,
            "card_position": int(pred.get("card_position", idx + 1)),
            "predicted_name": raw_pred_name,
            "pred_name_normalized": normalize_product_name(raw_pred_name),
            "predicted_price": _to_int_price(pred.get("predicted_price")),
        })

    # ==========================================================
    # 1. Tahap Matching
    # ==========================================================
    matched_map = {}  # gt_idx -> (pred_idx, match_score)

    if matching_mode == "hungarian":
        if n_gt > 0 and n_pred > 0:
            score_mat = np.zeros((n_gt, n_pred), dtype=float)
            for i, g in enumerate(gt_items):
                for j, p in enumerate(pred_items):
                    if g["gt_name_normalized"] and not p["pred_name_normalized"]:
                        score_mat[i, j] = 0.0
                        continue

                    _, _, f1 = _token_prf(g["gt_name_normalized"], p["pred_name_normalized"])
                    # Cegah pencocokan produk berbeda hanya karena harga sama
                    if g["gt_name_normalized"] and f1 <= min_name_f1:
                        score_mat[i, j] = 0.0
                        continue

                    price_eq = (
                        1.0
                        if (
                            g["normalized_price"] is not None
                            and p["predicted_price"] is not None
                            and g["normalized_price"] == p["predicted_price"]
                        )
                        else 0.0
                    )
                    score_mat[i, j] = name_weight * f1 + price_weight * price_eq

            row_ind, col_ind = linear_sum_assignment(-score_mat)
            for i, j in zip(row_ind, col_ind):
                if score_mat[i, j] >= min_match_score:
                    matched_map[i] = (j, float(score_mat[i, j]))

    elif matching_mode == "positional":
        for i in range(min(n_gt, n_pred)):
            matched_map[i] = (i, np.nan)
    else:
        raise ValueError("matching_mode harus 'hungarian' atau 'positional'.")

    # ==========================================================
    # 2. Metrik per baris ground truth
    # ==========================================================
    records = []
    shift_count = 0

    for i, g in enumerate(gt_items):
        if i in matched_map:
            pred_idx, m_score = matched_map[i]
            p = pred_items[pred_idx]
            pred_name_raw = p["predicted_name"]
            pred_name_norm = p["pred_name_normalized"]
            pred_price = p["predicted_price"]
            pred_pos = p["card_position"]
            match_status = "matched"
            pos_shifted = (pred_pos != g["card_position"])
            if pos_shifted:
                shift_count += 1
        else:
            pred_name_raw = ""
            pred_name_norm = ""
            pred_price = None
            pred_pos = np.nan
            m_score = 0.0
            match_status = "missed_gt"
            pos_shifted = False

        gt_name_norm = g["gt_name_normalized"]
        gt_price = g["normalized_price"]

        name_exact_match = (gt_name_norm == pred_name_norm) if match_status == "matched" else False
        edit_dist = levenshtein_distance(gt_name_norm, pred_name_norm)
        gt_len = len(gt_name_norm)
        name_cer = (edit_dist / gt_len) if gt_len > 0 else (0.0 if edit_dist == 0 else 1.0)

        tok_p, tok_r, tok_f1 = _token_prf(gt_name_norm, pred_name_norm)
        price_match = (gt_price is not None and pred_price is not None and gt_price == pred_price)
        strict_pair_match = bool(name_exact_match and price_match)
        joint_score = tok_f1 if price_match else 0.0

        records.append({
            "card_position": g["card_position"],
            "matched_pred_position": pred_pos,
            "position_shifted": pos_shifted,
            "match_status": match_status,
            "match_score": round(m_score, 4) if pd.notna(m_score) else np.nan,
            "product_name": g["product_name"],
            "normalized_price": gt_price,
            "predicted_name": pred_name_raw,
            "predicted_price": pred_price if pred_price is not None else np.nan,
            "gt_name_normalized": gt_name_norm,
            "pred_name_normalized": pred_name_norm,
            "name_exact_match": name_exact_match,
            "edit_distance": edit_dist,
            "name_cer": name_cer,
            "token_precision": tok_p,
            "token_recall": tok_r,
            "token_f1": tok_f1,
            "price_match": price_match,
            "strict_pair_match": strict_pair_match,
            "joint_name_price_score": joint_score,
        })

    comparison = pd.DataFrame(records)

    # ==========================================================
    # 3. Ringkasan metrik per gambar
    # ==========================================================
    matched_count = len(matched_map)
    unmatched_gt_count = n_gt - matched_count
    unmatched_pred_count = n_pred - matched_count

    card_precision = (matched_count / n_pred) if n_pred > 0 else 0.0
    card_recall = (matched_count / n_gt) if n_gt > 0 else 0.0
    card_f1 = (
        2 * card_precision * card_recall / (card_precision + card_recall)
        if (card_precision + card_recall) > 0
        else 0.0
    )

    total_gt_chars = comparison["gt_name_normalized"].str.len().sum() if n_gt > 0 else 0
    overall_cer_pct = (
        comparison["edit_distance"].sum() / total_gt_chars * 100.0
        if total_gt_chars > 0
        else 0.0
    )

    metrics = {
        "image_id": image_id,
        "method": method_name,
        "matching_mode": matching_mode,
        "gt_count": n_gt,
        "pred_count": n_pred,
        "matched_count": matched_count,
        "unmatched_gt_count": unmatched_gt_count,
        "unmatched_pred_count": unmatched_pred_count,
        "position_shift_count": shift_count,
        "card_precision_pct": card_precision * 100.0,
        "card_recall_pct": card_recall * 100.0,
        "card_f1_pct": card_f1 * 100.0,
        "overall_CER_pct": overall_cer_pct,
        "name_exact_match_pct": comparison["name_exact_match"].mean() * 100.0 if n_gt > 0 else 0.0,
        "token_precision_pct": comparison["token_precision"].mean() * 100.0 if n_gt > 0 else 0.0,
        "token_recall_pct": comparison["token_recall"].mean() * 100.0 if n_gt > 0 else 0.0,
        "token_f1_pct": comparison["token_f1"].mean() * 100.0 if n_gt > 0 else 0.0,
        "price_accuracy_pct": comparison["price_match"].mean() * 100.0 if n_gt > 0 else 0.0,
        "strict_pairing_accuracy_pct": comparison["strict_pair_match"].mean() * 100.0 if n_gt > 0 else 0.0,
        "joint_name_price_score_pct": comparison["joint_name_price_score"].mean() * 100.0 if n_gt > 0 else 0.0,
    }

    return comparison, metrics
