"""
vs_edge/src/label_analysis.py
==============================
Evaluate MedGemma reference labels against LIDC ground truth and
analyse spiculation score progression across VAE alpha values.

Generates:
  - outputs/analysis/agreement_report.txt
  - outputs/analysis/progression_stats.csv
  - outputs/analysis/confusion_matrix.csv

Usage
-----
    python label_analysis.py \\
        --labels_csv outputs/medgemma_reference_labels.csv \\
        --output_dir outputs/analysis
"""

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("vs_edge.label_analysis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_labels(csv_path: Path) -> List[Dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ═══════════════════════════════════════════════════════════════════════════════
# Agreement Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def compute_binary_agreement(rows: List[Dict]) -> Dict:
    """
    Compare MedGemma binary label vs LIDC binary label for original images.
    Excludes Ambiguous (LIDC score=3) and failed parses.
    """
    tp = tn = fp = fn = skipped = 0
    for r in rows:
        if r["image_type"] != "original":
            continue
        if not r["mg_parse_success"] == "True":
            skipped += 1
            continue
        lidc_bin = r["lidc_spiculation_binary"]
        if lidc_bin == "Ambiguous":
            skipped += 1
            continue
        mg_label = r["mg_spiculation_label"].lower()
        lidc_pos = (lidc_bin == "Spiculated")
        mg_pos = (mg_label == "spiculated")

        if lidc_pos and mg_pos:
            tp += 1
        elif not lidc_pos and not mg_pos:
            tn += 1
        elif not lidc_pos and mg_pos:
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn
    if total == 0:
        return {"error": "no valid rows"}

    accuracy = (tp + tn) / total
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0

    return {
        "total": total,
        "skipped": skipped,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": round(accuracy, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "PPV": round(ppv, 4),
        "NPV": round(npv, 4),
    }


def compute_score_correlation(rows: List[Dict]) -> Dict:
    """
    Pearson correlation between LIDC spiculation mode (1-5) and
    MedGemma spiculation score (1-5) on original images.
    """
    xs, ys = [], []
    for r in rows:
        if r["image_type"] != "original":
            continue
        if r["mg_parse_success"] != "True":
            continue
        try:
            lidc_score = int(r["lidc_spiculation_mode"])
            mg_score = int(r["mg_spiculation_score"])
        except (ValueError, TypeError):
            continue
        xs.append(lidc_score)
        ys.append(mg_score)

    if len(xs) < 2:
        return {"n": len(xs), "pearson_r": None}

    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = (sum((x - mx) ** 2 for x in xs)) ** 0.5
    dy = (sum((y - my) ** 2 for y in ys)) ** 0.5
    r = num / (dx * dy) if (dx * dy) > 0 else 0.0

    return {"n": n, "pearson_r": round(r, 4)}


# ═══════════════════════════════════════════════════════════════════════════════
# Progression Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def compute_progression_stats(rows: List[Dict]) -> List[Dict]:
    """
    For each alpha value (including original as alpha=0),
    compute aggregate MedGemma spiculation statistics:
      - mean / std score
      - fraction labelled 'spiculated'
      - mean confidence distribution
    """
    # Group by image_type / alpha
    by_type: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        if r["mg_parse_success"] != "True":
            continue
        by_type[r["image_type"]].append(r)

    stats = []
    for img_type, type_rows in sorted(by_type.items()):
        scores = []
        spic_count = 0
        conf_counts = {"high": 0, "medium": 0, "low": 0}
        for r in type_rows:
            try:
                s = int(r["mg_spiculation_score"])
                scores.append(s)
            except (ValueError, TypeError):
                continue
            lbl = r["mg_spiculation_label"].lower()
            if lbl == "spiculated":
                spic_count += 1
            c = r["mg_confidence"].lower()
            if c in conf_counts:
                conf_counts[c] += 1

        n = len(scores)
        if n == 0:
            continue
        mean_s = sum(scores) / n
        var_s = sum((s - mean_s) ** 2 for s in scores) / n
        std_s = var_s ** 0.5

        # Extract alpha value for sorting
        if img_type == "original":
            alpha = 0.0
        elif img_type.startswith("lrv_alpha_"):
            try:
                alpha = float(img_type.split("_")[-1])
            except ValueError:
                alpha = -1.0
        else:
            alpha = -1.0

        stats.append({
            "image_type": img_type,
            "alpha": alpha,
            "n": n,
            "spiculated_fraction": round(spic_count / n, 4),
            "mean_mg_score": round(mean_s, 4),
            "std_mg_score": round(std_s, 4),
            "conf_high_pct": round(conf_counts["high"] / n * 100, 1),
            "conf_medium_pct": round(conf_counts["medium"] / n * 100, 1),
            "conf_low_pct": round(conf_counts["low"] / n * 100, 1),
        })

    # Sort by alpha
    stats.sort(key=lambda x: x["alpha"])
    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# Per-Nodule Transition Tracking
# ═══════════════════════════════════════════════════════════════════════════════

def compute_nodule_transitions(rows: List[Dict]) -> List[Dict]:
    """
    For each nodule that has both original and LRV images,
    track whether MedGemma flips from non_spiculated → spiculated
    across alpha values. This mirrors the VAE centroid-distance validation
    from the paper (Table 3) but with semantic model scoring.
    """
    # Index rows by (nodule_id, image_type)
    by_nodule: Dict[int, Dict[str, Dict]] = defaultdict(dict)
    for r in rows:
        if r["mg_parse_success"] != "True":
            continue
        try:
            nid = int(r["nodule_id"])
        except ValueError:
            continue
        by_nodule[nid][r["image_type"]] = r

    transitions = []
    for nid, type_map in by_nodule.items():
        orig = type_map.get("original")
        if orig is None:
            continue
        orig_label = orig["mg_spiculation_label"].lower()

        nodule_row = {
            "nodule_id": nid,
            "lidc_binary": orig["lidc_spiculation_binary"],
            "lidc_score": orig["lidc_spiculation_mode"],
            "mg_original_label": orig_label,
            "mg_original_score": orig["mg_spiculation_score"],
        }

        # Check each LRV alpha
        lrv_types = sorted(
            [k for k in type_map if k.startswith("lrv_alpha_")],
            key=lambda s: float(s.split("_")[-1]) if s.split("_")[-1].replace(".", "").isdigit() else 0,
        )
        for lrv_type in lrv_types:
            alpha_str = lrv_type.split("_")[-1]
            lrv_row = type_map[lrv_type]
            lbl = lrv_row["mg_spiculation_label"].lower()
            nodule_row[f"mg_label_{alpha_str}"] = lbl
            nodule_row[f"mg_score_{alpha_str}"] = lrv_row["mg_spiculation_score"]

        # Flag if any transition from non→spiculated occurred
        original_non_spic = (orig_label == "non_spiculated")
        transitioned = any(
            type_map[t]["mg_spiculation_label"].lower() == "spiculated"
            for t in lrv_types
            if t in type_map
        )
        nodule_row["transitioned"] = transitioned if original_non_spic else None
        transitions.append(nodule_row)

    return transitions


# ═══════════════════════════════════════════════════════════════════════════════
# Report Generation
# ═══════════════════════════════════════════════════════════════════════════════

def generate_report(
    labels_csv: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_labels(labels_csv)

    # ── Binary agreement ──────────────────────────────────────────────────────
    agreement = compute_binary_agreement(rows)
    correlation = compute_score_correlation(rows)

    # ── Progression stats ─────────────────────────────────────────────────────
    prog_stats = compute_progression_stats(rows)

    # ── Nodule transitions ────────────────────────────────────────────────────
    transitions = compute_nodule_transitions(rows)

    # ── Write text report ────────────────────────────────────────────────────
    report_path = output_dir / "agreement_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("VS-Edge: MedGemma Reference Labels — Agreement Report\n")
        f.write("=" * 70 + "\n\n")

        f.write("── Binary Classification Agreement (Originals vs. LIDC) ────────\n")
        for k, v in agreement.items():
            f.write(f"  {k:20s}: {v}\n")

        f.write("\n── Spiculation Score Correlation ───────────────────────────────\n")
        for k, v in correlation.items():
            f.write(f"  {k:20s}: {v}\n")

        f.write("\n── MedGemma Spiculation Progression Across Alpha Values ────────\n")
        f.write(f"  {'image_type':<22} {'n':>5} {'spic_frac':>10} "
                f"{'mean_score':>11} {'std_score':>10}\n")
        f.write("  " + "-" * 62 + "\n")
        for s in prog_stats:
            f.write(
                f"  {s['image_type']:<22} {s['n']:>5} "
                f"{s['spiculated_fraction']:>10.3f} "
                f"{s['mean_mg_score']:>11.3f} "
                f"{s['std_mg_score']:>10.3f}\n"
            )

        n_orig_non_spic = sum(
            1 for t in transitions
            if t["mg_original_label"] == "non_spiculated"
        )
        n_transitioned = sum(
            1 for t in transitions
            if t.get("transitioned") is True
        )
        f.write(f"\n── Nodule Transition Summary ───────────────────────────────────\n")
        f.write(f"  Nodules with original label 'non_spiculated': {n_orig_non_spic}\n")
        f.write(f"  Of those, transitioned to 'spiculated' in ≥1 LRV: "
                f"{n_transitioned} "
                f"({100*n_transitioned/max(n_orig_non_spic,1):.1f}%)\n")

    log.info("Report → %s", report_path)

    # ── Write progression stats CSV ───────────────────────────────────────────
    prog_csv = output_dir / "progression_stats.csv"
    if prog_stats:
        with open(prog_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(prog_stats[0].keys()))
            writer.writeheader()
            writer.writerows(prog_stats)
    log.info("Progression stats → %s", prog_csv)

    # ── Write transitions CSV ─────────────────────────────────────────────────
    trans_csv = output_dir / "nodule_transitions.csv"
    if transitions:
        all_keys: List[str] = []
        for t in transitions:
            for k in t:
                if k not in all_keys:
                    all_keys.append(k)
        with open(trans_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for t in transitions:
                writer.writerow({k: t.get(k, "") for k in all_keys})
    log.info("Nodule transitions → %s", trans_csv)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="VS-Edge: Analyse MedGemma spiculation reference labels."
    )
    parser.add_argument("--labels_csv", required=True, type=Path)
    parser.add_argument("--output_dir", default="outputs/analysis", type=Path)
    args = parser.parse_args(argv)

    generate_report(args.labels_csv, args.output_dir)
    print(f"✓ Analysis complete → {args.output_dir}")


if __name__ == "__main__":
    main()
