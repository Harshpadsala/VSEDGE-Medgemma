"""
vs_edge/src/dry_run.py
=======================
Validate the VS-Edge pipeline end-to-end without requiring a GPU
or a real HuggingFace token, by monkey-patching MedGemma with a
deterministic mock that returns plausible structured JSON.

Run:
    python dry_run.py --zip_path /path/to/LIDC_data.zip --n_nodules 20
"""

import argparse
import json
import logging
import random
import sys
import time
import zipfile
import io
from pathlib import Path
from typing import List, Optional

from PIL import Image

log = logging.getLogger("vs_edge.dry_run")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")


# ═══════════════════════════════════════════════════════════════════════════════
# Mock MedGemma
# ═══════════════════════════════════════════════════════════════════════════════

MORPHOLOGY_POOL = [
    "irregular spiculated margins",
    "spike-like projections",
    "smooth well-defined border",
    "lobulated contour",
    "corona radiata pattern",
    "pleural tethering",
    "ground-glass halo",
    "dense solid core",
    "faint peripheral stranding",
]

MARGIN_DESCRIPTORS = {
    "non_spiculated": ["smooth and well-circumscribed",
                       "regular round border",
                       "sharply marginated"],
    "spiculated": ["irregular with radiating spicules",
                   "stellate projections at periphery",
                   "corona radiata-like margins"],
}


def _mock_infer(image, record, image_type: str, alpha: Optional[float]) -> str:
    """
    Return a plausible JSON string.
    Uses LIDC score + alpha to skew the synthetic MedGemma score.
    """
    base_score = record.lidc_spiculation_mode
    # LRV images at higher alpha should nudge score up
    if alpha is not None and alpha > 0:
        bump = min(int(alpha * 1.2), 2)
        score = min(5, base_score + bump)
    else:
        score = base_score

    # Add mild random noise ±1
    score = max(1, min(5, score + random.choice([-1, 0, 0, 1])))
    label = "spiculated" if score >= 3 else "non_spiculated"
    confidence = random.choice(["high", "medium", "medium", "low"])
    margin = random.choice(MARGIN_DESCRIPTORS[label])
    features = random.sample(MORPHOLOGY_POOL, k=random.randint(2, 4))

    return json.dumps({
        "spiculation_score": score,
        "spiculation_label": label,
        "confidence": confidence,
        "margin_descriptor": margin,
        "morphological_features": features,
        "reasoning": (
            f"Based on the CT patch morphology, this nodule exhibits "
            f"{'characteristic spiculation' if label=='spiculated' else 'smooth margins'} "
            f"consistent with a LIDC score of {score}/5."
        ),
    })


def patch_medgemma():
    """Monkey-patch MedGemmaLabeler.infer to use the mock."""
    import medgemma_labeler as ml

    original_load = ml.MedGemmaLabeler.load

    def _mock_load(self):
        log.info("[DRY RUN] MedGemma load skipped — using mock inference.")

    def _mock_infer_method(self, image, record, image_type, alpha=None):
        t0 = time.perf_counter()
        raw = _mock_infer(image, record, image_type, alpha)
        ms = (time.perf_counter() - t0) * 1000 + random.uniform(50, 300)

        parsed, success, err = ml.parse_medgemma_response(raw)
        return ml.MedGemmaLabel(
            nodule_id=record.new_nodule_id,
            image_type=image_type,
            alpha=alpha,
            raw_response=raw,
            spiculation_score=parsed.get("spiculation_score"),
            spiculation_label=parsed.get("spiculation_label"),
            confidence=parsed.get("confidence"),
            margin_descriptor=parsed.get("margin_descriptor"),
            morphological_features=parsed.get("morphological_features", []),
            parse_success=success,
            parse_error=err,
            inference_ms=ms,
        )

    ml.MedGemmaLabeler.load = _mock_load
    ml.MedGemmaLabeler.infer = _mock_infer_method
    log.info("[DRY RUN] MedGemmaLabeler patched with mock inference ✓")


# ═══════════════════════════════════════════════════════════════════════════════
# Dry Run Runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_dry_run(
    zip_path: Path,
    output_dir: Path,
    n_nodules: int = 20,
    alpha_values: Optional[List[float]] = None,
    seed: int = 42,
):
    random.seed(seed)
    sys.path.insert(0, str(Path(__file__).parent))
    patch_medgemma()

    import medgemma_labeler as ml

    # Temporarily create fake LRV dirs
    if alpha_values is None:
        alpha_values = [0.1, 0.5, 1.0, 2.0, 3.0]

    # Load a sample of real images from zip
    with zipfile.ZipFile(zip_path) as zf:
        csv_bytes = zf.read("LIDC_data/LIDC_MaxSlices_cp_2024.csv")
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(csv_bytes)
        tmp_csv = Path(tmp.name)
    records = ml.load_lidc_metadata(tmp_csv)
    os.unlink(tmp_csv)

    # Pick a random sample
    sample_ids = random.sample(list(records.keys()), min(n_nodules, len(records)))
    log.info("Dry run: %d sample nodules: %s", len(sample_ids), sample_ids[:10])

    # Load original images
    orig_images = ml.load_original_images_from_zip(zip_path, sample_ids)
    log.info("Loaded %d original images for dry run.", len(orig_images))

    # Create fake LRV directories with resized/noise-augmented copies
    lrv_root = output_dir / "_fake_lrv"
    alpha_dirs = []
    for alpha in alpha_values:
        alpha_dir = lrv_root / f"alpha_{alpha:.2f}"
        alpha_dir.mkdir(parents=True, exist_ok=True)
        for nid, img in orig_images.items():
            # Simulate spiculation by adding a tiny bit of noise to pixels
            import numpy as np
            arr = np.array(img, dtype=np.float32)
            noise = np.random.normal(0, alpha * 5, arr.shape).astype(np.float32)
            augmented = np.clip(arr + noise, 0, 255).astype(np.uint8)
            Image.fromarray(augmented, mode="L").save(alpha_dir / f"{nid}.jpg")
        alpha_dirs.append((alpha, alpha_dir))
    log.info("Created fake LRV directories for %d alpha values.", len(alpha_values))

    # Run pipeline
    out = ml.run_pipeline(
        zip_path=zip_path,
        output_dir=output_dir / "dry_run_output",
        hf_token="dry_run_token",
        alpha_dirs=alpha_dirs,
        nodule_ids=sample_ids,
        include_originals=True,
        batch_size=10,
        device="cpu",
        resume=False,
    )
    log.info("Dry run labels written → %s", out)

    # Run analysis
    from label_analysis import generate_report
    generate_report(
        labels_csv=out,
        output_dir=output_dir / "dry_run_output" / "analysis",
    )
    log.info("Dry run analysis complete.")
    return out


def main():
    parser = argparse.ArgumentParser(
        description="VS-Edge dry run: validate pipeline without GPU/HF token."
    )
    parser.add_argument("--zip_path", required=True, type=Path)
    parser.add_argument("--output_dir", default="./dry_run_outputs", type=Path)
    parser.add_argument("--n_nodules", type=int, default=20,
                        help="Number of nodules to process (default: 20).")
    parser.add_argument("--alphas", nargs="*", type=float,
                        default=[0.1, 0.5, 1.0, 2.0, 3.0],
                        help="Alpha values to simulate.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = run_dry_run(
        zip_path=args.zip_path,
        output_dir=args.output_dir,
        n_nodules=args.n_nodules,
        alpha_values=args.alphas,
        seed=args.seed,
    )
    print(f"\n✓ Dry run complete. Output: {out}")
    print(f"  Analysis: {args.output_dir}/dry_run_output/analysis/")


if __name__ == "__main__":
    main()
