"""
vs_edge/src/medgemma_labeler.py
================================
MedGemma-based reference-truth generator for VAE-generated
lung nodule spiculation progression images (VS-Edge project).

Pipeline:
  1. Load LIDC original images  (lidc_orig_norm_images/*.jpg)
  2. Load LIDC metadata CSV     (LIDC_MaxSlices_cp_2024.csv)
  3. For each nodule (original + any VAE-generated LRV variants),
     query MedGemma-4B-IT with a structured clinical prompt.
  4. Parse the structured JSON response into a spiculation score
     and supporting morphological attributes.
  5. Write results to  outputs/medgemma_reference_labels.csv

Usage
-----
    python medgemma_labeler.py \\
        --zip_path  /path/to/LIDC_data.zip \\
        --output_dir ./outputs \\
        --hf_token  hf_xxxx \\
        --batch_size 32 \\
        --alpha_dirs /path/to/lrv_alpha_0.1 /path/to/lrv_alpha_0.5 ...

MedGemma model: google/medgemma-4b-it
    (requires HuggingFace access token after accepting model terms)
"""

import argparse
import base64
import csv
import io
import json
import logging
import os
import re
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vs_edge.medgemma_labeler")


# ═══════════════════════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class NoduleRecord:
    """One row in the LIDC metadata CSV that we care about."""
    new_nodule_id: int
    lidc_spiculation_mode: int          # radiologist-consensus (1–5)
    lidc_spiculation_binary: str        # "Spiculated" | "NonSpiculated" | "Ambiguous"
    lidc_malignancy: int
    lidc_margin: int
    lidc_subtlety: int
    lidc_texture: int
    area_px: float
    mean_intensity: float


@dataclass
class MedGemmaLabel:
    """Output from one MedGemma inference call."""
    nodule_id: int
    image_type: str          # "original" | "lrr" | "lrv_alpha_{α}"
    alpha: Optional[float]   # None for original / LRR

    # --- raw MedGemma outputs ---
    raw_response: str

    # --- parsed structured fields ---
    spiculation_score: Optional[int]        # 1–5 (None if parse failed)
    spiculation_label: Optional[str]        # "spiculated" | "non_spiculated"
    confidence: Optional[str]              # "high" | "medium" | "low"
    margin_descriptor: Optional[str]       # free text
    morphological_features: List[str] = field(default_factory=list)
    parse_success: bool = True
    parse_error: str = ""
    inference_ms: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt Engineering
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = (
    "You are a board-certified thoracic radiologist specialising in lung nodule "
    "characterisation. You analyse 71×71 pixel CT nodule patches cropped from "
    "full CT slices and normalised to [0,1] intensity range. "
    "Your analysis focuses exclusively on spiculation — the presence of irregular, "
    "spike-like projections from the nodule margin, which is a critical malignancy "
    "indicator. Respond ONLY with valid JSON; no markdown, no preamble."
)

USER_PROMPT_TEMPLATE = """Analyse this lung nodule CT patch for spiculation.

Context:
- Image dimensions: 71×71 pixels
- This is a {image_type} image{alpha_context}
- LIDC radiologist consensus spiculation rating: {lidc_score}/5 (1=not spiculated, 5=highly spiculated)
- LIDC malignancy rating: {lidc_malignancy}/5
- Nodule area: {area_px:.1f} px²

Task: Assess the spiculation characteristics visible in this nodule patch and output
a JSON object with exactly these fields:

{{
  "spiculation_score": <integer 1-5>,
  "spiculation_label": "<spiculated|non_spiculated>",
  "confidence": "<high|medium|low>",
  "margin_descriptor": "<one concise phrase describing the nodule margin>",
  "morphological_features": [<list of observed features, e.g. "irregular margins", "spike projections", "smooth border", etc.>],
  "reasoning": "<1-2 sentence clinical reasoning>"
}}

Classification rules:
- spiculation_score 1-2 → spiculation_label = "non_spiculated"
- spiculation_score 4-5 → spiculation_label = "spiculated"
- spiculation_score 3  → use your best clinical judgement; prefer "spiculated" if any projections visible
"""


def build_alpha_context(alpha: Optional[float], image_type: str) -> str:
    if image_type == "original":
        return ""
    if image_type == "lrr":
        return " (VAE latent representation reconstruction at α=0)"
    return (
        f" (VAE latent representation variation at α={alpha:.2f}; "
        "spiculation features have been progressively enhanced from the non-spiculated original)"
    )


def build_user_prompt(
    record: NoduleRecord,
    image_type: str,
    alpha: Optional[float],
) -> str:
    return USER_PROMPT_TEMPLATE.format(
        image_type=image_type,
        alpha_context=build_alpha_context(alpha, image_type),
        lidc_score=record.lidc_spiculation_mode,
        lidc_malignancy=record.lidc_malignancy,
        area_px=record.area_px,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Response Parsing
# ═══════════════════════════════════════════════════════════════════════════════

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_medgemma_response(raw: str) -> Tuple[Dict[str, Any], bool, str]:
    """
    Extract and validate the JSON payload from MedGemma's response text.
    Returns (parsed_dict, success, error_message).
    """
    match = _JSON_RE.search(raw)
    if not match:
        return {}, False, "No JSON object found in response"

    try:
        data = json.loads(match.group())
    except json.JSONDecodeError as e:
        return {}, False, f"JSON parse error: {e}"

    required = {"spiculation_score", "spiculation_label", "confidence",
                "margin_descriptor", "morphological_features"}
    missing = required - set(data.keys())
    if missing:
        return data, False, f"Missing keys: {missing}"

    score = data.get("spiculation_score")
    if not isinstance(score, int) or not (1 <= score <= 5):
        return data, False, f"spiculation_score out of range: {score!r}"

    return data, True, ""


# ═══════════════════════════════════════════════════════════════════════════════
# MedGemma Model Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

class MedGemmaLabeler:
    """
    Wraps google/medgemma-4b-it for batch inference over nodule images.

    Parameters
    ----------
    hf_token : str
        HuggingFace token with access to google/medgemma-4b-it.
    device : str
        "cuda", "cpu", or "auto" (default).
    max_new_tokens : int
        Max tokens in MedGemma response.
    temperature : float
        Sampling temperature (0 = greedy).
    """

    MODEL_ID = "google/medgemma-4b-it"

    def __init__(
        self,
        hf_token: str,
        device: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ):
        self.hf_token = hf_token
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._processor = None

    # ------------------------------------------------------------------
    def load(self):
        """Lazy-load the model on first use."""
        if self._model is not None:
            return

        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError:
            raise RuntimeError(
                "transformers >= 4.50.0 and accelerate are required.\n"
                "Run:  pip install -U transformers accelerate"
            )

        log.info("Loading MedGemma model: %s …", self.MODEL_ID)
        self._processor = AutoProcessor.from_pretrained(
            self.MODEL_ID,
            token=self.hf_token,
        )
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.MODEL_ID,
            torch_dtype=dtype,
            device_map=self.device,
            token=self.hf_token,
        )
        self._model.eval()
        log.info("MedGemma loaded ✓  (dtype=%s)", dtype)

    # ------------------------------------------------------------------
    def _prepare_image(self, img: Image.Image) -> Image.Image:
        """Upscale 71×71 → 224×224 RGB for the vision encoder."""
        img_rgb = img.convert("RGB")
        # Upscale with LANCZOS for cleaner high-frequency detail
        return img_rgb.resize((224, 224), Image.LANCZOS)

    # ------------------------------------------------------------------
    def infer(
        self,
        image: Image.Image,
        record: NoduleRecord,
        image_type: str,
        alpha: Optional[float] = None,
    ) -> MedGemmaLabel:
        """
        Run one inference call and return a MedGemmaLabel.
        """
        self.load()

        user_text = build_user_prompt(record, image_type, alpha)
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image", "image": self._prepare_image(image)},
                ],
            },
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        dtype = next(self._model.parameters()).dtype
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        # Cast float tensors to model dtype
        inputs = {
            k: v.to(dtype) if v.dtype in (torch.float32, torch.float16, torch.bfloat16) else v
            for k, v in inputs.items()
        }
        input_len = inputs["input_ids"].shape[-1]

        t0 = time.perf_counter()
        with torch.inference_mode():
            gen_kwargs = dict(
                max_new_tokens=self.max_new_tokens,
                do_sample=(self.temperature > 0),
            )
            if self.temperature > 0:
                gen_kwargs["temperature"] = self.temperature
            generation = self._model.generate(**inputs, **gen_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        new_tokens = generation[0][input_len:]
        raw_response = self._processor.decode(new_tokens, skip_special_tokens=True)

        parsed, success, parse_err = parse_medgemma_response(raw_response)

        return MedGemmaLabel(
            nodule_id=record.new_nodule_id,
            image_type=image_type,
            alpha=alpha,
            raw_response=raw_response,
            spiculation_score=parsed.get("spiculation_score"),
            spiculation_label=parsed.get("spiculation_label"),
            confidence=parsed.get("confidence"),
            margin_descriptor=parsed.get("margin_descriptor"),
            morphological_features=parsed.get("morphological_features", []),
            parse_success=success,
            parse_error=parse_err,
            inference_ms=elapsed_ms,
        )

    # ------------------------------------------------------------------
    def infer_batch(
        self,
        items: List[Tuple[Image.Image, NoduleRecord, str, Optional[float]]],
    ) -> List[MedGemmaLabel]:
        """
        Run inference on a list of (image, record, image_type, alpha) tuples.
        Falls back gracefully on individual item errors.
        """
        results = []
        for i, (img, record, img_type, alpha) in enumerate(items):
            try:
                label = self.infer(img, record, img_type, alpha)
                results.append(label)
                if (i + 1) % 10 == 0:
                    log.info("  Processed %d / %d items …", i + 1, len(items))
            except Exception as exc:
                log.warning("  Error on nodule %d (%s): %s",
                            record.new_nodule_id, img_type, exc)
                results.append(MedGemmaLabel(
                    nodule_id=record.new_nodule_id,
                    image_type=img_type,
                    alpha=alpha,
                    raw_response="",
                    spiculation_score=None,
                    spiculation_label=None,
                    confidence=None,
                    margin_descriptor=None,
                    morphological_features=[],
                    parse_success=False,
                    parse_error=str(exc),
                ))
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def load_lidc_metadata(csv_path: Path) -> Dict[int, NoduleRecord]:
    """
    Parse LIDC_MaxSlices_cp_2024.csv into a dict keyed by new_nodule_id.
    Handles mode-aggregated spiculation scores and binary labelling
    matching the paper's scheme (1-2 → NonSpiculated, 4-5 → Spiculated, 3 → Ambiguous).
    """
    records: Dict[int, NoduleRecord] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nid = int(row["new_noduleID"])
            spic = int(row["Spiculation"])
            if spic in (1, 2):
                binary = "NonSpiculated"
            elif spic in (4, 5):
                binary = "Spiculated"
            else:
                binary = "Ambiguous"

            records[nid] = NoduleRecord(
                new_nodule_id=nid,
                lidc_spiculation_mode=spic,
                lidc_spiculation_binary=binary,
                lidc_malignancy=int(row["Malignancy"]),
                lidc_margin=int(row["Margin"]),
                lidc_subtlety=int(row["Subtlety"]),
                lidc_texture=int(row["Texture"]),
                area_px=float(row["Area"]) if row["Area"] else 0.0,
                mean_intensity=float(row["MeanIntensity"]) if row["MeanIntensity"] else 0.0,
            )
    log.info("Loaded %d LIDC nodule records from CSV.", len(records))
    return records

def load_original_images_from_zip(
    zip_path: Path,
    nodule_ids: Optional[List[int]] = None,
) -> Dict[int, Image.Image]:
    """
    Extract lidc_orig_norm_images/<id>.jpg from the zip archive.
    If nodule_ids is None, loads all available images.
    """
    images: Dict[int, Image.Image] = {}
    prefix = "LIDC_data/lidc_orig_norm_images/"

    with zipfile.ZipFile(zip_path) as zf:
        all_names = {n for n in zf.namelist() if n.startswith(prefix) and n.endswith(".jpg")}
        for name in sorted(all_names):
            stem = Path(name).stem
            try:
                nid = int(stem)
            except ValueError:
                continue
            if nodule_ids is not None and nid not in nodule_ids:
                continue
            with zf.open(name) as f:
                images[nid] = Image.open(io.BytesIO(f.read())).copy()

    log.info("Loaded %d original nodule images from zip.", len(images))
    return images


def load_lrv_images_from_dir(
    lrv_dir: Path,
    alpha: float,
    nodule_ids: Optional[List[int]] = None,
) -> Dict[int, Image.Image]:
    """
    Load VAE-generated Latent Representation Variation images from a directory.

    Expected naming convention: <nodule_id>.jpg  (or <nodule_id>.png)
    inside  lrv_dir/  which corresponds to one alpha value.
    """
    images: Dict[int, Image.Image] = {}
    for p in sorted(lrv_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            nid = int(p.stem)
        except ValueError:
            continue
        if nodule_ids is not None and nid not in nodule_ids:
            continue
        images[nid] = Image.open(p).copy()

    log.info("Loaded %d LRV images (α=%.2f) from %s", len(images), alpha, lrv_dir)
    return images


# ═══════════════════════════════════════════════════════════════════════════════
# Output Writing
# ═══════════════════════════════════════════════════════════════════════════════

FIELDNAMES = [
    "nodule_id",
    "image_type",
    "alpha",
    # MedGemma outputs
    "mg_spiculation_score",
    "mg_spiculation_label",
    "mg_confidence",
    "mg_margin_descriptor",
    "mg_morphological_features",
    "mg_parse_success",
    "mg_parse_error",
    "mg_inference_ms",
    "mg_raw_response",
    # LIDC ground truth (for comparison)
    "lidc_spiculation_mode",
    "lidc_spiculation_binary",
    "lidc_malignancy",
    "lidc_area_px",
]


def write_labels_csv(labels: List[MedGemmaLabel],
                     records: Dict[int, NoduleRecord],
                     output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for lbl in labels:
            rec = records.get(lbl.nodule_id)
            writer.writerow({
                "nodule_id": lbl.nodule_id,
                "image_type": lbl.image_type,
                "alpha": lbl.alpha if lbl.alpha is not None else "",
                "mg_spiculation_score": lbl.spiculation_score or "",
                "mg_spiculation_label": lbl.spiculation_label or "",
                "mg_confidence": lbl.confidence or "",
                "mg_margin_descriptor": lbl.margin_descriptor or "",
                "mg_morphological_features": "|".join(lbl.morphological_features),
                "mg_parse_success": lbl.parse_success,
                "mg_parse_error": lbl.parse_error,
                "mg_inference_ms": f"{lbl.inference_ms:.1f}",
                "mg_raw_response": lbl.raw_response.replace("\n", " "),
                "lidc_spiculation_mode": rec.lidc_spiculation_mode if rec else "",
                "lidc_spiculation_binary": rec.lidc_spiculation_binary if rec else "",
                "lidc_malignancy": rec.lidc_malignancy if rec else "",
                "lidc_area_px": rec.area_px if rec else "",
            })
    log.info("Wrote %d labels → %s", len(labels), output_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    zip_path: Path,
    output_dir: Path,
    hf_token: str,
    alpha_dirs: Optional[List[Tuple[float, Path]]] = None,
    nodule_ids: Optional[List[int]] = None,
    include_originals: bool = True,
    batch_size: int = 32,
    device: str = "auto",
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    resume: bool = True,
) -> Path:
    """
    Full VS-Edge reference-truth generation pipeline.

    Parameters
    ----------
    zip_path       : Path to LIDC_data zip archive.
    output_dir     : Directory for output CSV and logs.
    hf_token       : HuggingFace token for MedGemma access.
    alpha_dirs     : List of (alpha_value, directory_path) for LRV images.
                     If None, only original LIDC images are processed.
    nodule_ids     : Subset of nodule IDs to process. None = all.
    include_originals : Whether to label the original LIDC images.
    batch_size     : Items per batch (for logging granularity).
    device         : Torch device string.
    max_new_tokens : MedGemma generation budget.
    temperature    : Sampling temperature.
    resume         : If True, skip already-labeled (nodule_id, image_type) pairs.

    Returns
    -------
    Path to the output CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "medgemma_reference_labels.csv"

    # ── 1. Load metadata ──────────────────────────────────────────────────────
    with zipfile.ZipFile(zip_path) as zf:
        csv_bytes = zf.read("LIDC_data/LIDC_MaxSlices_cp_2024.csv")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(csv_bytes)
        tmp_csv = Path(tmp.name)
    records = load_lidc_metadata(tmp_csv)
    os.unlink(tmp_csv)

    if nodule_ids:
        records = {k: v for k, v in records.items() if k in nodule_ids}
        log.info("Filtered to %d requested nodule IDs.", len(records))

    # ── 2. Determine already-done labels (resume) ─────────────────────────────
    done: set = set()
    if resume and output_csv.exists():
        with open(output_csv, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["nodule_id"]), row["image_type"]))
        log.info("Resuming — %d labels already exist.", len(done))

    # ── 3. Build work queue ───────────────────────────────────────────────────
    work_queue: List[Tuple[Image.Image, NoduleRecord, str, Optional[float]]] = []

    if include_originals:
        orig_images = load_original_images_from_zip(zip_path, list(records.keys()))
        for nid, img in orig_images.items():
            if (nid, "original") not in done and nid in records:
                work_queue.append((img, records[nid], "original", None))
        log.info("Queued %d original images.", sum(1 for _, _, t, _ in work_queue if t == "original"))

    if alpha_dirs:
        for alpha_val, lrv_path in alpha_dirs:
            img_type = f"lrv_alpha_{alpha_val:.2f}"
            lrv_imgs = load_lrv_images_from_dir(lrv_path, alpha_val, list(records.keys()))
            added = 0
            for nid, img in lrv_imgs.items():
                if (nid, img_type) not in done and nid in records:
                    work_queue.append((img, records[nid], img_type, alpha_val))
                    added += 1
            log.info("Queued %d LRV images for α=%.2f.", added, alpha_val)

    log.info("Total work queue size: %d items.", len(work_queue))
    if not work_queue:
        log.info("Nothing to process. Output: %s", output_csv)
        return output_csv

    # ── 4. Run MedGemma inference ─────────────────────────────────────────────
    labeler = MedGemmaLabeler(
        hf_token=hf_token,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    all_labels: List[MedGemmaLabel] = []
    for batch_start in range(0, len(work_queue), batch_size):
        batch = work_queue[batch_start: batch_start + batch_size]
        log.info(
            "Batch %d-%d / %d …",
            batch_start + 1,
            min(batch_start + batch_size, len(work_queue)),
            len(work_queue),
        )
        batch_labels = labeler.infer_batch(batch)
        all_labels.extend(batch_labels)

        # Incremental write after each batch (fault tolerant)
        _append_labels_csv(batch_labels, records, output_csv)

    log.info(
        "Done. Successes: %d / %d  (%.1f%%)",
        sum(l.parse_success for l in all_labels),
        len(all_labels),
        100 * sum(l.parse_success for l in all_labels) / max(len(all_labels), 1),
    )
    return output_csv


def _append_labels_csv(labels: List[MedGemmaLabel],
                        records: Dict[int, NoduleRecord],
                        output_path: Path) -> None:
    """Append a batch of labels to the CSV (creates with header if new)."""
    is_new = not output_path.exists()
    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        for lbl in labels:
            rec = records.get(lbl.nodule_id)
            writer.writerow({
                "nodule_id": lbl.nodule_id,
                "image_type": lbl.image_type,
                "alpha": lbl.alpha if lbl.alpha is not None else "",
                "mg_spiculation_score": lbl.spiculation_score or "",
                "mg_spiculation_label": lbl.spiculation_label or "",
                "mg_confidence": lbl.confidence or "",
                "mg_margin_descriptor": lbl.margin_descriptor or "",
                "mg_morphological_features": "|".join(lbl.morphological_features),
                "mg_parse_success": lbl.parse_success,
                "mg_parse_error": lbl.parse_error,
                "mg_inference_ms": f"{lbl.inference_ms:.1f}",
                "mg_raw_response": lbl.raw_response.replace("\n", " "),
                "lidc_spiculation_mode": rec.lidc_spiculation_mode if rec else "",
                "lidc_spiculation_binary": rec.lidc_spiculation_binary if rec else "",
                "lidc_malignancy": rec.lidc_malignancy if rec else "",
                "lidc_area_px": rec.area_px if rec else "",
            })


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_alpha_dirs(raw: List[str]) -> List[Tuple[float, Path]]:
    """Parse CLI strings of the form  '0.5:/path/to/dir'."""
    result = []
    for s in raw:
        parts = s.split(":", 1)
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"alpha_dir must be 'alpha:path', got: {s!r}"
            )
        alpha_val = float(parts[0])
        dir_path = Path(parts[1])
        if not dir_path.is_dir():
            raise argparse.ArgumentTypeError(f"LRV directory not found: {dir_path}")
        result.append((alpha_val, dir_path))
    return result


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="VS-Edge: Generate MedGemma reference labels for LIDC nodule images."
    )
    parser.add_argument(
        "--zip_path", required=True, type=Path,
        help="Path to LIDC_data-*.zip archive."
    )
    parser.add_argument(
        "--output_dir", default="./outputs", type=Path,
        help="Directory for output CSV (default: ./outputs)."
    )
    parser.add_argument(
        "--hf_token", required=True,
        help="HuggingFace token with access to google/medgemma-4b-it."
    )
    parser.add_argument(
        "--alpha_dirs", nargs="*", default=[],
        metavar="ALPHA:DIR",
        help=(
            "One or more 'alpha:path' pairs for LRV image directories. "
            "E.g. '0.1:/data/lrv_0.1' '0.5:/data/lrv_0.5'"
        )
    )
    parser.add_argument(
        "--nodule_ids", nargs="*", type=int, default=None,
        help="Subset of nodule IDs to process (default: all)."
    )
    parser.add_argument(
        "--no_originals", action="store_true",
        help="Skip labelling of original LIDC images."
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Logging batch size (default: 32)."
    )
    parser.add_argument(
        "--device", default="auto",
        help="Torch device: 'cuda', 'cpu', or 'auto' (default)."
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=512,
        help="Max tokens for MedGemma generation (default: 512)."
    )
    parser.add_argument(
        "--temperature", type=float, default=0.1,
        help="Sampling temperature (default: 0.1; 0=greedy)."
    )
    parser.add_argument(
        "--no_resume", action="store_true",
        help="Disable resume mode (re-process everything)."
    )

    args = parser.parse_args(argv)

    alpha_dirs = _parse_alpha_dirs(args.alpha_dirs) if args.alpha_dirs else None

    out = run_pipeline(
        zip_path=args.zip_path,
        output_dir=args.output_dir,
        hf_token=args.hf_token,
        alpha_dirs=alpha_dirs,
        nodule_ids=args.nodule_ids,
        include_originals=not args.no_originals,
        batch_size=args.batch_size,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        resume=not args.no_resume,
    )
    print(f"\n✓ Reference labels written to: {out}")


if __name__ == "__main__":
    main()
