# VS-Edge: MedGemma Reference Truth Generator
### Spiculation Labelling for VAE-Generated LIDC Progression Images

---

## Overview

VS-Edge is a pipeline that uses **Google MedGemma-4B-IT** — a 4-billion-parameter
medical vision-language model — to generate **reference truth spiculation labels**
for lung nodule images. It handles three image populations:

| Image Type | Source | Notes |
|---|---|---|
| `original` | LIDC `lidc_orig_norm_images/` | Raw 71×71 normalised CT patches |
| `lrv_alpha_<α>` | Your VAE pipeline output | Latent Representation Variations at each step size α |
| `lrr` | Your VAE pipeline output (optional) | Latent Representation Reconstructions (α=0) |

This builds the **semantic reference truth** the VS-Edge project needs: for each
VAE-generated progression image, MedGemma scores it on a 1–5 spiculation scale
with clinical reasoning — giving you a model-grounded label to compare against
both the original LIDC radiologist consensus and downstream ResNet18 classifier
outputs.

---

## Repository Structure

```
vs_edge/
├── src/
│   ├── medgemma_labeler.py   # Core inference pipeline (MedGemma wrapper)
│   ├── label_analysis.py     # Agreement + progression analysis
│   └── dry_run.py            # Full pipeline test without GPU/HF token
├── configs/
│   └── default.yaml          # All tunable parameters
└── outputs/                  # Auto-created; CSV labels written here
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install transformers>=4.50.0 accelerate torch Pillow
```

### 2. Accept MedGemma License

Go to [huggingface.co/google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it),
accept the Health AI Developer Foundations terms, then get your token from
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

### 3. Validate Without GPU (Dry Run)

```bash
cd vs_edge/src
python dry_run.py \
    --zip_path /path/to/LIDC_data.zip \
    --n_nodules 20 \
    --alphas 0.1 0.5 1.0 2.0 3.0
```

This monkey-patches MedGemma with a deterministic mock and exercises the full
data loading → inference → CSV writing → analysis pipeline.

### 4. Full Pipeline (GPU Required)

```bash
cd vs_edge/src

# Label original LIDC images only
python medgemma_labeler.py \
    --zip_path /data/LIDC_data.zip \
    --output_dir ./outputs \
    --hf_token hf_xxxxxxxxxxxx

# Label originals + LRV images from your VAE
python medgemma_labeler.py \
    --zip_path /data/LIDC_data.zip \
    --output_dir ./outputs \
    --hf_token hf_xxxxxxxxxxxx \
    --alpha_dirs "0.1:/vae_output/lrv_0.1" \
                 "0.5:/vae_output/lrv_0.5" \
                 "0.8:/vae_output/lrv_0.8" \
                 "1.0:/vae_output/lrv_1.0" \
                 "2.0:/vae_output/lrv_2.0" \
                 "3.0:/vae_output/lrv_3.0"

# Analyse the outputs
python label_analysis.py \
    --labels_csv ./outputs/medgemma_reference_labels.csv \
    --output_dir ./outputs/analysis
```

---

## Expected LRV Directory Layout

Your VAE pipeline should output one directory per alpha value, each containing
`<nodule_id>.jpg` files that match the `new_noduleID` column in the LIDC CSV:

```
/vae_output/
├── lrv_0.1/
│   ├── 1.jpg         # nodule_id=1 at α=0.1
│   ├── 42.jpg
│   └── ...
├── lrv_0.5/
│   └── ...
└── lrv_3.0/
    └── ...
```

Images should be 71×71 pixels, grayscale or RGB, normalised to [0,255].

---

## Output CSV Schema

`outputs/medgemma_reference_labels.csv`:

| Column | Description |
|---|---|
| `nodule_id` | LIDC `new_noduleID` |
| `image_type` | `"original"`, `"lrv_alpha_0.50"`, etc. |
| `alpha` | Float alpha value (empty for originals) |
| `mg_spiculation_score` | MedGemma 1–5 score |
| `mg_spiculation_label` | `"spiculated"` or `"non_spiculated"` |
| `mg_confidence` | `"high"`, `"medium"`, or `"low"` |
| `mg_margin_descriptor` | Short clinical phrase |
| `mg_morphological_features` | `|`-separated feature list |
| `mg_parse_success` | `True`/`False` |
| `mg_inference_ms` | Latency in milliseconds |
| `lidc_spiculation_mode` | Radiologist-consensus score (1–5) |
| `lidc_spiculation_binary` | `"Spiculated"`, `"NonSpiculated"`, `"Ambiguous"` |
| `lidc_malignancy` | LIDC malignancy rating |
| `lidc_area_px` | Nodule area in pixels² |

---

## Analysis Outputs

`outputs/analysis/`:

- **`agreement_report.txt`** — Binary agreement metrics (sensitivity, specificity,
  accuracy, PPV, NPV) and Pearson correlation between LIDC and MedGemma scores
  on original images.
- **`progression_stats.csv`** — Per-alpha aggregate: spiculated fraction, mean/std
  MedGemma score, confidence breakdown. Mirrors the VAE validation in Table 3
  of the paper.
- **`nodule_transitions.csv`** — Per-nodule tracking of label transitions from
  `non_spiculated → spiculated` across alpha values, as a semantic complement
  to the centroid-distance transitions in the paper.

---

## Design Notes

### Why MedGemma-4B-IT?

- **CT-trained vision encoder** (MedSigLIP): pre-trained on de-identified CT,
  MRI, and radiology images — directly applicable to LIDC nodule patches.
- **Structured JSON output**: the prompt enforces a machine-parseable response
  with explicit spiculation score, binary label, confidence, and morphological
  features.
- **Contextualised prompting**: LIDC metadata (radiologist consensus score,
  malignancy, area) is included in the prompt to anchor MedGemma's prior
  and reduce hallucination on small 71×71 patches.
- **Alpha context**: for LRV images, the prompt tells MedGemma it is looking
  at a VAE variation with enhanced spiculation features, improving calibration.

### Image Pre-processing

Original LIDC images are 71×71 grayscale, normalised to [0,1]. They are:
1. Converted to RGB (replicates the single channel across R, G, B)
2. Upscaled to 224×224 with LANCZOS resampling (preserves high-frequency edges)

### Fault Tolerance

- **Resume mode** (default): completed `(nodule_id, image_type)` pairs are
  skipped on restart.
- **Incremental writes**: each batch is appended to the CSV immediately, so
  a crash does not lose prior work.
- **Per-item error handling**: a single failed inference does not abort the run;
  `mg_parse_success=False` rows are recorded for later inspection.

---

## Hardware Requirements

| Setup | Notes |
|---|---|
| NVIDIA A100/H100 | ~1–2 s / image; full 2637 originals ≈ 1.5 hrs |
| RTX 3090/4090 (24 GB) | ~3–5 s / image; full run ≈ 3–4 hrs |
| CPU only | Very slow (~60 s / image); use `--nodule_ids` to subset |

For the full dataset + all 9 alpha values (≈24,000 images), use a GPU cluster
or Google Cloud Model Garden deployment.

---

## Citation

When using this pipeline, please cite the source paper:

```bibtex
@article{wang2025harnessinggenerativeai,
  title   = {Harnessing Generative AI for Lung Nodule Spiculation Characterization},
  author  = {Wang, Yiyang and Patel, Charmi and Tchoua, Roselyne and Furst, Jacob and Raicu, Daniela},
  journal = {Journal of Imaging Informatics in Medicine},
  year    = {2025},
  doi     = {10.1007/s10278-025-01573-9}
}
```

And MedGemma:

```bibtex
@misc{medgemma2025,
  title  = {MedGemma Technical Report},
  author = {Sellergren, Andrew and others},
  journal = {arXiv preprint arXiv:2507.05201},
  year   = {2025}
}
```
