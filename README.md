# Galaxy Morphology Image Classification (AN2DL Challenge)

Challenge project for the **Artificial Neural Networks and Deep Learning** course at Politecnico di Milano (A.Y. 2026–2027).

**Team (Aperol Negroni Negroni):** Matteo Enuț, Andrea Giovanelli, Andrea Grimaldi, Fidel Guri.

## Project Overview
This project tackles a **10-class galaxy morphology classification** task using 256×256 RGB images (4,328 labeled training images and 14,736 unlabeled test images) affected by significant class imbalance. After cleaning the raw dataset from out-of-distribution artifacts and saturated images (yielding 2,997 clean samples), we trained multiple pre-trained vision backbones on a shared 4-fold stratified split, combining them through **5 rounds of iterative pseudo-labeling** and **multi-view Test-Time Augmentation (TTA)**.

## Key Results
- **Single Models (OOF Weighted F1):** `EfficientNetV2-S v1` (`0.8318`), `ConvNeXt-Tiny` (`0.8401` round 0 / `0.8775` round 5), `DINOv2-B` (`0.8658` round 5).
- **Final Ensemble (Rounds 4 + 5, 26 networks):** **`0.8796` OOF Weighted F1** | **`0.8597` Public Leaderboard**.

## Repository Structure
- `APEROL_NEGRONI_NEGRONI_AN2DL_Report_2026_2027.pdf` — Complete challenge report detailing dataset inspection, preprocessing, model experiments, pseudo-labeling pipeline, and team contributions.
- `decoderPNG.ipynb` — Image decoding and preprocessing utilities for handling the raw PNG dataset.
- `alien-removal.ipynb` — Data inspection and filtering of out-of-distribution "alien" artifacts (332 images removed).
- `sature-removal.ipynb` — Detection and removal of saturated images with clipped cores and swapped labels (999 images removed).
- `effnetv2s-v1.ipynb` — `EfficientNetV2-S` (Variant 1): 4-fold stratified training with regularized MLP head, class-weighted Cross-Entropy with label smoothing, geometry-preserving augmentations, and 6-view TTA.
- `effnetv2s-v2.ipynb` — `EfficientNetV2-S` (Variant 2): full-data two-stage training on all 2,997 clean images with brightness jitter and 8-view D4 TTA.
- `convnexttiny.ipynb` — `ConvNeXt-Tiny`: central crop with `asinh` stretch (resized to 384×384), auxiliary spiral head, Mixup, EMA, and 8-view TTA.
- `dinov2b.ipynb` — `DINOv2-B` (ViT-B/14): transformer backbone for ensemble diversity, trained with layer-wise learning rate decay, Mixup, and pseudo-labels.
- `ensemble.ipynb` — Iterative pseudo-labeling pipeline and final probability averaging ensemble across all model families and folds.
