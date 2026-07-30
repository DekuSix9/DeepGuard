# DeepGuard-Fusion

A multimodal deepfake and misinformation detection system that combines text and image analysis through a novel adaptive fusion mechanism, rather than relying on a single modality alone.

## Overview

Most existing deepfake/fake-content detectors analyze either text or images in isolation. DeepGuard-Fusion processes both modalities jointly:

- **Text branch:** Fine-tuned BERT-base (last 6 layers + classifier trainable)
- **Image branch:** Fine-tuned EfficientNet-B0 (last 11 blocks + classifier trainable)
- **Fusion:** A custom Modality-Adaptive Gated Fusion (MAGF) module that learns, per sample, how much to weight each modality — rather than combining them with a fixed ratio
- **Dual output head:** produces both a classification (real/fake) and a confidence/calibration score, so low-confidence predictions can be flagged rather than forced through

Explanations are generated with LIME (text) and Grad-CAM (image), and presented together for the same prediction.

## Architecture
Total pipeline size: **~114.5M parameters** (~3.68× smaller than an estimated BERT-large + ViT-base baseline).

## Datasets

| Modality | Dataset | Role |
|---|---|---|
| Text | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | In-domain training |
| Text | [WELFake](https://zenodo.org/records/4561253) | In-domain training |
| Image | [CIFAKE](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset) | In-domain training |
| Image | [FaceForensics++](https://github.com/ondyari/FaceForensics) | External validation only (unseen during training) |
| Image | [DFDC](https://www.kaggle.com/competitions/deepfake-detection-challenge/data) | External validation only (unseen during training) |
| Image | [DF40-derived](https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification) | Supplementary external validation |

## Key Results

| Configuration | Accuracy | F1 |
|---|---|---|
| Text only (BERT) | 96.70% | 96.09% |
| Image only (EfficientNet-B0) | 98.12% | 98.12% |
| Fixed concatenation (no gating) | 99.60% | 99.60% |
| **Full MAGF (adaptive gating)** | **99.80%** | **99.80%** |

**Cross-dataset generalization:** the CIFAKE-trained image branch drops to near-random performance (48–52% accuracy, AUC ≈ 0.38–0.52) on all three external face-manipulation datasets, revealing a substantial domain gap between general AI-generated-image artifacts and identity-specific face manipulation — a key limitation discussed in the paper.

## Repository Contents

- `deepfake.ipynb` — full pipeline: data preprocessing, BERT/EfficientNet training, MAGF fusion module and training, evaluation (accuracy/precision/recall/F1/AUC), modality ablation, cross-dataset external validation, explainability (LIME + Grad-CAM), and efficiency benchmarking

## Requirements

- Python 3.12
- PyTorch (`torch`, `torchvision`)
- `transformers` (Hugging Face)
- `efficientnet_pytorch`
- `lime`
- `pytorch-grad-cam`
- `scikit-learn`, `pandas`, `numpy`, `opencv-python`

Developed and run on Kaggle Notebooks with a single Tesla T4 GPU.

## Author

Md Shamim Islam — MSc Information Security Management

## License

For academic/research use. Dataset licenses are governed by their respective sources (see Datasets table above).
