# CLIP Fine-Tuning: Full Fine-Tuning vs. LoRA

**Student ID:** BSCS23136  
**Model:** `openai/clip-vit-base-patch32` (CLIP ViT-B/32)  
**Dataset:** Flickr8k (`jxie/flickr8k`)  
**Hardware:** Google Colab (Tesla T4 GPU)

## Overview

This project evaluates pretrained CLIP (`openai/clip-vit-base-patch32`) on Flickr8k image-text retrieval and compares two fine-tuning strategies using a manually implemented symmetric contrastive loss:

1. **Full Fine-Tuning:** Updates all ~151.3M CLIP parameters.
2. **LoRA Fine-Tuning:** Freezes base weights and trains low-rank adapters (`r=8`, `alpha=16`, `dropout=0.1`) on `q_proj` and `v_proj` in both the vision and text encoders.

## Repository Structure

```text
CLIP-Fine-Tuning-Assignment/
├── README.md
├── BSCS23136-ASS4.ipynb
├── reports/
│   └── report.pdf
├── results/
│   ├── comparison.csv
│   └── plots/
└── checkpoints/
    └── (hosted on Google Drive — see link below)
```

## How to Run (Google Colab)

1. Open `BSCS23136-ASS4.ipynb` in Google Colab.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run all cells from top to bottom.
   - The Flickr8k dataset downloads automatically from Hugging Face (`jxie/flickr8k`).
   - Checkpoints, plots, and `comparison.csv` are saved to `MyDrive/CLIP_Assignment/`.

## Results Summary

| Metric | Original CLIP | Full Fine-Tuning | LoRA |
|---|---:|---:|---:|
| Training loss (final) | — | 0.0651 | 0.3336 |
| Validation loss (final) | — | 0.2809 | 0.3783 |
| Test loss | 1.7359 | 0.2960 | 0.3710 |
| Image-to-text R@1 | 52.42% | 56.92% | **60.42%** |
| Image-to-text R@5 | 79.50% | 83.67% | **85.58%** |
| Text-to-image R@1 | 50.00% | 58.08% | **60.17%** |
| Text-to-image R@5 | 79.17% | 84.25% | **85.00%** |
| Trainable parameters | 0 | 151,277,313 | **491,520** |
| Trainable percentage | 0% | 100.00% | **0.32%** |
| Training time (seconds) | — | 112.9 | **83.5** |
| Checkpoint size (MB) | — | 580.6 | **5.4** |

> *Note: Original CLIP is evaluated frozen without training, so training loss, validation loss, training time, and checkpoint size are not applicable (`—`).*

## Key Takeaways

- **Better generalization with LoRA:** On 2,000 training pairs, LoRA achieved higher test-set retrieval recall than Full Fine-Tuning across all R@1 and R@5 metrics while avoiding overfitting.
- **Massive efficiency gains:** LoRA trained only **0.32%** of the parameters, ran ~26% faster (`83.5s` vs. `112.9s`), and produced a checkpoint over **100× smaller** (`5.4 MB` vs. `580.6 MB`).

## Checkpoints

- **Google Drive Link (`full_finetuned/` and `clip_lora/`):** `[Paste your Google Drive share link here]`
