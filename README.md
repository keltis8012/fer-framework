# FER Framework

**Fidelity-Error-Relationship: A Unified Framework for Evaluating Synthetic Data Generation**

Code and experiments for evaluating the reliability of synthetic data in downstream classifier evaluation across tabular, image, text, and time-series modalities.

## Overview

When we use synthetic data to evaluate machine learning models, how much should we trust the results? The FER framework provides a principled answer grounded in the **Disagreement Discrepancy (Dis²)** — a domain-adaptation bound that predicts evaluation error without requiring ground-truth labels for the synthetic data.

- **Paper**: `paper_revised_v12.md` (submitted to *Machine Learning*)
- **Key insight**: The Dis² bound decomposes synthetic evaluation error into pairwise classifier disagreement + distribution shift, providing a computable, classifier-specific reliability metric.

## Repository Structure

```
fer-framework/
├── paper_revised_v12.md      # Paper (Markdown with LaTeX math)
├── figures/                  # Publication-quality figures (SVG/PDF/PNG)
├── experiments/
│   ├── run_full.py           # Full experiment pipeline
│   ├── run_small.py          # Small-scale smoke test
│   ├── run_baselines.py      # Baseline comparisons
│   ├── check_env.py          # Environment verification
│   ├── results/              # ← Experiment outputs go here
│   └── checkpoints/          # ← Model checkpoints
├── lib/
│   ├── config.py             # Global configuration
│   ├── data.py               # Unified data loading
│   ├── metrics.py            # Evaluation metrics (FID, BERTScore, etc.)
│   ├── bounds.py             # Dis² theoretical bound computation
│   ├── tabular.py            # Tabular data experiments
│   ├── image.py              # Image generation experiments
│   ├── text.py               # Text generation experiments
│   ├── timeseries.py         # Time-series experiments
│   ├── figures.py            # Figure generation
│   ├── tables.py             # Paper table generation
│   └── scaling.py            # Scaling analysis
├── requirements.txt          # Python dependencies
├── setup_cloud.sh            # Cloud instance bootstrap
└── README.md
```

## Datasets & Modalities

| Modality | Datasets | Generators | Classifiers |
|----------|----------|------------|-------------|
| Tabular | Adult, Covertype, HIGGS | CTGAN, TVAE, GReaT | XGBoost, MLP, Logistic Regression, Random Forest |
| Image | CIFAR-10 | DDPM, StyleGAN2 | ViT-Tiny, ResNet-18, RBF SVM |
| Text | AG News, IMDb, SST-2 | GPT-2, Llama-3.2-1B | DistilBERT, RoBERTa |
| Time Series | ECG200, FordA, ETTh1, Weather | TimeGAN, DiffTS, TimeVAE | LSTM, TCN, ROCKET |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify environment
python check_env.py

# 3. Run smoke test (~15-30 min)
python run_small.py

# 4. Run full experiment matrix
python run_full.py --mode tier1
```

## Key Results (202 generator-classifier-dataset groups)

- **Overall Dis²–MAE correlation**: Pearson r = 0.758 (p = 5.94×10⁻³⁹), Spearman ρ = 0.774
- **Tabular**: TVAE achieves 4.53pp MAE (best single config)
- **Text**: GPT-2+DistilBERT achieves 4.28pp MAE (best single config)
- **Image**: DDPM+ViT-Tiny achieves 12.65pp MAE (best single config)
- **Scaling**: Evaluation error is near-flat across n_G = 500–50,000 — generator quality dominates over sample budget

## Citation

If you use this code in your research, please cite:

```bibtex
@article{fer2025,
  title={The Fidelity-Error-Relationship: A Unified Framework for
         Evaluating Synthetic Data Generation in Machine Learning},
  author={[Authors]},
  journal={Machine Learning},
  year={2025}
}
```

## License

This repository contains the code and experiments accompanying the FER framework paper. Datasets are not included — see `lib/data.py` for dataset download sources.
