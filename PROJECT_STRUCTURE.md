- Zero-Day Attack Detection — Major Project

## "Generalizable Zero-Day Detection via Transformer Autoencoder with XAI & Adversarial Robustness"

---

## 📁 Full Project Structure

```
zero_day_major/
│
├── 📄 README.md                          ← Project overview, setup instructions
├── 📄 requirements.txt                   ← All pip dependencies
├── 📄 config.yaml                        ← Central config (paths, hyperparams, flags)
│
├── 📁 data/
│   ├── 📁 raw/
│   │   ├── cicids2017/                   ← Raw CICIDS 2017 CSV files (Monday–Friday)
│   │   └── unsw_nb15/                    ← Raw UNSW-NB15 CSV files
│   │
│   ├── 📁 processed/
│   │   ├── cicids_cleaned.csv            ← After cleaning + feature selection
│   │   ├── unsw_cleaned.csv
│   │   └── combined.csv                  ← Merged dataset (optional)
│   │
│   └── 📁 splits/
│       ├── train_known_attacks.csv       ← Known attack families for training
│       ├── test_known_attacks.csv        ← Known attacks test set
│       └── test_zeroday_attacks.csv      ← ⭐ UNSEEN attack families (true zero-day)
│
├── 📁 notebooks/                         ← Colab-ready .ipynb files (one per phase)
│   ├── 01_data_exploration.ipynb         ← EDA, class distributions, feature analysis
│   ├── 02_preprocessing.ipynb            ← Cleaning, scaling, zero-day split logic
│   ├── 03_baseline_models.ipynb          ← Your minor project models (FFNN, LSTM etc.)
│   ├── 04_transformer_model.ipynb        ← ⭐ New Transformer Autoencoder
│   ├── 05_xai_shap.ipynb                 ← SHAP explanations + visualizations
│   ├── 06_adversarial_robustness.ipynb   ← FGSM attacks + adversarial retraining
│   └── 07_evaluation_comparison.ipynb    ← Full model comparison + paper-ready plots
│
├── 📁 src/                               ← Clean Python modules (importable)
│   ├── 📄 __init__.py
│   │
│   ├── 📁 data/
│   │   ├── __init__.py
│   │   ├── loader.py                     ← Load raw CSVs, handle encoding issues
│   │   ├── preprocessor.py               ← Scaling, encoding, missing values
│   │   └── splitter.py                   ← ⭐ Zero-day split by attack family
│   │
│   ├── 📁 models/
│   │   ├── __init__.py
│   │   ├── baseline/
│   │   │   ├── autoencoder.py            ← From minor project
│   │   │   ├── ffnn.py                   ← From minor project
│   │   │   ├── lstm.py                   ← From minor project
│   │   │   └── cnn_bilstm.py             ← From minor project
│   │   │
│   │   └── transformer/
│   │       ├── transformer_ae.py         ← ⭐ Core: Transformer Autoencoder
│   │       ├── positional_encoding.py    ← Positional encoding layer
│   │       └── attention.py              ← Multi-head self-attention block
│   │
│   ├── 📁 training/
│   │   ├── __init__.py
│   │   ├── trainer.py                    ← Generic train loop, callbacks, checkpoints
│   │   ├── losses.py                     ← Custom loss functions (reconstruction etc.)
│   │   └── adversarial.py                ← ⭐ FGSM perturbation + adversarial training
│   │
│   ├── 📁 evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                    ← Accuracy, F1, AUC-ROC, per-class metrics
│   │   ├── confusion_matrix.py           ← Plot confusion matrices
│   │   └── cross_dataset.py              ← ⭐ Evaluate model trained on CICIDS → UNSW
│   │
│   └── 📁 xai/
│       ├── __init__.py
│       ├── shap_explainer.py             ← ⭐ SHAP values, summary plots
│       ├── lime_explainer.py             ← LIME for individual predictions
│       └── attention_viz.py              ← ⭐ Visualize Transformer attention weights
│
├── 📁 dashboard/                         ← Gradio real-time demo
│   ├── app.py                            ← ⭐ Main Gradio app entry point
│   ├── predictor.py                      ← Load model + run inference
│   ├── explainer.py                      ← SHAP for dashboard explanations
│   └── utils.py                          ← File upload handling, preprocessing
│
├── 📁 saved_models/                      ← Trained model weights
│   ├── transformer_ae_cicids.h5
│   ├── transformer_ae_unsw.h5
│   ├── ffnn_baseline.h5
│   └── model_configs.json                ← Hyperparams used for each saved model
│
├── 📁 results/                           ← All outputs for paper/report
│   ├── 📁 figures/                       ← PNG/SVG plots (confusion matrix, ROC etc.)
│   ├── 📁 shap_plots/                    ← SHAP summary + force plots
│   ├── 📁 attention_maps/                ← Transformer attention heatmaps
│   └── metrics_summary.csv              ← All model scores in one table
│
└── 📁 paper/                             ← For IEEE submission
    ├── draft.tex                         ← LaTeX paper draft
    ├── references.bib
    └── figures/                          ← High-res figures for paper
```

---

## 🗺️ What Each Phase Builds

| Phase                     | Notebooks | Src Modules             | Output                       |
| ------------------------- | --------- | ----------------------- | ---------------------------- |
| 1 — Data & Zero-Day Split | 01, 02    | data/                   | splits/ folder               |
| 2 — Transformer Model     | 04        | models/transformer/     | saved_models/                |
| 3 — Baseline Comparison   | 03, 07    | models/baseline/        | results/metrics              |
| 4 — XAI                   | 05        | xai/                    | shap_plots/, attention_maps/ |
| 5 — Adversarial           | 06        | training/adversarial.py | robustness metrics           |
| 6 — Dashboard             | —         | dashboard/              | Live Gradio app              |
| 7 — Paper                 | —         | paper/                  | IEEE draft                   |

---

## ⭐ Key Design Decisions

### Why Transformer Autoencoder?

- Self-attention captures **non-sequential** feature correlations in network flows
- Reconstruction error = anomaly score (unsupervised → generalizes to unseen attacks)
- Attention weights are naturally interpretable (free XAI)

### Why split by attack FAMILY not randomly?

- Random split = data leakage (model sees same attack type in train + test)
- Family split = true zero-day: model trained on DoS/DDoS, tested on Infiltration/Botnet
- This is the honest evaluation that makes the paper publishable

### Why two datasets?

- CICIDS 2017: 15 attack types, realistic traffic, widely cited
- UNSW-NB15: Different network environment, different attack mix
- Cross-dataset testing proves generalization (not just memorization)

---

## 🚀 Getting Started on Colab

```python
# Step 1: Clone/upload project structure
# Step 2: Install requirements
!pip install tensorflow shap lime gradio scikit-learn pandas numpy matplotlib seaborn

# Step 3: Download datasets
# CICIDS 2017: https://www.unb.ca/cic/datasets/ids-2017.html
# UNSW-NB15:   https://research.unsw.edu.au/projects/unsw-nb15-dataset

# Step 4: Start with notebook 01_data_exploration.ipynb
```
