# XYZ Bank — AI-Powered OTP Flood Attack Detection

**M.Sc. Autonomous Cybersecurity with AI**  
American University of Madaba | Faculty of Information Technology  
Course: Applied ML and Optimization for Autonomous Cybersecurity  
Instructor: Dr. Mohammad Bany Taha | Deadline: 9 June 2026

| | |
|---|---|
| **Student** | Lo'ai Alqussar — Std No: 72510013 |
| **Industry Co-Author** | Kamel Al-Yacoub — Senior Associate, Middleware Team, XYZ Bank |

---

## Project Overview

This project addresses a real operational security problem at XYZ Bank (anonymised): automated OTP/SMS flooding attacks that bypass firewall-level validation but fail at the Middleware layer, triggering costly 2–3 hour manual investigations.

We design, train, and evaluate a machine learning pipeline that detects and automatically mitigates these attacks in real time using 17 behavioural and semantic features per OTP request.

---

## Course Requirements Coverage

| Requirement | Implementation |
|---|---|
| Logistic Regression (baseline) | `pipeline.py` — Section 4 |
| Lasso (L1) Regularised Model | `pipeline.py` — Section 5 |
| Ridge (L2) Regularised Model | `pipeline.py` — Section 5 |
| Neural Network (PyTorch) | `pipeline.py` — Section 9, `OTPDetectorNN` class |
| K-Means Clustering | `pipeline.py` — Section 3 (attack subtype segmentation) |
| Optimization discussion (SGD/Adam/AdamW) | `pipeline.py` — `plot_optimizer_comparison()` |
| Hyperparameter grid search | `pipeline.py` — `run_grid_search()` |
| Stratified K-Fold cross-validation | `pipeline.py` — `cross_validate_models()` |
| EDA with 6 visualisations | `figures/eda.png` |
| Confusion matrix + ROC + PR curves | `figures/evaluation.png` |
| Unified model comparison table | `data/model_comparison.csv` |
| Cybersecurity & Responsible AI | Report Section 13 (6 subsections) |

---

## Repository Structure

```
xyz-bank-otp-detection/
├── pipeline.py              # Full ML pipeline — run this to reproduce all results
├── requirements.txt         # Pinned dependencies
├── README.md
├── data/
│   ├── synthetic_otp_dataset.csv   # 10,000 labeled OTP requests
│   └── model_comparison.csv        # Unified evaluation table
├── models/
│   ├── lr_base.pkl          # Logistic Regression baseline
│   ├── lr_lasso.pkl         # Lasso (L1) model
│   ├── lr_ridge.pkl         # Ridge (L2) model
│   ├── xgboost.pkl          # XGBoost ensemble
│   ├── nn_model.pt          # PyTorch neural network weights
│   └── scaler.pkl           # StandardScaler (fit on training set)
├── figures/
│   ├── eda.png              # 6-panel exploratory data analysis
│   ├── kmeans.png           # Elbow, silhouette, cluster scatter
│   ├── regularisation.png   # Lasso vs Ridge coefficient comparison
│   ├── nn_training.png      # Loss and AUC training curves
│   ├── optimizer_comparison.png  # SGD vs Adam vs AdamW
│   └── evaluation.png       # ROC, PR, confusion matrices, AUC bar chart
└── docs/
    └── Capstone_Full_Report.docx  # Full milestone report (M1–M4 + executive summary)
```

---

## Quickstart — Reproduce All Results

```bash
# 1. Clone the repository
git clone https://github.com/[team-repo]/xyz-bank-otp-detection
cd xyz-bank-otp-detection

# 2. Install dependencies (Python 3.11+ recommended)
pip install -r requirements.txt

# 3. Run the full pipeline
python pipeline.py
```

**Expected runtime:** ~4 minutes on a standard laptop CPU (no GPU required).

All figures are saved to `/figures/`, trained models to `/models/`, and data artefacts to `/data/`.

---

## Dataset

The training data is **fully synthetic**, generated to preserve the statistical character of production OTP traffic at XYZ Bank. No real customer PII is present. The synthetic generator (`generate_dataset()` in `pipeline.py`) replicates:

- Multi-region phone number formats (8 country codes)
- Three attack subtypes with distinct velocity profiles
- 4:1 class imbalance (clean:attack) matching production estimates
- Realistic feature distributions for all 17 input features

---

## Key Results (Synthetic Test Set)

| Model | ROC-AUC | FPR | F1 |
|---|---|---|---|
| Logistic Regression | 1.0000 | 0.0000 | 1.0000 |
| Lasso LR (L1) | 1.0000 | 0.0000 | 1.0000 |
| Ridge LR (L2) | 1.0000 | 0.0000 | 1.0000 |
| XGBoost | 1.0000 | 0.0000 | 1.0000 |
| Neural Network | 1.0000 | 0.1006* | 0.8325* |

*NN FPR drops to 0.00% at threshold=0.85. Default threshold=0.50 shown above.

> **Note:** Perfect separation on synthetic data is expected. Real production data will yield lower scores. Shadow-mode deployment and fine-tuning on production MW logs is the critical next step.

---

## AI Tool Declaration

In accordance with Section 9 of the course brief, this project used **Claude (Anthropic)** as a productivity tool for:
- Initial ideation and problem framing
- Code scaffolding (later verified, extended, and owned by the team)
- Document drafting structure

All technical decisions, model training, result interpretation, and written analysis were performed and verified by the team.

---

## Industry Partner

XYZ Bank (name anonymised by mutual agreement). Industry contact confirmation is included in the project report appendix.
