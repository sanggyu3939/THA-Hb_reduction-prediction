# Comparative Evaluation of Machine Learning Models for Predicting Hemoglobin Reduction After Total Hip Arthroplasty

This repository contains analysis code for developing, comparing, externally validating, and recalibrating prediction models for postoperative hemoglobin reduction after total hip arthroplasty.

## Repository structure

```text
THA_Hb_reduction_prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── analysis_clean.ipynb
├── src/
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── plotting.py
│   └── modeling.py
├── data/
│   └── README.md
└── outputs/
    ├── figures/
    └── tables/
```

## Data availability

Patient-level datasets are not publicly available because of institutional review board restrictions and privacy considerations. The analysis notebook assumes that the required CSV files are placed under the local `data/` directory. See `data/README.md` for the expected file names and key variables.

## Main analysis steps

1. Load development and external validation datasets.
2. Define postoperative hemoglobin reduction as preoperative hemoglobin minus the minimum postoperative hemoglobin during hospitalization.
3. Generate baseline and perioperative hemoglobin summary tables.
4. Compare linear regression, ridge regression, random forest, gradient boosting, XGBoost, LightGBM, TabNet, multilayer perceptron, and deep neural network models.
5. Select the final model based on predictive performance and interpretability.
6. Perform external validation in independent hospital datasets.
7. Apply linear recalibration using intercept and slope adjustment.
8. Generate tables and figures for manuscript reporting.

## Installation

```bash
pip install -r requirements.txt
```

## Running the analysis

```bash
jupyter notebook analysis_clean.ipynb
```

The notebook uses relative paths and writes outputs to:

- `outputs/tables/`
- `outputs/figures/`

## Notes

The repository intentionally excludes patient-level data and generated binary model files. Random seeds are set in the notebook to improve reproducibility.
