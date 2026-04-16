# Loan Default Classification and EDA

End-to-end exploratory data analysis and machine learning workflow for predicting loan default risk using Lending Club-style loan data.

## Project Overview

This project combines:
- Data cleaning and feature engineering
- Exploratory data analysis (EDA) focused on default behavior
- Baseline and tuned classification models
- Threshold tuning to improve minority-class detection

The main analysis lives in `wk-3_EDA.ipynb`.

## Goals

- Understand which borrower/loan attributes are associated with default
- Build classification models to predict default (`loan_status`)
- Improve recall/precision tradeoff for the default class through probability-threshold tuning
- Compare model families and inspect feature importance

## Dataset

The notebook analyzes loan-level records with features such as:
- `loan_amnt`, `int_rate`, `term`, `grade`, `purpose`
- `home_ownership`, `emp_length`, `dti`
- Target: `loan_status` (mapped to binary default / non-default)

From the EDA notes in the notebook, class imbalance is present (roughly ~18.5% default vs ~81.5% non-default), which motivates balanced training and threshold tuning.

## Project Structure

```text
.
├── wk-3_EDA.ipynb   # Full EDA + modeling workflow
└── README.md
```

## Environment and Setup

### 1) Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2) Create and activate a virtual environment

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

### 3) Install core dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
```

### 4) Run the notebook

```bash
jupyter notebook wk-3_EDA.ipynb
```

## Workflow Summary

### 1. Data Cleaning and Preparation

Key preprocessing steps include:
- Converting `term` to numeric months
- Cleaning `emp_length`
- Dropping high-cardinality / low-signal columns
- Encoding categorical variables
- Scaling numerical features

Example snippet:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# target mapping
df["loan_status"] = df["loan_status"].map({"Charged Off": 1, "Fully Paid": 0})

X = df.drop(columns=["loan_status"])
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])
```

### 2. EDA

The notebook includes:
- Overall default distribution
- Default rate by `loan_amnt`, `int_rate`, `term`
- Default rate by `emp_length`, `home_ownership`, `purpose`, and `grade`
- Distribution plots and labeled percent-based bar charts

### 3. Modeling

Models used:
- Logistic Regression (baseline + class-weighted)
- Random Forest (class-weighted)
- XGBoost
- GridSearchCV tuning for XGBoost

Example baseline model:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

### 4. Threshold Tuning

Instead of relying only on the default 0.5 threshold, the notebook evaluates multiple thresholds to balance business priorities (e.g., catching more defaults vs reducing false positives):

```python
y_prob = model.predict_proba(X_test)[:, 1]

for threshold in [0.3, 0.4, 0.5, 0.6]:
    y_pred_thresh = (y_prob >= threshold).astype(int)
    print(f"\nThreshold: {threshold}")
    print(classification_report(y_test, y_pred_thresh))
```

## Key Results (From Notebook Outputs)

- Baseline and weighted models were compared using classification metrics.
- Random Forest and XGBoost were tested with threshold tuning.
- Grid search was applied to improve XGBoost F1 performance.
- Feature importance was extracted from the tuned XGBoost model.

> Note: Exact values may vary if preprocessing, random seed usage, library versions, or data filtering steps change.

## Why This Project Matters

Loan default prediction is a high-impact classification problem with imbalanced classes. This project demonstrates practical ML skills relevant to real-world credit risk work:
- careful preprocessing
- class-imbalance handling
- model comparison
- decision-threshold calibration
- interpretable outputs (feature importance + EDA insights)

## Future Improvements

- Add `requirements.txt` or `environment.yml` for reproducibility
- Convert notebook pipeline into modular Python scripts (`src/`)
- Add ROC-AUC / PR-AUC and calibration analysis
- Add cross-validation reports and experiment tracking (e.g., MLflow)
- Add SHAP explanations for deeper model interpretability

## Author

Built by **Brand** as part of an ML practice portfolio focused on classification and EDA.

---

If you want, I can also create:
- a cleaner `requirements.txt`
- a `.gitignore` optimized for Jupyter + Python
- a short portfolio version of this README for recruiters.
