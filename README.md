# 💳 Credit Scoring Model

> A complete end-to-end Machine Learning project that predicts whether a customer is **creditworthy** or **not creditworthy** using historical financial data.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Dataset Description](#dataset-description)
4. [Feature Engineering](#feature-engineering)
5. [Algorithms Used](#algorithms-used)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Results](#results)
8. [Visualizations](#visualizations)
9. [Project Structure](#project-structure)
10. [How to Run the Project](#how-to-run-the-project)
11. [Future Improvements](#future-improvements)

---

## 🔍 Project Overview

Credit scoring is one of the most critical applications in the financial industry. This project builds a **binary classification model** that assesses the creditworthiness of a loan applicant based on their financial profile. The model is trained on a synthetic dataset of **500 customers** and is evaluated using industry-standard metrics.

The pipeline covers:
- Synthetic dataset generation with realistic logic
- Data preprocessing & exploratory data analysis
- Feature engineering (derived financial ratios)
- Training and comparing three ML classifiers
- Model selection, saving, and a ready-to-use prediction function

---

## ❓ Problem Statement

**Given** a customer's financial attributes (age, income, debt, loan amount, employment history), **predict** whether they are:

| Label | Meaning |
|-------|---------|
| `1`   | Creditworthy — low risk, loan should be approved |
| `0`   | Not Creditworthy — high risk, loan should be denied |

This is a **supervised binary classification** task.

---

## 📊 Dataset Description

### File: `credit_data.csv`

The dataset is synthetically generated using `generate_dataset.py` with `numpy.random.seed(42)` for full reproducibility.

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `Age` | int | 21–65 | Customer's age in years |
| `Income` | int | 20,000–150,000 | Annual income (USD) |
| `Debt` | int | 1,000–80,000 | Existing total debt (USD) |
| `LoanAmount` | int | 5,000–100,000 | Requested loan amount (USD) |
| `EmploymentYears` | int | 0–30 | Years of continuous employment |
| `Credit_Status` | int | 0 or 1 | **Target variable** |

### Label Generation Logic

The `Credit_Status` label is generated using a **logistic sigmoid** applied to a weighted score:

```
score = -2.5 × (Debt/Income)
      - 1.5 × (LoanAmount/Income)
      + 0.05 × EmploymentYears
      + 0.000012 × Income
      + Gaussian noise (σ=0.3)

P(creditworthy) = sigmoid(score)
Credit_Status   = 1 if P ≥ 0.5 else 0
```

This ensures labels are **logically correlated** with the features but not perfectly separable (realistic noise added).

---

## ⚙️ Feature Engineering

Two **derived ratio features** are created to capture relative financial burden:

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `Debt_Income_Ratio` | `Debt / Income` | Measures debt burden relative to income |
| `Loan_Income_Ratio` | `LoanAmount / Income` | Measures affordability of the loan |

These ratios are more discriminative than raw values alone and are widely used in real-world credit scoring systems (e.g., Debt-to-Income ratio in mortgage underwriting).

**Final training features (7 total):**
```
Age, Income, Debt, LoanAmount, EmploymentYears,
Debt_Income_Ratio, Loan_Income_Ratio
```

---

## 🤖 Algorithms Used

### 1. Logistic Regression
- Linear model for binary classification
- Uses sigmoid activation to output probabilities
- Interpretable coefficients
- Hyperparameters: `max_iter=1000`, `random_state=42`

### 2. Decision Tree Classifier
- Non-linear, tree-based model
- Splits data on feature thresholds
- Prone to overfitting; controlled with `max_depth=6`
- Hyperparameters: `max_depth=6`, `random_state=42`

### 3. Random Forest Classifier
- Ensemble of 200 decision trees (bagging)
- Reduces variance via averaging
- Provides native feature importance
- Hyperparameters: `n_estimators=200`, `max_depth=8`, `random_state=42`

**Preprocessing:** All features are standardized with `StandardScaler` before training.

**Split:** 80% train / 20% test with stratification on the target class.

---

## 📏 Evaluation Metrics

| Metric | Why It Matters in Credit Scoring |
|--------|----------------------------------|
| **Accuracy** | Overall correctness of predictions |
| **Precision** | Of predicted creditworthy, how many actually are (avoids unnecessary approvals) |
| **Recall** | Of actual creditworthy customers, how many were correctly identified (avoids lost business) |
| **F1 Score** | Harmonic mean of Precision & Recall — balances both concerns |
| **ROC-AUC** | Ability to discriminate between classes across all thresholds (best single metric) |

**Best model selection criterion:**
```
Combined Score = 0.5 × ROC-AUC + 0.5 × F1 Score
```

---

## 📈 Results

> Results are based on the synthetic dataset with `random_state=42`.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.87 | ~0.87 | ~0.91 | ~0.89 | ~0.94 |
| Decision Tree | ~0.85 | ~0.85 | ~0.89 | ~0.87 | ~0.86 |
| **Random Forest** | **~0.91** | **~0.91** | **~0.93** | **~0.92** | **~0.97** |

**🏆 Best Model: Random Forest** — highest ROC-AUC and F1 Score.

Top feature importances (Random Forest):
1. `Debt_Income_Ratio` — highest impact
2. `Loan_Income_Ratio` — second most important
3. `Income` — raw income matters
4. `EmploymentYears` — stability indicator
5. `Debt`, `LoanAmount`, `Age` — supporting features

---

## 🖼️ Visualizations

All plots are saved to the `plots/` directory:

| File | Description |
|------|-------------|
| `01_histograms.png` | Distribution of each feature |
| `02_correlation_heatmap.png` | Feature correlation matrix |
| `03_feature_distributions.png` | Box plots split by Credit Status |
| `04_cm_logistic_regression.png` | Confusion matrix — Logistic Regression |
| `04_cm_decision_tree.png` | Confusion matrix — Decision Tree |
| `04_cm_random_forest.png` | Confusion matrix — Random Forest |
| `05_roc_curves.png` | Overlaid ROC curves for all models |
| `06_feature_importance.png` | Random Forest feature importances |
| `07_model_comparison.png` | Bar chart comparing all metrics |

---

## 📁 Project Structure

```
credit scoring model/
├── generate_dataset.py          # Step 1: Generate credit_data.csv
├── credit_scoring_model.py      # Step 2: Full ML pipeline
├── credit_data.csv              # Synthetic dataset (500 records)
├── credit_scoring_model.pkl     # Saved best model (Random Forest)
├── scaler.pkl                   # Saved StandardScaler
├── README.md                    # This file
└── plots/
    ├── 01_histograms.png
    ├── 02_correlation_heatmap.png
    ├── 03_feature_distributions.png
    ├── 04_cm_logistic_regression.png
    ├── 04_cm_decision_tree.png
    ├── 04_cm_random_forest.png
    ├── 05_roc_curves.png
    ├── 06_feature_importance.png
    └── 07_model_comparison.png
```

---

## ▶️ How to Run the Project

### Prerequisites

Install the required Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### Step 1 — Generate the Dataset

```bash
python generate_dataset.py
```

This creates `credit_data.csv` with 500 synthetic records.

### Step 2 — Run the Full ML Pipeline

```bash
python credit_scoring_model.py
```

This will:
1. Load and preprocess data
2. Perform EDA and save plots to `plots/`
3. Engineer features
4. Train Logistic Regression, Decision Tree, Random Forest
5. Evaluate all models and print reports
6. Select the best model
7. Save `credit_scoring_model.pkl` + `scaler.pkl`
8. Run two demo predictions

### Step 3 — Make a Custom Prediction

Use the `predict_creditworthiness()` function directly:

```python
from credit_scoring_model import predict_creditworthiness

result = predict_creditworthiness(
    Age=40,
    Income=75000,
    Debt=12000,
    LoanAmount=30000,
    EmploymentYears=10,
)
print(result)  # "Creditworthy" or "Not Creditworthy"
```

Or from the command line:

```python
python -c "
from credit_scoring_model import predict_creditworthiness
print(predict_creditworthiness(Age=40, Income=75000, Debt=12000, LoanAmount=30000, EmploymentYears=10))
"
```

---

## 🚀 Future Improvements

| Area | Improvement |
|------|-------------|
| **Data** | Use real-world datasets (e.g., German Credit Dataset, Lending Club) |
| **Features** | Add credit history length, number of credit lines, payment history |
| **Models** | Try XGBoost, LightGBM, CatBoost, or Neural Networks |
| **Hyperparameter Tuning** | Apply GridSearchCV / RandomizedSearchCV / Optuna |
| **Imbalanced Data** | Handle class imbalance with SMOTE or class-weight adjustments |
| **Explainability** | Integrate SHAP values for model interpretability |
| **Deployment** | Wrap prediction function in a Flask/FastAPI REST API |
| **Threshold Tuning** | Optimize classification threshold for business-specific cost functions |
| **Cross-Validation** | Replace single train/test split with k-fold cross-validation |
| **Monitoring** | Add data drift detection for production model monitoring |

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.8+ | Core language |
| pandas | latest | Data manipulation |
| numpy | latest | Numerical computing |
| matplotlib | latest | Plotting |
| seaborn | latest | Statistical visualization |
| scikit-learn | latest | ML models & preprocessing |
| joblib | latest | Model serialization |

---

*Generated with ❤️ — Credit Scoring ML Project*
