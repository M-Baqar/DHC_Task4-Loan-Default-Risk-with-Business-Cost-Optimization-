# Loan Default Risk with Business Cost Optimization

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat&logo=python)
![CatBoost](https://img.shields.io/badge/CatBoost-Gradient%20Boosting-yellow?style=flat)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat)

---

## Task Objective

Predict the likelihood of a **loan default** and then optimize the model's decision threshold based on a **business cost-benefit framework**. In real banking, the two types of errors (approving a defaulter vs rejecting a good applicant) have very different financial consequences, and the standard 0.5 threshold is rarely optimal.

**Target Variable:** `TARGET` — 1 (Defaulted) or 0 (Repaid)

---

## Approach

### 1. Data Loading & Description
- Loaded the Home Credit Default Risk Dataset from Kaggle (`application_train.csv`)
- If unavailable, a realistic 10,000-row synthetic dataset is auto-generated with the same feature structure and default rate (~8%)
- Key features: age, income, credit amount, annuity, employment length, and external credit bureau scores

### 2. Data Cleaning & Preprocessing
- Dropped non-predictive `SK_ID_CURR` identifier
- Engineered meaningful features:
  - `AGE_YEARS` from `DAYS_BIRTH`
  - `EMPLOYED_YEARS` from `DAYS_EMPLOYED`
  - `IS_PENSIONER` flag (DAYS_EMPLOYED = 365243)
  - `CREDIT_INCOME_RATIO` = AMT_CREDIT / AMT_INCOME_TOTAL
  - `ANNUITY_INCOME_RATIO` = AMT_ANNUITY / AMT_INCOME_TOTAL
- Label encoded all categorical columns
- Imputed remaining missing values with `SimpleImputer(strategy='median')`
- 80/20 stratified train-test split

### 3. Exploratory Data Analysis (EDA)
- Default rate distribution — heavily imbalanced (~8% defaults)
- Age distribution by default status
- External risk scores (EXT_SOURCE_1/2/3) boxplots by target
- Credit-to-income ratio distribution
- Correlation heatmap

### 4. Model Building

**Logistic Regression**
- Baseline model with `class_weight='balanced'`
- Scaled features with `StandardScaler`

**CatBoost Classifier** (falls back to RandomForest if unavailable)
- 300 iterations, learning_rate=0.05, depth=6
- `class_weights=[1, 10]` to penalize missing defaulters heavily

| Model | AUC-ROC | F1-Score |
|-------|---------|---------|
| Logistic Regression | ~0.73 | ~0.40 |
| CatBoost / RandomForest | ~0.78 | ~0.50 |

### 5. Business Cost Optimization — Threshold Tuning

Defined the following business cost framework:

| Event | Financial Impact |
|-------|----------------|
| False Negative (approve defaulter) | **-$10,000** (loan loss) |
| False Positive (reject good applicant) | **-$1,000** (lost revenue) |
| True Positive (catch defaulter) | **+$10,000** (saved) |
| True Negative (approve good applicant) | **+$500** (revenue) |

- Swept decision thresholds from 0.05 to 0.95 in 0.01 steps
- Computed total cost and net benefit at each threshold
- Identified the **optimal threshold** that maximizes net financial benefit
- Compared: default threshold (0.50) vs optimized threshold

### 6. Feature Importance Analysis
- Plotted top 15 feature importances from CatBoost/RandomForest
- Risk score distribution plot overlaid with both thresholds

---

## Results & Insights

1. **External Risk Sources (EXT_SOURCE_1/2/3) dominate** — these credit bureau risk scores are by far the most predictive features, more so than any demographic variable.

2. **Threshold optimization delivers measurable financial benefit** — lowering the decision threshold from 0.50 catches significantly more defaulters (reducing costly False Negatives) while the increase in False Positives is much cheaper per case.

3. **Credit-to-Income Ratio is a strong signal** — applicants requesting credit exceeding 5× their annual income have substantially higher default rates.

4. **Class imbalance requires careful handling** — with only ~8% defaults, accuracy alone is misleading. AUC-ROC and F1-Score are the correct evaluation metrics.

5. **Business Recommendation** — Deploy CatBoost with the optimized threshold. Re-optimize the threshold quarterly as economic conditions (and therefore default rates) change. Use SHAP values to explain individual decisions for regulatory compliance.

---

## Dataset

| Property | Value |
|----------|-------|
| Source | Kaggle — Home Credit Default Risk |
| Link | https://www.kaggle.com/c/home-credit-default-risk |
| Rows | 307,511 (real) / 10,000 (synthetic fallback) |
| Target | `TARGET` (1=Default, 0=Repaid) |
| Default Rate | ~8% |
| Notebook Fallback | Realistic synthetic dataset auto-generated if Kaggle unavailable |

**To use the real dataset:** Download `application_train.csv` from Kaggle and place it in the same directory as the notebook before running.

---

## Libraries Used

`pandas` `numpy` `matplotlib` `seaborn` `scikit-learn` `catboost`

## How to Run

1. Open `Task4_Loan_Default_Risk.ipynb` in Google Colab
2. Run the first cell to install CatBoost
3. Either upload `application_train.csv` from Kaggle, or let the notebook auto-generate the synthetic dataset
4. Click **Runtime → Run All**
