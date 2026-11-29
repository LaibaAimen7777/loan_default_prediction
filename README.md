# Loan Default Prediction Using Machine Learning and Statistical Data Fusion

## 1. Project Overview

This research project investigates how different class-imbalance handling techniques affect the performance of machine-learning models for loan default prediction. It also tests whether adding credit-history features from a second, real loan dataset through statistical data fusion changes these results.

The study uses two datasets:
- **Credit Risk Dataset (recipient):** loan and borrower information, including the loan default target. 32,581 records; 32,416 after removing 165 duplicates. Default rate 21.87%.
- **Lending Club Accepted Loans 2007–2018Q4 (donor):** a random sample of 50,000 real Lending Club loans (seed 42), restricted to loans issued from 2013 onwards (47,720 loans). It is used only to supply credit-history attributes; donor repayment outcomes are never used.

## 2. Research Questions

**Main question:** How do different class-imbalance handling techniques affect the performance of machine-learning models for loan default prediction?

**Secondary question:** Do the results change when the feature set is enriched through statistical data fusion?

## 3. Project Pipeline

The project follows these stages:

1. **Data Inspection and EDA:** Examine both datasets, their features, distributions, missing values, outliers and data quality, and compare how the recipient and donor populations overlap.
2. **Data Preprocessing:** Remove duplicates, exclude loan grade and interest rate (they are the lender's own risk judgement), and prepare the donor sample (2013 onwards, because bankruptcy and mortgage-account fields were recorded differently before then).
3. **Train-Test Splitting:** Split the recipient dataset 80/20 with stratified sampling (seed 42) before any fusion: 25,932 training and 6,484 test records.
4. **Statistical Data Fusion:**
   - Match each recipient to its 5 nearest donors on standardised log annual income and log loan amount, within exact home-ownership groups. Ties are broken by donor row order, so matching is reproducible.
   - Transfer only attributes that pass a predictability gate in the donor data (cross-validated R² ≥ 0.05 or ROC-AUC ≥ 0.55): revolving balance, open accounts, total accounts, mortgage accounts, any public record and any bankruptcy. FICO score and revolving utilisation fail the gate.
   - Aggregate the 5 donors by median (numerical attributes) or proportion (binary attributes).
   - Mark a recipient as eligible only if it lies inside the donor 1st–99th percentile range and its 5th-nearest donor is within the distance threshold τ = 0.098, which is set on training data and reused unchanged for the test set.
5. **Dataset Construction:** Prepare three variants:
   - Original dataset (9 predictors)
   - Fusion-enhanced dataset (16 predictors: original + 6 donor attributes + eligibility flag)
   - Fusion-enhanced dataset without the eligibility feature (15 predictors)
6. **Model Development:** Train Logistic Regression, Random Forest and XGBoost. Hyperparameters are tuned with RandomizedSearchCV (5-fold, PR-AUC scoring).
7. **Imbalance Handling:** Compare four strategies, applied only inside training folds:
   - Baseline (no resampling)
   - SMOTENC
   - Random Over-Sampling (ROS)
   - Random Under-Sampling (RUS)
8. **Model Evaluation:** Repeated stratified 5-fold cross-validation with 5 repeats (36 configurations, 900 fits), evaluated on Accuracy, Precision, Recall, F1-score, ROC-AUC and PR-AUC.
9. **Statistical Analysis:** Nadeau–Bengio corrected t-tests and confidence intervals, with Holm adjustment within two families per metric (strategy vs Baseline; fused variant vs Original).
10. **Final Testing:** Evaluate every configuration once on the held-out test set at the default 0.5 threshold.
11. **Additional Analyses:**
    - Decision-threshold study (thresholds tuned on out-of-fold training predictions, bootstrap comparison)
    - Strategy-specific hyperparameter tuning
    - Nested cross-validation
    - ADASYN with category snapping
    - Random-donor placebo experiment (20 random-donor draws)

## 4. Key Findings

- No single configuration is best on every metric. Baseline XGBoost on the original features has the highest test PR-AUC (0.8349) and ROC-AUC (0.9135); random under-sampling gives the highest recall and random over-sampling the highest F1 at the 0.5 threshold.
- Most of the resampling gain is a decision-threshold effect: with tuned thresholds, the F1 spread across strategies shrinks from 0.030–0.037 to 0.007–0.022.
- Matched donors outperform all 20 random-donor draws, but fusion clearly improves PR-AUC only for Logistic Regression, mainly through the eligibility flag.

## 5. Repository Structure

```text
loan-default-prediction/
│
├── Loan_Default_Research/
│   ├── datasets/
│   │   ├── processed/              # Cleaned, split and fused datasets
│   │   └── raw/                    # Original datasets (Credit Risk, Lending Club)
│   │
│   ├── notebooks/
│   │   ├── 01_Data_Inspection_and_EDA.ipynb
│   │   ├── 02_Lending_Club_Inspection_and_EDA.ipynb
│   │   ├── 03_Statistical_Data_Fusion.ipynb
│   │   └── 04_Model_Experiments.ipynb
│   │
│   ├── results/                    # Experimental results, statistical outputs and figures
│   │   └── figures/                # Notebook figures and paper figures
│   │
│   ├── lc_donor_prep.py            # Lending Club donor sampling and preparation
│   ├── donor_gate.py               # Predictability gate for donor attributes
│   ├── make_figures.py             # Builds the paper figures from saved results
│   ├── README.md                   # Research project documentation
│   └── requirements.txt            # Python dependencies (pinned versions)
│
├── Notebook_01_Output/             # Outputs from Notebook 01
│
├── Notebook_02_Output/             # Outputs from Notebook 02
│
├── Notebook_03_Output/             # Outputs from Notebook 03
│
├── Notebook_04_Output/             # Outputs from Notebook 04
│
├── .gitignore                      # Files excluded from Git
│
└── README.md                       # Main repository documentation
```

## 6. Models and Techniques

**Machine-learning models**
- Logistic Regression
- Random Forest
- XGBoost

**Class-imbalance techniques**
- Baseline
- SMOTENC
- Random Over-Sampling
- Random Under-Sampling
- ADASYN with category snapping (additional analysis)

**Evaluation metrics**
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

## 7. Tools and Technologies

- Python
- Jupyter Notebook
- Pandas and NumPy
- SciPy and Statsmodels
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Matplotlib and Seaborn

## 8. Contributors

- Arzu Ali
- Laiba Aimen

## 9. Project Status

Academic research project — Master of Science in Data Science, NUCES Islamabad.
