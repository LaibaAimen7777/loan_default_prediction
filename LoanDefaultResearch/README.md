Loan Default Prediction Using Machine Learning

Project Overview

This MS Data Science semester project investigates how different class-imbalance handling techniques affect the performance of machine-learning models for loan default prediction.

The project uses two datasets: a Credit Risk dataset as the recipient dataset and a random sample of real Lending Club loans as the donor dataset. Statistical data fusion is applied to transfer additional credit-history attributes from donor records to recipient records.

Research Question

How do different class-imbalance handling techniques affect the performance of machine-learning models for loan default prediction?

Project Objectives

• Inspect and preprocess the recipient and donor datasets.
• Apply statistical data fusion using shared attributes.
• Compare original and fused datasets.
• Examine the effect of including and excluding the fusion-eligibility indicator.
• Compare different class-imbalance handling techniques.
• Separate ranking effects from decision-threshold effects.
• Check the comparison with strategy-specific tuning and nested cross-validation.
• Evaluate Logistic Regression, Random Forest, and XGBoost.
• Assess model performance using repeated stratified cross-validation and a held-out test set.
• Conduct statistical comparisons between experimental configurations.
• Validate the fusion process using distribution checks and a random-donor placebo experiment.

Project Structure

Loan_Default_Research/
│
├── README.md
├── requirements.txt
├── lc_donor_prep.py
├── donor_gate.py
├── make_figures.py
│
├── datasets/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_Data_Inspection_and_EDA.ipynb
│   ├── 02_Lending_Club_Inspection_and_EDA.ipynb
│   ├── 03_Statistical_Data_Fusion.ipynb
│   └── 04_Model_Experiments.ipynb
│
└── results/
    ├── figures/
    │   ├── Notebook_01_EDA/
    │   ├── Notebook_02_EDA/
    │   ├── Notebook_03_Fusion/
    │   ├── Notebook_04_Experiments/
    │   └── Paper_Figures/
    │
    ├── all_hyperparameter_tuning_results.csv
    ├── repeated_cv_fold_results.csv
    ├── repeated_cv_summary.csv
    ├── confidence_intervals.csv
    ├── final_test_results.csv
    ├── corrected_statistical_tests.csv
    ├── random_donor_placebo_cv_results.csv
    ├── random_donor_placebo_summary.csv
    ├── random_donor_placebo_statistical_tests.csv
    ├── placebo_final_test_comparison.csv
    ├── threshold_study_results.csv
    ├── strategy_specific_tuning_results.csv
    ├── nested_cv_results.csv
    ├── adasyn_snapped_cv_results.csv
    ├── random_donor_null_summary.csv
    ├── corrected_tests_explicit_holm_families.csv
    └── fusion_audit_lendingclub.json
    
Datasets

1. Credit Risk Dataset (Recipient)

• Target column: loan_status
• 0 represents non-default.
• 1 represents default.
• Original dataset: 32,581 rows and 12 columns.
• Cleaned dataset: 32,416 rows after removing duplicates.

2. Lending Club Dataset (Donor)

• A random sample (seed 42) of 50,000 accepted Lending Club loans, created from the Kaggle file accepted_2007_to_2018Q4.csv with lc_donor_prep.py.
• Loans issued before 2013 are removed (bankruptcy recording changed in 2013; mort_acc is missing before 2012), leaving 47,720 donors.
• Used only as the donor dataset. Lending Club repayment outcomes are not used.
• A synthetic Financial Risk dataset was tried first and rejected because its attributes could not be predicted from the shared variables.

Raw datasets are stored in datasets/raw/, while cleaned, processed, and fused datasets are stored in datasets/processed/.

Methodology

1. Data Inspection and Preprocessing

The first two notebooks perform exploratory data analysis and preprocessing of the recipient and donor datasets. They examine missing values, duplicates, data types, distributions, outliers, and relationships between variables.

2. Statistical Data Fusion

The third notebook performs statistical data fusion using shared attributes between the recipient and donor datasets.

• Recipient dataset: Credit Risk.
• Donor dataset: Lending Club.
• Matching variables: log(1 + annual income) and log(1 + loan amount), standardised on the donor data, with home ownership as an exact matching group.
• Five nearest donors by Euclidean distance; ties between equally close donors are broken by donor row order, so the matching is identical on every machine.
• Six donor attributes pass the predictability gate (donor_gate.py) and are transferred: revol_bal, open_acc, total_acc, mort_acc (median of five donors) and pub_rec_any, bankruptcy_any (proportion of five donors).
• Eligibility: inside the donor 1st–99th percentile support and 5th-neighbour distance below the 95th percentile threshold estimated on training data only.
• Original recipient target labels are retained and never used for matching.

Three dataset variants are prepared:

1. Original: Original recipient features.
2. Fused: Original features combined with transferred donor features and the fusion-eligibility indicator.
3. Fused_No_Eligibility: Fused features without the eligibility indicator.

Fusion validation includes distribution comparisons and a random-donor placebo experiment.

3. Class-Imbalance Handling

Four strategies are evaluated:

• Baseline (No Resampling)
• SMOTENC
• Random Over-Sampling
• Random Under-Sampling

Plain ADASYN generated fractional values in one-hot encoded categorical features, so it is not one of the four main strategies. A repaired version, ADASYN with category snapping, is evaluated separately in Notebook 04 (Section D).

Resampling is performed only on training folds. Validation and final test data retain their original class distributions.

4. Machine-Learning Models

Three models are evaluated:

• Logistic Regression
• Random Forest
• XGBoost

Hyperparameters are tuned for each model and dataset variant using baseline pipelines. The selected parameters are then applied across the four imbalance-handling strategies for the corresponding model and dataset variant. Notebook 04 also checks this choice with strategy-specific tuning (Section B) and nested cross-validation (Section C); class weights are excluded from those search spaces.

5. Model Evaluation

The main experiment includes:

• 3 dataset variants
• 3 machine-learning models
• 4 imbalance-handling strategies
• 36 experimental configurations
• 25 cross-validation folds per configuration
• 900 total cross-validation fits

Repeated stratified five-fold cross-validation is used for model evaluation.

The following metrics are reported:

• Accuracy
• Precision
• Recall
• F1-score
• ROC-AUC
• PR-AUC

Corrected approximate 95% confidence intervals are calculated using the Nadeau-Bengio correction.

Corrected resampled t-tests are used for statistical comparisons, with Holm adjustment applied within explicit families (one per metric: strategy versus Baseline, and fused variant versus Original; Notebook 04, Section F).

Final model evaluation is performed using the held-out test set, which is not used for hyperparameter tuning or model selection.

6. Random-Donor Placebo Experiment

A random-donor placebo experiment compares:

• Original dataset
• Matched fused dataset
• Random-donor fused dataset

This experiment investigates whether matching donor records provides useful information beyond randomly assigning donor records. Notebook 04 (Section E) also compares the matched donors with 20 independent random-donor draws.

7. Decision-Threshold Study

Notebook 04 (Section A) tunes the decision threshold of every configuration on out-of-fold training predictions and applies it once to the test set, to separate ranking quality from the choice of operating point.

Tools and Technologies

• Python
• Jupyter Notebook
• pandas
• NumPy
• SciPy
• Matplotlib
• Seaborn
• scikit-learn
• imbalanced-learn
• XGBoost
• statsmodels

Installation and Execution

1. Create a virtual environment

python -m venv .venv

Activate on Windows:

.venv\Scripts\activate

Activate on macOS/Linux:

source .venv/bin/activate

2. Install dependencies

pip install -r requirements.txt

3. Launch Jupyter Notebook

jupyter notebook

4. Execute notebooks in order

1. 01_Data_Inspection_and_EDA.ipynb
2. 02_Lending_Club_Inspection_and_EDA.ipynb
3. 03_Statistical_Data_Fusion.ipynb
4. 04_Model_Experiments.ipynb
5. make_figures.py (paper figures, from the result files)

The tested environment is pinned in requirements.txt (Python 3.14.6). The paper figures are in results/figures/Paper_Figures/.

Later notebooks depend on the processed datasets and outputs generated by earlier notebooks.

Note: Notebook 04 includes hyperparameter tuning, repeated cross-validation, strategy-specific tuning and nested cross-validation, and takes several hours. Previously generated results are available in the results/ directory.

Results

The results/ directory contains:

• Hyperparameter-tuning results.
• Repeated cross-validation fold-level results.
• Cross-validation summary.
• Corrected confidence intervals.
• Final test evaluation results.
• Corrected statistical test results.
• Random-donor placebo cross-validation results.
• Random-donor placebo final test comparison.
• Random-donor placebo statistical test results with Holm-adjusted p-values.
• Threshold-study, strategy-specific tuning, nested cross-validation and ADASYN-with-snapping results.
• The 20-draw random-donor null distribution and the explicit Holm families.
• The fusion audit (fusion_audit_lendingclub.json).

Authors

• Arzu Ali
• Laiba Aimen

Project Type

MS Data Science Semester Project