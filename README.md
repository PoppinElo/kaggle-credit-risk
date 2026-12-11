# Credit Risk Evaluation --- I2A2 Peru

Binary classification project developed for the
**I2A2 Peru - Bank Credit Risk Evaluation** Kaggle competition.

The goal is to predict whether an applicant represents a good or bad
credit risk based on financial information and personal characteristics.

The project implements a reproducible workflow that integrates data
ingestion, storage in PostgreSQL, exploratory analysis, feature
engineering, modeling, cross-validation, feature ablation, and
prediction generation for Kaggle.

The solution combines tools from the Python ecosystem with `ds_lib_v2`,
a custom library that centralizes utilities for validation, evaluation,
and analysis of machine learning experiments.

------------------------------------------------------------------------

## Table of Contents

1. [Objective and metric](#1-objective-and-metric)
2. [Dataset](#2-dataset)
3. [Project architecture](#3-project-architecture)
4. [Technologies and tools](#4-technologies-and-tools)
5. [Environment setup](#5-environment-setup)
6. [Workflow](#6-workflow)
   - [Ingestion and storage](#61-ingestion-and-storage)
   - [Data transformation](#62-data-transformation)
   - [Dataset construction](#63-dataset-construction)
   - [Exploratory analysis and Metabase](#64-exploratory-analysis-and-metabase)
7. [Feature engineering and evaluation of created features](#7-feature-engineering-and-evaluation-of-created-features)
8. [Modeling](#8-modeling)
9. [Cross-validation](#9-cross-validation)
10. [Feature importance and ablation](#10-feature-importance-and-ablation)
11. [Final models and results](#11-final-models-and-results)
    - [Logistic Regression V2 — Selected Features](#111-logistic-regression-v2--selected-features)
    - [Logistic Regression V2 — Typed Selected Features](#112-logistic-regression-v2--typed-selected-features)
    - [OR combination](#113-or-combination)
    - [Results comparison](#114-results-comparison)
12. [Submission generation](#12-submission-generation)
13. [Experiment tracking and traceability](#13-experiment-tracking-and-traceability)
14. [Methodological considerations](#14-methodological-considerations)
15. [Next steps](#15-next-steps)
16. [Author](#author)

------------------------------------------------------------------------

## 1. Objective and metric

The target variable is `good_credit_risk`:

| Value | Meaning |
|---|---|
| `1` | Good credit risk |
| `0` | Bad credit risk |

The main competition metric is **F-beta with β = 0.5**:

$$ F_{0.5} = (1 + 0.5^2) \cdot
(\mathrm{Precision} \cdot \mathrm{Recall})/(0.5^2 \cdot \mathrm{Precision} +
\mathrm{Recall}) $$

With β = 0.5, precision has greater weight than recall. In the context
of the problem, classifying an applicant who is actually a bad risk as a
good risk represents a particularly costly error.

Therefore, development considers both classification performance and the
behavior of probabilities, threshold selection, and prediction
combination.

Complementary metrics:

-   Precision
-   Recall
-   PR-AUC
-   ROC-AUC

------------------------------------------------------------------------

## 2. Dataset

Files provided by the competition:

| File | Description |
|---|---|
| `train.csv` | Training data with the target variable. |
| `test_without_labels.csv` | Data to generate Kaggle predictions. |
| `sample_submission.csv` | Submission format template. |

General characteristics:

-   Problem: binary classification.
-   Unit of analysis: credit application.
-   Target variable: `good_credit_risk`.
-   Training dataset used in the experiments:
    approximately 700 observations.
-   Source: I2A2 Peru - Bank Credit Risk Evaluation competition.

The observed proportion is close to 30% good risks and 70% bad
risks. This imbalance is taken into account when interpreting
distributions and evaluating models.

Due to the small size of the dataset, repeated cross-validation via
**Stratified Monte Carlo** is used to evaluate models across
different splits.

------------------------------------------------------------------------

## 3. Project architecture

The structure organizes code by responsibilities: ingestion,
transformation, features, modeling, experimentation, and result
generation.

``` text
.
├── artifacts/
│   └── models/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   ├── test_without_labels.csv
│   │   └── sample_submission.csv
│   ├── processed/
│   └── registry.py
├── models/
│   ├── logistic_regression__all_ftrs__v01.py
│   ├── logistic_regression__all_ftrs__v02.py
│   ├── logistic_regression__selected_ftrs__v01.py
│   ├── logistic_regression__ablt_selected_ftrs__v02.py
│   ├── logistic_regression__ablt_selected_typed_ftrs__v02.py
│   ├── logistic_regression__ablt_rescued_ftrs__v02.py
│   ├── logistic_regression__ablt_rescued_typed_ftrs__v02.py
│   └── registry.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_eda v01.ipynb
│   ├── combo_exploration.ipynb
│   ├── cross_val_results_analysis.ipynb
│   ├── LRAFTRSV01_post_ablation_analysis.ipynb
│   └── LRAFTRSV02_post_ablation_analysis.ipynb
├── results/
│   ├── ablation_importance/
│   └── cross_validation/
├── scripts/
│   ├── build_dataset.py
│   ├── generate_submission.py
│   ├── run_ablation_importance.py
│   ├── run_cross_validation.py
│   ├── run_extract_and_load.py
│   └── run_transformation.py
├── sql/
│   └── init.sql
├── src/
│   ├── elt/
│   │   ├── database.py
│   │   ├── elt.py
│   │   └── kaggle.py
│   ├── experiments/
│   │   ├── ablation_importance.py
│   │   └── cross_validation.py
│   ├── features/
│   │   ├── registry.py
│   │   ├── v01.py
│   │   └── v02.py
│   └── modeling/
│       ├── base_estimators.py
│       ├── preprocessors.py
│       └── registry.py
├── submissions/
│   ├── combos/
│   └── *.csv
├── requirements.txt
└── README.md
```

### Responsibilities

| Directory | Responsibility |
|---|---|
| `data/` | Raw data and processed datasets. |
| `src/elt/` | Extraction, loading, and access to PostgreSQL. |
| `src/features/` | Transformations and feature registry. |
| `src/modeling/` | Estimators, preprocessors, and model registry. |
| `src/experiments/` | Cross-validation and feature ablation logic. |
| `models/` | Standalone model configurations. |
| `scripts/` | Entry points to run processes. |
| `notebooks/` | EDA and complementary analyses. |
| `sql/` | Database initialization. |
| `results/` | Experiment results, metrics, and artifacts. |
| `artifacts/` | Serialized final models. |
| `submissions/` | Predictions generated for Kaggle. |

------------------------------------------------------------------------

## 4. Technologies and tools

| Technology | Use |
|---|---|
| Python | Data processing and modeling. |
| Pandas / NumPy | Data manipulation and analysis. |
| PostgreSQL | Data storage and querying. |
| Metabase | Analytical exploration and dashboards. |
| Scikit-learn | Pipelines, preprocessing, and estimators. |
| Altair | Interactive visualization. |
| Joblib | Model serialization. |
| `ds_lib_v2` | Cross-validation, metrics, analysis, and feature importance. |
| MLflow | Planned integration for experiment tracking. |

### `ds_lib_v2`

`ds_lib_v2` is a custom library developed to centralize reusable data
science functionality. It is mainly used for:

-   Reproducible generation of validation splits.
-   Model training and evaluation.
-   Unified metric calculation.
-   Analysis of per-fold results and OOF predictions.
-   Evaluation of metric behavior across thresholds.
-   Feature importance and drop-column ablation.
-   Correlation and multicollinearity analysis.
-   Interactive visualizations with Altair.

------------------------------------------------------------------------

## 5. Environment setup

The project uses a Conda environment named `ds_elo`.

``` bash
conda activate ds_elo
pip install -r requirements.txt
```

The `ds_lib_v2` library must be available in the environment. Scripts
are run from the root of the repository.

### PostgreSQL

Initial database setup is located in `sql/init.sql`. Connection and
data access operations are managed from `src/elt/database.py`.

Credentials and connection parameters must be kept outside the source
code.

------------------------------------------------------------------------

## 6. Workflow

### 6.1. Ingestion and storage

``` bash
python -m scripts.run_extract_and_load
```

Extraction and loading logic is located in `src/elt/`. PostgreSQL
acts as the storage layer for raw and processed data.

### 6.2. Data transformation

``` bash
python -m scripts.run_transformation
```

Transformations are organized by version inside `src/features/`:

-   `v01`: first version of the feature engineering process.
-   `v02`: evolution of transformations and new variable
    representations.

The transformation registry is located in `src/features/registry.py`.

### 6.3. Dataset construction

``` bash
python -m scripts.build_dataset --source data_v01 --version v02
```

The process generates consistent datasets from registered
transformations. Processed datasets are stored in `data/processed/` and
identified through a centralized registry.

### 6.4. Exploratory analysis and Metabase

Exploratory analysis is developed in notebooks and complemented with a Metabase dashboard connected to PostgreSQL. The dashboard is organized into four tabs. Each addresses a different dimension of the set of applications and allows relating category frequency (`Count`) with the good credit risk rate (`GCR`, proportion of `good_credit_risk = 1`).

The dashboard runs locally; therefore, the repository documents its results through exported images. The indicated paths are placeholders to incorporate those images.

#### Dashboard: Data Overview

![DATA OVERVIEW](docs/metabase/images/DATA_OVERVIEW.png)

This tab presents an overview of the dataset: target variable distribution, composition of the original variables, and univariate signal observed via Information Value (IV).

**Distribution of `good_credit_risk`**

The sample contains 700 applications. Approximately 30% correspond to good risks and 70% to bad risks. This imbalance is important to contextualize the rates observed in the other tabs and the subsequent evaluation of models.

**Composition of the original variables**

Variables were classified according to their nature to describe the structure of the dataset and guide their handling during preprocessing.

| Type | #features | Variables |
|---|---:|---|
| Categorical | 13 | `status_of_existing_checking_account`, `credit_history`, `purpose`, `savings_account_or_bounds`, `present_employment_since`, `personal_status_and_sex`, `other_debtors_or_guarantors`, `property`, `other_installment_plans`, `housing`, `job`, `telephone`, `foreign_worker` |
| Cardinal | 3 | `duration_in_month`, `credit_amount`, `age_in_years` |
| Ordinal | 3 | `installment_rate_in_percentage_of_disposable_income`, `present_residence_since`, `number_of_existing_credits_at_this_bank` |
| Binary | 1 | `number_of_people_being_liable_to_provide_maintenance_for` |
| Identificator | 1 | `id` |
| Target | 1 | `good_credit_risk` |

**Information Value of raw features**

The IV of the original variables was calculated to identify which ones showed a more pronounced univariate association with the target. The table also presents the number of distinct values and the type assigned to each variable.

| Raw feature | Distinct values | Type | IV |
|---|---:|---|---:|
| `status_of_existing_checking_account` | 4 | Categorical | 0.6400 |
| `duration_in_month` | 30 | Cardinal | 0.2600 |
| `credit_history` | 5 | Categorical | 0.2500 |
| `savings_account_or_bounds` | 5 | Categorical | 0.2300 |
| `present_employment_since` | 5 | Categorical | 0.1400 |
| `property` | 4 | Categorical | 0.1400 |
| `purpose` | 10 | Categorical | 0.1300 |
| `other_installment_plans` | 3 | Categorical | 0.1200 |
| `housing` | 3 | Categorical | 0.1000 |
| `age_in_years` | 52 | Cardinal | 0.0930 |
| `credit_amount` | 658 | Cardinal | 0.0860 |
| `foreign_worker` | 2 | Categorical | 0.0770 |
| `personal_status_and_sex` | 4 | Categorical | 0.0390 |
| `installment_rate_in_percentage_of_disposable_income` | 4 | Ordinal | 0.0340 |
| `other_debtors_or_guarantors` | 3 | Categorical | 0.0270 |
| `job` | 4 | Categorical | 0.0230 |
| `number_of_existing_credits_at_this_bank` | 4 | Ordinal | 0.0035 |
| `telephone` | 2 | Categorical | 0.0029 |
| `present_residence_since` | 4 | Ordinal | 0.0018 |
| `number_of_people_being_liable_to_provide_maintenance_for` | 2 | Binary | 0.00017 |

The most notable values correspond to checking account status (IV = 0.64), credit duration (0.26), credit history (0.25), and savings (0.23). Signals also appear in employment tenure, property, and credit purpose. These results motivated a more detailed analysis of some categorical variables and the exploration of derived representations.

IV is a univariate measure: it helps prioritize variables to investigate, but does not prove causality or that a variable contributes incremental information when combined with others.

#### Dashboard: Financial Behavior & Credit History

![01 - FINANCIAL BEHAVIOR & CREDIT HISTORY](docs/metabase/images/01_FINANCIAL_BEHAVIOR_&_CREDIT_HISTORY.png)

This tab brings together the variables related to the applicant's credit history and financial situation. The charts show the number of applications for each category and its GCR.

**Credit History**

| Category | Count | GCR |
|---|---:|---:|
| Critical account / other credits existing | 205 | 18% |
| Existing credits paid back duly till now | 362 | 32% |
| Delay in paying off in the past | 67 | 33% |
| All credits at this bank paid back duly | 38 | 55% |
| No credits taken / all credits paid back duly | 28 | 57% |

Categories associated with more favorable track records show higher good credit risk rates. The difference between categories supports the exploratory relevance of credit history, which also showed a high IV in the raw analysis.

**Number of Existing Credits at This Bank**

| Existing credits | Count | GCR |
|---:|---:|---:|
| 1 | 439 | 31% |
| 2 | 243 | 28% |
| 3 | 15 | 33% |
| 4 | 3 | 33% |

Rates are relatively close across categories. However, this variable is considered alongside credit history, since their combination can represent profiles that are not distinguished when analyzing each variable separately. The categories with three and four credits have few records.

**Savings Account or Bounds**

| Category | Count | GCR |
|---|---:|---:|
| >= 1000 DM | 37 | 14% |
| Unknown / no savings account | 124 | 15% |
| 500 <= ... < 1000 DM | 41 | 17% |
| 100 <= ... < 500 DM | 81 | 32% |
| < 100 DM | 417 | 37% |

Differences are observed across savings levels, although the relationship does not follow a monotonic order. The `< 100 DM` category concentrates the largest number of applications, so its rate represents a considerable segment of the sample.

**Status of Existing Checking Account**

| Category | Count | GCR |
|---|---:|---:|
| No checking account | 276 | 12% |
| >= 200 DM / salary assignments at least 1 year | 44 | 27% |
| 0 <= ... < 200 DM | 188 | 39% |
| < 0 DM | 192 | 48% |

This variable shows one of the most pronounced separations between categories. The result is consistent with its raw IV of 0.64, the highest among the evaluated variables. The observed association is descriptive and should not be interpreted as causal.

#### Dashboard: Applicant Profile & Stability

![02 - APPLICANT PROFILE & STABILITY](docs/metabase/images/02_APPLICANT_PROFILE_&_STABILITY.png)

This tab explores personal, family, employment, and residential characteristics of applicants.

**Present Employment Since**

| Category | Count | GCR |
|---|---:|---:|
| 4 <= ... < 7 years | 113 | 20% |
| >= 7 years | 184 | 26% |
| 1 <= ... < 4 years | 246 | 28% |
| < 1 year | 120 | 43% |
| Unemployed | 37 | 46% |

Observed rates do not follow a monotonic relationship with employment tenure. Therefore, longer employment tenure is not assumed to necessarily imply a higher GCR.

**Housing × Residence Duration**

| Housing | Residence duration | Count | GCR |
|---|---|---:|---:|
| Own | Longer | 149 | 17% |
| Own | Shorter | 353 | 29% |
| For free | Shorter | 15 | 33% |
| Rent | Shorter | 55 | 38% |
| Rent | Longer | 68 | 43% |
| For free | Longer | 60 | 43% |

Combining housing and residence duration makes it possible to observe differences across profiles. This pattern motivated exploring a joint feature (`residence_housing_profile`) in feature engineering.

**Personal Status & Sex**

| Category | Count | GCR |
|---|---:|---:|
| Male single | 386 | 27% |
| Male married / widowed | 67 | 28% |
| Female divorced / separated / married | 209 | 35% |
| Male divorced / separated | 38 | 37% |

Differences are observed across categories, although sample sizes are not equal. The chart is interpreted descriptively and does not attribute causality to personal characteristics.

**Dependents × Personal Status / Sex**

| Dependents | Category | Count | GCR |
|---:|---|---:|---:|
| 1 | Female divorced / separated / married | 197 | 35% |
| 1 | Male divorced / separated | 35 | 40% |
| 1 | Male married / widowed | 67 | 28% |
| 1 | Male single | 290 | 26% |
| 2 | Female divorced / separated / married | 12 | 42% |
| 2 | Male divorced / separated | 3 | 0% |
| 2 | Male single | 96 | 30% |

Segmentation allows observing differences across family profiles. Categories with very few applications —for example, three observations— must be interpreted with special caution.

**Foreign Worker**

| Category | Count | GCR |
|---|---:|---:|
| No | 28 | 7.1% |
| Yes | 672 | 31% |

The difference between categories is visible, but there is a strong imbalance in its frequency. The `No` category contains only 28 applications, so its rate may be unstable.

**Other Debtors / Guarantors**

| Category | Count | GCR |
|---|---:|---:|
| Guarantor | 34 | 21% |
| None | 636 | 30% |
| Co-applicant | 30 | 43% |

Applications with a co-applicant show a higher GCR in this sample. However, both this category and guarantor have few records.

#### Dashboard: Credit Structure

![03 - CREDIT STRUCTURE & REPAYMENT](docs/metabase/images/03_CREDIT_STRUCTURE_&_REPAYMENT_CONDITIONS.png)

This tab brings together variables describing the quantitative conditions of the credit.

**Duration in Month**

| Duration (months) | Count | GCR |
|---:|---:|---:|
| 4 | 5 | 0% |
| 6 | 53 | 11% |
| 7 | 3 | 0% |
| 8 | 5 | 0% |
| 9 | 37 | 27% |
| 10 | 21 | 14% |
| 11 | 5 | 0% |
| 12 | 131 | 27% |
| 13 | 1 | 0% |
| 14 | 3 | 0% |
| 15 | 45 | 22% |
| 18 | 74 | 39% |
| 20 | 7 | 14% |
| 21 | 18 | 33% |
| 22 | 1 | 0% |
| 24 | 130 | 33% |
| 26 | 1 | 0% |
| 27 | 8 | 25% |
| 28 | 2 | 50% |
| 30 | 29 | 34% |
| 33 | 2 | 0% |
| 36 | 59 | 44% |
| 39 | 4 | 25% |
| 40 | 1 | 100% |
| 42 | 9 | 22% |
| 45 | 2 | 50% |
| 47 | 1 | 0% |
| 48 | 33 | 55% |
| 54 | 1 | 100% |
| 60 | 9 | 44% |

The bubble chart allows observing duration, GCR, and volume of applications jointly. Some durations show high rates, but with very few records; for example, 40 and 54 months have a single observation each. Conclusions should focus on patterns supported by groups with higher frequency.

**Installment Rate**

| Installment rate | Count | GCR |
|---:|---:|---:|
| 1 | 99 | 24% |
| 2 | 167 | 26% |
| 3 | 112 | 32% |
| 4 | 322 | 33% |

A moderate increase in GCR is observed across categories. This variable represents the proportion of disposable income committed to installments; its behavior is analyzed as a descriptive association.

#### Synthesis of exploratory analysis

The analysis made it possible to identify raw variables with notable univariate signal and categories with descriptive differences in GCR. In particular, credit history, checking account status, and savings showed relevant patterns. Interaction hypotheses also emerged, especially between credit history and existing credits, and between housing and residence duration.

These findings guided feature engineering. They do not constitute causal evidence nor are they sufficient to state that a variable improves the model: that contribution is tested later via cross-validation and feature ablation.

------------------------------------------------------------------------

## 7. Feature engineering and evaluation of created features

Observations from the EDA and the IV analysis of the original variables served as a starting point to formulate hypotheses for new representations.

Transformations are organized by version in `src/features/`. Version `v02` incorporates, among others, ordinal features and profiles derived from combinations of variables.

Some examples of explored hypotheses:

| Derived feature | Source variables | Explored hypothesis |
|---|---|---|
| `checking_account_ranked` | Checking account status | Represent the defined order for checking account categories. |
| `credit_history_credits_profile_ranked` | Credit history + existing credits | Combine history quality with the number of credits at the bank. |
| `savings_account_or_bounds_ranked` | Savings category | Represent savings categories using a defined ordinal encoding. |
| `duration_in_year` | Duration in months | Express duration on a more interpretable time scale. |
| `residence_housing_profile_ranked` | Housing + residence duration | Represent combined residential profiles. |
| `present_employment_since_ranked` | Employment tenure | Encode employment categories on a defined ordered scale. |
| `purpose_checking_profile_ranked` | Purpose + checking account status | Explore profiles combining loan purpose and account status. |
| `property_credit_profile_ranked` | Property + credit amount | Explore profiles combining declared assets and requested amount. |
| `maintenance_credit_profile_ranked` | Dependents + credit amount | Explore combining family obligations and requested amount. |
| `maintenance_family_profile_ranked` | Dependents + marital status/sex | Represent combined family profiles. |

Ordinal encodings represent order hypotheses defined for the problem. They should not be automatically interpreted as equal distances between categories.

### IV of created features

After building the new representations, IV was calculated again to study their individual association with the target.

| Created feature | IV |
|---|---:|
| `checking_account_ranked` | 0.64 |
| `credit_history_credits_profile_ranked` | 0.28 |
| `savings_account_or_bounds_ranked` | 0.23 |
| `duration_in_year` | 0.22 |
| `residence_housing_profile_ranked` | 0.17 |
| `present_employment_since_ranked` | 0.14 |
| `credit_amount_ranked` | 0.12 |
| `credit_amount` | 0.10 |
| `foreign_worker_is_yes` | 0.08 |
| `personal_status_and_sex_ranked` | 0.04 |
| `installment_rate_in_percentage_of_disposable_income` | 0.03 |
| `other_debtors_or_guarantors_ranked` | 0.01 |

#### Comparison and interpretation

The comparison between raw IV results and those of created features helped evaluate the initial hypotheses:

- `checking_account_ranked` preserves a high univariate signal, consistent with the IV of the original variable.
- `credit_history_credits_profile_ranked` shows an IV of 0.28, higher than the raw IV of `credit_history` (0.25). It is a favorable exploratory signal for the combination with existing credits.
- `residence_housing_profile_ranked` shows an IV of 0.17, whereas `present_residence_since` on its own had an IV of 0.0018. This supports investigating the combined representation with housing, although the comparison alone does not constitute proof of predictive improvement.
- `duration_in_year` maintains a relevant univariate signal (IV = 0.22), close to that observed for `duration_in_month` (IV = 0.26).
- Some variables with low raw IV were kept as candidates to explore their contribution in combination with other variables.

IV comparison must be interpreted carefully: variables can have different cardinality, groupings, and encodings. IV serves to prioritize hypotheses; incremental utility evaluation is carried out through cross-validation and feature ablation.

### Multicollinearity: VIF

The Variance Inflation Factor (VIF) was calculated to check linear multicollinearity among the features in the evaluated set.

| Feature | VIF | Evaluation |
|---|---:|---|
| `credit_history_ranked` | 1.25 | Low (< 5) |
| `number_of_existing_credits_at_this_bank_eq1` | 1.20 | Low (< 5) |
| `checking_account_ranked` | 1.15 | Low (< 5) |
| `savings_account_or_bounds_ranked` | 1.10 | Low (< 5) |
| `duration_in_year` | 1.09 | Low (< 5) |
| `maintenance_family_profile_ranked` | 1.08 | Low (< 5) |
| `present_employment_since_ranked` | 1.07 | Low (< 5) |
| `installment_rate_in_percentage_of_disposable_income` | 1.06 | Low (< 5) |
| `foreign_worker_is_yes` | 1.06 | Low (< 5) |
| `residence_housing_profile_ranked` | 1.06 | Low (< 5) |
| `other_debtors_or_guarantors_ranked` | 1.05 | Low (< 5) |

The observed values are low and do not indicate concerning linear multicollinearity within the evaluated set. This does not imply that variables are statistically independent nor does it rule out non-linear redundancies. The table corresponds to the set of features used in that analysis and not necessarily the same set as the IV table.

------------------------------------------------------------------------

## 8. Modeling

Base estimators and preprocessors are located in `src/modeling/`.
Specific configurations are organized inside `models/`.

The developed models use Logistic Regression as the main estimator,
with different feature sets and preprocessing strategies.

Evaluated strategies:

-   `standard_scaler`: standard scaling of variables.
-   `typed_preprocessor`: differentiated preprocessing according to
    variable type.

Models are registered in `models/registry.py`, allowing them to be
selected by identifier when running experiments.

------------------------------------------------------------------------

## 9. Cross-validation

Cross-validation is executed via:

``` bash
python -m scripts.run_cross_validation
```

Experimental logic is located in `src/experiments/cross_validation.py`
and uses `ds_lib_v2` to generate splits, train models, and analyze
results.

### Reference configuration

  Parameter         Value
  ----------------- ------------------------
  Validation type   Stratified Monte Carlo
  Number of folds   30
  Test fraction     30%
  Seed              123
  Primary metric    F0.5

Stratification allows keeping the class proportion of the target
approximately constant across training and evaluation sets. With
approximately 700 observations, each fold uses around 210 observations
for evaluation.

### Analyzed metrics

-   F0.5 Score.
-   Precision.
-   Recall.
-   PR-AUC.
-   ROC-AUC.

Metric behavior across different classification thresholds is also
studied.

### Generated artifacts

Each experiment is stored in a separate directory:

``` text
results/cross_validation/
└── exp_<experiment_id>/
    ├── config.json
    ├── cv_results.parquet
    ├── cv_splits.parquet
    ├── metrics/
    │   ├── fold_metrics_test.parquet
    │   ├── fold_metrics_train.parquet
    │   ├── fold_metrics_gap.parquet
    │   ├── summary_metrics_test.parquet
    │   ├── summary_metrics_train.parquet
    │   └── threshold_sweep_oof.parquet
    ├── models/
    └── plots/
```

Results allow analyzing average performance, variability across folds,
and the difference between training and evaluation.

------------------------------------------------------------------------

## 10. Feature importance and ablation

Feature importance analysis is executed via:

``` bash
python -m scripts.run_ablation_importance --help
```

Example:

``` bash
python -m scripts.run_ablation_importance \
    --model logistic_regression__all_ftrs__v02 \
    --dataset train_v02
```

The logic is located in `src/experiments/ablation_importance.py`.

The drop-column procedure consists of:

1.  Train and evaluate a model with the full set of features.
2.  Drop one feature.
3.  Retrain and re-evaluate the model.
4.  Compare performance against the baseline model.
5.  Identify the variables whose removal causes a greater loss of
    performance.

The reference metric used for the analysis is PR-AUC.

Results are stored in `results/ablation_importance/`. This analysis
allows identifying relevant variables and building more compact subsets,
which are subsequently evaluated through new cross-validation
experiments.

------------------------------------------------------------------------

## 11. Final models and results

After feature engineering, feature selection, and cross-validation
experiments, two Logistic Regression models were selected as components
of the final solution. A prediction combination strategy using logical
union (`OR`) was also evaluated.

### 11.1. Logistic Regression V2 --- Selected Features

![Metrics by threshold - LR Selected Features](results/cross_validation/exp_20261209_202209_0025/plots/logistic_regression__ablt_selected_ftrs__v02/metrics_vs_threshold.png)

| Parameter | Value |
|---|---|
| Model | Logistic Regression |
| Feature version | V02 |
| Number of features | 11 |
| Preprocessing | StandardScaler |
| Threshold | 0.50 |

Cross-validation metrics:

| Metric | Result |
|---|---:|
| F0.5 | 0.6101 |
| PR-AUC | 0.6547 |
| Precision | 0.6998 |
| Recall | 0.4138 |

Artifact:

``` text
artifacts/models/
└── logistic_regression__ablt_selected_ftrs__v02__thr050.joblib
```

Submission:

``` text
submissions/
└── logistic_regression__ablt_selected_ftrs__v02__thr050__submission.csv
```

### 11.2. Logistic Regression V2 --- Typed Selected Features

| Parameter | Value |
|---|---|
| Model | Logistic Regression |
| Feature version | V02 |
| Number of features | 11 |
| Preprocessing | Typed Preprocessor |
| Threshold | 0.53 |

Cross-validation metrics:

![Metrics by threshold - LR Typed Selected Features](results/cross_validation/exp_20261209_202209_0025/plots/logistic_regression__ablt_selected_typed_ftrs__v02/metrics_vs_threshold.png)

| Metric | Result |
|---|---:|
| F0.5 | 0.6080 |
| PR-AUC | 0.6578 |
| Precision | 0.6686 |
| Recall | 0.4524 |

Artifact:

``` text
artifacts/models/
└── logistic_regression__ablt_selected_typed_ftrs__v02__thr053.joblib
```

Submission:

``` text
submissions/
└── logistic_regression__ablt_selected_typed_ftrs__v02__thr053__submission.csv
```

### 11.3. OR combination

A strategy combining both models was explored. The OR rule considers an
observation positive when at least one of the two models predicts a good
credit risk:

$$\hat{y}_{\mathrm{OR}} = \hat{y}_{\mathrm{LR}} \lor \hat{y}_{\mathrm{Typed}}$$

Models keep their respective thresholds:

-   Logistic Regression V2: `0.50`.
-   Logistic Regression V2 Typed: `0.53`.

The combination aims to leverage the positive predictions of both
models.

![Prediction overlap between the two models](results/cross_validation/exp_20261209_202209_0025/plots/venn__logistic_regression__ablt_selected_ftrs__v02__vs__logistic_regression__ablt_selected_typed_ftrs__v02.png)

The distribution of decisions is as follows:

| Region | Approval rule | Records | Shown value |
|---|---|---:|---:|
| Intersection | Both models approve | 1,085 | 0.70 |
| Selected Features Only | Only LR Selected Features approves | 284 | 0.49 |
| Typed Selected Features Only | Only LR Typed Selected Features approves | 40 | 0.55 |
| None | Neither model approves | 4,891 | 0.20 |

Most approvals coincide between both models (1,085 records). There are
also 284 records approved solely by the Selected Features model and 40
approved solely by the Typed model. This difference shows that, although
both models have similar configurations and validation results, their
decisions are not identical.

**Note:** the 6,300 records were obtained by combining observations
across all cross-validation folds. Therefore, this visualization
summarizes pooled predictions across folds and should not be
interpreted as the number of unique applications in the original
dataset.

Submission:

``` text
submissions/combos/
└── logistic_regression__ablt_selected_ftrs_OR_typed_ftrs__v02__thr050_thr053__submission.csv
```

The OR combination is, so far, the best solution developed in the
project, reaching **Top 2 according to the Private Score** of the
competition.

### 11.4. Results comparison

| Model | Features | Preprocessing | Threshold | F0.5 CV | PR-AUC CV | Kaggle Public | Kaggle Private |
|---|---:|---|---:|---:|---:|---:|---:|
| LR V2 Selected | 11 | StandardScaler | 0.50 | 0.6101 | 0.6547 | 0.60606 | **0.64777** |
| LR V2 Typed | 11 | Typed | 0.53 | 0.6080 | 0.6578 | 0.60439 | **0.63876** |
| LR V2 OR Typed | 11 + 11 | - | 0.50 / 0.53 | - | - | 0.61306 | **0.68441** |

Cross-validation results and Kaggle results represent different
evaluations and must be interpreted separately.

------------------------------------------------------------------------

## 12. Submission generation

Serialized final models are located in `artifacts/models/`. Prediction
generation is performed via `scripts/generate_submission.py`.

Check available arguments:

``` bash
python -m scripts.generate_submission --help
```

The format required by Kaggle is:

``` csv
id,good_credit_risk
```

Predictions must be generated using the selected model and the
threshold defined in its configuration.

Individual submissions are stored in `submissions/` and prediction
combinations in `submissions/combos/`.

------------------------------------------------------------------------

## 13. Experiment tracking and traceability

Experiments are organized in separate directories inside
`results/cross_validation/`.

Each run retains information about:

-   Experiment configuration.
-   Evaluated models.
-   Validation splits.
-   OOF predictions.
-   Training and evaluation metrics.
-   Differences between training and evaluation.
-   Threshold sweeps.
-   Trained models per fold.
-   Analysis plots.

The file `results/cross_validation/experiments_registry.csv` allows
maintaining a centralized log of runs.

### Future integration with MLflow

Integrating MLflow is planned to centralize experiment tracking and
facilitate model comparison. The integration will allow logging
parameters, metrics, thresholds, feature ablation experiments, models,
and artifacts.

------------------------------------------------------------------------

## 14. Methodological considerations

To maintain reproducibility and reduce the risk of data leakage:

-   Transformations that learn parameters from data must be fit only on
    the training observations of each fold.
-   Feature selection must be performed without using information from
    the final test set.
-   Models must be compared using the same splits when seeking to
    attribute performance differences to changes in their
    configurations.
-   Threshold analysis must be performed on validation data.
-   Average metrics must be interpreted together with their variability
    across folds.
-   Kaggle results must be considered an external evaluation and not a
    substitute for cross-validation.
-   IV and GCR analyses are exploratory and should not be interpreted as
    causal evidence.

The goal is to maintain a controlled, reproducible, and easy-to-maintain
experimentation process.

------------------------------------------------------------------------

## 15. Next steps

-   Incorporate final images exported from Metabase.
-   Document new feature engineering hypotheses.
-   Integrate MLflow for experiment tracking and comparison.
-   Deepen analysis of prediction stability and threshold selection.
-   Evaluate new model combination strategies.
-   Automatizar la generación y validación de submissions.

------------------------------------------------------------------------

## Author

**Kevin Juan Roman**

Project developed for the **I2A2 Peru - Bank Credit Risk Evaluation**
Kaggle competition.