# ICU Sepsis Prediction with XGBoost & Explainable AI (SHAP)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Scikit-Learn](https://img.shields.io/badge/Validation-Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)

## Project Overview

Sepsis is a life-threatening medical emergency in Intensive Care Units (ICUs) where early detection is critical for patient survival. This project presents an **end-to-end, leakage-free machine learning pipeline** using **XGBoost** to predict ICU sepsis from longitudinal Electronic Health Record (EHR) data in the **PhysioNet 2019** dataset (27,186 patients).

Designed with both **clinical rigor** and **machine learning best practices**, the workflow addresses real-world healthcare data challenges—including high missingness in laboratory tests, physiologically impossible data entry errors, longitudinal-to-tabular feature aggregation, severe class imbalance, and model interpretability via SHAP.

---

## Key Highlights

* **Domain-Informed Data Cleaning:** Automated boxplot profiling across all clinical features to identify and filter physiologically impossible measurements (e.g., `FiO2` outside `[0, 1]`, `HCO3 == 0`, `BaseExcess > 50`).
* **Temporal Feature Engineering:** Subsetting to the clinically critical first 48 hours of ICU admission and aggregating longitudinal records into a patient-level dataset (`27,185 × 40`).
* **Leakage-Free Imbalanced Learning:** Leveraged XGBoost's native sparsity-aware split finding and cost-sensitive learning (`scale_pos_weight = 20`) instead of external imputation or SMOTE to prevent data leakage and synthetic-data overfitting.
* **Clinical Threshold Optimization:** Benchmarked 5-fold CV `RandomizedSearchCV` against stepwise `GridSearchCV` using **Average Precision (PR-AUC)**, then tuned out-of-fold decision thresholds to maximize the **F2 score** (prioritizing recall).
* **Validated Explainability (XAI):** Confirmed clinically coherent global and patient-level SHAP explanations and verified their stability across **5 bootstrap-resampled test sets**.

---

## Dataset & Problem Characteristics

* **Source:** PhysioNet / Computing in Cardiology Challenge 2019 (longitudinal ICU EHR records over 24–48 hours).
* **Cohort Size:** 27,186 patients initially; 27,185 retained after 48-hour temporal filtering (excluding 1 patient, `p010482`, with no pre-48-hour records).
* **Class Imbalance:** Severe minority-class imbalance—**92.7%** sepsis-negative (25,197) vs. **7.32%** sepsis-positive (1,989) in raw cohort profiling, yielding a **1:20.7** (`y=1 : y=0`) ratio in the final patient-level modeling table.
* **Missingness Pattern:** Missing values were heavily concentrated in laboratory measurements compared to routine vital signs, reflecting real-world clinical recording practices.

---

## Methodology & Pipeline

### 1. Exploratory Data Analysis & Physiological Cleaning
* Profiled missingness and feature distributions across sepsis-positive and sepsis-negative cohorts using custom automated boxplot loops.
* Replaced physiologically impossible values caused by manual entry errors with `NaN` rather than dropping patients:
  * `FiO2` outside `[0, 1]` (e.g., `-50`, `10`)
  * `HCO3` equal to `0`
  * `BaseExcess` greater than `50` (e.g., `100`)

### 2. Temporal Subsetting & Feature Engineering
* Restricted records to the **first 48 hours of ICU admission**, aligning with clinical literature showing diminishing predictive utility beyond 48 hours.
* Aggregated longitudinal time-series data into a tabular patient-level dataset (`27,185 × 40`):
  * **Time-varying variables:** Computed the difference between the first and last recorded values (assigning `NaN` rather than `0` when only a single measurement existed).
  * **Subject-varying variables:** Extracted the maximum value across records.
  * **Target (`SepsisLabel`):** Aggregated into a binary indicator reflecting whether sepsis occurred at any point during the window.

### 3. Preprocessing Strategy (Native XGBoost Design)
To prevent data leakage, reduce computational overhead, and avoid overfitting to synthetic samples, this pipeline deliberately avoided external scaling (`StandardScaler`), imputation (`KNNImputer`), and oversampling (`SMOTE`), relying instead on XGBoost's native strengths:
* **Rank-based tree splits** (invariant to monotonic feature scaling).
* **Sparsity-aware split finding** (learns optimal default directions for missing values, preserving informative clinical missingness).
* **Cost-sensitive learning** (`scale_pos_weight = 20`) to penalize missed sepsis cases.

### 4. Validation, Hyperparameter Tuning & Thresholding
* **Hold-Out Split:** Applied a stratified 80:20 train-test split on `SepsisLabel`, locking away the 20% test set for final evaluation.
* **Hyperparameter Optimization:** Tuned 7 parameters (`learning_rate`, `n_estimators`, `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`) using 5-fold stratified cross-validation optimizing **Average Precision (PR-AUC)**.
  * `RandomizedSearchCV` (`n_iter = 60`) achieved nearly identical validation performance to stepwise `GridSearchCV` (**0.483** vs. **0.485** Average Precision) while tuning interacting parameters simultaneously and more efficiently.
* **Clinical Cut-Off Tuning:** Derived the optimal probability threshold (**0.5744**) from out-of-fold predictions (`cross_val_predict`) to maximize the **F2 score**, prioritizing recall to minimize missed sepsis diagnoses.

---

## Hold-Out Test Set Results

Evaluated on the locked 20% hold-out test set using the F2-optimized threshold (`0.5744`):

| Metric | Score |
| :--- | :---: |
| **ROC AUC** | **0.850** |
| **Recall (Sensitivity)** | **0.562** |
| **Precision (PPV)** | **0.329** |
| **F1 Score** | **0.415** |
| **Accuracy** | **0.927** |

**Confusion Matrix Breakdown:**
* **True Negatives (TN):** 4,898
* **False Positives (FP):** 288
* **False Negatives (FN):** 110
* **True Positives (TP):** 141

> **Clinical Critique:** While the model achieves strong overall discrimination (`ROC AUC = 0.850`), severe class imbalance still constrains minority-class precision and recall. In a clinical setting, this highlights the inherent trade-off between catching life-threatening sepsis cases (reducing false negatives) and managing alarm fatigue (controlling false positives).

---

## Explainability (SHAP) & Robustness

To ensure the model's predictions are clinically trustworthy rather than a black box:
* **Global Interpretability:** SHAP summary plots confirmed clinically coherent predictors, including `ICULOS` (shorter stays linked to positive predictions), `FiO2`, and elevated laboratory markers (`Lactate`, `WBC`, `Creatinine`).
* **Local Interpretability:** SHAP waterfall plots were generated to explain individual patient-level risk predictions.
* **Bootstrap Stability Check:** Global SHAP rankings were regenerated across **5 bootstrap-resampled test sets** (`sklearn.utils.resample`), confirming consistent feature importance rankings and directional effects.

---

## Tech Stack

* **Data Processing:** `Python`, `pandas`, `numpy`
* **Modeling & Optimization:** `XGBoost`, `scikit-learn` (`StratifiedKFold`, `RandomizedSearchCV`, `GridSearchCV`, `cross_val_predict`, `resample`), `scipy.stats`
* **Visualization & XAI:** `matplotlib`, `seaborn`, `shap`

---

## Future Work

* **Temporal Modeling:** Explore sequence models (e.g., LSTMs, Temporal Convolutional Networks, or Transformers) to capture fine-grained hourly trajectories rather than 48-hour summary aggregations.
* **Calibration:** Apply post-hoc probability calibration (e.g., Platt scaling or isotonic regression) to improve the clinical interpretability of predicted sepsis risk scores.
* **External Validation:** Evaluate model generalizability across external ICU cohorts (e.g., MIMIC-IV) to assess robustness against institutional shift.
