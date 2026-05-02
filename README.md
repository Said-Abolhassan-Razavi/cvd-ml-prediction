# Cardiovascular Disease Prediction using Machine Learning

**Author:** Said Abolhassan Razavi  
**Dataset:** [Cardiovascular Disease Dataset - Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data)

---

## Overview

Cardiovascular diseases (CVDs) are the leading cause of death globally, responsible for approximately **17.9 million deaths per year** (WHO, 2021). Early identification of at-risk individuals enables timely preventive interventions and significantly improves patient outcomes.

This project develops a complete, end-to-end machine learning pipeline to predict CVD presence from non-invasive clinical measurements and lifestyle indicators. The pipeline covers exploratory data analysis, clinically motivated feature engineering, model training, rigorous hyperparameter tuning, and model persistence.

---

## Results

Best model performance on a held-out test set (20% of data):

| Metric | Score |
|--------|-------|
| Accuracy | ~73-75% |
| Recall | ~69-72% |
| F1-Score | ~72-74% |
| ROC-AUC | ~80-82% |

> Best model: **XGBoost** (ROC-AUC = 0.7993, 5-fold CV AUC = 0.800 +/- 0.003). Results require XGBoost to be installed; without it, Gradient Boosting achieves comparable performance.

---

## Dataset

The [Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data) contains **70,000 patient records** with 11 features:

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Objective | Age in days (converted to years in pipeline) |
| `gender` | Objective | 1 = female, 2 = male |
| `height` | Objective | Height in cm (converted to metres in pipeline) |
| `weight` | Objective | Weight in kg |
| `ap_hi` | Examination | Systolic blood pressure (mmHg) |
| `ap_lo` | Examination | Diastolic blood pressure (mmHg) |
| `cholesterol` | Examination | 1: normal, 2: above normal, 3: well above normal |
| `gluc` | Examination | 1: normal, 2: above normal, 3: well above normal |
| `smoke` | Subjective | Binary: smokes or not |
| `alco` | Subjective | Binary: drinks alcohol or not |
| `active` | Subjective | Binary: physically active or not |
| `cardio` | **Target** | 0 = no CVD, 1 = CVD present |

---

## Project Workflow

```
Raw Data (70,000 records)
        |
        v
  Data Cleaning
  +- Remove impossible blood pressure values (negative / inverted)
  +- Trim extreme outliers (1% each tail for ap_hi / ap_lo)
  +- Remove unrealistic height / weight values
        |
        v
  Feature Engineering
  +- BMI = weight / height^2  (height already in metres)
  +- Pulse Pressure = ap_hi - ap_lo
  +- Mean Arterial Pressure = (ap_hi + 2 * ap_lo) / 3
  +- BMI Category (WHO: Underweight / Normal / Overweight / Obese)
  +- Hypertension Stage (ACC/AHA 2017: Normal / Elevated / Stage 1 / Stage 2)
  +- Age Group (ordinal: <40 / 40-49 / 50-59 / 60+)
        |
        v
  Stratified 80/20 Train-Test Split  (random_state=42)
        |
        v
  sklearn Pipeline(StandardScaler -> Classifier)
  +- Logistic Regression
  +- Random Forest
  +- Gradient Boosting
  +- XGBoost  (optional)
  +- K-Nearest Neighbours
        |
        v
  GridSearchCV (StratifiedKFold=5, scoring=roc_auc)
        |
        v
  Evaluation
  +- Accuracy, Recall, F1-Score, ROC-AUC
  +- Confusion matrices
  +- ROC curves
  +- Precision-Recall curves
  +- 5-fold cross-validation with 95% confidence intervals
  +- Feature importance analysis
        |
        v
  Model Persistence (joblib)
```

---

## Feature Engineering Details

All six engineered features are derived from clinical domain knowledge:

| Feature | Formula | Clinical Significance |
|---------|---------|----------------------|
| `bmi` | weight (kg) / height^2 (m^2) | Obesity is a major independent CVD risk factor |
| `pulse_pressure` | ap_hi - ap_lo | Elevated PP (>60 mmHg) indicates arterial stiffness |
| `map` | (ap_hi + 2 * ap_lo) / 3 | Mean perfusion pressure; better BP summary than either reading alone |
| `bmi_category` | WHO classification (0-3) | Categorical risk stratification |
| `hypertension_stage` | ACC/AHA 2017 (0-3) | Standardised, clinically validated BP risk category |
| `age_group` | Decade bins (0-3) | Captures non-linear age-CVD relationship |

---

## Models

| Model | Type | Notes |
|-------|------|-------|
| Logistic Regression | Linear | Interpretable baseline; well-calibrated probabilities |
| Random Forest | Ensemble (bagging) | Robust; provides feature importance |
| Gradient Boosting | Ensemble (boosting) | Strong performance with proper tuning |
| XGBoost | Ensemble (boosting) | Best performance; requires `pip install xgboost` |
| K-Nearest Neighbours | Instance-based | Included for comparison |

---

## Repository Structure

```
cardiovascular-disease-prediction/
+-- cardiovascular_disease_prediction.ipynb   # Full pipeline notebook
+-- extract_figures.py                        # Helper: extract figures from notebook outputs
+-- requirements.txt                          # Python dependencies with versions
+-- README.md                                 # This file
+-- .gitignore
+-- figures/                                  # Auto-generated on notebook run (not committed)
+-- models/                                   # Saved models (auto-generated, not committed)
```

> **Note:** The dataset is not included in this repository. It is downloaded automatically via `kagglehub` when the notebook is run (see Setup below).

---

## Setup & Installation

### Prerequisites

- Python 3.10-3.12
- A [Kaggle account](https://www.kaggle.com/) with an API key configured

### Kaggle API setup (required for automatic dataset download)

```bash
# Install Kaggle CLI
pip install kaggle

# Place your kaggle.json in ~/.kaggle/
# (Download from: https://www.kaggle.com/settings -> API -> Create New Token)
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

```bash
jupyter notebook cardiovascular_disease_prediction.ipynb
```

Or open directly in VS Code / JupyterLab.

> **Tip:** Run all cells sequentially. The hyperparameter tuning section may take **20-40 minutes** on a standard laptop. All stages use `n_jobs=-1` for multi-core parallelism.

---

## Key Findings

1. **Blood pressure features dominate predictions.** `ap_hi`, `ap_lo`, `hypertension_stage`, and `map` are consistently the top predictors across all models, consistent with the well-established role of hypertension as a primary CVD risk factor.

2. **Gradient-boosted ensembles outperform simpler models.** XGBoost and Gradient Boosting achieve the highest ROC-AUC when properly tuned with a leak-free pipeline.

3. **Engineered features add meaningful signal.** `hypertension_stage` (ACC/AHA 2017) and `map` provide clinically interpretable signal beyond the raw BP readings.

4. **PCA reduces performance.** Removing low-variance components degrades results, confirming that all engineered features contribute discriminative information.

5. **Reported 83% accuracy on Kaggle is misleading.** Results of that magnitude from this dataset typically involve data leakage (scaling or feature engineering before train/test split). Our ~75% accuracy under rigorously leak-free conditions is consistent with the published literature.

---

## Limitations

- No temporal data: CVD onset time and disease progression cannot be modelled
- Binary target loses information about CVD type or severity
- Lifestyle features (smoking, alcohol) show unexpectedly weak correlation, likely due to self-reporting bias in the original survey
- Models should be periodically retrained as patient population distributions shift

---

## Comparison with Related Work

| Approach | Best Model | Accuracy | ROC-AUC | Notes |
|----------|-----------|----------|---------|-------|
| **This project** | XGBoost / Gradient Boosting | ~73-75% | ~80-82% | Leak-free; fixed BMI; corrected hypertension staging; 6 engineered features |
| Abdelalem (Kaggle) | Decision Tree depth=7 | ~83% | N/A | Likely data leakage |
| Vbmokin (Kaggle) | Voting Classifier | ~73% | N/A | 20-model ensemble |
| Detrano et al. (literature) | Logistic Regression | ~77% | ~85% | Different dataset (Cleveland, 303 patients) |

---

## Tools & Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.10+ | Core language |
| NumPy | >=1.26 | Numerical computing |
| Pandas | >=2.0 | Data manipulation |
| Scikit-learn | >=1.3 | ML models, pipelines, metrics |
| XGBoost | >=2.0 | Gradient boosting (optional) |
| Matplotlib | >=3.8 | Visualisation |
| Seaborn | >=0.13 | Statistical visualisation |
| Joblib | >=1.3 | Model persistence |
| KaggleHub | >=0.2 | Dataset download |

---

## Conclusions

This project demonstrates a rigorous, end-to-end machine learning pipeline for cardiovascular disease prediction under leak-free conditions.

**XGBoost** achieved the best performance with **ROC-AUC = 0.799** and **accuracy = 73.6%** on the held-out test set, confirmed by 5-fold cross-validation (AUC = 0.800 +/- 0.003). These results are consistent with the published literature and significantly more reliable than the inflated ~83% figures commonly reported on Kaggle, which typically arise from data leakage.

Key conclusions:

- **Hypertension is the strongest predictor.** `ap_hi`, `ap_lo`, `hypertension_stage`, and `map` dominate feature importance across all models, in line with well-established clinical evidence.
- **Feature engineering matters.** The six clinically motivated engineered features (BMI, pulse pressure, MAP, BMI category, hypertension stage, age group) meaningfully improve predictive performance beyond raw inputs.
- **Leak-free pipelines are essential.** All preprocessing is performed inside `sklearn.Pipeline`, ensuring the scaler is fitted only on training data. This is the main reason our results are lower but more trustworthy than many published Kaggle notebooks.
- **Gradient-boosted ensembles outperform linear and instance-based models** when hyperparameters are properly tuned via GridSearchCV.
- **PCA degrades performance**, confirming that all engineered features carry discriminative information and dimensionality reduction is not beneficial here.

This model is suitable as a **population-level screening tool** to flag patients warranting further clinical assessment. It does not replace medical diagnosis. Future improvements could include threshold optimisation using a clinical cost matrix, SHAP-based explainability, and validation on external datasets.

---

## License

This project is for academic and educational purposes.  
Dataset: [Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data) by Svetlana Ulianova, licensed under CC BY 4.0.
