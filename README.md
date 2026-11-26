# Exoplanet Classification with NASA Kepler Data

**An end-to-end Machine Learning project for distinguishing confirmed exoplanets from false-positive signals and prioritizing promising candidates.**

<p align="center">
  <img src="assets/figures/06_kepler_telescope.png" alt="Kepler telescope and exoplanet observation" width="850"/>
</p>

<p align="center">
  <strong>Master 2 Data Science — ISIMA Mahdia</strong><br/>
  Python · Pandas · Scikit-learn · Machine Learning · Streamlit
</p>

---
## Live Application

**Try it online:** https://kepler-exoplanet-classification.streamlit.app/


The application is hosted on Streamlit Community Cloud and is available at any time. It runs directly from this repository.

---
## 1. Project Overview

The Kepler space telescope observed hundreds of thousands of stars to detect exoplanets through the transit method.

When a planet passes in front of its host star, it causes a small, periodic decrease in the star's brightness. However, not every detected signal corresponds to a real planet. Some signals are caused by eclipsing binary stars, instrumental effects, or other astronomical phenomena.

The objective of this project is to develop a supervised Machine Learning pipeline capable of distinguishing:

- **CONFIRMED:** signals corresponding to confirmed exoplanets.
- **FALSE POSITIVE:** signals that resemble planetary transits but are not considered planets.

The project also applies the trained model to the `CANDIDATE` population to identify signals that deserve further scientific investigation.

The goal is not to automatically discover or confirm planets, but to provide a decision-support tool for prioritizing astronomical follow-up observations.

## 2. Dataset

The dataset comes from the NASA Exoplanet Archive, using the **Cumulative KOI (Kepler Objects of Interest)** table.

| Description | Value |
|---|---:|
| Initial observations | 9,564 |
| Initial features | 141 |
| Confirmed planets | 2,748 |
| False positives | 4,839 |
| Candidates | 1,977 |
| Features after preprocessing | 51 |

### Target distribution

The original dataset contains three categories:

| Class | Number | Percentage |
|---|---:|---:|
| FALSE POSITIVE | 4,839 | 50.60% |
| CONFIRMED | 2,748 | 28.73% |
| CANDIDATE | 1,977 | 20.67% |

The supervised classification task uses only `CONFIRMED` and `FALSE POSITIVE`.

The 1,977 candidates are kept separate and are evaluated later using the trained model. They are not treated as confirmed planets or false positives during training.

## 3. Data Cleaning and Leakage Prevention

Data preparation is an essential part of this project.

The original dataset contains variables that must not be used because they reveal information related to the final NASA classification.

The preprocessing pipeline includes:

1. Removing target-related and leakage-prone columns.
2. Removing identifiers that do not provide useful predictive information.
3. Removing uncertainty columns.
4. Removing fully empty columns.
5. Removing text and constant columns.
6. Handling missing values using median imputation.

### Dataset transformation

| Processing stage | Observations | Features |
|---|---:|---:|
| Initial dataset | 9,564 | 141 |
| After leakage and identifier removal | 9,564 | 127 |
| After selecting labeled observations | 7,587 | 127 |
| After removing uncertainty and empty columns | 7,587 | 64 |
| Final dataset | 7,587 | 51 |

### Missing values

120 of the original 141 columns contain at least one missing value.

A missing value (`NaN`) does not mean zero. It means that a measurement is unavailable.

Fully empty columns are removed, while partially missing numerical features are handled using:

`SimpleImputer(strategy="median")`

Median imputation is included in the preprocessing pipeline to avoid calculating imputation values using information from the test set.

## 4. Experimental Protocol

The labeled dataset is divided into:

| Subset | Observations |
|---|---:|
| Training set (80%) | 6,069 |
| Test set (20%) | 1,518 |

A stratified split is used to preserve the class distribution.

Model selection is performed using **5-fold stratified cross-validation** on the training set.

The random seed is fixed at 42 to make the experiments reproducible.

The independent test set is reserved for the final evaluation.

## 5. Baseline Model Comparison

Four baseline configurations are compared:

- Dummy Classifier
- Logistic Regression
- Random Forest
- Gradient Boosting (`HistGradientBoostingClassifier`)

### Cross-validation results

| Model | Mean F1-score | F1 standard deviation |
|---|---:|---:|
| Dummy Classifier | 0.000 | — |
| Logistic Regression | 0.909 | 0.007 |
| Random Forest | 0.959 | 0.003 |
| Gradient Boosting | **0.966** | 0.006 |

Gradient Boosting obtains the highest mean F1-score and is selected as the reference model for subsequent experiments.

The Dummy Classifier provides a baseline showing that a naive prediction strategy cannot properly identify the positive class.

## 6. Model Improvement Experiments

Three main improvement strategies are investigated.

### 6.1 Principal Component Analysis (PCA)

PCA is tested to determine whether reducing the dimensionality of the dataset can preserve or improve classification performance.

The initial dataset contains 51 features.

- 22 principal components retain approximately 90% of the variance.
- 27 principal components retain approximately 95% of the variance.

<p align="center">
  <img src="assets/figures/01_pca_explained_variance.png" alt="PCA cumulative explained variance" width="800"/>
</p>

**Figure 1 — Cumulative explained variance retained by PCA.**

However, PCA reduces classification performance:

| Model | Without PCA | With PCA (95%) |
|---|---:|---:|
| Logistic Regression | 0.909 | 0.892 |
| Random Forest | 0.959 | 0.878 |
| Gradient Boosting | 0.966 | 0.891 |

**Decision:** PCA is not retained in the final model because it decreases predictive performance.

### 6.2 Hyperparameter Optimization

Eight combinations of hyperparameters are tested using randomized search.

The best tuned F1-score is approximately 0.9679.

The improvement over the default configuration is approximately 0.002, which is smaller than the variability observed across cross-validation folds.

**Decision:** the default Gradient Boosting configuration is retained because the measured improvement does not justify the additional complexity.

### 6.3 Probability Calibration

A classifier can rank observations correctly while producing probabilities that do not accurately represent the real likelihood of an event.

Calibration is therefore investigated to improve the reliability of predicted probabilities.

Two methods are compared:

- Sigmoid calibration (Platt scaling).
- Isotonic calibration.

The sigmoid method is selected based on the cross-validation Brier score:

| Calibration method | CV Brier score |
|---|---:|
| Sigmoid | **0.0184** |
| Isotonic | 0.0186 |

A lower Brier score indicates better probabilistic predictions.

<p align="center">
  <img src="assets/figures/02_calibration_reliability.png" alt="Probability calibration reliability diagram" width="800"/>
</p>

**Figure 2 — Reliability diagram comparing raw and calibrated probabilities.**

The calibrated Gradient Boosting model improves the test-set probability metrics:

| Metric | Raw Gradient Boosting | Calibrated Gradient Boosting |
|---|---:|---:|
| Brier score | 0.0159 | **0.0155** |
| Log loss | 0.0679 | **0.0641** |

The sigmoid-calibrated model is retained for the final decision experiments.

## 7. Cost-Sensitive Decision Threshold

By default, a signal is classified as a confirmed planet when its predicted probability reaches 0.50.

However, the two types of classification errors do not necessarily have the same scientific cost:

- **False Negative (FN):** a real confirmed planet is missed.
- **False Positive (FP):** a false signal is incorrectly selected for follow-up.

In this project, a missed planet is assumed to cost ten times more than a false alarm.

The cost function is:

`Total Cost = 10 × FN + FP`

The threshold is selected using out-of-fold predictions on the training set, rather than optimizing directly on the test set.

<p align="center">
  <img src="assets/figures/03_cost_threshold.png" alt="Cost of classification errors according to the decision threshold" width="800"/>
</p>

**Figure 3 — Training out-of-fold error cost as a function of the decision threshold.**

The selected cost-oriented threshold is approximately 0.10.

### Test-set comparison

| Threshold | Missed planets (FN) | False alarms (FP) | Total cost |
|---|---:|---:|---:|
| 0.50 | 14 | 10 | 150 |
| 0.10 | 7 | 52 | **122** |

The lower threshold identifies seven additional confirmed planets, while producing 42 additional false alarms.

The total cost decreases from 150 to 122, corresponding to an 18.7% reduction under the assumed 10:1 cost ratio.

**Important:** the 10:1 ratio is a project assumption, not an established astronomical standard. The appropriate ratio should be determined with domain experts.

## 8. Feature Importance and Sensitivity Analysis

### 8.1 Permutation Feature Importance

Permutation importance is used to estimate how much each feature contributes to model performance.

The procedure consists of:

1. Measuring the model's baseline F1-score.
2. Randomly shuffling one feature.
3. Recalculating the F1-score.
4. Measuring the decrease in performance.

A large decrease indicates that the model relies strongly on that feature.

<p align="center">
  <img src="assets/figures/04_permutation_feature_importance.png" alt="Top 15 features ranked by permutation importance" width="850"/>
</p>

**Figure 4 — Top 15 features ranked by permutation importance on the training set.**

The most influential features include:

| Feature | Approximate F1 decrease |
|---|---:|
| koi_prad | 0.078 |
| koi_dikco_msky | 0.059 |
| koi_max_mult_ev | 0.029 |
| koi_count | 0.019 |
| koi_dor | 0.007 |
| koi_model_snr | 0.006 |

Permutation importance measures predictive dependence, not causality.

### 8.2 Centroid and Flux Feature Sensitivity

Some variables describe the apparent position of the transit signal on the detector.

These centroid and flux measurements are also used in astronomical vetting procedures.

To assess their contribution, 13 centroid/flux-related features are removed and the model is evaluated again using cross-validation.

| Configuration | Mean F1-score | Accuracy |
|---|---:|---:|
| All 51 features | 0.966 | 0.975 |
| Without the 13 selected features | 0.926 | 0.946 |

The F1-score decreases by approximately 0.040.

This experiment shows that these measurements provide substantial predictive information.

However, this result does not prove that they are free from every form of information leakage. They are not direct copies of the target label, but they are related to measurements used in NASA's vetting process.

The model should therefore be interpreted as a pre-screening system that partly relies on existing verification information.

## 9. Final Evaluation on the Independent Test Set

All final classification configurations are evaluated on the independent test set containing 1,518 observations.

| Model configuration | Threshold | F1-score | Accuracy | Errors |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.50 | 0.9126 | 0.9348 | 99 |
| Random Forest | 0.50 | 0.9651 | 0.9750 | 38 |
| Gradient Boosting (raw) | 0.50 | 0.9736 | 0.9809 | 29 |
| Gradient Boosting + PCA | 0.50 | 0.8942 | 0.9216 | 119 |
| **Gradient Boosting (calibrated)** | **0.50** | **0.9781** | **0.9842** | **24** |
| Gradient Boosting (calibrated, cost-sensitive) | 0.10 | 0.9485 | 0.9611 | 59 |

The calibrated Gradient Boosting model at threshold 0.50 provides the best F1-score and accuracy among the evaluated configurations.

The threshold 0.10 represents a different operational objective: reducing missed planets at the expense of more false alarms.

### Confusion Matrix Comparison

<p align="center">
  <img src="assets/figures/05_confusion_matrices.png" alt="Confusion matrices at thresholds 0.50 and 0.10" width="900"/>
</p>

**Figure 5 — Confusion matrices for the calibrated Gradient Boosting model.**

| Threshold | TN | FP | FN | TP | Total errors |
|---|---:|---:|---:|---:|---:|
| 0.50 | 958 | 10 | 14 | 536 | 24 |
| 0.10 | 916 | 52 | 7 | 543 | 59 |

At threshold 0.50, the model makes 24 errors, including 14 missed planets.

At threshold 0.10, missed planets decrease to 7, but false alarms increase to 52.

The final threshold must therefore depend on the scientific priorities and available follow-up resources.

## 10. Candidate Prioritization

After the evaluation stage, the calibrated model is applied to the 1,977 observations labeled `CANDIDATE`.

These observations were not used to train or evaluate the supervised classifier.

The model estimates a probability of belonging to the `CONFIRMED` class for each candidate.

### Candidate results

| Indicator | Result |
|---|---:|
| Candidates analyzed | 1,977 |
| Candidates with probability ≥ 0.90 | **322** |
| Percentage ≥ 0.90 | **16.3%** |

The 322 high-probability candidates form a priority group for further examination.

**Scientific caution:** a high model probability does not constitute a confirmed exoplanet discovery. Independent astronomical validation and additional observations are still required.

## 11. Streamlit Application

The project includes a Streamlit interface designed to make the trained model easier to explore.

The application provides access to the model's predictions and project analyses.

To run it locally:

```bash
streamlit run app.py
```

The application is available by default at:

`http://localhost:8501`

<!-- Insert a genuine screenshot of the Streamlit application here, once available. -->

## 12. Technologies

| Category | Tools |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Dimensionality reduction | PCA |
| Probability calibration | CalibratedClassifierCV |
| Visualization | Matplotlib, Seaborn |
| Model persistence | Joblib |
| Interactive application | Streamlit |
| Development | Jupyter Notebook, Git, GitHub |

## 13. Project Structure

```text
kepler-exoplanet-classification/
│
├── assets/
│   └── figures/
│       ├── 01_pca_explained_variance.png
│       ├── 02_calibration_reliability.png
│       ├── 03_cost_threshold.png
│       ├── 04_permutation_feature_importance.png
│       ├── 05_confusion_matrices.png
│       └── 06_kepler_telescope.png
│
├── data/
│   └── raw/
│       └── koi_cumulative.csv
│
├── models/
│   ├── kepler_calibrated_model.joblib
│   └── decision_threshold.json
│
├── notebooks/
│   └── kepler_complete_project.ipynb
│
├── app.py
├── requirements.txt
├── requirements_streamlit.txt
├── README.md
└── LICENSE
```

## 14. Running the Project Locally

Clone the repository:

```bash
git clone https://github.com/marwen-benhajkacem/kepler-exoplanet-classification.git

cd kepler-exoplanet-classification
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

To reproduce the complete experimental workflow, open the notebook:

```text
notebooks/kepler_complete_project.ipynb
```

Run the notebook cells in order, ensuring that the original dataset is available at the expected path.

## 15. Limitations and Future Work

### Limitations

- The model is trained on Kepler data and has not yet been validated on another mission such as TESS.
- Centroid and flux measurements contribute significantly to the predictive performance and are related to existing astronomical vetting procedures.
- The 10:1 error-cost ratio is an assumption that requires validation by domain experts.
- Some physically ambiguous observations remain difficult to classify.
- Candidate probabilities are predictions, not scientific confirmation.

### Future Work

- Evaluate generalization on TESS observations.
- Investigate feature contributions using SHAP.
- Validate the cost model with astronomers.
- Improve explanations for individual predictions.
- Test robustness against changes in data quality and measurement distributions.

## 16. Conclusion

This project develops a complete Machine Learning workflow for exoplanet signal classification, from data cleaning and leakage prevention to model evaluation and candidate prioritization.

The calibrated Gradient Boosting model achieves:

- **0.9781 F1-score**
- **98.42% accuracy**
- **24 classification errors** on the independent test set at threshold 0.50.

A cost-sensitive threshold of 0.10 reduces the number of missed planets from 14 to 7, illustrating how decision thresholds can be adapted to different scientific priorities.

The final system is intended to support the prioritization of astronomical observations, while preserving the need for scientific verification.

---

**Project:** Exoplanet Classification with Kepler Data  
**Institution:** ISIMA Mahdia  
**Field:** Master 2 Data Science  
**Author:** Marwen Ben Haj Kacem


