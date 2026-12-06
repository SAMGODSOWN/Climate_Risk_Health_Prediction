# Climate Risk and Health Prediction

## 1. Project Overview

This project investigates the classification of historical mortality records
according to whether they are labelled as climate-sensitive or not
climate-sensitive.

Using demographic, temporal, climate, and geographical characteristics,
the project develops and evaluates machine-learning classification models
using mortality records from Uganda.

The project combines exploratory data analysis, feature engineering,
comparative modelling, geographic validation, chronological validation,
probability assessment, and a Streamlit demonstration application.

**Important:** This is a retrospective mortality-record classification
project. It does not predict whether a living person will die, establish
clinical diagnoses, or demonstrate that climate conditions caused a death.

## 2. Research Objective

The primary objective is to investigate whether the available characteristics
of a recorded mortality event can distinguish records labelled as
climate-sensitive from those labelled as not climate-sensitive.

The target variable is:

- `is_climate_sensitive = 0`: Not climate-sensitive.
- `is_climate_sensitive = 1`: Climate-sensitive.

The criteria originally used to construct this target were not available
for independent verification. Consequently, model results are interpreted
as associations with the supplied labels rather than evidence of causation.

## 3. Dataset Description

The project contains:

| Dataset | Records | Description |
|---|---:|---|
| Training data | 3,146 | Records with target labels |
| Test data | 1,030 | Records without target labels |

The available predictors cover:

- Demographic information: age and gender.
- Temporal information: date-derived year, quarter, and cyclical month features.
- Climate measurements: average, maximum and minimum temperature, and precipitation.
- Geography: latitude, longitude, and location.
- Administrative information: zone.

The unique record identifier is retained for prediction output but excluded
from model predictors.

The project also contains data dictionaries documenting the supplied fields.

## 4. Project Methodology

The analysis follows a structured machine-learning workflow.

### 4.1 Business and Research Understanding

The research problem, target definition, scope, assumptions, and limitations
were established before modelling.

### 4.2 Data Understanding and Quality Assessment

The analysis examined:

- Dataset structure and variable types.
- Missing values and duplicate records.
- Identifier integrity and train-test overlap.
- Target distribution and class prevalence.
- Numerical and categorical feature distributions.
- Temporal and geographical coverage.
- Climate measurement structure.
- Repeated records and target consistency.

### 4.3 Exploratory Data Analysis

Exploratory analysis investigated demographic, climatic, temporal, and
geographical patterns associated with the target.

Particular attention was given to age distributions, changes in target
prevalence over time, and the relationship between age and the supplied
classification labels.

### 4.4 Feature Engineering and Preprocessing

Temporal predictors were derived from the date of death:

- `death_year`
- `death_quarter`
- `month_sin`
- `month_cos`

Cyclical month encoding represents the circular nature of calendar months.

The final model uses 14 predictors across demographic, temporal, climate,
geographical, and location feature groups.

Preprocessing is included in the fitted machine-learning pipeline.
Numerical and categorical variables are processed using the corresponding
transformations established during model development.

### 4.5 Baseline and Model Benchmarking

A dummy classifier was used as a baseline.

The benchmark included:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting

Comparisons considered precision-recall AUC, ROC-AUC, accuracy, precision,
recall, F1-score, and balanced accuracy.

### 4.6 Validation and Generalisation Assessment

Several validation strategies were investigated:

1. Stratified random holdout validation.
2. Location-grouped cross-validation.
3. Chronological holdout validation.
4. Geographic coordinate-clustering sensitivity analysis.

Location-grouped validation assessed performance when records from the
same normalised location were kept together.

Coordinate-based grouping was also investigated using alternative
geographic clustering thresholds.

Chronological validation assessed the model on a later time period than
the training period.

### 4.7 Age Stability and Probability Assessment

Additional analyses examined:

- Model performance with and without age.
- Age-target relationships across years and locations.
- Zero-age and early-childhood recording patterns.
- Changes in target prevalence across age groups and periods.
- Probability calibration and threshold behaviour.
- Chronological probability quality.
- Diagnostic sigmoid recalibration.

These analyses were important because age-target relationships and
classification prevalence changed substantially over time.

### 4.8 Final Model Development

The final selected model is a
`HistGradientBoostingClassifier`.

| Parameter | Value |
|---|---:|
| Maximum iterations | 150 |
| Learning rate | 0.05 |
| Maximum leaf nodes | 15 |
| Minimum samples per leaf | 20 |
| L2 regularisation | 1.0 |
| Random state | 42 |
| Number of predictors | 14 |
| Training records | 3,146 |

The fitted preprocessing and classification steps are saved together
as one pipeline.

The pipeline was fitted on all labelled training records and used to
generate predictions for the 1,030 unlabelled test records.

The reference classification threshold is 0.50. It was not optimised
for an operational decision.

## 5. Important Model Results

### 5.1 Validation Strategy Comparison

| Validation strategy | PR-AUC | ROC-AUC |
|---|---:|---:|
| Stratified random holdout | 0.8952 | 0.8239 |
| Location-grouped pooled OOF | 0.8881 | 0.8148 |
| Chronological holdout | 0.6300 | 0.5934 |

The random and location-grouped results are substantially stronger
than the chronological results.

This difference is a major limitation of the model. It indicates that
performance under random or location-grouped validation should not be
assumed to transfer to later time periods.

### 5.2 Geographic Generalisation Sensitivity

Alternative coordinate-based grouping strategies produced broadly
similar pooled out-of-fold results:

| Geographic grouping | PR-AUC | ROC-AUC |
|---|---:|---:|
| Location-name grouping | 0.8881 | 0.8148 |
| Coordinate clustering, 0.25 km | 0.8882 | 0.8131 |
| Coordinate clustering, 0.50 km | 0.8904 | 0.8144 |

The differences were small. These results do not resolve the
temporal generalisation limitations.

### 5.3 Age and Target Stability

Age was a dominant predictor in the analysis. However, the relationship
between age and the target varied considerably across calendar periods.

Removing age substantially reduced model performance, but this does not
establish that age is causal or that it was necessarily used to construct
the target.

The target-generation criteria were unavailable, so possible dependence
between predictor variables and label construction remains an important
research limitation.

### 5.4 Test Predictions

The final pipeline generated predictions for all 1,030 test records.

At the reference threshold of 0.50:

- Predicted class 0: 309 records.
- Predicted class 1: 721 records.

The test dataset has no supplied target labels. Therefore, independent
test-set accuracy, precision, recall, F1-score, and AUC cannot be calculated.

## 6. Streamlit Application

A Streamlit application is included for interactive demonstration.

It accepts:

- Age
- Gender
- Zone
- Date of death
- Average temperature
- Maximum temperature
- Minimum temperature
- Precipitation
- Latitude
- Longitude
- Location

The application automatically derives the temporal predictors and uses
the saved model pipeline to produce a classification.

### Run the application

First, install the dependencies:

```bash
pip install -r requirements.txt
```

Then launch the application from the project root:

```bash
python -m streamlit run app.py
```

The application includes input validation and displays the model score,
reference threshold, predicted classification, and important limitations.

## 7. Project Structure

The principal project structure is:

```text
Climate_Risk_Health_Prediction/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   ├── Train (1).csv
│   │   ├── Test.csv
│   │   ├── data_dictionary.csv
│   │   └── downloaded_climate_features_data_dictionary.csv
│   │
│   └── processed/
│       └── final_test_predictions.csv
│
├── notebooks/
│   ├── climate_risk_health_prediction.ipynb
│   └── climate_risk_health_prediction.html
│
├── outputs/
│   ├── models/
│   │   └── final_histgradientboosting_pipeline.joblib
│   │
│   ├── reports/
│   │   └── final_model_metadata.csv
│   │
│   └── visualizations/
│
├── src/
└── tests/
```

The folders may contain additional intermediate reports, analysis outputs,
and visualisations generated during the project.

## 8. Reproducibility and Saved Artifacts

The final model pipeline is saved at:

`outputs/models/final_histgradientboosting_pipeline.joblib`

The test predictions are saved at:

`data/processed/final_test_predictions.csv`

The model configuration and training metadata are saved at:

`outputs/reports/final_model_metadata.csv`

The saved pipeline was reloaded and verified. Predictions reproduced
from the reloaded pipeline matched the saved probabilities within
the numerical tolerance used in the verification checks.

The audit also checked test ID integrity, prediction-threshold consistency,
and metadata integrity.

## 9. Research Limitations and Responsible Interpretation

The following limitations are important when interpreting the results.

### 9.1 Retrospective Dataset

The model classifies supplied historical mortality records. It is not
a prospective individual-level mortality forecasting system.

### 9.2 Unknown Target Construction

The original criteria used to assign the climate-sensitive target labels
were not available for independent verification. Predictors may therefore
contain information associated with the original labelling process.

### 9.3 Temporal Generalisation

Chronological validation was substantially weaker than random and
location-grouped validation. This suggests that temporal changes in
the data and target relationship may limit transfer to later periods.

### 9.4 Age-Target Instability

Age was highly informative, but its relationship with the target changed
across periods. This warrants caution when interpreting the model's
dependence on age.

### 9.5 Geographic Representation

Location labels and coordinates do not necessarily represent perfectly
consistent geographic units. Alternative coordinate-clustering analyses
were conducted, but they do not establish universal geographic validity.

### 9.6 Climate Measurement Limitations

Climate variables were supplied with the records. Their temporal and
geographical measurement structure limits how confidently they can be
interpreted as independent local exposure measurements.

### 9.7 No Independent Test Labels

The test dataset contains no target labels. Consequently, its predictions
cannot be independently evaluated using conventional classification metrics.

### 9.8 No Causal or Clinical Claims

Predictive associations do not demonstrate that climate caused a recorded
death. The application must not be interpreted as a clinical diagnostic
or individual health-risk assessment tool.

## 10. Conclusion

This project demonstrates a complete machine-learning workflow for
classifying historical mortality records using demographic, temporal,
climate, and geographical information.

It includes data quality assessment, exploratory analysis, feature
engineering, preprocessing, baseline modelling, nonlinear model
benchmarking, location-grouped validation, chronological evaluation,
geographic sensitivity analysis, probability assessment, final model
fitting, artifact verification, and a Streamlit demonstration.

Although the model achieved strong results under random and location-grouped
validation, chronological performance was substantially weaker.

The findings therefore support further investigation rather than claims
of reliable future-period performance or causal climate-health relationships.

## 11. Author and Project Information

**Project:** Climate Risk and Health Prediction

**Domain:** Data Science and Machine Learning

**Study context:** Historical mortality records from Uganda

**Primary model:** HistGradientBoostingClassifier

**Application:** Streamlit

**Notebook:** `notebooks/climate_risk_health_prediction.ipynb`

---

*This project is an educational and analytical machine-learning study.
Its results should be interpreted within the documented data and
methodological limitations.*
