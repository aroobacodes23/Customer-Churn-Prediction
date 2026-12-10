# ML-POJECT-FINAL-

# Part 1 — One-Page Project Proposal

## Project Title
Customer Churn Prediction

## Problem
Customer churn is a binary prediction problem. The objective is to predict whether a customer will leave the service (`Churn = 1`) or remain (`Churn = 0`) using customer and service-related information.

## Dataset
The project uses the provided Customer Churn dataset. The original dataset contains 64,374 records and 12 columns. For Part 1, exactly 1,000 records are used as a reproducible sample with `random_state=42`. The dataset contains numerical variables such as Age, Tenure, Usage Frequency, Support Calls, Payment Delay, Total Spend, and Last Interaction, as well as categorical variables such as Gender, Subscription Type, and Contract Length.

`CustomerID` is treated as an identifier and is not used as a predictive feature.

## Target Variable
The target variable is **Churn**:
- `0` = customer did not churn
- `1` = customer churned

## Task Type
Binary classification.

## Success Metric
The primary success metric is **F1-score**, with accuracy and ROC-AUC as secondary metrics for later model evaluation. F1-score is useful because it balances precision and recall.

## Preprocessing Plan
The Part 1 pipeline will:
1. Split the data into training and test sets using stratification.
2. Construct `Spend_per_Tenure` and `Support_per_Usage`.
3. Handle potential numerical outliers using training-set IQR clipping.
4. Impute numerical values with the training median.
5. Impute categorical values with the training mode.
6. Standardize numerical features.
7. One-hot encode categorical features.
8. Select informative processed features using mutual information.
9. Use scikit-learn `Pipeline` and `ColumnTransformer` so preprocessing is fitted only on training data.

## EDA
At least three visualisations will be produced: churn distribution, churn rate by subscription type, and support calls by churn status.

## Expected Outcome
The completed Part 1 notebook will provide a clean, leakage-free preprocessing pipeline that can be reused in Part 2 for Naive Bayes and decision-tree models.
# ML-FINAL
# ML-PROJECT
# RECIPE_ROULETTE
# Skin-Lesion-Classification-and-Medical-Assistance-Agent
# Customer-Churn-Prediction
