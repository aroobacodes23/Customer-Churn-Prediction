# Customer Churn Prediction System

## Project Overview
This project uses machine learning to predict customer churn based on the IBM Telco Customer Churn dataset.

The goal is to identify customers who are likely to discontinue their services and understand the factors associated with customer churn.

## Dataset
- Source: IBM Telco Customer Churn dataset (Kaggle)
- Records: 7,043 customers
- Target variable: Churn
- Classes: Yes and No

## Data Preparation
- Handled missing values in TotalCharges.
- Removed duplicate records.
- Removed the customerID column.
- Applied numerical scaling and categorical encoding.
- Split the data into training and testing sets.

## Machine Learning Models
The initial models implemented are:
1. Logistic Regression
2. Decision Tree
3. Random Forest

Additional algorithms, ensemble methods, optimization, neural networks and unsupervised learning will be added by the project team.

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Project Structure
- `data/` — Cleaned dataset
- `notebooks/` — Jupyter notebook
- `models/` — Trained model files
- `results/` — Evaluation results and visualizations