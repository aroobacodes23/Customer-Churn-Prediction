# Customer Churn Prediction

A machine learning project that predicts customer churn using customer account information, service subscriptions, and billing details. The project explores multiple machine learning algorithms, compares their performance, and provides an interactive dashboard for making predictions.

## Project Overview

Customer churn occurs when customers stop using a company's services. Predicting churn helps businesses identify customers who may leave and take proactive steps to improve customer retention.

This project uses the IBM Telco Customer Churn dataset to:
- Analyze customer behaviour and churn patterns.
- Clean and preprocess customer data.
- Train and evaluate multiple machine learning models.
- Compare model performance using evaluation metrics.
- Visualize important features and customer clusters.
- Predict customer churn through an interactive Streamlit application.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Evaluation:** Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Application Framework:** Streamlit
- **Model Persistence:** Joblib
- **Development Tools:** Jupyter Notebook, Google Colab, VS Code, GitHub

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer information, including:
- Customer demographics
- Account information
- Internet and phone services
- Contract details
- Monthly and total charges
- Customer churn status

The target variable is `Churn`, which indicates whether a customer has left the service.

## Machine Learning Implementation

The project explores multiple algorithms across three stages.

### 1. Data Preprocessing and Baseline Models
- Data cleaning and handling missing values
- Exploratory Data Analysis (EDA)
- Feature selection and preprocessing
- Train-test splitting
- Logistic Regression
- Decision Tree
- Random Forest

### 2. Advanced Models and Optimization
- AdaBoost
- XGBoost
- Ridge Logistic Regression
- Lasso Logistic Regression
- Elastic Net Logistic Regression
- Hyperparameter tuning using GridSearchCV
- Cross-validation and model comparison

### 3. Neural Networks and Clustering
- Multi-Layer Perceptron (MLP)
- K-Means Clustering
- Principal Component Analysis (PCA)
- Model comparison and visualization
- Interpretability and fairness discussion

## Model Evaluation

Models are evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Precision | Correct positive predictions |
| Recall | Ability to identify customers who churn |
| F1-Score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish between churn classes |

The project also includes confusion matrices, ROC curves, feature importance analysis, and model comparison visualizations.

## Streamlit Application — Churn Guard

The project includes an interactive web application called **Churn Guard**.

Its features include:
- Upload customer data in CSV format.
- Preview uploaded customer records.
- Generate customer churn predictions.
- Display total customers, likely churners, and likely retained customers.
- Visualize the predicted churn rate.
- View individual customer predictions and churn probabilities.
- Download prediction results as a CSV file.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── cleaned_customer_churn.csv
│
├── notebooks/
│   └── customer_churn_prediction.ipynb
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── member2/
│   └── member3/
│
├── results/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── final_model_comparison.csv
│   ├── final_model_comparison.png
│   ├── all_models_final_comparison.csv
│   ├── member2/
│   └── member3/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aroobacodes23/Customer-Churn-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Customer-Churn-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Mac/Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

For compatibility with the saved Random Forest model, use:

```bash
pip install scikit-learn==1.6.1
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Repository

**GitHub:** https://github.com/aroobacodes23/Customer-Churn-Prediction

## Future Improvements

- Improve prediction performance through additional model optimization.
- Introduce more advanced customer segmentation techniques.
- Add interactive analytics and customer retention insights.
- Deploy the application online for wider accessibility.

## Conclusion

Customer Churn Prediction demonstrates how machine learning can be used to analyze customer behaviour, identify potential churn, and support data-driven business decisions. By combining multiple predictive models with an interactive dashboard, the project provides an end-to-end machine learning solution.

---

**Developed as a Machine Learning Semester Project.**
