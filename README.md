# Telco Customer Churn Predictor

An end-to-end machine learning project that predicts customer churn for a 
telecommunications company, from exploratory data analysis through model 
deployment as an interactive Streamlit app.

## Project Overview
Customer churn — when customers stop using a service — is one of the most 
important metrics for telecom companies. Predicting which customers are likely 
to churn allows businesses to take proactive retention measures.

This project covers the full ML pipeline:
1. Exploratory Data Analysis
2. Data cleaning & feature engineering
3. Model training & comparison (Logistic Regression, Random Forest, XGBoost)
4. Hyperparameter tuning
5. Model evaluation & interpretation
6. Deployment as a Streamlit web app

## Dataset
- **Source:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records:** ~7,043 customers
- **Features:** 21 (demographics, account info, services)
- **Target:** Churn (Yes/No)

## Tools
Python, pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE), matplotlib, 
seaborn, Streamlit

## How to Run
1. Clone: `git clone https://github.com/mharis8598/telco-churn-predictor.git`
2. Install: `pip install -r requirements.txt`
3. Run notebook: `jupyter notebook notebooks/01_eda.ipynb`
4. Run app: `streamlit run src/app.py`

## Key Findings
*(To be updated)*

## Screenshots
*(To be added)*