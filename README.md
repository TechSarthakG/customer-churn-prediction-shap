## Live Dashboard

[Open Customer Churn Prediction Dashboard](https://customer-churn-prediction-shap-ilxj5rvzgeqpbflaqcmjox.streamlit.app/)

# Customer Churn Prediction with SHAP

An end-to-end machine learning project that predicts customer churn and explains individual predictions using SHAP.

## Project Workflow
1. Explore the customer dataset.
2. Clean missing and invalid values.
3. Train a Random Forest classifier.
4. Evaluate model performance.
5. Explain predictions using SHAP.
6. Build an interactive Streamlit dashboard.

## Tools
- Python
- Pandas
- Scikit-learn
- Random Forest
- SHAP
- Streamlit
- Google Colab

## Dataset
[IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

- Customers: 7,043
- Features and target columns: 21
- Churned customers: 1,869

## Model Results

| Metric | Result |
|---|---|
| Accuracy | 79% |
| Churn Precision | 63% |
| Churn Recall | 49% |
| ROC AUC | 0.818 |

## Dashboard Features
- Enter customer details
- Predict churn probability
- View SHAP explanations

## Run the Dashboard

Install dependencies:

    python -m pip install -r requirements.txt

Start the dashboard:

    python -m streamlit run app.py

## Limitations
The model is trained on a historical sample dataset. Predictions should be evaluated on new customer data before business use.

The deployed app reads telcochurn.csv and churn_model_compressed.pkl from the repository root.

