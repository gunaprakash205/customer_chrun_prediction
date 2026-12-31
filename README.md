# Telecom Customer Churn Prediction

## Project Overview

Telecom Customer Churn Prediction is a machine learning project that identifies customers who are likely to leave a telecom company. The main objective is to help businesses understand customer churn and take proactive retention measures.

This project uses a Random Forest classification model to predict whether a customer is likely to churn or stay with the company.

## Problem Statement

Customer churn is a major challenge for telecom companies. Losing existing customers can affect business revenue and growth.

This project analyzes customer account information, service usage, subscription plans, and customer service interactions to identify customers who are more likely to leave.

## Dataset Information

- Total records: 3,333
- Total original columns: 20
- Target variable: `Churn`
- Not Churn (0): 85.51%
- Churn (1): 14.49%

The dataset contains customer information such as account length, service usage, international plans, voicemail plans, and customer service calls.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Random Forest
- Gradient Boosting
- Joblib
- Streamlit

## Project Workflow

1. Data loading and initial exploration
2. Data cleaning and quality checking
3. Exploratory Data Analysis (EDA)
4. Churn distribution analysis
5. Feature selection and correlation analysis
6. Categorical encoding and numerical scaling
7. Train-test splitting with stratification
8. Model training and comparison
9. Hyperparameter tuning
10. Classification threshold analysis
11. Final model evaluation
12. Model saving and deployment preparation

## Machine Learning Models

The following classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine (SVM)

Random Forest was selected as the leading model because identifying potential churn customers is the primary business objective.

## Final Model Performance

**Selected Model:** Random Forest

**Classification Threshold:** 0.45

| Metric | Score |
|---|---:|
| Accuracy | 90.85% |
| Precision | 65.25% |
| Recall | 79.38% |
| F1-Score | 71.63% |
| ROC-AUC | 89.72% |

## Confusion Matrix

| | Predicted Not Churn | Predicted Churn |
|---|---:|---:|
| Actual Not Churn | 529 | 41 |
| Actual Churn | 20 | 77 |

The model correctly identified 77 out of 97 actual churn customers in the test dataset.

## Key Insights

- Customers with an international plan showed a higher churn rate.
- Customers making frequent customer service calls had a higher likelihood of churn.
- Total day minutes was one of the most influential features.
- Customers with a voicemail plan showed a comparatively lower churn rate.
- Random Forest achieved better churn recall than Gradient Boosting at the selected thresholds.

## Business Objective

The main goal is to identify customers who are likely to leave the telecom company before they actually churn.

The predictions can help businesses:

- Identify high-risk customers.
- Prioritize customer retention activities.
- Contact customers who may need assistance.
- Develop targeted offers and retention strategies.
- Reduce potential customer loss.

## Model Files

- `random_forest_model.pkl` – Trained Random Forest model.
- `preprocessor.pkl` – Fitted preprocessing pipeline.
- `churn_threshold.pkl` – Selected classification threshold.

## Deployment

The project is prepared for deployment using Streamlit, providing an interactive interface for entering customer information and predicting churn.

## Conclusion

This project demonstrates an end-to-end customer churn prediction workflow using machine learning. Random Forest was selected as the leading model because it identified a higher proportion of actual churn customers, supporting the business goal of proactive customer retention.

## Author

**Guna Prakash Pokala**

- GitHub: https://github.com/gunaprakash205
- LinkedIn: https://linkedin.com/in/gunaprakash-pokala
