# Customer Churn Prediction

**Goal:** Identify telecom customers who are likely to leave the service, so the company can act before they cancel.

## Dataset
Telco Customer Churn (7,043 customers, 21 columns).
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Approach
1. Cleaned data (converted `TotalCharges` to numeric, filled missing values, removed `customerID`)
2. One-hot encoded categorical features and scaled numeric features
3. Stratified train/test split (80/20)
4. Handled class imbalance with SMOTE, applied only to training data
5. Trained Logistic Regression and Random Forest models
6. Evaluated with Precision, Recall, F1-score, and ROC-AUC

## Results

| Model               | Precision (Churn) | Recall (Churn) | F1 (Churn) | ROC-AUC |
|---------------------|-------------------|----------------|------------|---------|
| Logistic Regression | 0.51              | 0.79           | 0.62       | 0.84    |
| Random Forest       | 0.52              | 0.72           | 0.60       | 0.82    |

Logistic Regression had the higher recall and ROC-AUC, so it catches more churning customers. Random Forest was close behind. Top churn drivers (Random Forest) and confusion matrices are in the `.png` files in this repository.

## Conclusion
Recall on the churn class matters most, because missing a customer who is about to leave is costly. Logistic Regression performed best on this dataset. Limitation: the model is trained on one dataset and may not generalize to other telecom providers.

## How to Run
1. Open `churn_prediction.ipynb` in Google Colab (colab.research.google.com > File > Upload notebook).
2. Click **Runtime > Run all**.
3. The dataset loads automatically from the web.
