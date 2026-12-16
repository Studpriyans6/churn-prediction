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
| Logistic Regression | 0.50              | 0.79           | 0.62       | 0.84    |
| Random Forest       | 0.57              | 0.55           | 0.56       | 0.82    |

Logistic Regression caught more churning customers (recall 0.79 vs 0.55), which matters most for this business problem. Random Forest had higher precision (0.57 vs 0.50), meaning fewer of its churn predictions were false alarms. Top churn drivers (Random Forest) and confusion matrices are in the `.png` files in this repository.

## Conclusion
Recall on the churn class matters most, because missing a customer who is about to leave is costly. Logistic Regression performed best on recall and ROC-AUC for this dataset. Limitation: the model is trained on one dataset and may not generalize to other telecom providers.

## How to Run
1. Install the libraries: `pip install -r requirements.txt`
2. Run the script: `python churn_prediction.py`
3. The dataset loads automatically from the web, and the charts are saved as PNG files.
