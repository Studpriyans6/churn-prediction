import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, RocCurveDisplay)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ---------- 1. Load data ----------
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
df = pd.read_csv(URL)
print("Shape:", df.shape)

# ---------- 2. Clean data ----------
df = df.drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
print(df["Churn"].value_counts(normalize=True).round(3))

sns.countplot(x="Churn", data=df)
plt.xticks([0, 1], ["Stay", "Churn"])
plt.title("Churn Distribution")
plt.savefig("churn_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------- 3. Split and preprocess ----------
X = df.drop(columns="Churn")
y = df["Churn"]

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ---------- 4. Train and evaluate ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
}

fitted = {}
for name, model in models.items():
    pipe = ImbPipeline([
        ("prep", preprocess),
        ("smote", SMOTE(random_state=42)),  # applied to training data only
        ("clf", model),
    ])
    pipe.fit(X_train, y_train)
    fitted[name] = pipe

    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]

    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, target_names=["Stay", "Churn"]))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))

    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"cm_{name.replace(' ', '_')}.png", dpi=150, bbox_inches="tight")
    plt.close()

# ---------- 5. ROC curve comparison ----------
fig, ax = plt.subplots(figsize=(6, 5))
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.set_title("ROC Curve - Churn Models")
ax.legend()
fig.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- 6. Top churn drivers ----------
rf_pipe = fitted["Random Forest"]
feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = pd.Series(rf_pipe.named_steps["clf"].feature_importances_,
                        index=feature_names)
importances.nlargest(10).sort_values().plot(kind="barh", figsize=(8, 5))
plt.title("Top 10 Churn Drivers (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

print("Done. Charts saved as PNG files.")
