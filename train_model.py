from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "telco_churn.xlsx"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TARGET = "Churn"
DROP_COLUMNS = ["customerID"]

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]



def load_and_clean_data(path):
    """Load, normalize, and clean the Telco churn dataset."""

    df = pd.read_excel(path, engine="openpyxl")

    # Normalize column names to match the model's expected format.
    column_mapping = {
        "CustomerID": "customerID",
        "Gender": "gender",
        "Senior Citizen": "SeniorCitizen",
        "Tenure Months": "tenure",
        "Phone Service": "PhoneService",
        "Multiple Lines": "MultipleLines",
        "Internet Service": "InternetService",
        "Online Security": "OnlineSecurity",
        "Online Backup": "OnlineBackup",
        "Device Protection": "DeviceProtection",
        "Tech Support": "TechSupport",
        "Streaming TV": "StreamingTV",
        "Streaming Movies": "StreamingMovies",
        "Paperless Billing": "PaperlessBilling",
        "Payment Method": "PaymentMethod",
        "Monthly Charges": "MonthlyCharges",
        "Total Charges": "TotalCharges",
        "Churn Label": "Churn",
    }

    df.columns = df.columns.astype(str).str.strip()
    df = df.rename(columns=column_mapping)

    # Check whether all required columns are available.
    required_columns = [
        "Churn", "DeviceProtection", "InternetService",
        "MonthlyCharges", "MultipleLines", "OnlineBackup",
        "OnlineSecurity", "PaperlessBilling", "PaymentMethod",
        "PhoneService", "SeniorCitizen", "StreamingMovies",
        "StreamingTV", "TechSupport", "TotalCharges",
        "gender", "tenure", "Partner", "Dependents", "Contract"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"The dataset is missing these expected columns: {missing}"
        )

    # Keep only the columns needed for prediction.
    df = df[required_columns + ["customerID"]]

    # Convert numeric columns to proper numeric values.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df["SeniorCitizen"] = (
    df["SeniorCitizen"]
    .astype(str)
    .str.strip()
    .map({"Yes": 1, "No": 0})
)

    df["tenure"] = pd.to_numeric(
        df["tenure"], errors="coerce"
    )

    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"], errors="coerce"
    )

    # Remove rows with missing values.
    df = df.dropna()

    # Remove customer ID because it is not a useful predictive feature.
    df = df.drop(columns=["customerID"])

    # Convert target into consistent Yes/No labels.
    df["Churn"] = df["Churn"].astype(str).str.strip()

    return df

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = load_and_clean_data(DATA_PATH)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=2,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # The pipeline learns preprocessing only from training data,
    # preventing information from the test set leaking into training.
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    classes = list(model.named_steps["classifier"].classes_)
    churn_index = classes.index("Yes")
    churn_probabilities = probabilities[:, churn_index]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_churn": float(
            precision_score(y_test, predictions, pos_label="Yes", zero_division=0)
        ),
        "recall_churn": float(
            recall_score(y_test, predictions, pos_label="Yes", zero_division=0)
        ),
        "f1_churn": float(
            f1_score(y_test, predictions, pos_label="Yes", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score((y_test == "Yes").astype(int), churn_probabilities)),
        "test_rows": int(len(X_test)),
        "train_rows": int(len(X_train)),
    }

    joblib.dump(model, MODEL_DIR / "churn_pipeline.joblib")

    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(REPORT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, predictions, zero_division=0))

    # Confusion matrix image.
    cm = confusion_matrix(y_test, predictions, labels=["No", "Yes"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
    )
    plt.title("Customer Churn - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    # Random Forest feature importance after preprocessing.
    fitted_preprocessor = model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
    )
    importance_df.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    print("\nTraining complete.")
    print("\nEvaluation metrics:")
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"\nSaved model: {MODEL_DIR / 'churn_pipeline.joblib'}")
    print(f"Saved reports in: {REPORT_DIR}")


if __name__ == "__main__":
    main()
