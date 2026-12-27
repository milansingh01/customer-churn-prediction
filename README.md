# Customer Churn Prediction — Traditional Machine Learning

A beginner-friendly end-to-end classification project using the IBM Telco Customer Churn dataset, Scikit-learn, Random Forest, and Streamlit.

## 1. Project structure

```text
customer-churn-ml/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── telco_churn.csv
├── models/
│   └── churn_pipeline.joblib       # created after training
└── reports/
    ├── metrics.json                # created after training
    ├── classification_report.txt   # created after training
    ├── confusion_matrix.png        # created after training
    └── feature_importance.csv      # created after training
```

## 2. Dataset

Use the IBM Telco Customer Churn dataset (often distributed as `WA_Fn-UseC_-Telco-Customer-Churn.csv`).

Download the CSV from a reputable dataset source such as IBM's sample data repository or Kaggle. Put the CSV inside the `data` folder and rename it:

`telco_churn.csv`

The code expects the standard Telco Churn columns, including `customerID`, `tenure`, `MonthlyCharges`, `TotalCharges`, and `Churn`.

Do not upload customer-identifiable or private company data to a public repository.

## 3. Setup on Windows

Open PowerShell or the VS Code terminal in the project folder.

Create a virtual environment:

```powershell
py -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Train the model

Make sure the CSV is at `data/telco_churn.csv`, then run:

```powershell
python train_model.py
```

This script:
1. Loads and cleans the dataset.
2. Separates input features from the target label.
3. Splits data into training and test sets.
4. Builds preprocessing steps for numerical and categorical columns.
5. Trains a Random Forest classifier.
6. Evaluates it on the held-out test set.
7. Saves the complete preprocessing + model pipeline to `models/churn_pipeline.joblib`.
8. Saves evaluation reports in `reports/`.

The model's reported metrics are generated from your actual run. Do not copy or invent performance numbers.

## 5. Run the web application

After training finishes:

```powershell
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`. Open it in your browser, fill in the customer details, and select **Predict churn**.

## 6. What the code is doing

### Features and target
- Features (`X`): customer attributes such as tenure, contract type, and monthly charges.
- Target (`y`): `Churn`, which is either `Yes` or `No`.

### Preprocessing
- Missing numerical values are filled using the training-set median.
- Missing categorical values are filled using the most frequent training-set value.
- Text categories are converted into numeric columns using one-hot encoding.
- `customerID` is excluded because it is an identifier, not a meaningful customer behaviour feature.

### Train/test split
80% of the rows are used for training and 20% are held out for testing. Stratification preserves the class proportions in both sets.

### Why a Pipeline?
The Scikit-learn Pipeline keeps preprocessing and model training together. It learns imputation and encoding rules from training data only, then applies the same transformations to test and future customer records. This helps prevent data leakage and inconsistent preprocessing.

### Evaluation
The script reports:
- Accuracy: overall fraction of correct predictions.
- Precision for `Yes`: of customers predicted to churn, how many actually churned.
- Recall for `Yes`: of customers who churned, how many the model identified.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: how well the model ranks churn cases above non-churn cases across thresholds.
- Confusion matrix: counts of correct and incorrect predictions.

### Important limitations
- This is an educational demonstration, not a production retention system.
- A churn probability is not a certainty or a causal explanation.
- Model quality depends on the dataset, data quality, and evaluation method.
- Before real deployment, check calibration, subgroup performance, drift, privacy, security, and business costs of false positives and false negatives.
- Choose a decision threshold based on business needs rather than assuming 0.5 is always optimal.

## 7. Suggested next improvements

1. Compare Logistic Regression, Decision Tree, and Random Forest on the same split.
2. Tune hyperparameters using cross-validation.
3. Use permutation importance or SHAP for more careful explanations.
4. Add automated tests for input validation and prediction behaviour.
5. Deploy the app only after reviewing privacy, security, and monitoring requirements.
