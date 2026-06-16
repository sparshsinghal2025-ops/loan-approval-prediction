import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ===== 1. LOAD & CLEAN DATA =====
df = pd.read_csv(r"E:\Beginner ML projects datasets\loan_data.csv")

df.columns = df.columns.str.strip()
df = df.dropna(subset=["loan_status"])

# ===== 2. SEPARATE FEATURES & TARGET =====
target = "loan_status"
X = df.drop(columns=[target])
y = df[target]

numerical_cols = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
]

categorical_cols = [
    "person_gender",
    "person_education",
    "person_home_ownership",
    "loan_intent",
    "previous_loan_defaults_on_file",
]

X = X[numerical_cols + categorical_cols]

# ===== 3. SPLIT & PREPROCESS DATA =====
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

X_train_processed = preprocessor.fit_transform(X_train_raw)
X_test_processed = preprocessor.transform(X_test_raw)

# ===== 4. TUNED CLASSIFIERS CONFIGURATION =====
rf_estimators = [100, 200]
rf_splits = [2, 5]
xgb_estimators = [100]
xgb_depths = [3, 5]

models = {
    "LogisticRegression": {
        "model": LogisticRegression(random_state=42, max_iter=1000),
        "params": {"C": [0.1, 1.0, 10.0]},
    },
    "RandomForest": {
        # Added n_jobs=1 to stop internal model processing from locking up Windows
        "model": RandomForestClassifier(random_state=42, n_jobs=1),
        "params": {
            "n_estimators": rf_estimators,
            "max_depth": [10, 15, None],
            "min_samples_split": rf_splits,
        },
    },
    "XGBoost": {
        # Added n_jobs=1 to prevent core conflicts with Scikit-Learn
        "model": XGBClassifier(
            random_state=42, eval_metric="logloss", use_label_encoder=False, n_jobs=1
        ),
        "params": {
            "n_estimators": xgb_estimators,
            "max_depth": xgb_depths,
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 0.9],
        },
    },
}

# ===== 5. SAFE EXECUTION BLOCK FOR WINDOWS =====
if __name__ == '__main__':
    results = {}

    print("Tuning classifiers for absolute highest Loan Approval accuracy... ☕")
    print("-" * 75)

    for name, config in models.items():
        # Lowered n_iter to 3, cv to 3, and restricted n_jobs to 2 for safe multi-core usage
        search = RandomizedSearchCV(
            config["model"],
            config["params"],
            n_iter=3,
            cv=3,
            scoring="roc_auc",
            random_state=42,
            n_jobs=2,
        )
        search.fit(X_train_processed, y_train)
        best_model = search.best_estimator_

        y_pred = best_model.predict(X_test_processed)
        y_prob = best_model.predict_proba(X_test_processed)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        results[name] = {"Accuracy": acc, "AUC": auc, "Model": best_model}
        print(f"{name:20} | Best Params: {search.best_params_}")
        print(f"{'':20} | Accuracy = {acc:.4f} | ROC AUC Score = {auc:.4f}\n")

    # ===== 6. SHOW WINNER & EXPORT =====
    winner_name = max(results, key=lambda x: results[x]["AUC"])
    print("=" * 75)
    print(f"🏆 ULTIMATE WINNER FOR LOAN STATUS: {winner_name}")
    print(f"🥇 Highest ROC AUC Score Achieved: {results[winner_name]['AUC']:.4f}")
    print("=" * 75)

    print("\nFinal Model Classification Report Summary:")
    final_preds = results[winner_name]["Model"].predict(X_test_processed)
    print(classification_report(y_test, final_preds))

    # ===== NEW COMPRESSED WAY =====
import gzip  # Put this at the top of your file or right here

artifacts = {"model": results[winner_name]["Model"], "preprocessor": preprocessor}

# This automatically shrinks the file as it saves it
with gzip.open("LoanClassifier.pkl.gz", "wb") as f:
    pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)

print(
    "\nSaved a highly compressed model payload cleanly to LoanClassifier.pkl.gz"
)
