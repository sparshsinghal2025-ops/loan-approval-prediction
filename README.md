# 🏦 AI Loan Approval Predictor Dashboard

A production-ready, end-to-end Machine Learning web application that predicts automated loan risk assessment decisions. Built using an advanced scikit-learn preprocessing pipeline, hyperparameter-tuned tree classifiers, and deployed live via a cloud dashboard framework.

🌐 **Live Dashboard Link:** [View Live App on Streamlit](https://streamlit.app)

---

## 🚀 Key Highlights & Architectural Features

*   **93% Classification Accuracy:** Evaluated multiple model classes concurrently using Stratified K-Fold cross-validation to select the highest performing architecture.
*   **Robust Data Engineering Pipeline:** Features automated missing value estimation (median imputation for features like interest rates) and mathematical scaling to handle live applicant data without script errors.
*   **70%+ Artifact Compression:** Utilizes advanced serialized memory streaming (`gzip` + `pickle` highest protocol parsing) to shrink the model file size from raw footprints down into a lightweight cloud-native artifact (`.pkl.gz`).
*   **Cloud Architecture:** Fully decoupled model training engine script separated from live application UI runtime scripts for instantaneous sub-millisecond cloud predictions.

---

## 📊 Dataset Features & Schema

The predictive pipeline analyzes thirteen applicant data drivers to generate automated approval risk assessments:

### 🔢 Numerical Variables
*   `person_age` - Applicant age profile metric.
*   `person_income` - Absolute annual earning capacity.
*   `person_emp_exp` - Cumulative employment experience length in years.
*   `loan_amnt` - Principal value of requested funding capital.
*   `loan_int_rate` - Percentage rate assigned to the loan contract.
*   `loan_percent_income` - Financial leverage ratio comparing loan size against salary.
*   `cb_person_cred_hist_length` - Active credit account duration length.
*   `credit_score` - Credit risk validation rating.

### 🔠 Categorical Parameters
*   `person_gender` - Applicant identifier attributes.
*   `person_education` - Verified completed schooling milestones.
*   `person_home_ownership` - Real estate classification background (`OWN`, `MORTGAGE`, `RENT`).
*   `loan_intent` - Funding allocation classification purpose (`PERSONAL`, `EDUCATION`, etc.).
*   `previous_loan_defaults_on_file` - Historical loan performance flag (`Yes`/`No`).

---

## 🏆 Modeling Pipeline & Performance Metrics

We tested three distinct algorithms using a `RandomizedSearchCV` cross-validation framework to track the absolute highest Area Under the ROC Curve (**ROC AUC**) validation performance:

1.  **XGBoost Classifier (`XGBClassifier`)** — *Ultimate Selection Winner* 🏆
2.  **Random Forest Classifier**
3.  **Regularized Logistic Regression**

### 📈 Model Evaluation Metrics Summary
```text
              precision    recall  f1-score   support

           0       0.94      0.97      0.95      7000
           1       0.90      0.77      0.83      2000

    accuracy                           0.93      9000
   macro avg       0.92      0.87      0.89      9000
weighted avg       0.93      0.93      0.93      9000
```

### 🧠 Primary Predictive Drivers Indicated
Through structural feature importance calculations, the top three deciding drivers utilized by the model are:
1.  **Prior Default History** (`previous_loan_defaults_on_file`) 🚨
2.  **Loan-to-Income Debt Load Ratio** (`loan_percent_income`)
3.  **Assigned Base Interest Percentage** (`loan_int_rate`)

---

## 💻 Local Installation & Reproducibility Guide

Follow these simple steps to replicate the environment and execute the pipeline components locally on your terminal:

### 1. Clone the Workspace Repository
```bash
git clone https://github.com
cd YOUR_REPOSITORY_NAME
```

### 2. Set Up Package Environment Dependencies
```bash
pip install -r requirements.txt
```

### 3. Rerun Model Tuning & Generation 
```bash
python LoanApprovalPrediction.py
```

### 4. Fire Up the Streamlit Local Web Interface Server
```bash
streamlit run app.py
```

---

## 📂 Project Repository Directory Tree
```text
├── LoanApprovalPrediction.py   # Machine learning processing & hyperparameter tuning pipeline
├── app.py                      # Interactive front-end cloud UI deployment file
├── predict_loan.py             # Isolated diagnostic check script for new individual inputs
├── plot_importance.py          # Data logging visualization feature weight extraction tool
├── LoanClassifier.pkl.gz       # Gzip-compressed machine learning artifact
├── requirements.txt            # System dependencies tracking map
└── README.md                   # Technical portfolio documentation summary mapping
```
