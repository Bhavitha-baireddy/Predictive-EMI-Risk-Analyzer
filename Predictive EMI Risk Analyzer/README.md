# Predictive EMI Risk Analyzer

## Overview

**Predictive EMI Risk Analyzer** is a machine learning based financial assessment application that evaluates EMI eligibility, repayment risk, and maximum affordable monthly EMI.

The system combines classification and regression models with financial feature engineering. Users provide demographic, employment, income, expense, savings, credit, and loan-request information through a Streamlit application and receive an interactive financial assessment.

## Key Objectives

- Predict EMI eligibility and repayment risk.
- Estimate maximum affordable monthly EMI.
- Analyze income, expenses, savings, existing obligations, and credit information.
- Create meaningful financial risk features from raw applicant data.
- Compare multiple machine learning models.
- Evaluate classification and regression performance.
- Provide an interactive Streamlit dashboard.

## Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **XGBoost**
- **Joblib**
- **Matplotlib**
- **Streamlit**
- **Visual Studio Code**

## Main Features

### EMI Risk Classification

The classifier predicts one of three outcomes:

- Eligible
- High Risk
- Not Eligible

Classification models evaluated:

- XGBoost
- Random Forest
- Logistic Regression

XGBoost was selected as the final classifier.

### Maximum EMI Prediction

A regression model predicts the maximum affordable monthly EMI.

Regression models evaluated:

- Ridge Regression
- XGBoost Regression

XGBoost was selected as the final regression model.

## Dataset

The raw dataset contains **404,800 rows and 27 original columns**.

The classification target is:

```text
emi_eligibility
```

The regression target is:

```text
max_monthly_emi
```

### EMI Eligibility Distribution

| Class | Records |
|---|---:|
| Not Eligible | 312,868 |
| Eligible | 74,444 |
| High Risk | 17,488 |

The dataset contains **0 duplicate rows**.

## Data Preprocessing

The preprocessing pipeline:

1. Loads the raw dataset.
2. Inspects data types and missing values.
3. Cleans numerical and categorical fields.
4. Handles missing values.
5. Removes duplicate rows.
6. Creates financial indicators.
7. Validates the processed dataset.
8. Saves the cleaned data.

The processed dataset contains:

- **404,800 rows**
- **41 columns**
- **0 missing values**
- **0 duplicate rows**

## Feature Engineering

The project creates financial and risk-oriented features from the cleaned data.

### Financial Features

Examples include:

- Total monthly expenses
- Total monthly outflow
- Disposable income
- Expense-to-income ratio
- Current EMI-to-income ratio
- Outflow-to-income ratio
- Requested loan-to-income ratio
- Requested loan-to-annual-income ratio
- Emergency fund months
- Bank balance months
- Dependent ratio
- Employment stability

### Risk Features

Examples include:

- Income band
- Credit score band
- Total savings
- Savings-to-income ratio
- Requested amount-to-savings ratio
- Loan pressure score
- Financial stress index
- Bank balance-to-requested-loan ratio
- Emergency fund-to-requested-loan ratio
- Disposable income ratio
- Family expense per member
- Expense per dependent

These features provide the models with additional information about an applicant's financial capacity and repayment pressure.

## Machine Learning Workflow

```text
Raw Dataset
    |
    v
Data Preprocessing
    |
    v
Cleaned Dataset
    |
    v
Feature Engineering
    |
    v
Modeling Dataset
    |
    +----------------------+
    |                      |
    v                      v
Classification          Regression
    |                      |
    v                      v
Model Comparison        Model Comparison
    |                      |
    v                      v
Best Classifier         Best Regressor
    |                      |
    +----------+-----------+
               |
               v
        Saved Model Artifacts
               |
               v
          Prediction Layer
               |
               v
         Streamlit Dashboard
```

## Classification Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.9714 | 0.9203 | 0.8243 | 0.8584 | 0.9936 |
| Random Forest | 0.9198 | 0.7330 | 0.8293 | 0.7611 | 0.9749 |
| Logistic Regression | 0.8295 | 0.6911 | 0.8057 | 0.6820 | 0.9516 |

### Selected Classifier

**XGBoost** was selected as the final classifier.

Its evaluation results include:

- Accuracy: **97.14%**
- Macro Precision: **92.03%**
- Macro Recall: **82.43%**
- Macro F1: **85.84%**
- ROC-AUC: **99.36%**

## Regression Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| XGBoost | 216.66 | 669.70 | 0.9924 |
| Ridge Regression | 2256.01 | 3365.46 | 0.8081 |

### Selected Regressor

**XGBoost Regression** was selected because it achieved the strongest regression performance.

Results:

- MAE: **216.66**
- RMSE: **669.70**
- R²: **0.9924**

## Model Evaluation

The evaluation pipeline generates classification and regression metrics.

### Classification Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Classification report

### Regression Evaluation

- MAE
- RMSE
- R²
- Actual vs predicted analysis

Generated evaluation files include:

```text
classification_report.txt
classification_metrics.csv
classification_predictions.csv
confusion_matrix.png
regression_metrics.csv
regression_predictions.csv
actual_vs_predicted_emi.png
```

## Prediction System

The prediction module performs the same financial preprocessing and feature engineering required by the trained models.

```text
User Input
    |
    v
Input Validation
    |
    v
Financial Feature Creation
    |
    v
Risk Feature Engineering
    |
    +----------------------+
    |                      |
    v                      v
Risk Classifier        EMI Regressor
    |                      |
    v                      v
Risk Category          Maximum EMI
    |                      |
    +----------+-----------+
               |
               v
        Final Assessment
```

The classifier also returns probabilities for:

```text
Eligible
High_Risk
Not_Eligible
```

## Streamlit Application

The application provides a professional interactive dashboard.

### Applicant Information

- Age
- Gender
- Marital status
- Education
- Family size
- Dependents

### Employment & Income

- Monthly salary
- Employment type
- Years of employment
- Company type
- House type

### Monthly Expenses

- Monthly rent
- School fees
- College fees
- Travel expenses
- Groceries and utilities
- Other monthly expenses

### Financial Obligations

- Existing loans
- Current EMI amount
- Credit score
- Bank balance
- Emergency fund

### Loan Request

- EMI scenario
- Requested loan amount
- Requested tenure

### Results

The dashboard displays:

- Risk prediction
- Eligibility decision
- Maximum monthly EMI
- Risk probability distribution
- Monthly expenses
- Monthly outflow
- Disposable income
- Current EMI ratio
- Requested loan assessment
- Estimated requested EMI
- Financial recommendation
- Assessment summary

## Folder Structure

```text
Predictive EMI Risk Analyzer/
|
+-- data/
|   +-- raw/
|   |   +-- emi_prediction_dataset.csv
|   |
|   +-- processed/
|       +-- cleaned_emi_data.csv
|       +-- modeling_data.csv
|
+-- models/
|   +-- emi_risk_classifier.joblib
|   +-- emi_risk_label_encoder.joblib
|   +-- max_emi_predictor.joblib
|   +-- regression_results.csv
|
+-- notebooks/
|
+-- src/
|   +-- data_preprocessing.py
|   +-- feature_engineering.py
|   +-- train.py
|   +-- evaluate.py
|   +-- explain.py
|   +-- predict.py
|
+-- apps.py
+-- requirements.txt
+-- README.md
+-- .gitignore
```

## How to Run

### 1. Open the project

Open the project folder in Visual Studio Code.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run preprocessing

```bash
python src/data_preprocessing.py
```

### 6. Run feature engineering

```bash
python src/feature_engineering.py
```

### 7. Train the models

```bash
python src/train.py
```

### 8. Evaluate the models

```bash
python src/evaluate.py
```

Evaluation outputs are stored in:

```text
data/processed/evaluation/
```

### 9. Test prediction

```bash
python src/predict.py
```

### 10. Launch the application

From the project root:

```bash
python -m streamlit run apps.py
```

## Model Artifacts

The trained models are stored using Joblib.

```text
models/emi_risk_classifier.joblib
models/emi_risk_label_encoder.joblib
models/max_emi_predictor.joblib
```

The Streamlit application loads these saved artifacts to perform predictions without retraining the models.

## Example Prediction

A successful prediction can return:

```text
Risk Prediction:
Eligible

Decision:
Eligible

Maximum Monthly EMI:
₹27,598.92

Risk Probabilities:
Eligible: 99.64%
High_Risk: 0.35%
Not_Eligible: 0.01%
```

The actual result depends on the applicant information entered into the application.

## Project Improvements

Compared with a basic EMI eligibility classifier, this implementation includes:

- Dual classification and regression tasks
- Multiple model comparison
- Financial feature engineering
- Risk-oriented derived features
- Probability-based classification
- Maximum EMI estimation
- Model evaluation reports
- Confusion matrix analysis
- Regression prediction analysis
- Interactive Streamlit dashboard
- Input validation
- Financial assessment metrics
- Requested EMI comparison
- Saved model artifacts
- Separate preprocessing, feature engineering, training, evaluation, and prediction modules

## Explainability

The project includes an `explain.py` module for model explainability as an extension of the prediction pipeline.

The intended explainability layer can be used to provide:

- Important financial factors
- Feature importance
- Risk-driving variables
- More transparent prediction results

## Limitations

The application provides model-based financial assessments and should not be treated as an actual banking or lending approval system.

The predictions do not replace:

- Bank underwriting
- Credit bureau verification
- Income verification
- Legal or regulatory checks
- Human financial review

Model performance also depends on the quality and representativeness of the training data.

## Future Enhancements

- SHAP-based individual prediction explanations
- Interactive feature importance visualization
- Improved loan affordability recommendations
- EMI optimization across multiple tenures
- Financial health scoring
- Model monitoring and drift detection
- Hyperparameter optimization
- Cross-validation based model selection
- API deployment
- Cloud deployment
- User authentication
- Prediction history
- Automated model retraining

## End-to-End Workflow

```text
             RAW FINANCIAL DATA
                     |
                     v
            DATA PREPROCESSING
                     |
                     v
             FEATURE ENGINEERING
                     |
                     v
              MODEL TRAINING
                     |
          +----------+----------+
          |                     |
          v                     v
    CLASSIFICATION          REGRESSION
       XGBoost                XGBoost
          |                     |
          v                     v
       EMI RISK             MAXIMUM EMI
          |                     |
          +----------+----------+
                     |
                     v
                 EVALUATION
                     |
                     v
                 PREDICTION
                     |
                     v
              STREAMLIT APP
                     |
                     v
              FINAL ASSESSMENT
```

## Conclusion

**Predictive EMI Risk Analyzer** demonstrates an end-to-end machine learning solution for financial risk assessment.

The project combines data preprocessing, financial feature engineering, classification, regression, model comparison, evaluation, prediction, and an interactive Streamlit interface.

By predicting both **EMI risk** and **maximum affordable monthly EMI**, the system provides a broader financial assessment than a simple eligibility classifier.
