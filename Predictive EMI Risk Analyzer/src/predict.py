from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

CLASSIFIER_PATH = (
    MODEL_DIR / "emi_risk_classifier.joblib"
)

ENCODER_PATH = (
    MODEL_DIR / "emi_risk_label_encoder.joblib"
)

REGRESSOR_PATH = (
    MODEL_DIR / "max_emi_predictor.joblib"
)


# ============================================================
# MODEL FEATURES
# ============================================================

TARGET_COLUMNS = [
    "emi_eligibility",
    "max_monthly_emi",
]


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found:\n{CLASSIFIER_PATH}"
        )

    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            f"Label encoder not found:\n{ENCODER_PATH}"
        )

    if not REGRESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Regression model not found:\n{REGRESSOR_PATH}"
        )

    classifier = joblib.load(
        CLASSIFIER_PATH
    )

    label_encoder = joblib.load(
        ENCODER_PATH
    )

    regressor = joblib.load(
        REGRESSOR_PATH
    )

    return (
        classifier,
        label_encoder,
        regressor
    )


# ============================================================
# PREPROCESS RAW USER INPUT
# ============================================================

def preprocess_input(df):

    numeric_columns = [
        "age",
        "monthly_salary",
        "years_of_employment",
        "monthly_rent",
        "family_size",
        "dependents",
        "school_fees",
        "college_fees",
        "travel_expenses",
        "groceries_utilities",
        "other_monthly_expenses",
        "current_emi_amount",
        "credit_score",
        "bank_balance",
        "emergency_fund",
        "requested_amount",
        "requested_tenure",
    ]

    categorical_columns = [
        "gender",
        "marital_status",
        "education",
        "employment_type",
        "company_type",
        "house_type",
        "existing_loans",
        "emi_scenario",
    ]

    df = df.copy()

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Validate numeric input
    # --------------------------------------------------------

    if df[numeric_columns].isna().any().any():

        missing = (
            df[numeric_columns]
            .columns[
                df[numeric_columns]
                .isna()
                .any()
            ]
            .tolist()
        )

        raise ValueError(
            f"Invalid numeric input for: {missing}"
        )

    # --------------------------------------------------------
    # Validate age
    # --------------------------------------------------------

    if not (
        df["age"].between(
            18,
            100
        ).all()
    ):

        raise ValueError(
            "Age must be between 18 and 100."
        )

    # --------------------------------------------------------
    # Validate credit score
    # --------------------------------------------------------

    if not (
        df["credit_score"].between(
            0,
            1200
        ).all()
    ):

        raise ValueError(
            "Credit score must be between 0 and 1200."
        )

    # --------------------------------------------------------
    # Non-negative financial values
    # --------------------------------------------------------

    non_negative_columns = [
        "monthly_salary",
        "monthly_rent",
        "school_fees",
        "college_fees",
        "travel_expenses",
        "groceries_utilities",
        "other_monthly_expenses",
        "current_emi_amount",
        "bank_balance",
        "emergency_fund",
        "requested_amount",
        "requested_tenure",
    ]

    for column in non_negative_columns:

        if (
            df[column] < 0
        ).any():

            raise ValueError(
                f"{column} cannot be negative."
            )

    # --------------------------------------------------------
    # Salary must be positive
    # --------------------------------------------------------

    if (
        df["monthly_salary"] <= 0
    ).any():

        raise ValueError(
            "Monthly salary must be greater than zero."
        )

    # --------------------------------------------------------
    # Requested loan must be positive
    # --------------------------------------------------------

    if (
        df["requested_amount"] <= 0
    ).any():

        raise ValueError(
            "Requested amount must be greater than zero."
        )

    # --------------------------------------------------------
    # Clean categorical values
    # --------------------------------------------------------

    for column in categorical_columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    # --------------------------------------------------------
    # Create preprocessing financial features
    # --------------------------------------------------------

    expense_columns = [
        "monthly_rent",
        "school_fees",
        "college_fees",
        "travel_expenses",
        "groceries_utilities",
        "other_monthly_expenses",
    ]

    # Total living expenses
    df["total_monthly_expenses"] = (
        df[expense_columns]
        .sum(axis=1)
    )

    # Total monthly outflow
    df["total_monthly_outflow"] = (
        df["total_monthly_expenses"]
        + df["current_emi_amount"]
    )

    # Disposable income
    df["disposable_income"] = (
        df["monthly_salary"]
        - df["total_monthly_outflow"]
    )

    # Expense burden
    df["expense_to_income_ratio"] = (
        df["total_monthly_expenses"]
        / df["monthly_salary"]
    )

    # Current EMI burden
    df["current_emi_to_income_ratio"] = (
        df["current_emi_amount"]
        / df["monthly_salary"]
    )

    # Overall financial burden
    df["outflow_to_income_ratio"] = (
        df["total_monthly_outflow"]
        / df["monthly_salary"]
    )

    # Requested loan relative to income
    df["requested_loan_to_income_ratio"] = (
        df["requested_amount"]
        / df["monthly_salary"]
    )

    # Annual income
    annual_income = (
        df["monthly_salary"] * 12
    )

    # Requested loan relative to annual income
    df["requested_loan_to_annual_income_ratio"] = (
        df["requested_amount"]
        / annual_income
    )

    # Emergency fund coverage
    outflow = (
        df["total_monthly_outflow"]
    )

    df["emergency_fund_months"] = np.where(
        outflow > 0,
        df["emergency_fund"] / outflow,
        0
    )

    # Bank balance coverage
    df["bank_balance_months"] = np.where(
        outflow > 0,
        df["bank_balance"] / outflow,
        0
    )

    # Dependent ratio
    df["dependent_ratio"] = np.where(
        df["family_size"] > 0,
        df["dependents"] / df["family_size"],
        0
    )

    # Employment years ratio
    df["employment_years_ratio"] = (
        df["years_of_employment"]
        / df["age"]
    )

    # Bank balance relative to requested loan
    df["bank_balance_to_requested_loan"] = (
        df["bank_balance"]
        / df["requested_amount"]
    )

    # Emergency fund relative to requested loan
    df["emergency_fund_to_requested_loan"] = (
        df["emergency_fund"]
        / df["requested_amount"]
    )

    # --------------------------------------------------------
    # Additional risk features
    # --------------------------------------------------------

    # Income band
    df["income_band"] = pd.cut(
        df["monthly_salary"],
        bins=[
            -np.inf,
            25000,
            50000,
            100000,
            200000,
            np.inf,
        ],
        labels=[
            "Low",
            "Lower_Middle",
            "Middle",
            "Upper_Middle",
            "High",
        ]
    )

    # Credit score band
    df["credit_score_band"] = pd.cut(
        df["credit_score"],
        bins=[
            -np.inf,
            550,
            650,
            750,
            850,
            np.inf,
        ],
        labels=[
            "Very_Low",
            "Low",
            "Good",
            "Very_Good",
            "Excellent",
        ]
    )

    # Disposable income ratio
    df["disposable_income_ratio"] = (
        df["disposable_income"]
        / df["monthly_salary"]
    )

    # Total savings
    df["total_savings"] = (
        df["bank_balance"]
        + df["emergency_fund"]
    )

    # Savings to annual income
    df["savings_to_income_ratio"] = (
        df["total_savings"]
        / (
            df["monthly_salary"] * 12
        )
    )

    # Requested amount relative to savings
    df["requested_amount_to_savings"] = np.where(
        df["total_savings"] > 0,
        df["requested_amount"]
        / df["total_savings"],
        0
    )

    # Loan pressure
    df["loan_pressure_score"] = (
        df["current_emi_to_income_ratio"]
        + df["requested_loan_to_annual_income_ratio"]
    )

    # Financial stress
    df["financial_stress_index"] = (
        df["outflow_to_income_ratio"]
        + df["requested_loan_to_income_ratio"]
        - (
            df["emergency_fund_months"]
            .clip(upper=12)
            / 12
        )
    )

    # Employment stability
    df["employment_stability"] = pd.cut(
        df["years_of_employment"],
        bins=[
            -np.inf,
            1,
            3,
            5,
            10,
            np.inf,
        ],
        labels=[
            "Very_Low",
            "Low",
            "Moderate",
            "Stable",
            "Highly_Stable",
        ]
    )

    # Family expense per member
    df["family_expense_per_member"] = np.where(
        df["family_size"] > 0,
        df["total_monthly_expenses"]
        / df["family_size"],
        0
    )

    # Expense per dependent
    df["expense_per_dependent"] = (
        df["total_monthly_expenses"]
        / (df["dependents"] + 1)
    )

    # Available income after current EMI
    df["available_income_after_current_emi"] = (
        df["monthly_salary"]
        - df["total_monthly_expenses"]
        - df["current_emi_amount"]
    )

    # Remove infinite values
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # --------------------------------------------------------
    # Safety handling for any remaining numeric NaN
    # --------------------------------------------------------

    numeric_features = (
        df.select_dtypes(
            include=["number"]
        ).columns
    )

    for column in numeric_features:

        if df[column].isna().any():

            df[column] = (
                df[column]
                .fillna(0)
            )

    # --------------------------------------------------------
    # Safety handling for categorical NaN
    # --------------------------------------------------------

    categorical_features = (
        df.select_dtypes(
            include=[
                "object",
                "category",
                "string"
            ]
        ).columns
    )

    for column in categorical_features:

        if df[column].isna().any():

            mode = (
                df[column]
                .mode(
                    dropna=True
                )
            )

            if not mode.empty:

                df[column] = (
                    df[column]
                    .fillna(
                        mode.iloc[0]
                    )
                )

            else:

                df[column] = (
                    df[column]
                    .fillna("Unknown")
                )

    return df


# ============================================================
# PREPARE MODEL INPUT
# ============================================================

def prepare_model_input(input_data):

    if isinstance(
        input_data,
        dict
    ):

        df = pd.DataFrame(
            [input_data]
        )

    elif isinstance(
        input_data,
        pd.DataFrame
    ):

        df = input_data.copy()

    else:

        raise TypeError(
            "Input must be a dictionary "
            "or pandas DataFrame."
        )

    df = preprocess_input(
        df
    )

    # Never send targets to the models
    df = df.drop(
        columns=TARGET_COLUMNS,
        errors="ignore"
    )

    return df


# ============================================================
# PREDICTION
# ============================================================

def predict_emi_risk(input_data):

    # Load trained models
    (
        classifier,
        label_encoder,
        regressor
    ) = load_models()

    # Create exact engineered input
    model_input = (
        prepare_model_input(
            input_data
        )
    )

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    encoded_prediction = (
        classifier.predict(
            model_input
        )[0]
    )

    predicted_risk = (
        label_encoder.inverse_transform(
            [
                int(
                    encoded_prediction
                )
            ]
        )[0]
    )

    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------

    probabilities = (
        classifier.predict_proba(
            model_input
        )[0]
    )

    probability_dict = {}

    for (
        class_name,
        probability
    ) in zip(
        label_encoder.classes_,
        probabilities
    ):

        probability_dict[
            str(class_name)
        ] = round(
            float(probability),
            6
        )

    # --------------------------------------------------------
    # Maximum EMI
    # --------------------------------------------------------

    maximum_emi = (
        regressor.predict(
            model_input
        )[0]
    )

    maximum_emi = max(
        0.0,
        float(maximum_emi)
    )

    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    if predicted_risk == "Eligible":

        decision = "Eligible"

        recommendation = (
            "The applicant appears suitable "
            "for the requested EMI based on "
            "the model prediction."
        )

    elif predicted_risk == "High_Risk":

        decision = "High Risk"

        recommendation = (
            "The applicant has elevated repayment "
            "risk. Consider reducing the requested "
            "loan amount or increasing the tenure."
        )

    else:

        decision = "Not Eligible"

        recommendation = (
            "The applicant does not appear suitable "
            "for the requested EMI based on the "
            "model prediction."
        )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    result = {

        "risk_prediction":
            str(predicted_risk),

        "decision":
            decision,

        "maximum_monthly_emi":
            round(
                maximum_emi,
                2
            ),

        "risk_probabilities":
            probability_dict,

        "recommendation":
            recommendation
    }

    return result


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("PREDICTIVE EMI RISK ANALYZER")
    print("PREDICTION TEST")
    print("=" * 60)

    sample_input = {

        "age": 35,

        "gender": "Male",

        "marital_status": "Married",

        "education": "Professional",

        "monthly_salary": 75000,

        "employment_type": "Private",

        "years_of_employment": 8,

        "company_type": "MNC",

        "house_type": "Own",

        "monthly_rent": 0,

        "family_size": 3,

        "dependents": 1,

        "school_fees": 5000,

        "college_fees": 0,

        "travel_expenses": 4000,

        "groceries_utilities": 12000,

        "other_monthly_expenses": 5000,

        "existing_loans": "No",

        "current_emi_amount": 0,

        "credit_score": 750,

        "bank_balance": 150000,

        "emergency_fund": 100000,

        "emi_scenario": "Vehicle EMI",

        "requested_amount": 300000,

        "requested_tenure": 36
    }

    try:

        result = predict_emi_risk(
            sample_input
        )

        print("\nRisk Prediction:")
        print(
            result[
                "risk_prediction"
            ]
        )

        print("\nDecision:")
        print(
            result[
                "decision"
            ]
        )

        print("\nMaximum Monthly EMI:")
        print(
            f"₹{result['maximum_monthly_emi']:,.2f}"
        )

        print("\nRisk Probabilities:")

        for (
            class_name,
            probability
        ) in result[
            "risk_probabilities"
        ].items():

            print(
                f"{class_name}: "
                f"{probability * 100:.2f}%"
            )

        print("\nRecommendation:")
        print(
            result[
                "recommendation"
            ]
        )

        print("\n" + "=" * 60)
        print("PREDICTION COMPLETED SUCCESSFULLY")
        print("=" * 60)

    except Exception as error:

        print("\nPrediction failed:")
        print(error)