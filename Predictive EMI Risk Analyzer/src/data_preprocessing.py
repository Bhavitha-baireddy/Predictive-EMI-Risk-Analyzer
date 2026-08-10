from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "emi_prediction_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_emi_data.csv"


# ============================================================
# COLUMNS
# ============================================================

NUMERIC_COLUMNS = [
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

CATEGORICAL_COLUMNS = [
    "gender",
    "marital_status",
    "education",
    "employment_type",
    "company_type",
    "house_type",
    "existing_loans",
    "emi_scenario",
]

TARGET_COLUMNS = [
    "emi_eligibility",
    "max_monthly_emi",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    return pd.read_csv(
        RAW_DATA_PATH,
        low_memory=False
    )


# ============================================================
# VALIDATE COLUMNS
# ============================================================

def validate_columns(df):
    expected_columns = (
        NUMERIC_COLUMNS
        + CATEGORICAL_COLUMNS
        + TARGET_COLUMNS
    )

    missing_columns = [
        column
        for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )


# ============================================================
# CLEAN NUMERIC COLUMNS
# ============================================================

def clean_numeric_columns(df):

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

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
        df.loc[df[column] < 0, column] = np.nan

    df.loc[
        (df["age"] < 18) |
        (df["age"] > 100),
        "age"
    ] = np.nan

    df.loc[
        (df["credit_score"] < 0) |
        (df["credit_score"] > 1200),
        "credit_score"
    ] = np.nan

    return df


# ============================================================
# CLEAN CATEGORICAL COLUMNS
# ============================================================

def clean_categorical_columns(df):

    for column in CATEGORICAL_COLUMNS:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        df[column] = df[column].replace(
            ["", "nan", "None", "null"],
            pd.NA
        )

        mode = df[column].mode(dropna=True)

        if not mode.empty:
            df[column] = df[column].fillna(
                mode.iloc[0]
            )
        else:
            df[column] = df[column].fillna(
                "Unknown"
            )

    return df


# ============================================================
# HANDLE MISSING NUMERIC VALUES
# ============================================================

def handle_missing_values(df):

    for column in NUMERIC_COLUMNS:

        if df[column].isna().any():

            median_value = df[column].median()

            df[column] = df[column].fillna(
                median_value
            )

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_financial_features(df):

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
        df[expense_columns].sum(axis=1)
    )

    # Expenses + existing EMI
    df["total_monthly_outflow"] = (
        df["total_monthly_expenses"]
        + df["current_emi_amount"]
    )

    # Money remaining after monthly obligations
    df["disposable_income"] = (
        df["monthly_salary"]
        - df["total_monthly_outflow"]
    )

    # Expense burden
    df["expense_to_income_ratio"] = (
        df["total_monthly_expenses"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # Existing EMI burden
    df["current_emi_to_income_ratio"] = (
        df["current_emi_amount"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # Overall monthly financial burden
    df["outflow_to_income_ratio"] = (
        df["total_monthly_outflow"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # Requested loan relative to monthly income
    df["requested_loan_to_income_ratio"] = (
        df["requested_amount"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # Requested loan relative to annual income
    annual_income = df["monthly_salary"] * 12

    df["requested_loan_to_annual_income_ratio"] = (
        df["requested_amount"]
        / annual_income.replace(0, np.nan)
    )

    # Emergency fund coverage
    df["emergency_fund_months"] = (
        df["emergency_fund"]
        / df["total_monthly_outflow"].replace(0, np.nan)
    )

    # Bank balance coverage
    df["bank_balance_months"] = (
        df["bank_balance"]
        / df["total_monthly_outflow"].replace(0, np.nan)
    )

    # Dependents relative to family size
    df["dependent_ratio"] = (
        df["dependents"]
        / df["family_size"].replace(0, np.nan)
    )

    # Employment stability
    df["employment_years_ratio"] = (
        df["years_of_employment"]
        / df["age"].replace(0, np.nan)
    )

    # Savings relative to requested loan
    df["bank_balance_to_requested_loan"] = (
        df["bank_balance"]
        / df["requested_amount"].replace(0, np.nan)
    )

    # Emergency fund relative to requested loan
    df["emergency_fund_to_requested_loan"] = (
        df["emergency_fund"]
        / df["requested_amount"].replace(0, np.nan)
    )

    # Remove infinite values
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Fill engineered missing values
    engineered_columns = [
        "expense_to_income_ratio",
        "current_emi_to_income_ratio",
        "outflow_to_income_ratio",
        "requested_loan_to_income_ratio",
        "requested_loan_to_annual_income_ratio",
        "emergency_fund_months",
        "bank_balance_months",
        "dependent_ratio",
        "employment_years_ratio",
        "bank_balance_to_requested_loan",
        "emergency_fund_to_requested_loan",
    ]

    for column in engineered_columns:
        df[column] = df[column].fillna(
            df[column].median()
        )

    return df


# ============================================================
# TARGET CLEANING
# ============================================================

def clean_targets(df):

    df["emi_eligibility"] = (
        df["emi_eligibility"]
        .astype("string")
        .str.strip()
    )

    df["max_monthly_emi"] = pd.to_numeric(
        df["max_monthly_emi"],
        errors="coerce"
    )

    if df["emi_eligibility"].isna().any():
        raise ValueError(
            "emi_eligibility contains missing values."
        )

    if df["max_monthly_emi"].isna().any():
        raise ValueError(
            "max_monthly_emi contains missing values."
        )

    return df


# ============================================================
# VALIDATION
# ============================================================

def validate_data(df):

    missing_count = int(
        df.isna().sum().sum()
    )

    duplicate_count = int(
        df.duplicated().sum()
    )

    print("\n" + "=" * 60)
    print("FINAL DATA VALIDATION")
    print("=" * 60)

    print(f"Rows              : {len(df):,}")
    print(f"Columns           : {df.shape[1]}")
    print(f"Missing values    : {missing_count:,}")
    print(f"Duplicate rows    : {duplicate_count:,}")

    print("\nEMI Eligibility:")
    print(
        df["emi_eligibility"]
        .value_counts()
    )

    print("\nMaximum EMI:")
    print(
        df["max_monthly_emi"]
        .describe()
    )

    if missing_count != 0:
        raise ValueError(
            "Missing values remain after preprocessing."
        )


# ============================================================
# SAVE DATA
# ============================================================

def save_data(df):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print(
        f"\nProcessed dataset saved to:\n"
        f"{PROCESSED_DATA_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("PREDICTIVE EMI RISK ANALYZER")
    print("DATA PREPROCESSING")
    print("=" * 60)

    df = load_data()

    print(
        f"\nRaw dataset: "
        f"{df.shape[0]:,} rows × {df.shape[1]} columns"
    )

    validate_columns(df)

    df = clean_numeric_columns(df)

    df = clean_categorical_columns(df)

    df = handle_missing_values(df)

    df = create_financial_features(df)

    df = clean_targets(df)

    validate_data(df)

    save_data(df)

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()