from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_emi_data.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "modeling_data.csv"
)


# ============================================================
# TARGET COLUMNS
# ============================================================

TARGET_COLUMNS = [
    "emi_eligibility",
    "max_monthly_emi",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_processed_data():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found:\n{INPUT_PATH}"
        )

    return pd.read_csv(INPUT_PATH)


# ============================================================
# ADD FINANCIAL FEATURES
# ============================================================

def add_risk_features(df):

    # --------------------------------------------------------
    # Income bands
    # --------------------------------------------------------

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
        ],
    )

    # --------------------------------------------------------
    # Credit score bands
    # --------------------------------------------------------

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
        ],
    )

    # --------------------------------------------------------
    # Disposable income ratio
    # --------------------------------------------------------

    df["disposable_income_ratio"] = (
        df["disposable_income"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Savings buffer
    # --------------------------------------------------------

    df["total_savings"] = (
        df["bank_balance"]
        + df["emergency_fund"]
    )

    # --------------------------------------------------------
    # Savings-to-income ratio
    # --------------------------------------------------------

    df["savings_to_income_ratio"] = (
        df["total_savings"]
        / (df["monthly_salary"] * 12).replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Requested amount relative to savings
    # --------------------------------------------------------

    df["requested_amount_to_savings"] = (
        df["requested_amount"]
        / df["total_savings"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Current EMI + requested amount pressure
    # --------------------------------------------------------

    df["loan_pressure_score"] = (
        df["current_emi_to_income_ratio"]
        + df["requested_loan_to_annual_income_ratio"]
    )

    # --------------------------------------------------------
    # Financial stress indicator
    # --------------------------------------------------------

    df["financial_stress_index"] = (
        df["outflow_to_income_ratio"]
        + df["requested_loan_to_income_ratio"]
        - df["emergency_fund_months"].clip(
            upper=12
        ) / 12
    )

    # --------------------------------------------------------
    # Employment stability category
    # --------------------------------------------------------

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
        ],
    )

    # --------------------------------------------------------
    # Family financial pressure
    # --------------------------------------------------------

    df["family_expense_per_member"] = (
        df["total_monthly_expenses"]
        / df["family_size"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Dependent financial pressure
    # --------------------------------------------------------

    df["expense_per_dependent"] = (
        df["total_monthly_expenses"]
        / (df["dependents"] + 1)
    )

    # --------------------------------------------------------
    # Requested EMI affordability proxy
    #
    # This is NOT the target max_monthly_emi.
    # It is an independent financial ratio based only
    # on applicant income and current obligations.
    # --------------------------------------------------------

    df["available_income_after_current_emi"] = (
        df["monthly_salary"]
        - df["total_monthly_expenses"]
        - df["current_emi_amount"]
    )

    # --------------------------------------------------------
    # Normalize divisions
    # --------------------------------------------------------

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    return df


# ============================================================
# CLEAN ENGINEERED FEATURES
# ============================================================

def clean_engineered_features(df):

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    for column in numeric_columns:

        if df[column].isna().any():

            df[column] = df[column].fillna(
                df[column].median()
            )

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    for column in categorical_columns:

        if df[column].isna().any():

            mode = df[column].mode(
                dropna=True
            )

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
# REMOVE LEAKAGE
# ============================================================

def remove_target_leakage(df):

    leakage_columns = [
        "emi_eligibility",
        "max_monthly_emi",
    ]

    feature_df = df.drop(
        columns=leakage_columns,
        errors="ignore",
    )

    return feature_df


# ============================================================
# VALIDATE FEATURES
# ============================================================

def validate_features(
    original_df,
    feature_df,
):

    print("\n" + "=" * 60)
    print("FEATURE VALIDATION")
    print("=" * 60)

    print(
        f"Original columns : "
        f"{original_df.shape[1]}"
    )

    print(
        f"Feature columns  : "
        f"{feature_df.shape[1]}"
    )

    print(
        f"Rows             : "
        f"{feature_df.shape[0]:,}"
    )

    print(
        f"Missing values   : "
        f"{feature_df.isna().sum().sum():,}"
    )

    print(
        f"Duplicate rows   : "
        f"{feature_df.duplicated().sum():,}"
    )

    leakage_found = [
        column
        for column in TARGET_COLUMNS
        if column in feature_df.columns
    ]

    if leakage_found:
        raise ValueError(
            f"Target leakage detected: {leakage_found}"
        )

    if feature_df.isna().sum().sum() != 0:
        raise ValueError(
            "Missing values remain in feature data."
        )


# ============================================================
# SAVE MODELING DATA
# ============================================================

def save_modeling_data(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 60)
    print("MODELING DATA SAVED")
    print("=" * 60)

    print(
        f"File:\n{OUTPUT_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("PREDICTIVE EMI RISK ANALYZER")
    print("FEATURE ENGINEERING")
    print("=" * 60)

    # Load cleaned data
    df = load_processed_data()

    print(
        f"\nLoaded dataset: "
        f"{df.shape[0]:,} rows × "
        f"{df.shape[1]} columns"
    )

    # Preserve targets
    targets = df[TARGET_COLUMNS].copy()

    # Create additional financial features
    df = add_risk_features(df)

    # Clean newly generated features
    df = clean_engineered_features(df)

    # Create feature-only dataset
    feature_df = remove_target_leakage(df)

    # Validate
    validate_features(
        df,
        feature_df,
    )

    # Combine features + targets
    modeling_df = pd.concat(
        [
            feature_df,
            targets,
        ],
        axis=1,
    )

    # Final validation
    if modeling_df.isna().sum().sum() != 0:
        raise ValueError(
            "Modeling dataset contains missing values."
        )

    # Save
    save_modeling_data(modeling_df)

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()