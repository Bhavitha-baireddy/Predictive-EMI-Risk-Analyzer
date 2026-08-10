import sys
from pathlib import Path

import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from predict import predict_emi_risk


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive EMI Risk Analyzer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 2rem;
        border-radius: 18px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 2rem;
    }

    .hero h1 {
        margin-bottom: 0.5rem;
        font-size: 2.4rem;
    }

    .hero p {
        font-size: 1.05rem;
        opacity: 0.8;
        margin-bottom: 0;
    }

    .metric-card {
        padding: 1.2rem;
        border-radius: 14px;
        border: 1px solid rgba(128,128,128,0.25);
        text-align: center;
        min-height: 130px;
    }

    .metric-title {
        font-size: 0.9rem;
        opacity: 0.7;
        margin-bottom: 0.5rem;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
    }

    .result-box {
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }

    .small-note {
        font-size: 0.85rem;
        opacity: 0.65;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">

    <h1>💳 Predictive EMI Risk Analyzer</h1>

    <p>
    AI-powered financial assessment for EMI eligibility,
    repayment risk, and maximum affordable monthly EMI.
    </p>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("About the Analyzer")

    st.write(
        """
        This application analyzes applicant financial
        information and predicts:

        • EMI eligibility  
        • Repayment risk  
        • Maximum affordable monthly EMI  
        • Risk probabilities  
        • Financial recommendation
        """
    )

    st.divider()

    st.subheader("Model Information")

    st.write(
        """
        **Classification Model:** XGBoost

        **Regression Model:** XGBoost

        **Classification ROC-AUC:** 99.36%

        **Maximum EMI R²:** 0.9924
        """
    )

    st.divider()

    st.caption(
        "Predictive EMI Risk Analyzer"
    )


# ============================================================
# INPUT FORM
# ============================================================

st.markdown(
    '<div class="section-title">👤 Applicant Information</div>',
    unsafe_allow_html=True,
)

with st.form(
    "emi_prediction_form"
):

    # ========================================================
    # PERSONAL INFORMATION
    # ========================================================

    st.subheader("Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35,
            step=1,
        )

    with col2:

        gender = st.selectbox(
            "Gender",
            [
                "Male",
                "Female",
                "Other",
            ],
        )

    with col3:

        marital_status = st.selectbox(
            "Marital Status",
            [
                "Single",
                "Married",
                "Divorced",
                "Widowed",
            ],
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        education = st.selectbox(
            "Education",
            [
                "High School",
                "Graduate",
                "Post Graduate",
                "Professional",
            ],
        )

    with col2:

        family_size = st.number_input(
            "Family Size",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
        )

    with col3:

        dependents = st.number_input(
            "Dependents",
            min_value=0,
            max_value=20,
            value=1,
            step=1,
        )

    # ========================================================
    # EMPLOYMENT
    # ========================================================

    st.subheader("Employment & Income")

    col1, col2, col3 = st.columns(3)

    with col1:

        monthly_salary = st.number_input(
            "Monthly Salary (₹)",
            min_value=1.0,
            value=75000.0,
            step=1000.0,
        )

    with col2:

        employment_type = st.selectbox(
            "Employment Type",
            [
                "Private",
                "Government",
                "Self-employed",
            ],
        )

    with col3:

        years_of_employment = st.number_input(
            "Years of Employment",
            min_value=0.0,
            max_value=50.0,
            value=8.0,
            step=0.5,
        )

    col1, col2 = st.columns(2)

    with col1:

        company_type = st.selectbox(
            "Company Type",
            [
                "Large Indian",
                "MNC",
                "Mid-size",
                "Startup",
                "Small",
            ],
        )

    with col2:

        house_type = st.selectbox(
            "House Type",
            [
                "Own",
                "Rented",
                "Family",
            ],
        )

    # ========================================================
    # MONTHLY EXPENSES
    # ========================================================

    st.subheader("Monthly Expenses")

    col1, col2, col3 = st.columns(3)

    with col1:

        monthly_rent = st.number_input(
            "Monthly Rent (₹)",
            min_value=0.0,
            value=0.0,
            step=500.0,
        )

    with col2:

        school_fees = st.number_input(
            "School Fees (₹)",
            min_value=0.0,
            value=5000.0,
            step=500.0,
        )

    with col3:

        college_fees = st.number_input(
            "College Fees (₹)",
            min_value=0.0,
            value=0.0,
            step=500.0,
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        travel_expenses = st.number_input(
            "Travel Expenses (₹)",
            min_value=0.0,
            value=4000.0,
            step=500.0,
        )

    with col2:

        groceries_utilities = st.number_input(
            "Groceries & Utilities (₹)",
            min_value=0.0,
            value=12000.0,
            step=500.0,
        )

    with col3:

        other_monthly_expenses = st.number_input(
            "Other Monthly Expenses (₹)",
            min_value=0.0,
            value=5000.0,
            step=500.0,
        )

    # ========================================================
    # EXISTING FINANCIAL OBLIGATIONS
    # ========================================================

    st.subheader("Existing Financial Obligations")

    col1, col2, col3 = st.columns(3)

    with col1:

        existing_loans = st.selectbox(
            "Existing Loans",
            [
                "No",
                "Yes",
            ],
        )

    with col2:

        current_emi_amount = st.number_input(
            "Current EMI Amount (₹)",
            min_value=0.0,
            value=0.0,
            step=500.0,
        )

    with col3:

        credit_score = st.number_input(
        "Credit Score",
        min_value=300.0,
        max_value=900.0,
        value=750.0,
        step=1.0,
        )

    # ========================================================
    # SAVINGS
    # ========================================================

    st.subheader("Savings & Financial Reserves")

    col1, col2 = st.columns(2)

    with col1:

        bank_balance = st.number_input(
            "Bank Balance (₹)",
            min_value=0.0,
            value=150000.0,
            step=5000.0,
        )

    with col2:

        emergency_fund = st.number_input(
            "Emergency Fund (₹)",
            min_value=0.0,
            value=100000.0,
            step=5000.0,
        )

    # ========================================================
    # LOAN REQUEST
    # ========================================================

    st.subheader("EMI / Loan Request")

    col1, col2, col3 = st.columns(3)

    with col1:

        emi_scenario = st.selectbox(
            "EMI Scenario",
            [
                "Home Appliances EMI",
                "Personal Loan EMI",
                "E-commerce Shopping EMI",
                "Education EMI",
                "Vehicle EMI",
            ],
        )

    with col2:

        requested_amount = st.number_input(
            "Requested Loan Amount (₹)",
            min_value=1.0,
            value=300000.0,
            step=5000.0,
        )

    with col3:

        requested_tenure = st.number_input(
            "Requested Tenure (Months)",
            min_value=3,
            max_value=120,
            value=36,
            step=1,
        )

    st.markdown(
        '<p class="small-note">'
        'Enter accurate financial information for a more '
        'meaningful model prediction.'
        '</p>',
        unsafe_allow_html=True,
    )

    # ========================================================
    # SUBMIT
    # ========================================================

    submitted = st.form_submit_button(
        "🔍 Analyze EMI Risk",
        use_container_width=True,
        type="primary",
    )


# ============================================================
# PREDICTION
# ============================================================

if submitted:

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if dependents > family_size:

        st.error(
            "Dependents cannot be greater than family size."
        )

        st.stop()

    if (
        existing_loans == "No"
        and current_emi_amount > 0
    ):

        st.warning(
            "Current EMI is greater than zero while "
            "existing loans is set to No. Please verify "
            "the information."
        )

    # --------------------------------------------------------
    # Create input dictionary
    # --------------------------------------------------------

    input_data = {

        "age": age,

        "gender": gender,

        "marital_status": marital_status,

        "education": education,

        "monthly_salary": monthly_salary,

        "employment_type": employment_type,

        "years_of_employment": years_of_employment,

        "company_type": company_type,

        "house_type": house_type,

        "monthly_rent": monthly_rent,

        "family_size": family_size,

        "dependents": dependents,

        "school_fees": school_fees,

        "college_fees": college_fees,

        "travel_expenses": travel_expenses,

        "groceries_utilities": groceries_utilities,

        "other_monthly_expenses":
            other_monthly_expenses,

        "existing_loans":
            existing_loans,

        "current_emi_amount":
            current_emi_amount,

        "credit_score":
            credit_score,

        "bank_balance":
            bank_balance,

        "emergency_fund":
            emergency_fund,

        "emi_scenario":
            emi_scenario,

        "requested_amount":
            requested_amount,

        "requested_tenure":
            requested_tenure,
    }

    # --------------------------------------------------------
    # Run model
    # --------------------------------------------------------

    with st.spinner(
        "Analyzing financial profile..."
    ):

        try:

            result = predict_emi_risk(
                input_data
            )

        except Exception as error:

            st.error(
                "Prediction could not be completed."
            )

            st.exception(
                error
            )

            st.stop()

    # ========================================================
    # RESULTS
    # ========================================================

    st.divider()

    st.markdown(
        '<div class="section-title">'
        '📊 EMI Risk Assessment'
        '</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # Main metrics
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    risk = result[
        "risk_prediction"
    ]

    decision = result[
        "decision"
    ]

    maximum_emi = result[
        "maximum_monthly_emi"
    ]

    with col1:

        st.metric(
            "Risk Prediction",
            risk.replace(
                "_",
                " "
            ),
        )

    with col2:

        st.metric(
            "Decision",
            decision,
        )

    with col3:

        st.metric(
            "Maximum Monthly EMI",
            f"₹{maximum_emi:,.2f}",
        )

    # --------------------------------------------------------
    # Risk status
    # --------------------------------------------------------

    if risk == "Eligible":

        st.success(
            "✅ The applicant is predicted to be eligible."
        )

    elif risk == "High_Risk":

        st.warning(
            "⚠️ The applicant is classified as high risk."
        )

    else:

        st.error(
            "❌ The applicant is predicted to be not eligible."
        )

    # ========================================================
    # PROBABILITIES
    # ========================================================

    st.subheader(
        "Risk Probability Distribution"
    )

    probabilities = result[
        "risk_probabilities"
    ]

    probability_columns = st.columns(
        len(probabilities)
    )

    for column, (
        class_name,
        probability
    ) in zip(
        probability_columns,
        probabilities.items()
    ):

        with column:

            st.metric(
                class_name.replace(
                    "_",
                    " "
                ),
                f"{probability * 100:.2f}%"
            )

            st.progress(
                float(probability)
            )

    # ========================================================
    # FINANCIAL INSIGHT
    # ========================================================

    st.subheader(
        "Financial Assessment"
    )

    monthly_expenses = (
        monthly_rent
        + school_fees
        + college_fees
        + travel_expenses
        + groceries_utilities
        + other_monthly_expenses
    )

    monthly_outflow = (
        monthly_expenses
        + current_emi_amount
    )

    disposable_income = (
        monthly_salary
        - monthly_outflow
    )

    expense_ratio = (
        monthly_expenses
        / monthly_salary
    )

    emi_ratio = (
        current_emi_amount
        / monthly_salary
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Monthly Expenses",
            f"₹{monthly_expenses:,.0f}",
        )

    with col2:

        st.metric(
            "Monthly Outflow",
            f"₹{monthly_outflow:,.0f}",
        )

    with col3:

        st.metric(
            "Disposable Income",
            f"₹{disposable_income:,.0f}",
        )

    with col4:

        st.metric(
            "Current EMI Ratio",
            f"{emi_ratio * 100:.1f}%",
        )

    # ========================================================
    # RECOMMENDATION
    # ========================================================

    st.subheader(
        "💡 Recommendation"
    )

    st.info(
        result[
            "recommendation"
        ]
    )

    # ========================================================
    # REQUESTED EMI COMPARISON
    # ========================================================

    st.subheader(
        "Requested Loan Assessment"
    )

    # Approximate EMI calculation
    # Used only for UI comparison.
    # The ML model remains responsible for
    # maximum affordable EMI prediction.

    principal = requested_amount

    months = requested_tenure

    annual_interest_rate = 10.5

    monthly_rate = (
        annual_interest_rate
        / 12
        / 100
    )

    if monthly_rate > 0:

        requested_emi = (
            principal
            * monthly_rate
            * (
                (1 + monthly_rate) ** months
            )
            / (
                ((1 + monthly_rate) ** months)
                - 1
            )
        )

    else:

        requested_emi = (
            principal / months
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Requested Amount",
            f"₹{requested_amount:,.0f}",
        )

    with col2:

        st.metric(
            "Tenure",
            f"{requested_tenure} months",
        )

    with col3:

        st.metric(
            "Estimated Requested EMI",
            f"₹{requested_emi:,.2f}",
        )

    if requested_emi <= maximum_emi:

        st.success(
            "The estimated requested EMI is within "
            "the model's predicted maximum affordable EMI."
        )

    else:

        st.warning(
            "The estimated requested EMI is above "
            "the model's predicted maximum affordable EMI. "
            "Consider reducing the loan amount or "
            "increasing the tenure."
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    st.divider()

    st.subheader(
        "Assessment Summary"
    )

    summary_data = {

        "Applicant Age":
            age,

        "Monthly Salary":
            f"₹{monthly_salary:,.0f}",

        "Credit Score":
            f"{credit_score:,.0f}",

        "Requested Amount":
            f"₹{requested_amount:,.0f}",

        "Requested Tenure":
            f"{requested_tenure} months",

        "Predicted Risk":
            risk.replace(
                "_",
                " "
            ),

        "Maximum Affordable EMI":
            f"₹{maximum_emi:,.2f}",
    }

    for (
        label,
        value
    ) in summary_data.items():

        col1, col2 = st.columns(
            [1, 2]
        )

        with col1:

            st.write(
                f"**{label}**"
            )

        with col2:

            st.write(
                value
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Predictive EMI Risk Analyzer • "
    "Machine Learning Based Financial Assessment"
)