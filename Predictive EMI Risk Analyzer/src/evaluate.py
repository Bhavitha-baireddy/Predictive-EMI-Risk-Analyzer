from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_data.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MODEL FILES
# ============================================================

CLASSIFIER_PATH = (
    MODEL_DIR
    / "emi_risk_classifier.joblib"
)

ENCODER_PATH = (
    MODEL_DIR
    / "emi_risk_label_encoder.joblib"
)

REGRESSOR_PATH = (
    MODEL_DIR
    / "max_emi_predictor.joblib"
)


# ============================================================
# TARGETS
# ============================================================

CLASSIFICATION_TARGET = "emi_eligibility"
REGRESSION_TARGET = "max_monthly_emi"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n" + "=" * 60)
    print("LOADING EVALUATION DATA")
    print("=" * 60)

    print(
        f"Rows    : {df.shape[0]:,}"
    )

    print(
        f"Columns : {df.shape[1]}"
    )

    return df


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            "Classification model not found."
        )

    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            "Classification label encoder not found."
        )

    if not REGRESSOR_PATH.exists():
        raise FileNotFoundError(
            "Regression model not found."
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
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    X = df.drop(
        columns=[
            CLASSIFICATION_TARGET,
            REGRESSION_TARGET
        ]
    )

    y_classification = df[
        CLASSIFICATION_TARGET
    ]

    y_regression = df[
        REGRESSION_TARGET
    ]

    return (
        X,
        y_classification,
        y_regression
    )


# ============================================================
# CLASSIFICATION EVALUATION
# ============================================================

def evaluate_classification(
    classifier,
    label_encoder,
    X_test,
    y_test
):

    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION")
    print("=" * 60)

    # Convert actual labels into encoded values
    y_test_encoded = (
        label_encoder.transform(
            y_test
        )
    )

    # Generate predictions
    predictions_encoded = (
        classifier.predict(
            X_test
        )
    )

    # Convert predictions back to readable labels
    predictions = (
        label_encoder.inverse_transform(
            predictions_encoded.astype(int)
        )
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test_encoded,
        predictions_encoded
    )

    precision = precision_score(
        y_test_encoded,
        predictions_encoded,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test_encoded,
        predictions_encoded,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test_encoded,
        predictions_encoded,
        average="macro",
        zero_division=0
    )

    print(
        f"\nAccuracy       : {accuracy:.4f}"
    )

    print(
        f"Macro Precision: {precision:.4f}"
    )

    print(
        f"Macro Recall   : {recall:.4f}"
    )

    print(
        f"Macro F1       : {f1:.4f}"
    )

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    roc_auc = None

    try:

        probabilities = (
            classifier.predict_proba(
                X_test
            )
        )

        roc_auc = roc_auc_score(
            y_test_encoded,
            probabilities,
            multi_class="ovr",
            average="macro"
        )

        print(
            f"Macro ROC-AUC  : {roc_auc:.4f}"
        )

    except Exception:

        print(
            "Macro ROC-AUC  : Not available"
        )

    # --------------------------------------------------------
    # Classification Report
    # --------------------------------------------------------

    report = classification_report(
        y_test_encoded,
        predictions_encoded,
        target_names=label_encoder.classes_,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    report_path = (
        OUTPUT_DIR
        / "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_test_encoded,
        predictions_encoded
    )

    print("\nConfusion Matrix:")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=label_encoder.classes_
    )

    display.plot(
        xticks_rotation=30
    )

    plt.title(
        "EMI Risk Classification - Confusion Matrix"
    )

    plt.tight_layout()

    confusion_path = (
        OUTPUT_DIR
        / "confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Save Classification Predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame(
        {
            "actual_risk": y_test.values,
            "predicted_risk": predictions
        }
    )

    prediction_path = (
        OUTPUT_DIR
        / "classification_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    # --------------------------------------------------------
    # Save Classification Metrics
    # --------------------------------------------------------

    metrics = pd.DataFrame(
        [
            {
                "accuracy": accuracy,
                "macro_precision": precision,
                "macro_recall": recall,
                "macro_f1": f1,
                "macro_roc_auc": roc_auc
            }
        ]
    )

    metrics.to_csv(
        OUTPUT_DIR
        / "classification_metrics.csv",
        index=False
    )


# ============================================================
# REGRESSION EVALUATION
# ============================================================

def evaluate_regression(
    regressor,
    X_test,
    y_test
):

    print("\n" + "=" * 60)
    print("REGRESSION EVALUATION")
    print("=" * 60)

    # Generate predictions
    predictions = (
        regressor.predict(
            X_test
        )
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    print(
        f"\nMAE  : {mae:.2f}"
    )

    print(
        f"RMSE : {rmse:.2f}"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    # --------------------------------------------------------
    # Save Regression Predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame(
        {
            "actual_max_monthly_emi": y_test.values,
            "predicted_max_monthly_emi": predictions
        }
    )

    prediction_df[
        "prediction_error"
    ] = (
        prediction_df[
            "actual_max_monthly_emi"
        ]
        -
        prediction_df[
            "predicted_max_monthly_emi"
        ]
    )

    prediction_df.to_csv(
        OUTPUT_DIR
        / "regression_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save Regression Metrics
    # --------------------------------------------------------

    metrics = pd.DataFrame(
        [
            {
                "mae": mae,
                "rmse": rmse,
                "r2": r2
            }
        ]
    )

    metrics.to_csv(
        OUTPUT_DIR
        / "regression_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # Actual vs Predicted Plot
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 6)
    )

    plt.scatter(
        y_test,
        predictions,
        alpha=0.25,
        s=10
    )

    minimum = min(
        y_test.min(),
        predictions.min()
    )

    maximum = max(
        y_test.max(),
        predictions.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel(
        "Actual Maximum EMI"
    )

    plt.ylabel(
        "Predicted Maximum EMI"
    )

    plt.title(
        "Actual vs Predicted Maximum EMI"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "actual_vs_predicted_emi.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("PREDICTIVE EMI RISK ANALYZER")
    print("MODEL EVALUATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load everything
    # --------------------------------------------------------

    df = load_data()

    (
        classifier,
        label_encoder,
        regressor
    ) = load_models()

    (
        X,
        y_classification,
        y_regression
    ) = prepare_features(df)

    # --------------------------------------------------------
    # CLASSIFICATION TEST SPLIT
    # --------------------------------------------------------

    (
        X_class_train,
        X_class_test,
        y_class_train,
        y_class_test
    ) = train_test_split(
        X,
        y_classification,
        test_size=0.20,
        random_state=42,
        stratify=y_classification
    )

    # --------------------------------------------------------
    # REGRESSION TEST SPLIT
    #
    # IMPORTANT:
    # Use the SAME X split for regression so that the
    # features and target rows always correspond correctly.
    # --------------------------------------------------------

    (
        X_reg_train,
        X_reg_test,
        y_reg_train,
        y_reg_test
    ) = train_test_split(
        X,
        y_regression,
        test_size=0.20,
        random_state=42
    )

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    evaluate_classification(
        classifier,
        label_encoder,
        X_class_test,
        y_class_test
    )

    # --------------------------------------------------------
    # Regression
    # --------------------------------------------------------

    evaluate_regression(
        regressor,
        X_reg_test,
        y_reg_test
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nEvaluation files saved to:")

    print(
        "data/processed/evaluation/"
    )

    print("\nGenerated files:")

    print(
        "  classification_report.txt"
    )

    print(
        "  classification_metrics.csv"
    )

    print(
        "  classification_predictions.csv"
    )

    print(
        "  confusion_matrix.png"
    )

    print(
        "  regression_metrics.csv"
    )

    print(
        "  regression_predictions.csv"
    )

    print(
        "  actual_vs_predicted_emi.png"
    )


if __name__ == "__main__":
    main()