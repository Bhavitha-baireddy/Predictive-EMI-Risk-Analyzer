from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBClassifier, XGBRegressor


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

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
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
            f"Modeling dataset not found:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n" + "=" * 60)
    print("LOADING MODELING DATA")
    print("=" * 60)

    print(f"Rows    : {df.shape[0]:,}")
    print(f"Columns : {df.shape[1]}")

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df, target):

    X = df.drop(
        columns=[
            CLASSIFICATION_TARGET,
            REGRESSION_TARGET
        ]
    )

    y = df[target]

    return X, y


# ============================================================
# GET COLUMN TYPES
# ============================================================

def get_column_types(X):

    categorical_columns = X.select_dtypes(
        include=[
            "object",
            "category",
            "string"
        ]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include=[
            "int64",
            "int32",
            "float64",
            "float32"
        ]
    ).columns.tolist()

    return numerical_columns, categorical_columns


# ============================================================
# PREPROCESSOR
# ============================================================

def build_preprocessor(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    if scale_numeric:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

    else:

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                )
            ]
        )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ],
        remainder="drop"
    )


# ============================================================
# CLASSIFICATION MODELS
# ============================================================

def build_classification_models():

    return {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                max_depth=18,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            ),

        "XGBoost":
            XGBClassifier(
                n_estimators=250,
                max_depth=7,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="multi:softprob",
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=42
            )
    }


# ============================================================
# REGRESSION MODELS
# ============================================================

def build_regression_models():

    return {

        "Ridge Regression":
            Ridge(
                alpha=1.0
            ),

        "XGBoost":
            XGBRegressor(
                n_estimators=250,
                max_depth=7,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=42
            )
    }


# ============================================================
# CLASSIFICATION TRAINING
# ============================================================

def train_classification(df):

    print("\n" + "=" * 60)
    print("EMI RISK CLASSIFICATION")
    print("=" * 60)

    X, y = prepare_features(
        df,
        CLASSIFICATION_TARGET
    )

    # Encode target labels
    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y)

    print("\nClass Mapping:")

    for class_name, class_number in zip(
        label_encoder.classes_,
        label_encoder.transform(
            label_encoder.classes_
        )
    ):
        print(
            f"{class_name} -> {class_number}"
        )

    numerical_columns, categorical_columns = (
        get_column_types(X)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(
        f"\nTraining rows : {len(X_train):,}"
    )

    print(
        f"Testing rows  : {len(X_test):,}"
    )

    models = build_classification_models()

    results = []

    best_model = None
    best_score = -1
    best_name = None

    for name, model in models.items():

        print(
            f"\nTraining {name}..."
        )

        preprocessor = build_preprocessor(
            numerical_columns,
            categorical_columns,
            scale_numeric=(
                name == "Logistic Regression"
            )
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        roc_auc = None

        try:

            probabilities = (
                pipeline.predict_proba(
                    X_test
                )
            )

            roc_auc = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="macro"
            )

        except Exception:

            roc_auc = None

        results.append(
            {
                "model": name,
                "accuracy": accuracy,
                "macro_precision": precision,
                "macro_recall": recall,
                "macro_f1": f1,
                "roc_auc": roc_auc
            }
        )

        print(
            f"Accuracy       : {accuracy:.4f}"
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

        if roc_auc is not None:

            print(
                f"Macro ROC-AUC  : {roc_auc:.4f}"
            )

        # Select using Macro F1
        if f1 > best_score:

            best_score = f1
            best_model = pipeline
            best_name = name

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="macro_f1",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("CLASSIFICATION MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False
        )
    )

    # Save classifier
    classifier_path = (
        MODEL_DIR
        / "emi_risk_classifier.joblib"
    )

    joblib.dump(
        best_model,
        classifier_path
    )

    # Save label encoder
    label_encoder_path = (
        MODEL_DIR
        / "emi_risk_label_encoder.joblib"
    )

    joblib.dump(
        label_encoder,
        label_encoder_path
    )

    # Save results
    results_df.to_csv(
        MODEL_DIR
        / "classification_results.csv",
        index=False
    )

    # Save metadata
    metadata = {
        "model": best_name,
        "selection_metric": "macro_f1",
        "score": float(best_score),
        "target": CLASSIFICATION_TARGET,
        "classes": label_encoder.classes_.tolist()
    }

    with open(
        MODEL_DIR / "classification_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        f"\nBest classifier : {best_name}"
    )

    print(
        f"Best Macro F1  : {best_score:.4f}"
    )

    print(
        f"Classifier saved: {classifier_path}"
    )

    return results_df


# ============================================================
# REGRESSION TRAINING
# ============================================================

def train_regression(df):

    print("\n" + "=" * 60)
    print("MAXIMUM EMI REGRESSION")
    print("=" * 60)

    X, y = prepare_features(
        df,
        REGRESSION_TARGET
    )

    numerical_columns, categorical_columns = (
        get_column_types(X)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print(
        f"\nTraining rows : {len(X_train):,}"
    )

    print(
        f"Testing rows  : {len(X_test):,}"
    )

    models = build_regression_models()

    results = []

    best_model = None
    best_score = float("-inf")
    best_name = None

    for name, model in models.items():

        print(
            f"\nTraining {name}..."
        )

        preprocessor = build_preprocessor(
            numerical_columns,
            categorical_columns,
            scale_numeric=(
                name == "Ridge Regression"
            )
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(
            X_test
        )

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

        results.append(
            {
                "model": name,
                "mae": mae,
                "rmse": rmse,
                "r2": r2
            }
        )

        print(
            f"MAE  : {mae:.2f}"
        )

        print(
            f"RMSE : {rmse:.2f}"
        )

        print(
            f"R²   : {r2:.4f}"
        )

        if r2 > best_score:

            best_score = r2
            best_model = pipeline
            best_name = name

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="r2",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("REGRESSION MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False
        )
    )

    # Save best regression model
    regressor_path = (
        MODEL_DIR
        / "max_emi_predictor.joblib"
    )

    joblib.dump(
        best_model,
        regressor_path
    )

    # Save results
    results_df.to_csv(
        MODEL_DIR
        / "regression_results.csv",
        index=False
    )

    # Save metadata
    metadata = {
        "model": best_name,
        "selection_metric": "r2",
        "score": float(best_score),
        "target": REGRESSION_TARGET
    }

    with open(
        MODEL_DIR / "regression_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        f"\nBest regressor : {best_name}"
    )

    print(
        f"Best R²        : {best_score:.4f}"
    )

    print(
        f"Regressor saved: {regressor_path}"
    )

    return results_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("PREDICTIVE EMI RISK ANALYZER")
    print("MODEL TRAINING PIPELINE")
    print("=" * 60)

    df = load_data()

    train_classification(df)

    train_regression(df)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nGenerated models:")

    print("  models/emi_risk_classifier.joblib")
    print("  models/emi_risk_label_encoder.joblib")
    print("  models/max_emi_predictor.joblib")

    print("\nGenerated evaluation files:")

    print("  models/classification_results.csv")
    print("  models/regression_results.csv")

    print("\nGenerated metadata:")

    print("  models/classification_metadata.json")
    print("  models/regression_metadata.json")


if __name__ == "__main__":
    main()