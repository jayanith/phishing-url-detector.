import pandas as pd
import os
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def train_models():
    train_file = "processed/splits/train.csv"
    validation_file = "processed/splits/validation.csv"
    test_file = "processed/splits/test.csv"

    model_dir = "models/traditional"
    os.makedirs(model_dir, exist_ok=True)

    train_df = pd.read_csv(train_file)
    validation_df = pd.read_csv(validation_file)
    test_df = pd.read_csv(test_file)

    feature_columns = [
        "url_length",
        "domain_length",
        "path_length",
        "query_length",
        "fragment_length",
        "num_dots",
        "num_hyphens",
        "num_underscores",
        "num_slashes",
        "num_digits",
        "num_alpha",
        "num_special_chars",
        "num_at_symbols",
        "num_question_marks",
        "num_equals",
        "num_ampersands",
        "num_percent",
        "num_subdomains",
        "num_query_params",
        "path_depth",
        "has_ip_address",
        "is_https",
        "has_port",
        "num_suspicious_keywords",
        "num_encoded_chars",
        "has_percent_encoding",
        "has_hex_sequence",
        "double_slash_in_path",
        "url_entropy"
    ]

    X_train = train_df[feature_columns]
    y_train = train_df["label"]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df["label"]

    X_test = test_df[feature_columns]
    y_test = test_df["label"]

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                probability=True,
                random_state=42
            ))
        ]),

        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ),

        "catboost": CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.1,
            loss_function="Logloss",
            verbose=False,
            random_seed=42
        )
    }

    print("Stage 4 - Traditional ML Models")
    print("--------------------------------")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_validation))
    print("Test samples:", len(X_test))
    print("Features:", len(feature_columns))

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        validation_probability = model.predict_proba(
            X_validation
        )[:, 1]

        test_probability = model.predict_proba(
            X_test
        )[:, 1]

        validation_prediction = (
            validation_probability >= 0.5
        ).astype(int)

        test_prediction = (
            test_probability >= 0.5
        ).astype(int)

        validation_output = pd.DataFrame({
            "url": validation_df["url"],
            "label": y_validation,
            "probability": validation_probability,
            "prediction": validation_prediction
        })

        test_output = pd.DataFrame({
            "url": test_df["url"],
            "label": y_test,
            "probability": test_probability,
            "prediction": test_prediction
        })

        validation_output.to_csv(
            f"{model_dir}/{name}_validation_predictions.csv",
            index=False
        )

        test_output.to_csv(
            f"{model_dir}/{name}_test_predictions.csv",
            index=False
        )

        joblib.dump(
            model,
            f"{model_dir}/{name}.joblib"
        )

        print(f"{name} completed.")
        print(
            f"Model saved: "
            f"{model_dir}/{name}.joblib"
        )

    print("\nStage 4 completed.")
    print(
        "All five traditional ML models "
        "have been trained and saved."
    )


if __name__ == "__main__":
    train_models()