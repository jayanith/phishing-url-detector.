import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)


def calculate_metrics(labels, predictions, probabilities):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions
    ).ravel()

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    roc_auc = roc_auc_score(
        labels,
        probabilities
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "roc_auc": roc_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def load_prediction(path):
    return pd.read_csv(path)


def build_ensemble():

    print("Stage 8 - 7-Model Ensemble")
    print("--------------------------------")

    prediction_files = {
        "logistic_regression":
            "models/traditional/"
            "logistic_regression_test_predictions.csv",

        "random_forest":
            "models/traditional/"
            "random_forest_test_predictions.csv",

        "svm":
            "models/traditional/"
            "svm_test_predictions.csv",

        "xgboost":
            "models/traditional/"
            "xgboost_test_predictions.csv",

        "catboost":
            "models/traditional/"
            "catboost_test_predictions.csv",

        "character_cnn":
            "models/char_cnn/"
            "char_cnn_test_predictions.csv",

        "xgboost_cnn_hybrid":
            "models/hybrid/"
            "hybrid_test_predictions.csv"
    }

    predictions = {}

    for model_name, path in prediction_files.items():

        print(f"Loading {model_name}...")

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Prediction file not found: {path}"
            )

        predictions[model_name] = load_prediction(path)

    reference = predictions[
        "logistic_regression"
    ]

    reference_urls = reference["url"].values
    reference_labels = reference["label"].values

    probability_columns = []

    for model_name, df in predictions.items():

        if len(df) != len(reference):
            raise ValueError(
                f"{model_name} has a different "
                "number of test samples."
            )

        if not np.array_equal(
            df["url"].values,
            reference_urls
        ):
            raise ValueError(
                f"URLs do not match for {model_name}."
            )

        if not np.array_equal(
            df["label"].values,
            reference_labels
        ):
            raise ValueError(
                f"Labels do not match for {model_name}."
            )

        if model_name == "xgboost_cnn_hybrid":
            probability = df[
                "hybrid_probability"
            ].values
        else:
            probability = df[
                "probability"
            ].values

        probability_columns.append(
            probability
        )

    probability_matrix = np.column_stack(
        probability_columns
    )

    ensemble_probability = np.mean(
        probability_matrix,
        axis=1
    )

    ensemble_prediction = (
        ensemble_probability >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        reference_labels,
        ensemble_prediction,
        ensemble_probability
    )

    results = pd.DataFrame({
        "url": reference_urls,
        "label": reference_labels,

        "logistic_regression_probability":
            probability_matrix[:, 0],

        "random_forest_probability":
            probability_matrix[:, 1],

        "svm_probability":
            probability_matrix[:, 2],

        "xgboost_probability":
            probability_matrix[:, 3],

        "catboost_probability":
            probability_matrix[:, 4],

        "character_cnn_probability":
            probability_matrix[:, 5],

        "xgboost_cnn_hybrid_probability":
            probability_matrix[:, 6],

        "ensemble_probability":
            ensemble_probability,

        "prediction":
            ensemble_prediction
    })

    os.makedirs(
        "models/ensemble",
        exist_ok=True
    )

    results.to_csv(
        "models/ensemble/"
        "ensemble_test_predictions.csv",
        index=False
    )

    metrics_df = pd.DataFrame([
        {
            "model": "7_model_ensemble",
            **metrics
        }
    ])

    os.makedirs(
        "results",
        exist_ok=True
    )

    metrics_df.to_csv(
        "results/ensemble_metrics.csv",
        index=False
    )

    confusion_matrix_df = pd.DataFrame(
        [
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]]
        ],
        index=[
            "Actual Legitimate",
            "Actual Phishing"
        ],
        columns=[
            "Predicted Legitimate",
            "Predicted Phishing"
        ]
    )

    os.makedirs(
        "results/confusion_matrices",
        exist_ok=True
    )

    confusion_matrix_df.to_csv(
        "results/confusion_matrices/"
        "7_model_ensemble_confusion_matrix.csv"
    )

    print()
    print("Ensemble Results")
    print("--------------------------------")

    print(
        f"Accuracy:            {metrics['accuracy']:.6f}"
    )

    print(
        f"Precision:           {metrics['precision']:.6f}"
    )

    print(
        f"Recall:              {metrics['recall']:.6f}"
    )

    print(
        f"F1-score:            {metrics['f1_score']:.6f}"
    )

    print(
        f"Specificity:         {metrics['specificity']:.6f}"
    )

    print(
        f"False Positive Rate: {metrics['false_positive_rate']:.6f}"
    )

    print(
        f"ROC-AUC:             {metrics['roc_auc']:.6f}"
    )

    print()
    print("Confusion Matrix")
    print(confusion_matrix_df)

    print()
    print("Stage 8 completed.")

    print(
        "Ensemble predictions saved: "
        "models/ensemble/ensemble_test_predictions.csv"
    )