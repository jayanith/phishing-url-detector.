import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

from stages.stage5_char_cnn import CharacterCNN


def calculate_metrics(labels, predictions, probabilities):
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions
    ).ravel()

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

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


def evaluate_traditional_models(test_df):
    feature_columns = [
        column
        for column in test_df.columns
        if column not in ["url", "label"]
    ]

    X_test = test_df[feature_columns]
    y_test = test_df["label"].values

    model_names = [
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
        "catboost"
    ]

    results = []

    for model_name in model_names:

        print(f"Evaluating {model_name}...")

        model_path = (
            f"models/traditional/{model_name}.joblib"
        )

        model = joblib.load(model_path)

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        metrics = calculate_metrics(
            y_test,
            predictions,
            probabilities
        )

        metrics["model"] = model_name

        results.append(metrics)

    return results


def load_char_cnn_predictions(test_df):

    prediction_path = (
        "models/char_cnn/"
        "char_cnn_test_predictions.csv"
    )

    predictions_df = pd.read_csv(
        prediction_path
    )

    labels = predictions_df["label"].values

    probabilities = predictions_df[
        "probability"
    ].values

    predictions = predictions_df[
        "prediction"
    ].values

    metrics = calculate_metrics(
        labels,
        predictions,
        probabilities
    )

    metrics["model"] = "character_cnn"

    return metrics


def save_confusion_matrix(
    model_name,
    metrics
):

    os.makedirs(
        "results/confusion_matrices",
        exist_ok=True
    )

    matrix = np.array([
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]]
    ])

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "Actual Legitimate",
            "Actual Phishing"
        ],
        columns=[
            "Predicted Legitimate",
            "Predicted Phishing"
        ]
    )

    matrix_df.to_csv(
        f"results/confusion_matrices/"
        f"{model_name}_confusion_matrix.csv"
    )


def save_roc_data(
    model_name,
    labels,
    probabilities
):

    fpr, tpr, thresholds = roc_curve(
        labels,
        probabilities
    )

    roc_df = pd.DataFrame({
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "threshold": thresholds
    })

    os.makedirs(
        "results/roc_data",
        exist_ok=True
    )

    roc_df.to_csv(
        f"results/roc_data/"
        f"{model_name}_roc.csv",
        index=False
    )


def evaluate_all_models():

    print("Stage 6 - Model Evaluation")
    print("--------------------------------")

    test_path = (
        "processed/splits/test.csv"
    )

    test_df = pd.read_csv(test_path)

    print(
        f"Test samples: {len(test_df)}"
    )

    all_results = []

    traditional_results = evaluate_traditional_models(
        test_df
    )

    all_results.extend(
        traditional_results
    )

    print("Evaluating character_cnn...")

    cnn_metrics = load_char_cnn_predictions(
        test_df
    )

    all_results.append(
        cnn_metrics
    )

    results_df = pd.DataFrame(
        all_results
    )

    results_df = results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "specificity",
            "false_positive_rate",
            "roc_auc",
            "tn",
            "fp",
            "fn",
            "tp"
        ]
    ]

    os.makedirs(
        "results",
        exist_ok=True
    )

    results_df.to_csv(
        "results/model_comparison.csv",
        index=False
    )

    for _, row in results_df.iterrows():

        save_confusion_matrix(
            row["model"],
            row.to_dict()
        )

    for model_name in [
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
        "catboost"
    ]:

        prediction_path = (
            f"models/traditional/"
            f"{model_name}_test_predictions.csv"
        )

        prediction_df = pd.read_csv(
            prediction_path
        )

        save_roc_data(
            model_name,
            prediction_df["label"].values,
            prediction_df["probability"].values
        )

    cnn_predictions = pd.read_csv(
        "models/char_cnn/"
        "char_cnn_test_predictions.csv"
    )

    save_roc_data(
        "character_cnn",
        cnn_predictions["label"].values,
        cnn_predictions["probability"].values
    )

    print()
    print("Model Comparison")
    print("--------------------------------")

    display_columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "false_positive_rate",
        "roc_auc"
    ]

    print(
        results_df[
            display_columns
        ].to_string(index=False)
    )

    print()
    print("Stage 6 completed.")
    print(
        "Results saved: "
        "results/model_comparison.csv"
    )