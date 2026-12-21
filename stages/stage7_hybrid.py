import os
import joblib
import numpy as np
import pandas as pd
import torch

from stages.stage5_char_cnn import CharacterCNN


def calculate_metrics(labels, predictions, probabilities):
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_auc_score
    )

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


def load_xgboost_predictions():
    path = (
        "models/traditional/"
        "xgboost_test_predictions.csv"
    )

    df = pd.read_csv(path)

    return df


def load_cnn_predictions():
    path = (
        "models/char_cnn/"
        "char_cnn_test_predictions.csv"
    )

    df = pd.read_csv(path)

    return df


def build_hybrid():

    print("Stage 7 - XGBoost + Character CNN Hybrid")
    print("--------------------------------")

    xgb_df = load_xgboost_predictions()
    cnn_df = load_cnn_predictions()

    if len(xgb_df) != len(cnn_df):
        raise ValueError(
            "XGBoost and CNN prediction files "
            "have different numbers of rows."
        )

    if not np.array_equal(
        xgb_df["label"].values,
        cnn_df["label"].values
    ):
        raise ValueError(
            "Labels do not match between "
            "XGBoost and CNN predictions."
        )

    if not np.array_equal(
        xgb_df["url"].values,
        cnn_df["url"].values
    ):
        raise ValueError(
            "URLs do not match between "
            "XGBoost and CNN predictions."
        )

    xgb_probability = xgb_df[
        "probability"
    ].values

    cnn_probability = cnn_df[
        "probability"
    ].values

    labels = xgb_df[
        "label"
    ].values

    hybrid_probability = (
        xgb_probability +
        cnn_probability
    ) / 2.0

    hybrid_prediction = (
        hybrid_probability >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        labels,
        hybrid_prediction,
        hybrid_probability
    )

    results = pd.DataFrame({
        "url": xgb_df["url"],
        "label": labels,
        "xgboost_probability": xgb_probability,
        "cnn_probability": cnn_probability,
        "hybrid_probability": hybrid_probability,
        "prediction": hybrid_prediction
    })

    os.makedirs(
        "models/hybrid",
        exist_ok=True
    )

    results.to_csv(
        "models/hybrid/"
        "hybrid_test_predictions.csv",
        index=False
    )

    metrics_df = pd.DataFrame([
        {
            "model": "xgboost_cnn_hybrid",
            **metrics
        }
    ])

    metrics_df.to_csv(
        "results/hybrid_metrics.csv",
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
        "xgboost_cnn_hybrid_confusion_matrix.csv"
    )

    print()
    print("Hybrid Model Results")
    print("--------------------------------")
    print(
        f"Accuracy:           {metrics['accuracy']:.6f}"
    )
    print(
        f"Precision:          {metrics['precision']:.6f}"
    )
    print(
        f"Recall:             {metrics['recall']:.6f}"
    )
    print(
        f"F1-score:           {metrics['f1_score']:.6f}"
    )
    print(
        f"Specificity:        {metrics['specificity']:.6f}"
    )
    print(
        f"False Positive Rate:{metrics['false_positive_rate']:.6f}"
    )
    print(
        f"ROC-AUC:            {metrics['roc_auc']:.6f}"
    )

    print()
    print("Confusion Matrix")
    print(confusion_matrix_df)

    print()
    print("Stage 7 completed.")
    print(
        "Hybrid predictions saved: "
        "models/hybrid/hybrid_test_predictions.csv"
    )