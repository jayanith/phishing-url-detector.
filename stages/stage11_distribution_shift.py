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
    roc_auc_score
)

from stages.stage2_features import extract_features


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "processed",
    "splits",
    "test.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results",
    "distribution_shift"
)


FEATURE_COLUMNS = [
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


class CharacterCNN(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            32,
            padding_idx=0
        )

        self.conv1 = nn.Conv1d(
            32,
            128,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            128,
            64,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(
            64,
            64
        )

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(
            64,
            1
        )

    def forward(self, x):

        x = self.embedding(x)

        x = x.transpose(1, 2)

        x = torch.relu(
            self.conv1(x)
        )

        x = torch.max_pool1d(
            x,
            2
        )

        x = torch.relu(
            self.conv2(x)
        )

        x = self.pool(x)

        x = x.squeeze(2)

        x = torch.relu(
            self.fc1(x)
        )

        x = self.dropout(x)

        x = self.fc2(x)

        return x.squeeze(1)


def load_cnn():

    model_path = os.path.join(
        MODEL_DIR,
        "char_cnn",
        "char_cnn.pt"
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    vocabulary = checkpoint[
        "char_to_index"
    ]

    vocab_size = checkpoint[
        "vocab_size"
    ]

    max_length = checkpoint[
        "max_length"
    ]

    model = CharacterCNN(
        vocab_size
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    return (
        model,
        vocabulary,
        max_length
    )


def encode_url(
    url,
    vocabulary,
    max_length
):

    sequence = []

    for char in str(url)[:max_length]:

        sequence.append(
            vocabulary.get(
                char,
                vocabulary["<UNK>"]
            )
        )

    if len(sequence) < max_length:

        sequence += [
            vocabulary["<PAD>"]
        ] * (
            max_length - len(sequence)
        )

    return sequence


def predict_cnn(
    urls,
    model,
    vocabulary,
    max_length
):

    encoded_urls = [
        encode_url(
            url,
            vocabulary,
            max_length
        )
        for url in urls
    ]

    tensor = torch.tensor(
        encoded_urls,
        dtype=torch.long
    )

    with torch.no_grad():

        outputs = model(
            tensor
        )

        probabilities = torch.sigmoid(
            outputs
        ).numpy()

    return probabilities


def calculate_metrics(
    labels,
    probabilities
):

    predictions = (
        np.array(probabilities) >= 0.5
    ).astype(int)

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

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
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
        "roc_auc": roc_auc
    }


def load_models():

    model_paths = {

        "logistic_regression":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "logistic_regression.joblib"
        ),

        "random_forest":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "random_forest.joblib"
        ),

        "svm":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "svm.joblib"
        ),

        "xgboost":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "xgboost.joblib"
        ),

        "catboost":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "catboost.joblib"
        )
    }

    models = {}

    for name, path in model_paths.items():

        models[name] = joblib.load(
            path
        )

    return models


def predict_models(
    features,
    urls
):

    models = load_models()

    cnn_model, vocabulary, max_length = (
        load_cnn()
    )

    probabilities = {}

    for name, model in models.items():

        probabilities[name] = (
            model.predict_proba(
                features
            )[:, 1]
        )

    probabilities[
        "character_cnn"
    ] = predict_cnn(
        urls,
        cnn_model,
        vocabulary,
        max_length
    )

    probabilities[
        "hybrid"
    ] = (
        probabilities["xgboost"]
        + probabilities["character_cnn"]
    ) / 2

    ensemble_names = [
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
        "catboost",
        "character_cnn",
        "hybrid"
    ]

    probabilities[
        "ensemble"
    ] = np.mean(
        [
            probabilities[name]
            for name in ensemble_names
        ],
        axis=0
    )

    return probabilities


def create_shifted_dataset(test_df):

    legitimate = test_df[
        test_df["label"] == 0
    ].copy()

    phishing = test_df[
        test_df["label"] == 1
    ].copy()

    legitimate["url_length"] = (
        legitimate["url"]
        .astype(str)
        .str.len()
    )

    phishing["url_length"] = (
        phishing["url"]
        .astype(str)
        .str.len()
    )

    legitimate_count = max(
        1,
        int(len(legitimate) * 0.10)
    )

    phishing_count = max(
        1,
        int(len(phishing) * 0.10)
    )

    legitimate_shifted = (
        legitimate
        .sort_values(
            "url_length",
            ascending=False
        )
        .head(legitimate_count)
    )

    phishing_shifted = (
        phishing
        .sort_values(
            "url_length",
            ascending=False
        )
        .head(phishing_count)
    )

    shifted_df = pd.concat(
        [
            legitimate_shifted,
            phishing_shifted
        ],
        ignore_index=True
    )

    shifted_df = shifted_df.sample(
        frac=1,
        random_state=42
    ).reset_index(
        drop=True
    )

    return shifted_df


def run_stage11():

    print("=" * 60)
    print("STAGE 11 - DISTRIBUTION SHIFT TESTING")
    print("=" * 60)

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    test_df = pd.read_csv(
        TEST_PATH
    )

    print(
        f"\nTotal test URLs: {len(test_df)}"
    )

    shifted_df = create_shifted_dataset(
        test_df
    )

    print(
        f"\nShifted evaluation URLs: "
        f"{len(shifted_df)}"
    )

    print(
        "\nShifted class distribution:"
    )

    print(
        shifted_df["label"]
        .value_counts()
        .sort_index()
    )

    shifted_lengths = (
        shifted_df["url"]
        .astype(str)
        .str.len()
    )

    print(
        "\nShifted URL length statistics:"
    )

    print(
        shifted_lengths.describe()
    )

    shifted_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "shifted_urls.csv"
        ),
        index=False
    )

    original_features = test_df[
        FEATURE_COLUMNS
    ]

    shifted_features = shifted_df[
        FEATURE_COLUMNS
    ]

    original_labels = (
        test_df["label"]
        .astype(int)
        .to_numpy()
    )

    shifted_labels = (
        shifted_df["label"]
        .astype(int)
        .to_numpy()
    )

    original_urls = (
        test_df["url"]
        .astype(str)
        .tolist()
    )

    shifted_urls = (
        shifted_df["url"]
        .astype(str)
        .tolist()
    )

    print(
        "\nRunning predictions..."
    )

    original_probabilities = predict_models(
        original_features,
        original_urls
    )

    shifted_probabilities = predict_models(
        shifted_features,
        shifted_urls
    )

    model_display_names = {

        "logistic_regression":
        "Logistic Regression",

        "random_forest":
        "Random Forest",

        "svm":
        "SVM",

        "xgboost":
        "XGBoost",

        "catboost":
        "CatBoost",

        "character_cnn":
        "Character CNN",

        "hybrid":
        "XGBoost + CNN Hybrid",

        "ensemble":
        "7-Model Ensemble"
    }

    rows = []

    for name, display_name in (
        model_display_names.items()
    ):

        original_metrics = calculate_metrics(
            original_labels,
            original_probabilities[name]
        )

        shifted_metrics = calculate_metrics(
            shifted_labels,
            shifted_probabilities[name]
        )

        rows.append({

            "model":
            display_name,

            "original_accuracy":
            original_metrics["accuracy"],

            "shifted_accuracy":
            shifted_metrics["accuracy"],

            "accuracy_change":
            shifted_metrics["accuracy"]
            - original_metrics["accuracy"],

            "original_precision":
            original_metrics["precision"],

            "shifted_precision":
            shifted_metrics["precision"],

            "original_recall":
            original_metrics["recall"],

            "shifted_recall":
            shifted_metrics["recall"],

            "original_f1":
            original_metrics["f1_score"],

            "shifted_f1":
            shifted_metrics["f1_score"],

            "original_specificity":
            original_metrics["specificity"],

            "shifted_specificity":
            shifted_metrics["specificity"],

            "original_false_positive_rate":
            original_metrics[
                "false_positive_rate"
            ],

            "shifted_false_positive_rate":
            shifted_metrics[
                "false_positive_rate"
            ],

            "original_roc_auc":
            original_metrics["roc_auc"],

            "shifted_roc_auc":
            shifted_metrics["roc_auc"]
        })

    results_df = pd.DataFrame(
        rows
    )

    results_path = os.path.join(
        RESULTS_DIR,
        "distribution_shift_model_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    prediction_rows = []

    for index in range(
        len(shifted_df)
    ):

        row = {

            "url":
            shifted_df.iloc[index]["url"],

            "label":
            shifted_labels[index]
        }

        for name in model_display_names:

            row[
                f"{name}_probability"
            ] = shifted_probabilities[
                name
            ][index]

        prediction_rows.append(
            row
        )

    prediction_df = pd.DataFrame(
        prediction_rows
    )

    prediction_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "shifted_predictions.csv"
        ),
        index=False
    )

    print(
        "\nDistribution Shift Results"
    )

    print(
        "---------------------------"
    )

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    print(
        "\nFiles saved:"
    )

    print(
        os.path.join(
            RESULTS_DIR,
            "shifted_urls.csv"
        )
    )

    print(
        os.path.join(
            RESULTS_DIR,
            "shifted_predictions.csv"
        )
    )

    print(
        results_path
    )

    print(
        "\nStage 11 completed."
    )


if __name__ == "__main__":

    run_stage11()