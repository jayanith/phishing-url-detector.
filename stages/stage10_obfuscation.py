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
from urllib.parse import urlsplit, urlunsplit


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
    "obfuscation"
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

    return model, vocabulary, max_length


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


def cnn_probability(
    url,
    model,
    vocabulary,
    max_length
):

    encoded = encode_url(
        url,
        vocabulary,
        max_length
    )

    tensor = torch.tensor(
        [encoded],
        dtype=torch.long
    )

    with torch.no_grad():

        output = model(
            tensor
        )

        probability = torch.sigmoid(
            output
        ).item()

    return probability


def obfuscate_url(url):

    parts = urlsplit(url)

    path = parts.path

    safe_characters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    for character in path:

        if character in safe_characters:

            encoded_character = (
                "%" + format(
                    ord(character),
                    "02X"
                )
            )

            new_path = path.replace(
                character,
                encoded_character,
                1
            )

            return urlunsplit(
                (
                    parts.scheme,
                    parts.netloc,
                    new_path,
                    parts.query,
                    parts.fragment
                )
            )

    return url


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
        "roc_auc": roc_auc
    }


def run_stage10():

    print("=" * 60)
    print("STAGE 10 - URL OBFUSCATION TESTING")
    print("=" * 60)

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    test_df = pd.read_csv(
        TEST_PATH
    )

    print(
        f"\nTest samples: {len(test_df)}"
    )

    print(
        "\nCreating controlled URL transformations..."
    )

    obfuscated_urls = []

    for url in test_df["url"]:

        obfuscated_urls.append(
            obfuscate_url(url)
        )

    obfuscated_df = test_df.copy()

    obfuscated_df[
        "obfuscated_url"
    ] = obfuscated_urls

    changed_count = (
        obfuscated_df["url"]
        != obfuscated_df["obfuscated_url"]
    ).sum()

    unchanged_count = (
        len(obfuscated_df)
        - changed_count
    )

    print(
        f"URLs transformed: {changed_count}"
    )

    print(
        f"URLs unchanged: {unchanged_count}"
    )

    obfuscated_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "obfuscated_urls.csv"
        ),
        index=False
    )

    traditional_models = {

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

    loaded_models = {}

    for name, path in traditional_models.items():

        loaded_models[name] = joblib.load(
            path
        )

    cnn_model, vocabulary, max_length = load_cnn()

    original_features = test_df[
        FEATURE_COLUMNS
    ]

    original_labels = (
        test_df["label"]
        .astype(int)
        .to_numpy()
    )

    transformed_urls = (
        obfuscated_df[
            "obfuscated_url"
        ]
        .tolist()
    )

    from stages.stage2_features import extract_features

    transformed_features = pd.DataFrame(
        [
            extract_features(url)
            for url in transformed_urls
        ],
        columns=FEATURE_COLUMNS
    )

    original_probabilities = {}
    transformed_probabilities = {}

    print(
        "\nEvaluating traditional models..."
    )

    for name, model in loaded_models.items():

        original_probabilities[name] = (
            model.predict_proba(
                original_features
            )[:, 1]
        )

        transformed_probabilities[name] = (
            model.predict_proba(
                transformed_features
            )[:, 1]
        )

    print(
        "Evaluating Character CNN..."
    )

    original_cnn = []

    transformed_cnn = []

    for url in test_df["url"]:

        original_cnn.append(
            cnn_probability(
                url,
                cnn_model,
                vocabulary,
                max_length
            )
        )

    for url in transformed_urls:

        transformed_cnn.append(
            cnn_probability(
                url,
                cnn_model,
                vocabulary,
                max_length
            )
        )

    original_probabilities[
        "character_cnn"
    ] = np.array(
        original_cnn
    )

    transformed_probabilities[
        "character_cnn"
    ] = np.array(
        transformed_cnn
    )

    original_probabilities[
        "hybrid"
    ] = (
        original_probabilities[
            "xgboost"
        ]
        + original_probabilities[
            "character_cnn"
        ]
    ) / 2

    transformed_probabilities[
        "hybrid"
    ] = (
        transformed_probabilities[
            "xgboost"
        ]
        + transformed_probabilities[
            "character_cnn"
        ]
    ) / 2

    model_names = [
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
        "catboost",
        "character_cnn",
        "hybrid"
    ]

    original_probabilities[
        "ensemble"
    ] = np.mean(
        [
            original_probabilities[name]
            for name in model_names
        ],
        axis=0
    )

    transformed_probabilities[
        "ensemble"
    ] = np.mean(
        [
            transformed_probabilities[name]
            for name in model_names
        ],
        axis=0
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

    for name in model_display_names:

        original_metrics = calculate_metrics(
            original_labels,
            original_probabilities[name]
        )

        transformed_metrics = calculate_metrics(
            original_labels,
            transformed_probabilities[name]
        )

        rows.append({

            "model":
            model_display_names[name],

            "original_accuracy":
            original_metrics["accuracy"],

            "obfuscated_accuracy":
            transformed_metrics["accuracy"],

            "original_precision":
            original_metrics["precision"],

            "obfuscated_precision":
            transformed_metrics["precision"],

            "original_recall":
            original_metrics["recall"],

            "obfuscated_recall":
            transformed_metrics["recall"],

            "original_f1":
            original_metrics["f1_score"],

            "obfuscated_f1":
            transformed_metrics["f1_score"],

            "original_specificity":
            original_metrics["specificity"],

            "obfuscated_specificity":
            transformed_metrics["specificity"],

            "original_false_positive_rate":
            original_metrics[
                "false_positive_rate"
            ],

            "obfuscated_false_positive_rate":
            transformed_metrics[
                "false_positive_rate"
            ],

            "original_roc_auc":
            original_metrics["roc_auc"],

            "obfuscated_roc_auc":
            transformed_metrics["roc_auc"]
        })

    results_df = pd.DataFrame(
        rows
    )

    results_path = os.path.join(
        RESULTS_DIR,
        "obfuscation_model_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    prediction_rows = []

    for index in range(
        len(test_df)
    ):

        row = {
            "url":
            test_df.iloc[index]["url"],

            "obfuscated_url":
            obfuscated_df.iloc[index][
                "obfuscated_url"
            ],

            "label":
            original_labels[index]
        }

        for name in model_display_names:

            row[
                f"{name}_original_probability"
            ] = original_probabilities[
                name
            ][index]

            row[
                f"{name}_obfuscated_probability"
            ] = transformed_probabilities[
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
            "obfuscation_predictions.csv"
        ),
        index=False
    )

    print(
        "\nObfuscation Results"
    )

    print(
        "-------------------"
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
            "obfuscated_urls.csv"
        )
    )

    print(
        os.path.join(
            RESULTS_DIR,
            "obfuscation_predictions.csv"
        )
    )

    print(
        results_path
    )

    print(
        "\nStage 10 completed."
    )


if __name__ == "__main__":

    run_stage10()