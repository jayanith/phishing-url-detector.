import os
import joblib
import pandas as pd
import torch
import torch.nn as nn
from urllib.parse import urlparse

from stages.stage2_features import extract_features


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

COMBINED_PATH = os.path.join(
    BASE_DIR,
    "processed",
    "combined_urls.csv"
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "processed",
    "splits",
    "train.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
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


def normalize_url(url):

    return str(url).strip().lower()


def get_domain(url):

    try:

        parsed = urlparse(url)

        return (
            parsed.hostname or ""
        ).lower()

    except Exception:

        return ""


def url_exists(url, dataset):

    normalized_url = normalize_url(
        url
    )

    normalized_dataset_urls = (
        dataset["url"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return normalized_dataset_urls.eq(
        normalized_url
    ).any()


def domain_exists(url, dataset):

    target_domain = get_domain(
        url
    )

    if not target_domain:

        return False

    domains = set(
        dataset["url"].apply(
            get_domain
        )
    )

    return target_domain in domains


def encode_url(
    url,
    vocabulary,
    max_length=200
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


def predict_cnn(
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


def test_unseen_url():

    print("=" * 60)
    print("STAGE 9 - NEW URL TESTING")
    print("=" * 60)

    url = input(
        "\nEnter a URL to test: "
    ).strip()

    if not url:

        print("No URL entered.")

        return

    combined_df = pd.read_csv(
        COMBINED_PATH
    )

    train_df = pd.read_csv(
        TRAIN_PATH
    )

    normalized_url = normalize_url(
        url
    )

    exact_seen = url_exists(
        normalized_url,
        combined_df
    )

    domain_seen = domain_exists(
        normalized_url,
        train_df
    )

    print("\nURL Analysis")
    print("-" * 60)

    print(
        "URL:",
        url
    )

    print(
        "Domain:",
        get_domain(url)
    )

    if exact_seen:

        print(
            "Exact URL status: Seen"
        )

    else:

        print(
            "Exact URL status: Unseen"
        )

    if domain_seen:

        print(
            "Domain status: Seen in training data"
        )

    else:

        print(
            "Domain status: Unseen in training data"
        )

    features = extract_features(
        url
    )

    feature_df = pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS
    )

    models = {

        "Logistic Regression":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "logistic_regression.joblib"
        ),

        "Random Forest":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "random_forest.joblib"
        ),

        "SVM":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "svm.joblib"
        ),

        "XGBoost":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "xgboost.joblib"
        ),

        "CatBoost":
        os.path.join(
            MODEL_DIR,
            "traditional",
            "catboost.joblib"
        )
    }

    probabilities = {}

    print("\nModel Predictions")
    print("-" * 60)

    for name, model_path in models.items():

        model = joblib.load(
            model_path
        )

        probability = model.predict_proba(
            feature_df
        )[0][1]

        probabilities[name] = probability

        prediction = (
            "Phishing"
            if probability >= 0.5
            else "Legitimate"
        )

        print(
            f"{name}: "
            f"{prediction} "
            f"(Probability: {probability:.4f})"
        )

    cnn_model, vocabulary, max_length = load_cnn()

    cnn_probability = predict_cnn(
        url,
        cnn_model,
        vocabulary,
        max_length
    )

    probabilities[
        "Character CNN"
    ] = cnn_probability

    cnn_prediction = (
        "Phishing"
        if cnn_probability >= 0.5
        else "Legitimate"
    )

    print(
        f"Character CNN: "
        f"{cnn_prediction} "
        f"(Probability: {cnn_probability:.4f})"
    )

    xgb_probability = probabilities[
        "XGBoost"
    ]

    hybrid_probability = (
        xgb_probability +
        cnn_probability
    ) / 2

    hybrid_prediction = (
        "Phishing"
        if hybrid_probability >= 0.5
        else "Legitimate"
    )

    print(
        f"XGBoost + CNN Hybrid: "
        f"{hybrid_prediction} "
        f"(Probability: {hybrid_probability:.4f})"
    )

    ensemble_probability = (
        probabilities[
            "Logistic Regression"
        ]
        + probabilities[
            "Random Forest"
        ]
        + probabilities[
            "SVM"
        ]
        + probabilities[
            "XGBoost"
        ]
        + probabilities[
            "CatBoost"
        ]
        + cnn_probability
        + hybrid_probability
    ) / 7

    ensemble_prediction = (
        "Phishing"
        if ensemble_probability >= 0.5
        else "Legitimate"
    )

    print(
        f"7-Model Ensemble: "
        f"{ensemble_prediction} "
        f"(Probability: {ensemble_probability:.4f})"
    )

    print("\nFinal Prediction")
    print("-" * 60)

    print(
        ensemble_prediction
    )

    print(
        "\nNote: This is a model prediction "
        "for a new URL. It is not a verified "
        "ground-truth label."
    )


if __name__ == "__main__":

    test_unseen_url()