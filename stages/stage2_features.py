import os
import re
import math
import pandas as pd
from urllib.parse import urlparse


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR,
    "processed",
    "combined_urls.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "processed",
    "url_features.csv"
)


SUSPICIOUS_KEYWORDS = {
    "login",
    "signin",
    "verify",
    "verification",
    "account",
    "password",
    "credential",
    "bank",
    "paypal",
    "wallet",
    "recover",
    "unlock",
    "authentication",
    "payment"
}


def calculate_entropy(text):
    if not text:
        return 0.0

    frequencies = {}

    for char in text:
        frequencies[char] = frequencies.get(char, 0) + 1

    entropy = 0.0
    length = len(text)

    for count in frequencies.values():
        probability = count / length
        entropy -= probability * math.log2(probability)

    return entropy


def extract_features(url):

    url = str(url).strip()

    parsed = urlparse(url)

    hostname = parsed.hostname or ""

    path = parsed.path or ""

    query = parsed.query or ""

    fragment = parsed.fragment or ""

    full_url = url

    feature_values = []

    feature_values.append(len(full_url))

    feature_values.append(len(hostname))

    feature_values.append(len(path))

    feature_values.append(len(query))

    feature_values.append(len(fragment))

    feature_values.append(full_url.count("."))

    feature_values.append(full_url.count("-"))

    feature_values.append(full_url.count("_"))

    feature_values.append(full_url.count("/"))

    feature_values.append(sum(c.isdigit() for c in full_url))

    feature_values.append(sum(c.isalpha() for c in full_url))

    feature_values.append(
        sum(
            not c.isalnum() and not c.isspace()
            for c in full_url
        )
    )

    feature_values.append(full_url.count("@"))

    feature_values.append(full_url.count("?"))

    feature_values.append(full_url.count("="))

    feature_values.append(full_url.count("&"))

    feature_values.append(full_url.count("%"))

    host_parts = [
        part for part in hostname.split(".")
        if part
    ]

    subdomain_count = max(
        len(host_parts) - 2,
        0
    )

    feature_values.append(subdomain_count)

    feature_values.append(
        len(
            [x for x in query.split("&") if x]
        )
    )

    path_depth = len(
        [x for x in path.split("/") if x]
    )

    feature_values.append(path_depth)

    ip_pattern = (
        r"^(?:\d{1,3}\.){3}\d{1,3}$"
    )

    feature_values.append(
        int(
            re.match(
                ip_pattern,
                hostname
            ) is not None
        )
    )

    feature_values.append(
        int(
            parsed.scheme.lower() == "https"
        )
    )

    feature_values.append(
        int(
            parsed.port is not None
            if hostname
            else False
        )
    )

    lowercase_url = full_url.lower()

    keyword_count = sum(
        lowercase_url.count(keyword)
        for keyword in SUSPICIOUS_KEYWORDS
    )

    feature_values.append(keyword_count)

    encoded_matches = re.findall(
        r"%[0-9a-fA-F]{2}",
        full_url
    )

    feature_values.append(
        len(encoded_matches)
    )

    feature_values.append(
        int(len(encoded_matches) > 0)
    )

    hex_matches = re.findall(
        r"(?:0x[0-9a-fA-F]+)",
        full_url
    )

    feature_values.append(
        int(len(hex_matches) > 0)
    )

    path_double_slash = (
        int("//" in path)
    )

    feature_values.append(
        path_double_slash
    )

    feature_values.append(
        calculate_entropy(full_url)
    )

    return feature_values


def create_features():

    df = pd.read_csv(INPUT_PATH)

    feature_names = [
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

    feature_rows = []

    for url in df["url"]:
        feature_rows.append(
            extract_features(url)
        )

    feature_df = pd.DataFrame(
        feature_rows,
        columns=feature_names
    )

    result = pd.concat(
        [
            df[["url", "label"]].reset_index(drop=True),
            feature_df
        ],
        axis=1
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Stage 2 completed.")
    print(
        f"Total URLs: {len(result)}"
    )

    print(
        f"Total features: {len(feature_names)}"
    )

    print(
        f"Feature shape: {result.shape}"
    )

    print(
        f"Missing values: "
        f"{result.isnull().sum().sum()}"
    )

    print(
        f"Saved to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    create_features()