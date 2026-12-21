import pandas as pd
import os
from sklearn.model_selection import train_test_split


def split_dataset():
    urls_file = "processed/combined_urls.csv"
    features_file = "processed/url_features.csv"
    output_dir = "processed/splits"

    os.makedirs(output_dir, exist_ok=True)

    urls_df = pd.read_csv(urls_file)
    features_df = pd.read_csv(features_file)

    if len(urls_df) != len(features_df):
        raise ValueError(
            "URL dataset and feature dataset have different row counts."
        )

    if not urls_df["label"].equals(features_df["label"]):
        raise ValueError(
            "URL labels and feature labels do not match."
        )

    feature_columns = [
        column
        for column in features_df.columns
        if column not in ["url", "label"]
    ]

    print("Dataset Analysis")
    print("----------------")
    print("Total URLs:", len(urls_df))
    print("Total features:", len(feature_columns))

    print("\nClass distribution:")
    print(
        urls_df["label"]
        .value_counts()
        .sort_index()
    )

    print("\nClass percentages:")
    print(
        (
            urls_df["label"]
            .value_counts(normalize=True)
            .sort_index()
            * 100
        ).round(2)
    )

    print(
        "\nDuplicate URLs:",
        urls_df["url"].duplicated().sum()
    )

    print(
        "Duplicate feature rows:",
        features_df[feature_columns].duplicated().sum()
    )

    print(
        "Missing URL values:",
        urls_df["url"].isnull().sum()
    )

    print(
        "Missing feature values:",
        features_df[feature_columns].isnull().sum().sum()
    )

    print("\nURL statistics:")
    print(
        urls_df["url"]
        .str.len()
        .describe()
    )

    indices = urls_df.index

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=urls_df.loc[indices, "label"],
        random_state=42
    )

    validation_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=urls_df.loc[temp_idx, "label"],
        random_state=42
    )

    train_df = features_df.loc[
        train_idx,
        ["url"] + feature_columns + ["label"]
    ].copy()

    validation_df = features_df.loc[
        validation_idx,
        ["url"] + feature_columns + ["label"]
    ].copy()

    test_df = features_df.loc[
        test_idx,
        ["url"] + feature_columns + ["label"]
    ].copy()

    train_df.to_csv(
        f"{output_dir}/train.csv",
        index=False
    )

    validation_df.to_csv(
        f"{output_dir}/validation.csv",
        index=False
    )

    test_df.to_csv(
        f"{output_dir}/test.csv",
        index=False
    )

    print("\nSplit Results")
    print("------------")
    print("Training:", len(train_df))
    print("Validation:", len(validation_df))
    print("Test:", len(test_df))

    print("\nTraining class distribution:")
    print(
        train_df["label"]
        .value_counts()
        .sort_index()
    )

    print("\nValidation class distribution:")
    print(
        validation_df["label"]
        .value_counts()
        .sort_index()
    )

    print("\nTest class distribution:")
    print(
        test_df["label"]
        .value_counts()
        .sort_index()
    )

    print("\nFiles saved:")
    print(f"{output_dir}/train.csv")
    print(f"{output_dir}/validation.csv")
    print(f"{output_dir}/test.csv")


if __name__ == "__main__":
    split_dataset()