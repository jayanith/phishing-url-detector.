import pandas as pd
import os

def prepare_dataset():
    input_file = "data/phiusiil.csv"
    output_file = "processed/combined_urls.csv"

    os.makedirs("processed", exist_ok=True)

    df = pd.read_csv(
        input_file,
        usecols=["URL", "label"],
        low_memory=False
    )

    df = df.rename(columns={"URL": "url"})

    df["url"] = df["url"].astype(str).str.strip()

    df = df[df["url"] != ""]
    df = df[df["url"].str.lower() != "nan"]

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])

    df["label"] = df["label"].map({
        1: 0,
        0: 1
    })

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df = df.drop_duplicates(subset=["url"])

    legitimate = df[df["label"] == 0]
    phishing = df[df["label"] == 1]

    print("Available legitimate URLs:", len(legitimate))
    print("Available phishing URLs:", len(phishing))

    sample_size = min(50000, len(legitimate), len(phishing))

    legitimate = legitimate.sample(n=sample_size, random_state=42)
    phishing = phishing.sample(n=sample_size, random_state=42)

    final_df = pd.concat(
        [legitimate, phishing],
        ignore_index=True
    )

    final_df = final_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    final_df.to_csv(output_file, index=False)

    print("\nStage 1 completed.")
    print("Total URLs:", len(final_df))
    print("Legitimate:", (final_df["label"] == 0).sum())
    print("Phishing:", (final_df["label"] == 1).sum())
    print("Null URLs:", final_df["url"].isna().sum())
    print("Duplicate URLs:", final_df["url"].duplicated().sum())
    print("\nClass distribution:")
    print(final_df["label"].value_counts().sort_index())
    print("\nSample:")
    print(final_df.head(10))
    print("\nSaved to:", output_file)