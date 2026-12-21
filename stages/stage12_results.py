import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc
)


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

PLOTS_DIR = os.path.join(
    RESULTS_DIR,
    "plots"
)


def save_bar_chart(
    df,
    model_column,
    metric_column,
    title,
    ylabel,
    filename
):

    plt.figure(figsize=(11, 6))

    plt.bar(
        df[model_column],
        df[metric_column]
    )

    plt.title(title)

    plt.ylabel(ylabel)

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.ylim(
        0,
        1.05
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            filename
        ),
        dpi=300
    )

    plt.close()


def create_model_comparison_plots():

    path = os.path.join(
        RESULTS_DIR,
        "model_comparison.csv"
    )

    df = pd.read_csv(path)

    metrics = [
        (
            "accuracy",
            "Model Accuracy",
            "Accuracy",
            "model_accuracy.png"
        ),
        (
            "precision",
            "Model Precision",
            "Precision",
            "model_precision.png"
        ),
        (
            "recall",
            "Model Recall",
            "Recall",
            "model_recall.png"
        ),
        (
            "f1_score",
            "Model F1-Score",
            "F1-Score",
            "model_f1.png"
        ),
        (
            "false_positive_rate",
            "False Positive Rate",
            "False Positive Rate",
            "false_positive_rate.png"
        ),
        (
            "roc_auc",
            "ROC-AUC Comparison",
            "ROC-AUC",
            "roc_auc.png"
        )
    ]

    for (
        metric,
        title,
        ylabel,
        filename
    ) in metrics:

        save_bar_chart(
            df,
            "model",
            metric,
            title,
            ylabel,
            filename
        )


def create_roc_curve():

    path = os.path.join(
        RESULTS_DIR,
        "roc_curves.csv"
    )

    if not os.path.exists(path):

        print(
            "ROC curve data not found."
        )

        return

    df = pd.read_csv(path)

    plt.figure(figsize=(9, 7))

    models = df["model"].unique()

    for model in models:

        model_df = df[
            df["model"] == model
        ]

        plt.plot(
            model_df["fpr"],
            model_df["tpr"],
            label=model
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "ROC Curves"
    )

    plt.legend(
        loc="lower right",
        fontsize=8
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            "roc_curves.png"
        ),
        dpi=300
    )

    plt.close()


def create_confusion_matrix_plot(
    matrix_path,
    title,
    filename
):

    if not os.path.exists(
        matrix_path
    ):

        return

    matrix = pd.read_csv(
        matrix_path,
        index_col=0
    )

    values = matrix.values

    plt.figure(
        figsize=(6, 5)
    )

    plt.imshow(
        values
    )

    plt.title(title)

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "Actual Label"
    )

    plt.xticks(
        [0, 1],
        ["Legitimate", "Phishing"]
    )

    plt.yticks(
        [0, 1],
        ["Legitimate", "Phishing"]
    )

    for i in range(2):

        for j in range(2):

            plt.text(
                j,
                i,
                values[i, j],
                ha="center",
                va="center"
            )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            filename
        ),
        dpi=300
    )

    plt.close()


def create_confusion_matrices():

    confusion_dir = os.path.join(
        RESULTS_DIR,
        "confusion_matrices"
    )

    create_confusion_matrix_plot(
        os.path.join(
            confusion_dir,
            "xgboost_cnn_hybrid_confusion_matrix.csv"
        ),
        "XGBoost + CNN Hybrid Confusion Matrix",
        "confusion_matrix_hybrid.png"
    )

    create_confusion_matrix_plot(
        os.path.join(
            confusion_dir,
            "7_model_ensemble_confusion_matrix.csv"
        ),
        "7-Model Ensemble Confusion Matrix",
        "confusion_matrix_ensemble.png"
    )


def create_obfuscation_plot():

    path = os.path.join(
        RESULTS_DIR,
        "obfuscation",
        "obfuscation_model_comparison.csv"
    )

    if not os.path.exists(path):

        return

    df = pd.read_csv(path)

    x = np.arange(
        len(df)
    )

    width = 0.35

    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        x - width / 2,
        df["original_accuracy"],
        width,
        label="Original"
    )

    plt.bar(
        x + width / 2,
        df["obfuscated_accuracy"],
        width,
        label="Obfuscated"
    )

    plt.xticks(
        x,
        df["model"],
        rotation=30,
        ha="right"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "Original vs Obfuscated URL Accuracy"
    )

    plt.ylim(
        0,
        1.05
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            "obfuscation_comparison.png"
        ),
        dpi=300
    )

    plt.close()


def create_distribution_shift_plot():

    path = os.path.join(
        RESULTS_DIR,
        "distribution_shift",
        "distribution_shift_model_comparison.csv"
    )

    if not os.path.exists(path):

        return

    df = pd.read_csv(path)

    x = np.arange(
        len(df)
    )

    width = 0.35

    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        x - width / 2,
        df["original_accuracy"],
        width,
        label="Original Test"
    )

    plt.bar(
        x + width / 2,
        df["shifted_accuracy"],
        width,
        label="Shifted Test"
    )

    plt.xticks(
        x,
        df["model"],
        rotation=30,
        ha="right"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "Original vs Distribution-Shift Accuracy"
    )

    plt.ylim(
        0,
        1.05
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOTS_DIR,
            "distribution_shift_comparison.png"
        ),
        dpi=300
    )

    plt.close()


def create_roc_data():

    prediction_files = {

        "Logistic Regression":
        "logistic_regression_test_predictions.csv",

        "Random Forest":
        "random_forest_test_predictions.csv",

        "SVM":
        "svm_test_predictions.csv",

        "XGBoost":
        "xgboost_test_predictions.csv",

        "CatBoost":
        "catboost_test_predictions.csv",

        "Character CNN":
        os.path.join(
            "char_cnn",
            "char_cnn_test_predictions.csv"
        ),

        "XGBoost + CNN Hybrid":
        os.path.join(
            "hybrid",
            "hybrid_test_predictions.csv"
        ),

        "7-Model Ensemble":
        os.path.join(
            "ensemble",
            "ensemble_test_predictions.csv"
        )
    }

    rows = []

    for model_name, relative_path in (
        prediction_files.items()
    ):

        path = os.path.join(
            BASE_DIR,
            "models",
            relative_path
        )

        if not os.path.exists(path):

            continue

        df = pd.read_csv(path)

        labels = df["label"].to_numpy()

        if "probability" in df.columns:

            probabilities = (
                df["probability"]
                .to_numpy()
            )

        elif "hybrid_probability" in df.columns:

            probabilities = (
                df["hybrid_probability"]
                .to_numpy()
            )

        elif "ensemble_probability" in df.columns:

            probabilities = (
                df["ensemble_probability"]
                .to_numpy()
            )

        else:

            continue

        fpr, tpr, thresholds = (
            roc_curve(
                labels,
                probabilities
            )
        )

        for i in range(
            len(fpr)
        ):

            rows.append({

                "model":
                model_name,

                "fpr":
                fpr[i],

                "tpr":
                tpr[i],

                "threshold":
                thresholds[i]
            })

    if rows:

        roc_df = pd.DataFrame(
            rows
        )

        roc_df.to_csv(
            os.path.join(
                RESULTS_DIR,
                "roc_curves.csv"
            ),
            index=False
        )


def create_summary():

    summary = []

    comparison_path = os.path.join(
        RESULTS_DIR,
        "model_comparison.csv"
    )

    if os.path.exists(
        comparison_path
    ):

        df = pd.read_csv(
            comparison_path
        )

        summary.append(
            "MODEL COMPARISON"
        )

        summary.append(
            df.to_string(
                index=False
            )
        )

    obfuscation_path = os.path.join(
        RESULTS_DIR,
        "obfuscation",
        "obfuscation_model_comparison.csv"
    )

    if os.path.exists(
        obfuscation_path
    ):

        df = pd.read_csv(
            obfuscation_path
        )

        summary.append(
            "\nOBFUSCATION TESTING"
        )

        summary.append(
            df.to_string(
                index=False
            )
        )

    shift_path = os.path.join(
        RESULTS_DIR,
        "distribution_shift",
        "distribution_shift_model_comparison.csv"
    )

    if os.path.exists(
        shift_path
    ):

        df = pd.read_csv(
            shift_path
        )

        summary.append(
            "\nDISTRIBUTION SHIFT TESTING"
        )

        summary.append(
            df.to_string(
                index=False
            )
        )

    summary_path = os.path.join(
        RESULTS_DIR,
        "results_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n\n".join(summary)
        )


def run_stage12():

    print("=" * 60)
    print("STAGE 12 - RESULTS GENERATION")
    print("=" * 60)

    os.makedirs(
        PLOTS_DIR,
        exist_ok=True
    )

    print(
        "\nCreating model comparison plots..."
    )

    create_model_comparison_plots()

    print(
        "Creating ROC curve data..."
    )

    create_roc_data()

    print(
        "Creating ROC curve plot..."
    )

    create_roc_curve()

    print(
        "Creating confusion matrix plots..."
    )

    create_confusion_matrices()

    print(
        "Creating obfuscation comparison..."
    )

    create_obfuscation_plot()

    print(
        "Creating distribution shift comparison..."
    )

    create_distribution_shift_plot()

    print(
        "Creating results summary..."
    )

    create_summary()

    print(
        "\nStage 12 completed."
    )

    print(
        f"\nResults directory:\n{RESULTS_DIR}"
    )

    print(
        f"\nPlots directory:\n{PLOTS_DIR}"
    )

    print(
        "\nGenerated visualization files:"
    )

    for filename in sorted(
        os.listdir(PLOTS_DIR)
    ):

        print(
            filename
        )


if __name__ == "__main__":

    run_stage12()