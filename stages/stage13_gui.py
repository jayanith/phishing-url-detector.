import os
import joblib
import torch
import torch.nn as nn
import tkinter as tk

from tkinter import messagebox, ttk
from urllib.parse import urlparse

from stages.stage2_features import extract_features


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)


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


class PhishingURLDetector:

    def __init__(self):

        self.xgboost = joblib.load(
            os.path.join(
                MODEL_DIR,
                "traditional",
                "xgboost.joblib"
            )
        )

        checkpoint = torch.load(
            os.path.join(
                MODEL_DIR,
                "char_cnn",
                "char_cnn.pt"
            ),
            map_location="cpu",
            weights_only=False
        )

        self.vocabulary = checkpoint[
            "char_to_index"
        ]

        self.max_length = checkpoint[
            "max_length"
        ]

        self.cnn = CharacterCNN(
            checkpoint["vocab_size"]
        )

        self.cnn.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        self.cnn.eval()

    def encode_url(self, url):

        sequence = []

        for char in str(url)[
            :self.max_length
        ]:

            sequence.append(
                self.vocabulary.get(
                    char,
                    self.vocabulary["<UNK>"]
                )
            )

        if len(sequence) < self.max_length:

            sequence += [
                self.vocabulary["<PAD>"]
            ] * (
                self.max_length
                - len(sequence)
            )

        return sequence

    def predict(self, url):

        features = extract_features(
            url
        )

        xgb_probability = (
            self.xgboost
            .predict_proba(
                [features]
            )[0][1]
        )

        encoded = self.encode_url(
            url
        )

        tensor = torch.tensor(
            [encoded],
            dtype=torch.long
        )

        with torch.no_grad():

            output = self.cnn(
                tensor
            )

            cnn_probability = (
                torch.sigmoid(
                    output
                ).item()
            )

        hybrid_probability = (
            xgb_probability
            + cnn_probability
        ) / 2

        if hybrid_probability >= 0.5:

            prediction = "PHISHING"

        else:

            prediction = "LEGITIMATE"

        return (
            prediction,
            hybrid_probability,
            xgb_probability,
            cnn_probability
        )


def load_comparison_data():

    comparison_path = os.path.join(
        RESULTS_DIR,
        "model_comparison.csv"
    )

    hybrid_path = os.path.join(
        RESULTS_DIR,
        "hybrid_metrics.csv"
    )

    ensemble_path = os.path.join(
        RESULTS_DIR,
        "ensemble_metrics.csv"
    )

    data = []

    if os.path.exists(comparison_path):

        comparison = __import__(
            "pandas"
        ).read_csv(
            comparison_path
        )

        for _, row in comparison.iterrows():

            data.append(
                {
                    "model": str(row["model"]),
                    "accuracy": float(row["accuracy"]),
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1_score": float(row["f1_score"]),
                    "specificity": float(row["specificity"]),
                    "false_positive_rate": float(
                        row["false_positive_rate"]
                    ),
                    "roc_auc": float(row["roc_auc"])
                }
            )

    def add_extra_model(
        path,
        model_name
    ):

        if not os.path.exists(path):

            return

        pandas = __import__(
            "pandas"
        )

        df = pandas.read_csv(
            path
        )

        if len(df) == 0:

            return

        row = df.iloc[0]

        data.append(
            {
                "model": model_name,
                "accuracy": float(
                    row["accuracy"]
                ),
                "precision": float(
                    row["precision"]
                ),
                "recall": float(
                    row["recall"]
                ),
                "f1_score": float(
                    row["f1_score"]
                ),
                "specificity": float(
                    row["specificity"]
                ),
                "false_positive_rate": float(
                    row["false_positive_rate"]
                ),
                "roc_auc": float(
                    row["roc_auc"]
                )
            }
        )

    add_extra_model(
        hybrid_path,
        "XGBoost + CNN Hybrid"
    )

    add_extra_model(
        ensemble_path,
        "7-Model Ensemble"
    )

    return data


def create_gui():

    detector = PhishingURLDetector()

    root = tk.Tk()

    root.title(
        "Phishing URL Detection System"
    )

    root.geometry(
        "1100x750"
    )

    root.minsize(
        800,
        650
    )

    background = "#071A33"
    card = "#0D2747"
    input_bg = "#102F52"
    border = "#1C4B73"

    white = "#F5F9FF"
    light_text = "#B8C9DC"
    muted_text = "#7F9BB7"

    blue = "#2388D9"
    blue_hover = "#176FB8"

    green = "#21C77A"
    red = "#FF5C67"

    root.configure(
        bg=background
    )

    root.grid_rowconfigure(
        0,
        weight=1
    )

    root.grid_columnconfigure(
        0,
        weight=1
    )

    notebook_style = ttk.Style()

    notebook_style.theme_use(
        "default"
    )

    notebook_style.configure(
        "Dark.TNotebook",
        background=background,
        borderwidth=0
    )

    notebook_style.configure(
        "Dark.TNotebook.Tab",
        background=input_bg,
        foreground=light_text,
        padding=[
            25,
            10
        ],
        font=(
            "Arial",
            11,
            "bold"
        )
    )

    notebook_style.map(
        "Dark.TNotebook.Tab",
        background=[
            ("selected", blue)
        ],
        foreground=[
            ("selected", white)
        ]
    )

    notebook = ttk.Notebook(
        root,
        style="Dark.TNotebook"
    )

    notebook.grid(
        row=0,
        column=0,
        sticky="nsew",
        padx=25,
        pady=25
    )

    detection_page = tk.Frame(
        notebook,
        bg=background
    )

    analysis_page = tk.Frame(
        notebook,
        bg=background
    )

    notebook.add(
        detection_page,
        text="  URL Detection  "
    )

    notebook.add(
        analysis_page,
        text="  Comparative Analysis  "
    )

    detection_page.grid_columnconfigure(
        0,
        weight=1
    )

    detection_page.grid_rowconfigure(
        3,
        weight=1
    )

    title = tk.Label(
        detection_page,
        text="PHISHING URL DETECTION",
        font=(
            "Arial",
            25,
            "bold"
        ),
        bg=background,
        fg=white
    )

    title.grid(
        row=0,
        column=0,
        pady=(10, 5)
    )

    subtitle = tk.Label(
        detection_page,
        text="Machine Learning Based URL Security Analysis",
        font=(
            "Arial",
            11
        ),
        bg=background,
        fg=light_text
    )

    subtitle.grid(
        row=1,
        column=0,
        pady=(0, 20)
    )

    input_card = tk.Frame(
        detection_page,
        bg=card,
        highlightbackground=border,
        highlightthickness=1
    )

    input_card.grid(
        row=2,
        column=0,
        sticky="ew",
        padx=35
    )

    input_card.grid_columnconfigure(
        0,
        weight=1
    )

    url_label = tk.Label(
        input_card,
        text="Enter URL",
        font=(
            "Arial",
            12,
            "bold"
        ),
        bg=card,
        fg=white
    )

    url_label.grid(
        row=0,
        column=0,
        sticky="w",
        padx=30,
        pady=(22, 8)
    )

    url_entry = tk.Entry(
        input_card,
        font=(
            "Arial",
            13
        ),
        bg=input_bg,
        fg=white,
        insertbackground=white,
        relief="flat",
        highlightbackground=border,
        highlightcolor=blue,
        highlightthickness=1
    )

    url_entry.grid(
        row=1,
        column=0,
        sticky="ew",
        padx=30,
        ipady=11
    )

    button_frame = tk.Frame(
        input_card,
        bg=card
    )

    button_frame.grid(
        row=2,
        column=0,
        pady=18
    )

    result_card = tk.Frame(
        detection_page,
        bg=card,
        highlightbackground=border,
        highlightthickness=1
    )

    result_card.grid(
        row=3,
        column=0,
        sticky="nsew",
        padx=35,
        pady=(20, 0)
    )

    result_card.grid_columnconfigure(
        0,
        weight=1
    )

    result_card.grid_rowconfigure(
        5,
        weight=1
    )

    result_title = tk.Label(
        result_card,
        text="DETECTION RESULT",
        font=(
            "Arial",
            10,
            "bold"
        ),
        bg=card,
        fg=muted_text
    )

    result_title.grid(
        row=0,
        column=0,
        pady=(22, 5)
    )

    result_label = tk.Label(
        result_card,
        text="Enter a URL to begin",
        font=(
            "Arial",
            23,
            "bold"
        ),
        bg=card,
        fg=light_text
    )

    result_label.grid(
        row=1,
        column=0,
        sticky="ew",
        padx=30,
        pady=5
    )

    probability_label = tk.Label(
        result_card,
        text="",
        font=(
            "Arial",
            12
        ),
        bg=card,
        fg=light_text
    )

    probability_label.grid(
        row=2,
        column=0,
        sticky="ew",
        padx=30,
        pady=5
    )

    progress_style = ttk.Style()

    progress_style.configure(
        "DarkBlue.Horizontal.TProgressbar",
        troughcolor=input_bg,
        background=blue,
        thickness=12
    )

    progress_style.configure(
        "Green.Horizontal.TProgressbar",
        troughcolor=input_bg,
        background=green,
        thickness=12
    )

    progress_style.configure(
        "Red.Horizontal.TProgressbar",
        troughcolor=input_bg,
        background=red,
        thickness=12
    )

    probability_bar = ttk.Progressbar(
        result_card,
        style="DarkBlue.Horizontal.TProgressbar",
        orient="horizontal",
        mode="determinate",
        maximum=100
    )

    probability_bar.grid(
        row=3,
        column=0,
        sticky="ew",
        padx=50,
        pady=15
    )

    detail_label = tk.Label(
        result_card,
        text="",
        font=(
            "Arial",
            10
        ),
        bg=card,
        fg=muted_text,
        justify="center",
        wraplength=800
    )

    detail_label.grid(
        row=4,
        column=0,
        sticky="ew",
        padx=30,
        pady=(5, 20)
    )

    footer = tk.Label(
        detection_page,
        text="URL-only analysis  •  No webpage content is accessed",
        font=(
            "Arial",
            9
        ),
        bg=background,
        fg=muted_text
    )

    footer.grid(
        row=4,
        column=0,
        pady=12
    )

    def detect_url():

        url = url_entry.get().strip()

        if not url:

            messagebox.showwarning(
                "Input Required",
                "Please enter a URL."
            )

            return

        try:

            parsed = urlparse(
                url
            )

            if (
                not parsed.scheme
                or not parsed.netloc
            ):

                messagebox.showwarning(
                    "Invalid URL",
                    "Please enter a valid URL containing http:// or https://"
                )

                return

            (
                prediction,
                hybrid_probability,
                xgb_probability,
                cnn_probability
            ) = detector.predict(
                url
            )

            probability = (
                hybrid_probability * 100
            )

            if prediction == "PHISHING":

                result_label.config(
                    text="⚠  PHISHING",
                    fg=red
                )

                probability_bar.configure(
                    style="Red.Horizontal.TProgressbar"
                )

            else:

                result_label.config(
                    text="✓  LEGITIMATE",
                    fg=green
                )

                probability_bar.configure(
                    style="Green.Horizontal.TProgressbar"
                )

            probability_label.config(
                text=(
                    f"Phishing Probability: "
                    f"{probability:.2f}%"
                )
            )

            probability_bar["value"] = (
                probability
            )

            detail_label.config(
                text=(
                    f"XGBoost: "
                    f"{xgb_probability * 100:.2f}%"
                    f"     |     "
                    f"Character CNN: "
                    f"{cnn_probability * 100:.2f}%"
                )
            )

            result_card.update_idletasks()

            detail_label.config(
                wraplength=max(
                    result_card.winfo_width() - 60,
                    400
                )
            )

        except Exception as error:

            messagebox.showerror(
                "Prediction Error",
                str(error)
            )

    def clear_url():

        url_entry.delete(
            0,
            tk.END
        )

        result_label.config(
            text="Enter a URL to begin",
            fg=light_text
        )

        probability_label.config(
            text=""
        )

        probability_bar.configure(
            style="DarkBlue.Horizontal.TProgressbar"
        )

        probability_bar["value"] = 0

        detail_label.config(
            text=""
        )

        url_entry.focus()

    detect_button = tk.Button(
        button_frame,
        text="CHECK URL",
        command=detect_url,
        font=(
            "Arial",
            11,
            "bold"
        ),
        bg=blue,
        fg=white,
        activebackground=blue_hover,
        activeforeground=white,
        relief="flat",
        cursor="hand2",
        width=18,
        pady=10
    )

    detect_button.grid(
        row=0,
        column=0,
        padx=8
    )

    clear_button = tk.Button(
        button_frame,
        text="CLEAR",
        command=clear_url,
        font=(
            "Arial",
            11
        ),
        bg=input_bg,
        fg=light_text,
        activebackground=border,
        activeforeground=white,
        relief="flat",
        cursor="hand2",
        width=12,
        pady=10
    )

    clear_button.grid(
        row=0,
        column=1,
        padx=8
    )

    url_entry.focus()

    analysis_page.grid_rowconfigure(
        2,
        weight=1
    )

    analysis_page.grid_columnconfigure(
        0,
        weight=1
    )

    analysis_title = tk.Label(
        analysis_page,
        text="MODEL COMPARATIVE ANALYSIS",
        font=(
            "Arial",
            24,
            "bold"
        ),
        bg=background,
        fg=white
    )

    analysis_title.grid(
        row=0,
        column=0,
        pady=(15, 5)
    )

    analysis_subtitle = tk.Label(
        analysis_page,
        text=(
            "Performance comparison on the common test dataset"
        ),
        font=(
            "Arial",
            11
        ),
        bg=background,
        fg=light_text
    )

    analysis_subtitle.grid(
        row=1,
        column=0,
        pady=(0, 18)
    )

    table_frame = tk.Frame(
        analysis_page,
        bg=card,
        highlightbackground=border,
        highlightthickness=1
    )

    table_frame.grid(
        row=2,
        column=0,
        sticky="nsew",
        padx=20,
        pady=5
    )

    table_frame.grid_rowconfigure(
        0,
        weight=1
    )

    table_frame.grid_columnconfigure(
        0,
        weight=1
    )

    columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "false_positive_rate",
        "roc_auc"
    ]

    headings = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Specificity",
        "False Positive Rate",
        "ROC-AUC"
    ]

    tree = ttk.Treeview(
        table_frame,
        columns=columns,
        show="headings",
        height=12
    )

    column_widths = [
        190,
        90,
        90,
        90,
        90,
        100,
        140,
        90
    ]

    for index, column in enumerate(columns):

        tree.heading(
            column,
            text=headings[index]
        )

        tree.column(
            column,
            width=column_widths[index],
            minwidth=70,
            anchor="center"
        )

    tree.column(
        "model",
        anchor="w"
    )

    vertical_scrollbar = ttk.Scrollbar(
        table_frame,
        orient="vertical",
        command=tree.yview
    )

    horizontal_scrollbar = ttk.Scrollbar(
        table_frame,
        orient="horizontal",
        command=tree.xview
    )

    tree.configure(
        yscrollcommand=vertical_scrollbar.set,
        xscrollcommand=horizontal_scrollbar.set
    )

    tree.grid(
        row=0,
        column=0,
        sticky="nsew"
    )

    vertical_scrollbar.grid(
        row=0,
        column=1,
        sticky="ns"
    )

    horizontal_scrollbar.grid(
        row=1,
        column=0,
        sticky="ew"
    )

    tree_style = ttk.Style()

    tree_style.configure(
        "Treeview",
        background=input_bg,
        foreground=white,
        fieldbackground=input_bg,
        rowheight=35,
        font=(
            "Arial",
            10
        )
    )

    tree_style.configure(
        "Treeview.Heading",
        background=blue,
        foreground=white,
        font=(
            "Arial",
            10,
            "bold"
        ),
        padding=8
    )

    tree_style.map(
        "Treeview",
        background=[
            ("selected", "#176FB8")
        ],
        foreground=[
            ("selected", white)
        ]
    )

    tree.tag_configure(
        "hybrid",
        background="#123A5E"
    )

    tree.tag_configure(
        "ensemble",
        background="#183E57"
    )

    def refresh_comparison():

        for item in tree.get_children():

            tree.delete(
                item
            )

        try:

            data = load_comparison_data()

            if not data:

                tree.insert(
                    "",
                    "end",
                    values=(
                        "No results found",
                        "-",
                        "-",
                        "-",
                        "-",
                        "-",
                        "-",
                        "-"
                    )
                )

                return

            for row in data:

                model_name = row[
                    "model"
                ]

                tag = ()

                if model_name == "XGBoost + CNN Hybrid":

                    tag = (
                        "hybrid",
                    )

                elif model_name == "7-Model Ensemble":

                    tag = (
                        "ensemble",
                    )

                tree.insert(
                    "",
                    "end",
                    values=(
                        model_name,
                        f"{row['accuracy'] * 100:.2f}%",
                        f"{row['precision'] * 100:.2f}%",
                        f"{row['recall'] * 100:.2f}%",
                        f"{row['f1_score'] * 100:.2f}%",
                        f"{row['specificity'] * 100:.2f}%",
                        f"{row['false_positive_rate'] * 100:.2f}%",
                        f"{row['roc_auc']:.4f}"
                    ),
                    tags=tag
                )

        except Exception as error:

            messagebox.showerror(
                "Analysis Error",
                str(error)
            )

    refresh_button = tk.Button(
        analysis_page,
        text="REFRESH RESULTS",
        command=refresh_comparison,
        font=(
            "Arial",
            10,
            "bold"
        ),
        bg=blue,
        fg=white,
        activebackground=blue_hover,
        activeforeground=white,
        relief="flat",
        cursor="hand2",
        width=18,
        pady=9
    )

    refresh_button.grid(
        row=3,
        column=0,
        pady=15
    )

    analysis_footer = tk.Label(
        analysis_page,
        text=(
            "Results generated from the Stage 6, Stage 7 and Stage 8 evaluations"
        ),
        font=(
            "Arial",
            9
        ),
        bg=background,
        fg=muted_text
    )

    analysis_footer.grid(
        row=4,
        column=0,
        pady=(0, 10)
    )

    refresh_comparison()

    root.mainloop()


if __name__ == "__main__":

    create_gui()