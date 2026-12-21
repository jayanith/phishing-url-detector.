# Phishing URL Detection System

A machine-learning desktop application that detects whether a URL is phishing or legitimate.

The project combines handcrafted URL features with XGBoost and a Character CNN. It includes a Tkinter interface, model comparisons, evaluation plots, obfuscation testing, and distribution-shift analysis.

## Features

- Phishing and legitimate URL classification
- XGBoost and Character CNN hybrid model
- Individual and hybrid probability scores
- Tkinter desktop interface
- Comparative model analysis
- ROC curves and confusion matrices
- Obfuscation and distribution-shift testing

## Models

- Logistic Regression
- Random Forest
- Support Vector Machine
- XGBoost
- CatBoost
- Character CNN
- XGBoost + CNN hybrid
- Seven-model ensemble

### Hybrid Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 99.75% |
| Precision | 100.00% |
| Recall | 99.51% |
| F1-Score | 99.75% |
| ROC-AUC | 99.83% |
| False Positive Rate | 0.00% |

## Technologies

- Python
- Tkinter
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost
- PyTorch
- Matplotlib
- Joblib

## Project Structure

```text
phishing-url-detector-v2/
├── data/
│   └── phiusiil.csv
├── models/
│   ├── char_cnn/
│   └── traditional/
├── processed/
├── results/
│   ├── plots/
│   ├── confusion_matrices/
│   ├── distribution_shift/
│   └── obfuscation/
├── stages/
│   ├── stage1_dataset.py
│   ├── stage2_features.py
│   ├── stage3_split.py
│   ├── stage4_traditional_ml.py
│   ├── stage5_char_cnn.py
│   ├── stage6_evaluation.py
│   ├── stage7_hybrid.py
│   ├── stage8_ensemble.py
│   ├── stage9_unseen.py
│   ├── stage10_obfuscation.py
│   ├── stage11_distribution_shift.py
│   ├── stage12_results.py
│   └── stage13_gui.py
└── main.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/jayanith/phishing-url-detector..git
cd phishing-url-detector.
```

### 2. Create a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib joblib torch xgboost catboost
```

## Run the Application

```bash
python main.py
```

The application includes:

- **URL Detection:** Enter a URL and receive a classification
- **Comparative Analysis:** View model metrics and evaluation plots

## Prediction Process

1. The URL is converted into handcrafted features.
2. XGBoost calculates its phishing probability.
3. The URL characters are encoded and passed to the Character CNN.
4. The XGBoost and CNN probabilities are averaged.
5. A probability of `0.5` or higher is classified as phishing.

## Extracted Features

- URL and domain lengths
- Path, query, and fragment lengths
- Dot, slash, hyphen, underscore, and digit counts
- IP address format
- HTTPS usage
- Suspicious keywords
- URL entropy
- Encoded and hexadecimal characters
- Subdomain count
- Path depth
- Special character count

## Dataset

The project uses `data/phiusiil.csv` for training and evaluation.

## Limitations

- Predictions are probabilistic and may not detect every phishing URL.
- The model may not recognize newly emerging techniques.
- Results should be combined with DNS, domain reputation, and browser security checks.
- This project is intended for educational and research purposes.

## Future Improvements

- Add live URL reputation APIs
- Deploy as a web application
- Add DNS and domain-age checks
- Support batch URL analysis
- Add PDF or CSV reports
- Improve prediction explainability
