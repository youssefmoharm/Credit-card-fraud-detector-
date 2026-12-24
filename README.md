# FraudGuard: Credit Card Fraud Detection

[![CI](https://github.com/youssefmoharm/Credit-card-fraud-detector-/actions/workflows/ci.yml/badge.svg)](https://github.com/youssefmoharm/Credit-card-fraud-detector-/actions/workflows/ci.yml)

**Live demo:** https://credit-card-fraud-detector-zeta.vercel.app

![FraudGuard web demo: threshold at 0.85 catches 81% of fraud with no false alarms on the test rows](docs/web.png)

FraudGuard is a web demo and a Streamlit app for training and comparing fraud-detection models on credit card transactions. It is built around the problem that makes fraud detection hard: fraud is rare (0.17% of transactions in the well-known [ULB/Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)), so a model that never flags anything is 99.8% "accurate". The app trains several models with class balancing, then evaluates them on untouched, realistically imbalanced test data using the metrics that matter for rare events.

The full project report is in [`Credit Card Fraud Detection.pdf`](Credit%20Card%20Fraud%20Detection.pdf).

## Features

- **Data**: upload a CSV/Excel file (for example the 284,807-row `creditcard.csv`, target `Class`) or generate a synthetic dataset with the same schema. Rows with missing values, duplicates and non-numeric columns are handled and reported.
- **Exploration**: class balance, summary statistics, correlation of each feature with fraud.
- **Training**: Logistic Regression, Random Forest and k-Nearest Neighbours, with random undersampling, SMOTE or no balancing.
- **Evaluation** (Streamlit, see [screenshot](docs/evaluation.png)): precision-recall and ROC curves against a no-skill baseline, confusion matrix, classification report, Random Forest feature importance.
- **Prediction**: score a single transaction, starting from a real fraud or legitimate example from the data.

## Web demo

The live demo is a static page in `public/` backed by a small Flask API (`api/index.py`) on Vercel. It trains the three models on 20,000 synthetic transactions when the function starts, then lets you:

- switch class balancing (undersampling, SMOTE, none) and the fraud rate, and retrain;
- compare models on held-out data by PR AUC, with the no-skill line drawn on the precision-recall chart;
- **move the decision threshold** and watch caught fraud, missed fraud and false alarms change on the real test rows;
- score a single transaction, starting from a known fraud or legitimate row, after changing its amount or its most important features.

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/api/model?balancing=&fraud_rate=` | | Metrics, curves, test-set scores, examples, feature importance |
| `POST` | `/api/train` | `{balancing, fraud_rate}` | Same as above for other settings |
| `POST` | `/api/predict` | `{features: {Time, V1..V28, Amount}, balancing?, fraud_rate?}` | Fraud probability from each model |

`balancing` is `undersample`, `smote` or `none`; `fraud_rate` is `0.002`, `0.005`, `0.01` or `0.02`.

## How evaluation works (and why it changed)

```mermaid
flowchart LR
  D[Clean data] --> S{Stratified split}
  S -- 80% --> TR[Training split]
  S -- 20%, real fraud rate --> TE[Test split]
  TR --> P["Pipeline: StandardScaler -> sampler -> model"]
  P --> M[Fitted model]
  TE --> E[Precision, recall, F1, PR AUC, ROC AUC]
  M --> E
```

The test split is taken **first** and keeps the real fraud rate. Scaling and resampling live inside an `imblearn` pipeline, so they are fitted on training rows only.

The original version undersampled the **whole** dataset before splitting. On a synthetic dataset with 100,000 rows and 0.2% fraud, that approach tested on just 98 rows (half of them fraud) and reported precision of about 0.86. Evaluated correctly on a 20,000-row test set with the real ratio, the same undersampled Random Forest has precision of **0.014**: almost every transaction it flags is legitimate. That gap is the reason the app now ranks models by **PR AUC** and shows a no-skill baseline. (Numbers from `make_synthetic_transactions(100_000, fraud_rate=0.002)`; real-data results will differ.)

## Project structure

| Path | Purpose |
|---|---|
| `public/` | Web demo front end (HTML, CSS, vanilla JS) |
| `api/index.py` | Flask API for the web demo |
| `app.py` | Vercel entrypoint (imports the Flask app) |
| `streamlit_app.py` | Streamlit interface (5 pages) |
| `fraudguard/data.py` | Loading, validation, synthetic data generator |
| `fraudguard/pipeline.py` | Leak-free training pipelines and evaluation |
| `tests/` | Unit tests plus an end-to-end Streamlit `AppTest` |
| `legacy/` | The original single-file script, kept for reference |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Web demo at http://127.0.0.1:5174
pip install -r requirements.txt
python api/index.py

# Streamlit app (upload your own CSV, e.g. the Kaggle creditcard.csv)
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

25 tests cover the web API (payload shape, both classes in the examples, input validation, and that the demo model clears the no-skill baseline by a wide margin), data validation, the synthetic generator, that the test set keeps the real class ratio, that the scaler never sees test rows, that every model beats the no-skill baseline, and a full click-through of the Streamlit UI. CI runs them on Python 3.11 to 3.13.

## Deploy

**Vercel (web demo):** the repository is linked to a Vercel project. Vercel detects the Flask app in `app.py` and serves `public/` from its CDN; every push to `main` deploys. No secrets are needed.

**Streamlit Community Cloud (optional):** New app → this repository → main file `streamlit_app.py`, requirements file `requirements-streamlit.txt`.

## Limitations

- The Streamlit app's metrics use a fixed 0.5 threshold; the web demo lets you move it.
- The synthetic data is for demonstration; it is generated by `sklearn.datasets.make_classification`, not drawn from real transactions.
- Models are retrained in each browser session; nothing is persisted.

## Licence

[MIT](LICENSE). Copyright Youssef Moharm, Bassma Ashraf and Mostafa Kassab.
