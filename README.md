# FraudGuard: Credit Card Fraud Detection

[![CI](https://github.com/youssefmoharm/Credit-card-fraud-detector-/actions/workflows/ci.yml/badge.svg)](https://github.com/youssefmoharm/Credit-card-fraud-detector-/actions/workflows/ci.yml)

**Live demo:** https://credit-card-fraud-detector-zeta.vercel.app

![FraudGuard web demo: on real held-out transactions, XGBoost catches 73 of 95 frauds with 8 false alarms](docs/web.png)

FraudGuard is a web demo and a Streamlit app for training and comparing fraud-detection models on credit card transactions. It is built around the problem that makes fraud detection hard: fraud is rare (0.17% of transactions in the well-known [ULB/Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)), so a model that never flags anything is 99.8% "accurate". The app trains several models, then evaluates them on untouched test data at the real fraud rate, using the metrics that matter for rare events.

## Results on real transactions

Trained and tested on the [Kaggle/ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 card payments, 492 of them fraud. The test set is 55,133 transactions with 95 frauds, and it was scored once, after every choice had been made.

| Model | PR AUC (cross-validation) | PR AUC (test) | Precision | Recall | Frauds caught | False alarms |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.851** | **0.842** | **0.90** | **0.77** | 73 of 95 | 8 |
| Random Forest | 0.839 | 0.818 | 0.86 | 0.80 | 76 of 95 | 12 |
| K-Nearest Neighbors | 0.781 | 0.741 | 0.90 | 0.74 | 70 of 95 | 8 |
| Logistic Regression | 0.742 | 0.728 | 0.77 | 0.76 | 72 of 95 | 22 |

How to read these numbers:

- **They are not exact.** With only 95 test frauds, the 95% intervals for XGBoost are 0.84 to 0.96 for precision and 0.68 to 0.84 for recall. XGBoost and Random Forest are close; XGBoost was picked because it led in cross-validation.
- **Balancing did not help.** Every model scored best in cross-validation with no resampling. For XGBoost, SMOTE gave 0.837 and undersampling 0.692, against 0.851 without either. Choosing the decision threshold did the job instead.
- **It holds up on later transactions.** Trained on the first 80% of the period and tested on the last 20%, XGBoost with the same threshold has precision 0.93 and recall 0.76 (56 of 74 frauds, 4 false alarms).
- **The data is old and small.** It covers two days in September 2013, so this says nothing about today's fraud.

To reproduce it, download `creditcard.csv` from Kaggle and run `python scripts/train_real.py creditcard.csv` (about 8 minutes on 4 cores). The script documents each step, and writes the results and the model to `fraudguard/real/`.

The full project report is in [`Credit Card Fraud Detection.pdf`](Credit%20Card%20Fraud%20Detection.pdf).

## Features

- **Data**: upload a CSV/Excel file (for example the 284,807-row `creditcard.csv`, target `Class`) or generate a synthetic dataset with the same schema. Rows with missing values, duplicates and non-numeric columns are handled and reported.
- **Exploration**: class balance, summary statistics, correlation of each feature with fraud.
- **Training**: Logistic Regression, Random Forest, k-Nearest Neighbours and XGBoost, with random undersampling, SMOTE or no balancing.
- **Evaluation** (Streamlit, see [screenshot](docs/evaluation.png)): precision-recall and ROC curves against a no-skill baseline, confusion matrix, classification report, feature importance for the tree models.
- **Prediction**: score a single transaction, starting from a real fraud or legitimate example from the data.

## Web demo

The live demo is a static page in `public/` backed by a small Flask API (`api/index.py`) on Vercel. It opens on the real-data results above and lets you:

- compare models on held-out data by PR AUC, with the no-skill line drawn on the precision-recall chart;
- **move the decision threshold** and watch caught fraud, missed fraud and false alarms change on the real test rows;
- score a single transaction, starting from a known fraud or legitimate row, after changing its amount or its most important features;
- switch to 20,000 synthetic transactions, change class balancing (undersampling, SMOTE, none) and the fraud rate, and train the four models live.

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/api/model?data=&balancing=&fraud_rate=` | | Metrics, curves, test-set scores, examples, feature importance |
| `POST` | `/api/train` | `{balancing, fraud_rate}` | Same as above, trained on synthetic rows |
| `POST` | `/api/predict` | `{features: {V1..V28, Amount}, data?, balancing?, fraud_rate?}` | Fraud probability: from XGBoost for real data, from each model for synthetic |

`data` is `real` (default) or `synthetic`, which also needs `Time` to score a row. The other two apply to synthetic data: `balancing` is `undersample`, `smote` or `none`; `fraud_rate` is `0.002`, `0.005`, `0.01` or `0.02`.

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

The original version undersampled the **whole** dataset before splitting, so it tested on a set that was half fraud. Repeating that on the real data gives a precision of **0.97** on 190 test rows. The same model wrongly flags 3.3% of legitimate transactions, so at the real fraud rate its precision is **0.05**: about 19 of every 20 alerts are false. That gap is why the app ranks models by **PR AUC** and shows a no-skill baseline.

## Project structure

| Path | Purpose |
|---|---|
| `public/` | Web demo front end (HTML, CSS, vanilla JS) |
| `api/index.py` | Flask API for the web demo |
| `app.py` | Vercel entrypoint (imports the Flask app) |
| `streamlit_app.py` | Streamlit interface (5 pages) |
| `fraudguard/data.py` | Loading, validation, synthetic data generator |
| `fraudguard/pipeline.py` | Leak-free training pipelines and evaluation |
| `fraudguard/real_model.py`, `fraudguard/real/` | The real-data results and the trained XGBoost model |
| `scripts/train_real.py` | Trains and tests on the Kaggle dataset |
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

30 tests cover the web API (payload shape, both classes in the examples, input validation, and that the demo model clears the no-skill baseline by a wide margin, and that the real-data table matches the stored test scores), data validation, the synthetic generator, that the test set keeps the real class ratio, that the scaler never sees test rows, that every model beats the no-skill baseline, and a full click-through of the Streamlit UI. CI runs them on Python 3.11 to 3.13.

## Deploy

**Vercel (web demo):** the repository is linked to a Vercel project. Vercel detects the Flask app in `app.py` and serves `public/` from its CDN; every push to `main` deploys. No secrets are needed.

**Streamlit Community Cloud (optional):** New app → this repository → main file `streamlit_app.py`, requirements file `requirements-streamlit.txt`.

## Limitations

- The Streamlit app and the synthetic mode report metrics at a fixed 0.5 threshold; the web demo lets you move it.
- V1 to V28 are anonymised components, so the model cannot explain a decision in terms a bank would recognise.
- The synthetic data is for demonstration; it is generated by `sklearn.datasets.make_classification`, not drawn from real transactions.
- Models trained in the Streamlit app last for one browser session; nothing is persisted.

## Licence

[MIT](LICENSE). Copyright Youssef Moharm, Bassma Ashraf and Mostafa Kassab.
