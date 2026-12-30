# Customer Lifetime Value Prediction

[![tests](https://github.com/SumitYesade22/Customer-Lifetime-Value-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/SumitYesade22/Customer-Lifetime-Value-Prediction/actions/workflows/tests.yml)

**[Live Demo](https://clv-dashboard.victoriousflower-6b31bc60.eastasia.azurecontainerapps.io)** (the first visit can take a little time, because the app sleeps when nobody uses it)

This project predicts how much each customer of an online store will spend in the next 12 months. A business can use it to decide whom to reward, keep or win back.

It is a complete system, not only a notebook: data cleaning, features, segments, a model, a monthly pipeline, monitoring, retraining, a dashboard and automatic builds.

> **The data is synthetic.** It is a made-up Indian online store (2021 to 2025, about 30,000 customers and 195,000 orders). The results show that the method and the system work. They are not proof of accuracy on real customers.

## Results

The model was tested once on the year 2025, after all choices were made on 2024.

The baseline is a simple rule: "a customer will spend the same as in the last 12 months".

| Measure | Baseline | Model | Meaning |
|---|---|---|---|
| Spearman correlation | 0.421 | **0.536** | Are customers ranked in the right order? Higher is better |
| Top 10% revenue capture | 47.5% | **51.3%** | Share of all revenue that came from the 10% of customers ranked highest. Higher is better |
| Mean absolute error | Rs. 9,204 | **Rs. 7,278** | Typical error per customer. Lower is better |
| Predicted total / actual total | 1.38 | **1.05** | Closer to 1 is better |

**Where the model is weak**

- Customers with only one order are hard to predict.
- In the "New or occasional" segment, the model has a higher error than the baseline.

## Retention

Customers are grouped by the quarter of their first order (a cohort). For each group, I count how many bought again in each of the next 12 months. On the synthetic data, about 16% buy in the month after their first order and about 13% in the twelfth month, averaged over the groups.

## Churn risk

A customer churns if they bought in the last 12 months but place no delivered order in the next 6 months. Every recent customer gets a risk between 0% and 100%. From 45% up, the customer is marked "at risk".

The model is logistic regression with 6 features (orders, days since the last order, how late the next order is, tenure, orders in the last 90 days and the trend of the gaps between orders) and the month of the prediction.

**Test on 2025**, used once, with the seven months January to July together. The simple rule marks the same number of customers, the ones with the most days since their last order.

| Measure | Simple rule | Model |
|---|---|---|
| AUC | 0.713 | **0.764** |
| Precision | 0.67 | **0.70** |
| Recall | 0.79 | **0.83** |

- The model is better than the simple rule, but not by a large amount.
- The first model learned only from January and July, and predicted too little churn in other months. Training on every month and adding the month fixed most of this.
- LightGBM was only slightly better than logistic regression, so the simpler model was chosen.
- About 6 in 10 customers are marked at risk, so the dashboard lists them by predicted spend.

## What the dashboard shows

| Tab | Content |
|---|---|
| Overview | Total predicted spend, the four customer segments and what to do with each |
| Customers | Top spenders, biggest expected drop and growth, search and CSV download |
| Retention | How many new customers buy again in each month after their first order |
| Churn | Customers at risk, biggest predicted spend first, with a segment filter and CSV download |
| Model health | Past predictions compared with real spend, data drift and run history |
| Upload data | Add new monthly files. It needs a password |

## How it works

```mermaid
flowchart LR
    A[Raw tables in Postgres] --> B[Clean and join]
    B --> C[Features before the cutoff date]
    C --> D[Segments]
    C --> E[LightGBM model]
    C --> J[Churn model]
    J --> F
    D --> F[Predictions]
    E --> F
    F --> G[Dashboard]
    F --> H[Monitoring]
    H --> I[Retrain and compare]
    I -->|a person approves| E
```

**Cutoff date.** Features use only the 12 months before this date. The target uses only the 12 months after it. A test changes the data after the cutoff and checks that no feature changes, so the model cannot see the future.

| Purpose | Cutoff dates |
|---|---|
| Train | Five dates from January 2022 to January 2023 |
| Validation | January 2024 |
| Test, used once | January 2025 |

**Features.** 21 features were built and 8 were kept: orders, spend, spend in the last 90 days, days since the last order, how late the next order is, tenure, units per order and GST number.

**Segments.** K-Means on recency, frequency and spend gives four groups: Champions, Regulars, New or occasional, and Lapsed.

**Model.** LightGBM with Tweedie loss. This loss suits spend data, where many customers spend nothing and a few spend a lot. It was compared with the baseline, Lasso, Random Forest and a small neural network. Using the segments inside the model did not give a clear gain, so the model does not use them.

## Automation

| Workflow | When it runs | What it does |
|---|---|---|
| `tests.yml` | Every push and pull request | Runs the tests. On `main`, also builds the Docker image and pushes it to Docker Hub |
| `monthly.yml` | 3rd day of each month, or by hand | Makes new spend and churn predictions, updates retention and checks for drift |
| `retrain.yml` | Every quarter, or by hand | Compares a new model with the current one |

- A new model is used only when a person asks for it, and the old one is kept for rollback.
- Running the same month again replaces its results, so there are no duplicates.
- The dashboard runs on Azure Container Apps. Moving a new image to Azure is a manual step for now.

## Tools

Python, pandas, scikit-learn, LightGBM, SHAP, Streamlit, Plotly, PostgreSQL (Neon), pytest, Docker, GitHub Actions, Docker Hub and Azure Container Apps.

## Run it on your computer

You need Python 3.12.

```bash
git clone https://github.com/SumitYesade22/Customer-Lifetime-Value-Prediction.git
cd Customer-Lifetime-Value-Prediction
pip install -r requirements.txt
python -m pytest
```

The tests do not need any data or database.

**Data.** Data files are not stored in Git. First download the source files listed in [data/README.md](data/README.md), then run:

```bash
python scripts/convert_uci.py
python scripts/generate_synthetic.py
python scripts/check_synthetic.py
```

**Model.** Run the notebooks in order, from `01` to `09`. They create the processed data and the saved models. Notebook `11` covers retention, and `12` to `15` cover churn. `scripts/upload_models.py` trains the churn model.

**Monthly predictions**

```bash
python pipelines/monthly_run.py
python pipelines/monthly_run.py --cutoff 2025-03-01
python pipelines/monthly_run.py --replay 2025
```

**Retraining**

```bash
python pipelines/retrain.py
python pipelines/retrain.py --deploy
python pipelines/retrain.py --rollback
```

**Database and dashboard.** Create a `.env` file with your own values:

```
DATABASE_URL=your Postgres connection string
UPLOAD_PASSWORD=a password for the upload tab
```

Then load the data and models once, make predictions and open the dashboard:

```bash
python scripts/upload_to_db.py
python scripts/upload_models.py
python pipelines/monthly_run.py --source db
streamlit run app/dashboard.py
```

## Folders

| Folder | Content |
|---|---|
| `notebooks/` | Data study, feature selection, models and test results |
| `src/clv/` | Final code for cleaning, features, segments, training, churn, retention and monitoring |
| `pipelines/` | Monthly run and retraining |
| `app/` | Dashboard |
| `scripts/` | Data generation and one-time uploads |
| `sql/` | Database tables |
| `tests/` | Automated tests |

The design is explained in [ARCHITECTURE.md](ARCHITECTURE.md).

## Limits and next steps

- The data is synthetic, so real customers may behave differently.
- The target is revenue, not profit, because there is no cost data.
- The churn model is not retrained or checked automatically yet.
- The drift rule is simple. It also warns for normal growth and when Diwali moves to another month.
- Next: deploy to Azure automatically, track experiments with MLflow and handle very large buyers separately.
