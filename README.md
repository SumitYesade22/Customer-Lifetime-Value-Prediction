# Customer Lifetime Value Prediction

[![tests](https://github.com/SumitYesade22/Customer-Lifetime-Value-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/SumitYesade22/Customer-Lifetime-Value-Prediction/actions/workflows/tests.yml)

**[Live Demo](https://clv-dashboard.victoriousflower-6b31bc60.eastasia.azurecontainerapps.io)** (the first visit can take a little time, because the app sleeps when nobody uses it)

This project answers three questions about the customers of an online store:

1. **Spend:** how much will each customer spend in the next 12 months?
2. **Churn:** how likely is each customer to place no order in the next 6 months?
3. **Retention:** how many new customers buy again in the months after their first order?

A business can use the answers to decide whom to reward, keep or win back.

It is a complete system, not only a notebook: data cleaning, features, segments, two models, a monthly pipeline, monitoring, retraining, a dashboard and automatic builds.

> **The data is synthetic.** It is a made-up Indian online store (2021 to 2025, about 30,000 customers and 195,000 orders). The results show that the method and the system work. They are not proof of accuracy on real customers.

## Results: spend prediction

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

A customer churns if they bought in the last 12 months but place no delivered order in the next 6 months. Every recent customer gets a risk between 0% and 100%. From 45% up, the customer is marked "at risk". This limit was chosen on validation: precision of 0.70 or more, then the highest recall.

The model is logistic regression with 6 features (orders, days since the last order, how late the next order is, tenure, orders in the last 90 days and the trend of the gaps between orders) and the month of the prediction.

| Purpose | Cutoff dates |
|---|---|
| Train, for validation | Every month from January 2022 to July 2023 |
| Validation | January to July 2024 |
| Train, saved model | Every month from January 2022 to July 2024 |
| Test, used once | January to July 2025 |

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
- Predictions made from August to December are not tested, because their answers lie beyond the data.

## What the dashboard shows

| Tab | Content |
|---|---|
| Overview | Total predicted spend, the four customer segments and what to do with each |
| Customers | Top spenders, biggest expected drop and growth, search and CSV download |
| Retention | How many new customers buy again in each month after their first order |
| Churn | Customers at risk, biggest predicted spend first, with a segment filter and CSV download |
| Model health | Both models: training date and past predictions compared with what happened. Also data drift and run history |
| Upload data | Add new monthly files. It needs a password |

## System design

The whole system: where the code, the data and the jobs live.

![System design](docs/system_design.png)

The next three diagrams show which function calls which. Read them from top to bottom: an arrow goes from a function to a function that it calls.

### Monthly run

![Monthly run: which function calls which](docs/monthly_run_flow.png)

### Training and retraining

![Training and retraining: which function calls which](docs/training_flow.png)

### Dashboard

![Dashboard: which function calls which](docs/dashboard_flow.png)

The diagrams are drawn by `python docs/draw_diagrams.py`.

## How the spend model works

**Cutoff date.** Features use only the 12 months before this date. The target uses only the 12 months after it. A test changes the data after the cutoff and checks that no feature changes, so the model cannot see the future.

| Purpose | Cutoff dates |
|---|---|
| Train | Five dates from January 2022 to January 2023 |
| Validation | January 2024 |
| Test, used once | January 2025 |

**Features.** 21 features were built and 8 were kept: orders, spend, spend in the last 90 days, days since the last order, how late the next order is, tenure, units per order and GST number.

**Segments.** K-Means on recency, frequency and spend gives four groups: Champions, Regulars, New or occasional, and Lapsed.

**Model.** LightGBM with Tweedie loss. This loss suits spend data, where many customers spend nothing and a few spend a lot. It was compared with the baseline, Lasso, Random Forest and a small neural network. Using the segments inside the model did not give a clear gain, so the model does not use them. A separate model for "New or occasional" customers was also tried (notebook `10`). It did not pass the rule that was set before looking at its result, so it was not kept.

## Automation

| Workflow | When it runs | What it does |
|---|---|---|
| `tests.yml` | Every push and pull request | Runs the tests. On `main`, also builds the Docker image and pushes it to Docker Hub |
| `monthly.yml` | 3rd day of each month, or by hand | Makes new spend and churn predictions, updates retention, checks older predictions and checks for drift |
| `retrain.yml` | Every quarter, or by hand | Compares a new model with the current one |

- A new model is used only when a person asks for it, and the old one is kept for rollback.
- Running the same month again replaces its results, so there are no duplicates.
- The dashboard runs on Azure Container Apps. Moving a new image to Azure is a manual step for now.

## App monitoring

The app runs with 0.5 CPU and 1 GB of memory. Azure Monitor records requests, CPU, memory, replicas and restarts. This is the built-in Grafana dashboard of Azure, for 24 to 30 December 2026.

![Azure monitoring of the dashboard app](docs/azure_monitoring.png)

The app stops when nobody uses it, so most of the time the graphs are at zero or empty.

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

**Models.** Run the notebooks in order, from `01` to `09`. They create the processed data, the segment model and the spend model. Notebook `10` is the new customer experiment, `11` covers retention, and `12` to `15` cover churn.

**Monthly predictions**

```bash
python pipelines/monthly_run.py
python pipelines/monthly_run.py --cutoff 2025-03-01
python pipelines/monthly_run.py --replay 2025
```

The monthly run skips churn until `data/processed/churn_model.joblib` exists. `scripts/upload_models.py` creates it: it trains the churn model first and then uploads all models, so it needs `DATABASE_URL` to finish. Use `--train-churn` to train it again.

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
| `docs/` | System design diagrams and the script that draws them |

The design is explained in [ARCHITECTURE.md](ARCHITECTURE.md).

## Limits and next steps

- The data is synthetic, so real customers may behave differently.
- The target is revenue, not profit, because there is no cost data.
- The churn model is checked every month, 6 months after each prediction, but it is not retrained automatically yet.
- The drift rule is simple. It also warns for normal growth and when Diwali moves to another month.
- Next: deploy to Azure automatically, track experiments with MLflow and handle very large buyers separately.
