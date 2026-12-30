# Customer Lifetime Value (CLV) Prediction: Architecture

## 1. Goal

Predict how much each customer of an online store will spend in the next 12 months, so the business can decide who to retain, reward or win back. It also gives each recent customer a churn risk, and shows how many new customers buy again. Everything refreshes every month as new orders arrive.

- **Spend target:** net revenue in the 12 months after a cutoff date ("12-month CLV").
- **Churn target:** no delivered order in the 6 months after a cutoff date (section 11).
- **Retention:** a count of repeat buyers per cohort, with no model (section 12).
- **Scope:** this is future *revenue*, not profit, because there is no cost data.

## 2. Dataset

One dataset: a **synthetic** Indian online store, January 2021 - December 2025, prices in INR. It has about 30,000 customers and 195,000 orders. Every column is explained in `data/README.md`.

**Why synthetic?** No public dataset we found has five years of customer orders together with discounts, coupons, returns and customer details.

**How it stays realistic:** order hours and wholesale order sizes come from the real UCI Online Retail II dataset, prices follow India's CPI, and festival dates are real. Overall patterns were compared with UCI.

**Limitation:** scores show that the method and system work on simulated data. They are not evidence of accuracy on real customers. The README must say this.

```
customers --(customer_id)-- orders --(order_id)-- order_items --(product_id)-- products
                              |                        |
        support_tickets --(order_id)      returns --(order_id + product_id)

calendar_events and cpi_monthly are matched by date.
```

## 3. System overview

```
 Raw tables --> Validate --> Clean and join --> Features as of cutoff
                                   |                     |
                                   |                     +--> Segments ----------+
                                   |                     +--> Spend model -------+--> Results --> Dashboard
                                   |                     +--> Churn model -------+
                                   |                                             |
                                   +--> Retention table -------------------------+

 Predictions --> Monitor the spend model --> Retrain and compare --> a person approves
```

![System design](docs/system_design.png)

Diagrams that show which function calls which are in the [README](README.md#system-design).

Everything is built and tested locally first. The same code then runs in the cloud. Only `io.py`, which loads and saves data, should need to change.

## 4. Technology

| Need | Tool | Stage |
|---|---|---|
| Data work | Python, pandas | Local |
| Charts | matplotlib, seaborn, Jupyter; Plotly in the dashboard | Local |
| Models | scikit-learn, LightGBM | Local |
| Explanations | SHAP | Local |
| Tests | pytest | Local |
| Code history | Git, GitHub | From day one |
| Database | Neon Postgres (free: 1 GB per project) | Cloud |
| Experiment tracking | MLflow on DagsHub (planned, not built) | Cloud |
| Monthly automation | GitHub Actions, public repo (schedule stops after 60 days without repo activity) | Cloud |
| Dashboard | Streamlit on Azure Container Apps (scales to zero when unused) | Cloud |
| Packaging | Docker | Last |
| Tests and image build | GitHub Actions, Docker Hub | Cloud |

Free-tier limits were checked in December 2026.

## 5. Cleaning rules

| Issue | Treatment |
|---|---|
| Duplicate rows | Remove before joining |
| Missing `customer_id` (guest orders) | Exclude from modeling; report the revenue share lost |
| Mixed date formats | Convert to one format |
| Prices saved as text or clearly mistyped | Convert or correct, and count them |
| Different spellings (city, gender, payment) | Map to one name |
| Impossible values | Set to missing, and count them |
| Test orders | Remove |
| Cancelled or refused orders | Exclude from revenue |
| Very large buyers | Keep; an `is_bulk_buyer` flag is planned, not built |
| Products missing from the product list | Keep the sale; category = "Unknown" |

**Net revenue** = `selling_price x quantity` - coupon share - refunds, for delivered orders. Shipping is excluded.

- The coupon belongs to the whole order, so it is shared between items in proportion to their value.
- Each amount counts on the date it happened. A January refund for a December order reduces January revenue. This keeps later information out of earlier periods.

Every cleaning step reports rows and revenue before and after.

## 6. Time split

This is the split of the spend model. The churn model has its own split (section 11).

Features use only the 12 months before the cutoff. The target uses only the 12 months from the cutoff onwards. A customer is included if they had a delivered order in the feature window.

| Purpose | Cutoff | Features | Target |
|---|---|---|---|
| Train | 1 Jan, 1 Apr, 1 Jul and 1 Oct 2022 | 12 months before | 12 months after |
| Train | 1 Jan 2023 | 2022 | 2023 |
| Validation | 1 Jan 2024 | 2023 | 2024 |
| **Test (used once)** | 1 Jan 2025 | 2024 | 2025 |

- All choices are made on validation. The chosen model is then refitted on the training and validation rows and tested once.
- The same customer can appear at several cutoffs. That is not leakage, because each row uses only its own past. In cross-validation, all rows of one customer stay in the same fold.
- No training target goes past 31 Dec 2023, so training never sees the validation year.
- Test rows are saved in a separate file, `features_test.parquet`.
- An automated test changes data after the cutoff and checks that no feature changes.

## 7. Features

21 features are built in `05_features.ipynb`. `06_feature_selection.ipynb` keeps 8 of them, using training rows only: orders, spend, spend in the last 90 days, days since last order, late ratio, tenure, units per order and GST number. This is checked again on validation.

- **How often:** orders, active months
- **How much:** net spend, average order value, spend in the last 90 days
- **How recent:** days since last order, and that divided by the usual gap
- **Trend:** spend in the last 90 days minus the 90 days before
- **Basket:** categories bought, units per order, favourite category
- **Discount habit:** average discount, share of orders with a coupon, share on store-sale days
- **Returns and service:** return rate, support tickets per order
- **Customer:** GST number, tenure, city tier, acquisition channel, main payment method

Only past behaviour is used. A future store sale is unknown until its `announced_date`. For one-time buyers the order gap stays missing, because zero would wrongly mean "buys constantly".

For monthly cutoffs, the number of Diwalis in the target window is also needed: Diwali moves between October and November, so 12 months can contain zero, one or two. Each cutoff above contains exactly one.

## 8. Segments

K-Means on RFM, in `07_segments.ipynb`. Orders and spend are logged (spend below 100 rupees counts as 100), recency is not, then all three are scaled. K is chosen with the elbow method, silhouette score and business meaning: 4 groups, named Champions, Regulars, New or occasional, and Lapsed. It is fitted on training data only. Segments are named after looking at them.

## 9. Models

1. **Baseline:** next 12 months = last 12 months
2. **Lasso, Random Forest and a small neural network** for comparison
3. **LightGBM with Tweedie loss** (chosen, in `08_models.ipynb`)

The target stays in rupees. Training on the log ranks customers well, but its total was only about a third of the real revenue on validation. Tweedie loss is made for amounts with many zeros and a few very large values, and it gets both the ranking and the total reasonably right.

The model uses the 8 selected features. All 21 were under 2% better on MAE, which is not worth keeping 13 more columns. The saved model is trained on train and validation together (`clv_model.joblib`).

Lasso, Random Forest and LightGBM were also tuned on training folds. The wider LightGBM search lowered MAE only by predicting lower and ranked customers slightly worse, so the simpler grid setting is kept.

**Segment experiment, judged on validation**

| Option | Design |
|---|---|
| A | One model without segments |
| B | One model with segment as a feature |
| C | A separate model for each segment |

Result: A. B changed almost nothing, and C was about 1% better on MAE but slightly worse on ranking, which is not a clear win for four models.

**New customer experiment** (`10_new_customers.ipynb`): a separate model with features of the first order, only for the "New or occasional" segment. It had to pass a rule written before looking at the result. It did not, so it is not used.

## 10. Evaluation

| Metric | Question answered |
|---|---|
| Spearman correlation | Are customers ranked correctly? |
| Top 10% revenue capture | Do we find the most valuable customers? |
| MAE | How large is the typical error? |
| Total predicted / total actual | Is the forecast too high or too low overall? |

Results are also reported per segment, for one-time buyers, and with and without bulk buyers. MAE is never used alone: predicting zero for everyone can look good when many customers spend nothing.

SHAP explains the model's predictions. It does not prove real-world cause and effect.

**Result on the 2025 test year** (synthetic data, `09_evaluation.ipynb`, used once):

| | Baseline | Model |
|---|---|---|
| Spearman | 0.421 | 0.536 |
| Top 10% revenue capture | 47.5% | 51.3% |
| MAE (rupees) | 9,204 | 7,278 |
| Total predicted / actual | 1.38 | 1.05 |

Weak spots: customers with one order, and the "New or occasional" segment, where the model's MAE is worse than the baseline's.

## 11. Churn risk

**Question:** will a customer who bought in the last 12 months place no delivered order in the next 6 months? The code is in `churn.py`.

- **Features (6):** orders, days since the last order, late ratio, tenure, orders in the last 90 days and the trend of the gaps between orders. The month of the cutoff is also given to the model.
- **Model:** logistic regression, tuned on AUC with all rows of one customer in the same fold. LightGBM was only slightly better, so the simpler model was chosen.
- **Training rows:** every month whose 6-month window has finished.
- **Risk limit:** 45%. From there up, a customer is "at risk". Chosen on validation: precision of 0.70 or more, then the highest recall.

| Purpose | Cutoff dates |
|---|---|
| Train, for validation | Every month from January 2022 to July 2023 |
| Validation | January to July 2024 |
| Train, saved model | Every month from January 2022 to July 2024 |
| Test (used once) | January to July 2025 |

The first model learned only from January and July, and predicted too little churn in other months. Training on every month and adding the month mostly fixed this (`14_churn_all_months.ipynb`).

**Result on the test months** (synthetic data, `15_churn_test.ipynb`, used once). The simple rule marks the same number of customers, those with the most days since their last order.

| Measure | Simple rule | Model |
|---|---|---|
| AUC | 0.713 | 0.764 |
| Accuracy | 0.667 | 0.710 |
| Precision | 0.669 | 0.702 |
| Recall | 0.793 | 0.831 |
| F1 | 0.726 | 0.761 |

Weak spots: the gain over the simple rule is modest, precision is below 0.70 in some months, and predictions made from August to December are not tested.

## 12. Retention

A cohort is the group of customers whose first delivered order was in the same quarter. For each cohort, `retention.py` counts how many bought in each of the 12 months after their first order.

- Only orders before the cutoff are used.
- Only customers who signed up from 2021 are counted, because the first order of an older customer is not in the data.
- A month is shown only when every customer of the cohort has had time to reach it.

## 13. Monthly pipeline

For each new month:

1. Load the raw tables, clean them and check them. Stop if checks fail.
2. Build features from the last 12 months.
3. Predict the spend and segment of every eligible customer and save them.
4. Build the retention table and save it.
5. Predict churn risk and save it. This step is skipped, with a message, if no churn model is saved.
6. Run monitoring checks: drift and past spend predictions, and churn predictions made 6 months earlier.
7. Record the run as success or failed.

Retraining is a separate job. Every quarter it trains a challenger for the spend model and compares it with the current one.

Re-running a month must replace its data, not duplicate it.

**Demo:** after the final test, 2025 is replayed month by month as if it were arriving live.

**Monitoring.** A 12-month prediction takes 12 months to judge fully, so there are three checks:

| Check | Available |
|---|---|
| Data quality, and feature drift against the same month last year | Immediately |
| Do customers ranked highly spend more in their first 3 months? | After 3 months |
| Full evaluation | After 12 months |

These checks are for the spend model. The churn model has one check: 6 months after a prediction, AUC, precision, recall and predicted against actual churn are saved. It is not retrained automatically yet.

**Fair retraining comparison at month `T`**

- Judge on cutoff `T - 12 months`, the newest one with a complete target.
- Train both the current settings and the challenger only on cutoffs up to `T - 24 months`, so neither has seen the judging period.
- Refit the winner on all completed cutoffs before using it. Keep the previous model for rollback.

The data contains a planned behaviour change in July 2024 to test monitoring.

**Adding new data from the dashboard**

New monthly files are uploaded on the dashboard as CSV.

1. Ask for a password, because the dashboard link is public.
2. Check the columns and values with the same rules as `clean.py`. Reject the whole upload if a check fails.
3. Add the rows to the database. Uploading the same file again must not create duplicates.
4. The monthly run then makes the new predictions.

## 14. Database tables (cloud stage)

The database keeps the **raw** input tables, and every run cleans them with `clean.py`. This way a cleaning rule can change without losing the original values, and a new return can be matched to an old order.

| Table | Type | One row per |
|---|---|---|
| `customers` | Input | Customer |
| `products` | Input | Product |
| `orders` | Input | Order |
| `order_items` | Input | Product in an order |
| `returns` | Input | Returned product |
| `support_tickets` | Input | Ticket |
| `calendar_events` | Input | Event |
| `customer_features` | Output | Customer + cutoff |
| `predictions` | Output | Customer + cutoff + model version |
| `model_metrics` | Output | Model version + cutoff + months checked (3 or 12) |
| `drift_checks` | Output | Cutoff + check + measure |
| `retention` | Output | Cutoff + cohort + month number |
| `churn_predictions` | Output | Customer + cutoff + model version |
| `churn_metrics` | Output | Model version + cutoff |
| `model_info` | Model | Model name: version and training date |
| `retrain_runs` | Output | Retraining run: scores and decision |
| `saved_models` | Model | Model name (spend, its backup, segments, churn) |
| `pipeline_runs` | Output | Pipeline run |

The 2021-2025 files are uploaded once. After that only new data is added. The files in `_ground_truth/` are never uploaded.

## 15. Build steps

| Step | Done when |
|---|---|
| 1. Setup | Tests run and the project is in Git |
| 2. Clean and join | Cleaning report explains every row and rupee removed |
| 3. EDA | Main findings are written down |
| 4. Features and target | Leakage test passes |
| 5. Segments | Groups make business sense |
| 6. Models | Winner chosen on validation |
| 7. Evaluate and explain | Test used once; results in README |
| **Milestone 1** | **Complete ML project, runs locally** |
| 8. Monthly script | 2025 replays locally with one command per month |
| 9. Database and tracking | Same script works with Neon (MLflow is not built yet) |
| 10. Automation and monitoring | GitHub Actions run succeeds; planned change is detected |
| 11. Dashboard | Public link works |
| 12. Finish | Docker, README and diagram done |
| 13. Churn and retention | Churn tested once; both shown on the dashboard |
| **Milestone 2** | **Live end-to-end system** |

## 16. Folder structure

```
CLTV/
  data/
    synthetic/       raw store tables (the project data)
    processed/       cleaned tables, features and saved models
    raw/             real data used to build the synthetic store
  scripts/           data generation and one-time uploads
  notebooks/         data study, feature selection, models and tests
  src/clv/
    io.py            load and save data
    clean.py         cleaning rules
    features.py      features and target for a cutoff
    segment.py       RFM segments
    train.py         train the spend model and predict
    churn.py         churn features, training and risk
    retention.py     cohort retention table
    evaluate.py      scores
    monitor.py       drift and accuracy checks
    insights.py      tables for the dashboard
    upload.py        checks for uploaded CSV files
  pipelines/         monthly_run.py, retrain.py
  sql/               table definitions
  app/               Streamlit dashboard
  tests/
  docs/              system design diagrams
  .github/workflows/
```

## 17. Progress and remaining work

**Done:** notebooks 01-15, and the code in `src/clv/` with tests.

**Monthly script (step 8)**

- [x] `pipelines/monthly_run.py`: check the data, clean, build features, predict, add segments, save.
- [x] Choose the cutoff from the data: the first day of the month after the last complete day.
- [x] Running the same month again replaces its results. A test checks this.
- [x] Replay 2025 month by month.

**Monitoring**

- [x] `monitor.py`: feature drift and a single-month check on orders, customers and revenue (both warn above a 20% change), the 3-month ranking check, and the full check after 12 months. Data quality checks are in `clean.py`.
- [ ] The 20% rule does not flag the planned July 2024 change cleanly. The single-month check warns from November 2024, but it also warns for normal growth (2023) and when Diwali moves to another month. Decide on a better drift rule.

**Churn and retention (step 13)**

- [x] `retention.py`, the `retention` table, the monthly run and the Retention tab.
- [x] `churn.py`, the `churn_predictions` table, the monthly run and the Churn tab. Tested once on 2025.
- [x] Accuracy check for the churn model, 6 months after each prediction, shown in the Model health tab.
- [ ] A separate drift check for the churn features.
- [ ] Retraining of the churn model.

**Database and tracking (step 9)**

- [x] `sql/` table definitions and a one-time upload script.
- [x] Database functions in `io.py`, and `monthly_run.py --source db`. Passwords stay in `.env`, never in the code.
- [x] Models are saved in the database (`saved_models`), uploaded once with `scripts/upload_models.py`. In database mode the database copy is the one in use.
- [ ] Log model runs and save model versions in MLflow.

**Retraining**

Training and comparison are automatic. Deploying the new model needs a person's approval.

- [x] `pipelines/retrain.py`: train a challenger, compare it with the current model, deploy only with `--deploy`, and `--rollback`. First run on 2025: challenger not better, model unchanged.
- [x] Deploy rule: Spearman not lower and MAE at least 2% lower. The previous model is kept.
- [ ] Review the deploy rule. The judged challenger has almost the same data as the current model, so 2% is unlikely. After a deploy, the next fair comparison is possible only one year later.
- [x] `retrain.yml` compares every quarter. Deploy and rollback are started by hand. A run that is too early to compare is recorded, not failed.

**Automation and dashboard (steps 10 and 11)**

- [x] GitHub Actions workflow `tests.yml` that runs the tests on every push.
- [x] `monthly.yml` runs the monthly script on the 3rd of every month.
- [ ] Add the `DATABASE_URL` secret on GitHub and check the first run of both workflows.
- [x] Streamlit dashboard (`app/dashboard.py`): predictions, segments, customer lists and monitoring results. Reads the database. Deployed on Azure Container Apps.
- [x] Password-protected CSV upload on the dashboard (section 13): every file is checked with the cleaning rules, only rows with new IDs are added, all or nothing. Changes to existing rows are not applied.
- [ ] Optional: a "run now" button after an upload.

**Finish (step 12)**

- [x] README with the results, saying the data is synthetic.
- [x] `Dockerfile` for the dashboard. `tests.yml` builds the image and pushes it to Docker Hub.
- [ ] Update the Azure app automatically after a new image is pushed.
- [x] System design diagrams in the README, drawn by `docs/draw_diagrams.py`.

**Planned earlier but not built yet: decide whether to add or remove**

- [ ] `is_bulk_buyer` flag (section 5) and results with and without bulk buyers (section 10).
- [ ] Number of Diwalis in the target window as a feature (section 7).
