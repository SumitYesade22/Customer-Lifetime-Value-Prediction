# Customer Lifetime Value (CLV) Prediction: Architecture

## 1. Goal

Predict how much each customer of an online store will spend in the next 12 months, so the business can decide who to retain, reward or win back. Predictions refresh every month as new orders arrive.

- **Target:** net revenue in the 12 months after a cutoff date ("12-month CLV").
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
 Raw tables --> Validate --> Clean and join --> Features as of cutoff --> Segment
                                                                             |
 Dashboard <-- Predictions <-- Score <-- Best model <-- Train and compare <--+
                    |                        ^
                    v                        |
                 Monitor ----------------> Retrain if needed
```

Everything is built and tested locally first. The same code then runs in the cloud. Only `io.py`, which loads and saves data, should need to change.

## 4. Technology

| Need | Tool | Stage |
|---|---|---|
| Data work | Python, pandas | Local |
| Charts | matplotlib, seaborn, Jupyter | Local |
| Models | scikit-learn, LightGBM | Local |
| Explanations | SHAP | Local |
| Tests | pytest | Local |
| Code history | Git, GitHub | From day one |
| Database | Neon Postgres (free: 1 GB per project) | Cloud |
| Experiment tracking | MLflow on DagsHub (confirm limits at setup) | Cloud |
| Monthly automation | GitHub Actions, public repo (schedule stops after 60 days without repo activity) | Cloud |
| Dashboard | Streamlit Community Cloud (sleeps after 12 hours without traffic) | Cloud |
| Packaging | Docker | Last |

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
| Very large buyers | Keep; add `is_bulk_buyer` |
| Products missing from the product list | Keep the sale; category = "Unknown" |

**Net revenue** = `selling_price x quantity` - coupon share - refunds, for delivered orders. Shipping is excluded.

- The coupon belongs to the whole order, so it is shared between items in proportion to their value.
- Each amount counts on the date it happened. A January refund for a December order reduces January revenue. This keeps later information out of earlier periods.

Every cleaning step reports rows and revenue before and after.

## 6. Time split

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

## 11. Monthly pipeline

For each new month:

1. Load and validate the data. Stop if checks fail.
2. Build features from the last 12 months.
3. Predict the next 12 months for all eligible customers and save the results.
4. Run monitoring checks.
5. Every quarter, train a challenger and compare it with the current model.

Re-running a month must replace its data, not duplicate it.

**Demo:** after the final test, 2025 is replayed month by month as if it were arriving live.

**Monitoring.** A 12-month prediction takes 12 months to judge fully, so there are three checks:

| Check | Available |
|---|---|
| Data quality, and feature drift against the same month last year | Immediately |
| Do customers ranked highly spend more in their first 90 days? | After 3 months |
| Full evaluation | After 12 months |

**Fair retraining comparison at month `T`**

- Judge on cutoff `T - 12 months`, the newest one with a complete target.
- Train both the current settings and the challenger only on cutoffs up to `T - 24 months`, so neither has seen the judging period.
- Refit the winner on all completed cutoffs before using it. Keep the previous model for rollback.

The data contains a planned behaviour change in July 2024 to test monitoring.

## 12. Database tables (cloud stage)

| Table | One row per |
|---|---|
| `transactions` | Order line or refund |
| `customer_features` | Customer + cutoff |
| `predictions` | Customer + cutoff + model version |
| `model_metrics` | Model version + cutoff |
| `pipeline_runs` | Pipeline run |

## 13. Build steps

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
| 9. Database and tracking | Same script works with Neon and MLflow |
| 10. Automation and monitoring | GitHub Actions run succeeds; planned change is detected |
| 11. Dashboard | Public link works |
| 12. Finish | Docker, README and diagram done |
| **Milestone 2** | **Live end-to-end system** |

## 14. Planned folder structure

```
CLTV/
  data/
    synthetic/       raw store tables (the project data)
    processed/       cleaned tables and features
    raw/             real data used to build the synthetic store
  scripts/           data generation
  notebooks/         EDA only
  src/clv/
    io.py            load and save data
    clean.py  features.py  segment.py
    train.py  evaluate.py  predict.py  monitor.py
  pipelines/         monthly_run.py
  app/               Streamlit dashboard
  tests/
  .github/workflows/
```
