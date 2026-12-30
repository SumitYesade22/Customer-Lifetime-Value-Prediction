CREATE TABLE IF NOT EXISTS customers (
    customer_id          TEXT,
    signup_date          TEXT,
    birth_year           DOUBLE PRECISION,
    gender               TEXT,
    city                 TEXT,
    state                TEXT,
    city_tier            INTEGER,
    acquisition_channel  TEXT,
    marketing_opt_in     TEXT,
    has_gst_number       TEXT
);

CREATE TABLE IF NOT EXISTS products (
    product_id    TEXT,
    product_name  TEXT,
    category      TEXT,
    sub_category  TEXT,
    brand         TEXT,
    launch_mrp    DOUBLE PRECISION,
    launch_date   TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id         TEXT,
    customer_id      TEXT,
    order_ts         TEXT,
    sales_channel    TEXT,
    payment_method   TEXT,
    coupon_code      TEXT,
    coupon_discount  DOUBLE PRECISION,
    shipping_fee     INTEGER,
    order_status     TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    order_id       TEXT,
    product_id     TEXT,
    quantity       INTEGER,
    mrp            DOUBLE PRECISION,
    selling_price  TEXT
);

CREATE TABLE IF NOT EXISTS returns (
    return_id      TEXT,
    order_id       TEXT,
    product_id     TEXT,
    return_ts      TEXT,
    quantity       INTEGER,
    refund_amount  DOUBLE PRECISION,
    reason         TEXT
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id           TEXT,
    order_id            TEXT,
    customer_id         TEXT,
    opened_ts           TEXT,
    issue_type          TEXT,
    resolution_hours    DOUBLE PRECISION,
    satisfaction_score  DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS calendar_events (
    event_name      TEXT,
    event_type      TEXT,
    start_date      TEXT,
    end_date        TEXT,
    announced_date  TEXT,
    region          TEXT
);

CREATE INDEX IF NOT EXISTS orders_order_id ON orders (order_id);
CREATE INDEX IF NOT EXISTS order_items_order_id ON order_items (order_id);
CREATE INDEX IF NOT EXISTS returns_order_id ON returns (order_id);

CREATE TABLE IF NOT EXISTS customer_features (
    customer_id            TEXT NOT NULL,
    cutoff                 DATE NOT NULL,
    orders_12m             INTEGER,
    active_months          INTEGER,
    avg_order_value        DOUBLE PRECISION,
    days_since_last_order  INTEGER,
    categories_bought      INTEGER,
    spend_12m              DOUBLE PRECISION,
    spend_last_90d         DOUBLE PRECISION,
    has_gst_number         INTEGER,
    late_ratio             DOUBLE PRECISION,
    spend_change_90d       DOUBLE PRECISION,
    avg_discount           DOUBLE PRECISION,
    coupon_share           DOUBLE PRECISION,
    sale_day_share         DOUBLE PRECISION,
    return_rate            DOUBLE PRECISION,
    tickets_per_order      DOUBLE PRECISION,
    avg_units_per_order    DOUBLE PRECISION,
    favourite_category     TEXT,
    payment_method         TEXT,
    tenure_days            INTEGER,
    acquisition_channel    TEXT,
    city_tier              INTEGER,
    PRIMARY KEY (customer_id, cutoff)
);

CREATE TABLE IF NOT EXISTS predictions (
    customer_id      TEXT NOT NULL,
    cutoff           DATE NOT NULL,
    model_version    TEXT NOT NULL,
    segment          TEXT,
    predicted_spend  DOUBLE PRECISION,
    PRIMARY KEY (customer_id, cutoff, model_version)
);

CREATE TABLE IF NOT EXISTS model_metrics (
    model_version  TEXT NOT NULL,
    cutoff         DATE NOT NULL,
    months         INTEGER NOT NULL,
    spearman       DOUBLE PRECISION,
    top10_share    DOUBLE PRECISION,
    mae            DOUBLE PRECISION,
    total_ratio    DOUBLE PRECISION,
    PRIMARY KEY (model_version, cutoff, months)
);

CREATE TABLE IF NOT EXISTS drift_checks (
    cutoff     DATE NOT NULL,
    kind       TEXT NOT NULL,
    measure    TEXT NOT NULL,
    last_year  DOUBLE PRECISION,
    this_year  DOUBLE PRECISION,
    change     DOUBLE PRECISION,
    warning    BOOLEAN,
    PRIMARY KEY (cutoff, kind, measure)
);

CREATE TABLE IF NOT EXISTS retention (
    cutoff        DATE NOT NULL,
    cohort        TEXT NOT NULL,
    month_number  INTEGER NOT NULL,
    customers     INTEGER,
    cohort_size   INTEGER,
    share         DOUBLE PRECISION,
    PRIMARY KEY (cutoff, cohort, month_number)
);

CREATE TABLE IF NOT EXISTS churn_predictions (
    customer_id    TEXT NOT NULL,
    cutoff         DATE NOT NULL,
    model_version  TEXT NOT NULL,
    churn_risk     DOUBLE PRECISION,
    PRIMARY KEY (customer_id, cutoff, model_version)
);

CREATE TABLE IF NOT EXISTS churn_metrics (
    model_version    TEXT NOT NULL,
    cutoff           DATE NOT NULL,
    customers        INTEGER,
    auc              DOUBLE PRECISION,
    precision_score  DOUBLE PRECISION,
    recall_score     DOUBLE PRECISION,
    actual_churn     DOUBLE PRECISION,
    predicted_churn  DOUBLE PRECISION,
    PRIMARY KEY (model_version, cutoff)
);

CREATE TABLE IF NOT EXISTS model_info (
    name           TEXT PRIMARY KEY,
    model_version  TEXT NOT NULL,
    trained_until  DATE NOT NULL,
    saved_at       TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS retrain_runs (
    run_at               TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    judged_cutoff        DATE,
    current_version      TEXT,
    new_version          TEXT,
    current_mae          DOUBLE PRECISION,
    challenger_mae       DOUBLE PRECISION,
    current_spearman     DOUBLE PRECISION,
    challenger_spearman  DOUBLE PRECISION,
    decision             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS saved_models (
    name      TEXT PRIMARY KEY,
    model     BYTEA NOT NULL,
    saved_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    started_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    cutoff      DATE,
    status      TEXT,
    customers   INTEGER,
    message     TEXT
);
