"""Customer lifetime value dashboard. Run with: streamlit run app/dashboard.py"""

import hmac
import sys
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import charts
from clv import churn, insights, io, monitor, upload

VIEWS = ["Top spenders", "Biggest drop", "Biggest growth"]

ACTIONS = {
    "Champions": "Reward them and keep them close",
    "Regulars": "Offer related products to grow their basket",
    "New or occasional": "Encourage the next order",
    "Lapsed": "Send a win-back offer",
}

PAGE_STYLE = """<style>
.block-container {padding-top: 2.5rem; max-width: 1200px;}
h1 {padding-bottom: 0.25rem;}
</style>"""

MEASURES = {
    "orders_12m": "Orders per customer",
    "days_since_last_order": "Days since last order",
    "spend_12m": "Spend per customer",
    "spend_last_90d": "Spend in last 90 days",
    "late_ratio": "Lateness compared with usual gap",
    "avg_units_per_order": "Units per order",
    "has_gst_number": "Customers with GST number",
    "customers": "Active customers (12 months)",
    "orders": "Orders in the month",
    "active_customers": "Active customers in the month",
    "revenue": "Revenue in the month",
}


@st.cache_data(ttl=600, show_spinner="Loading data...")
def query(sql, values=None):
    with io.connect(autocommit=True) as connection:
        return io.load_query(connection, sql, values)


def load_month(cutoff):
    predictions = query(
        "SELECT customer_id, model_version, segment, predicted_spend FROM predictions WHERE cutoff = %s", [cutoff]
    )
    newest = query("SELECT current_version, new_version FROM retrain_runs ORDER BY run_at DESC LIMIT 1")
    wanted = None if newest.empty else newest.iloc[0]["new_version"] or newest.iloc[0]["current_version"]
    versions = predictions["model_version"].unique()
    version = wanted if wanted in versions else sorted(versions)[-1]

    history = query(
        "SELECT customer_id, spend_12m, spend_last_90d, orders_12m, days_since_last_order "
        "FROM customer_features WHERE cutoff = %s", [cutoff]
    )
    return insights.customer_table(predictions[predictions["model_version"] == version], history), version


def overview(table):
    last, predicted = table["spend_12m"].sum(), table["predicted_spend"].sum()

    cards = st.columns(4)
    cards[0].metric("Active customers", f"{len(table):,}", help="Bought in the last 12 months", border=True)
    cards[1].metric(
        "Revenue, next 12 months", insights.rupees(predicted),
        f"{predicted / last - 1:+.1%} vs last 12 months", delta_color="off", border=True,
        help="Predicted for these customers only. New customers are not included and some stop buying.",
    )
    cards[2].metric("Predicted per customer", insights.rupees(predicted / len(table)), border=True)
    cards[3].metric(
        "Top 10% share", f"{insights.top_share(table['predicted_spend']):.0%}",
        help="Share of predicted revenue from the top 10% of customers", border=True,
    )

    summary = insights.segment_summary(table)
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("#### Predicted revenue by segment")
        labels = [f"{insights.rupees(value)} ({share:.0%})" for value, share in zip(summary["next_12m"], summary["share"])]
        st.plotly_chart(charts.segment_bars(summary, "next_12m", labels, "Predicted revenue"), config={"displayModeBar": False})
    with right.container(border=True):
        st.markdown("#### Customers by segment")
        labels = [f"{value:,}" for value in summary["customers"]]
        st.plotly_chart(charts.segment_bars(summary, "customers", labels, "Customers"), config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown("#### What to do with each segment")
        plan = summary.assign(
            per_customer=summary["per_customer"].round(),
            share=summary["share"] * 100,
            action=summary["segment"].map(ACTIONS),
        )
        st.dataframe(
            plan[["segment", "customers", "per_customer", "share", "action"]],
            hide_index=True,
            column_config={
                "segment": "Segment",
                "customers": st.column_config.NumberColumn("Customers", format="localized"),
                "per_customer": st.column_config.NumberColumn("Predicted per customer (₹)", format="localized"),
                "share": st.column_config.NumberColumn("Revenue share", format="%.0f%%"),
                "action": "Suggested action",
            },
        )

    with st.container(border=True):
        st.markdown("#### How concentrated is the revenue?")
        curve = insights.revenue_curve(table["predicted_spend"])
        st.plotly_chart(charts.revenue_curve(curve), config={"displayModeBar": False})


def customer_detail(row):
    with st.container(border=True):
        st.markdown(f"#### Customer {row['customer_id']}")
        st.caption(f"Segment: {row['segment']}")
        cards = st.columns(4)
        cards[0].metric("Last 12 months", insights.rupees(row["spend_12m"]))
        cards[1].metric("Next 12 months (estimate)", insights.rupees(row["predicted_spend"]), f"{row['change']:+,.0f}")
        cards[2].metric("Orders in 12 months", f"{row['orders_12m']:.0f}")
        cards[3].metric("Days since last order", f"{row['days_since_last_order']:.0f}")

        history = query(
            "SELECT cutoff, AVG(predicted_spend) AS predicted_spend FROM predictions "
            "WHERE customer_id = %s GROUP BY cutoff ORDER BY cutoff", [row["customer_id"]]
        )
        if len(history) > 1:
            st.markdown("**Prediction over time**")
            st.plotly_chart(
                charts.trend_line(history, "predicted_spend", ",.0f", "Predicted spend"),
                config={"displayModeBar": False},
            )


def customers(table, cutoff):
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    view = left.segmented_control("List", VIEWS, default=VIEWS[0]) or VIEWS[0]
    search = right.text_input("Customer ID", placeholder="Search")
    segments = st.pills("Segment", sorted(table["segment"].unique()), selection_mode="multi")

    shown = table
    if segments:
        shown = shown[shown["segment"].isin(segments)]
    if search:
        shown = shown[shown["customer_id"].str.contains(search.strip(), case=False, regex=False)]
    if view == "Biggest drop":
        shown = shown[shown["change"] < 0].sort_values("change")
    elif view == "Biggest growth":
        shown = shown[shown["change"] > 0].sort_values("change", ascending=False)

    if shown.empty:
        st.info("No customer matches these filters.")
        return

    st.caption(f"{len(shown):,} customers. Click a row to see the customer. Predicted spend is an estimate.")
    columns = ["customer_id", "segment", "spend_12m", "predicted_spend", "change"]
    money = ["spend_12m", "predicted_spend", "change"]
    picked = st.dataframe(
        shown[columns].round(dict.fromkeys(money, 0)),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "customer_id": "Customer",
            "segment": "Segment",
            "spend_12m": st.column_config.NumberColumn("Last 12 months (₹)", format="localized"),
            "predicted_spend": st.column_config.ProgressColumn(
                "Next 12 months (₹)", format="localized", min_value=0, max_value=float(table["predicted_spend"].max())
            ),
            "change": st.column_config.NumberColumn("Change (₹)", format="localized"),
        },
    )
    st.download_button(
        "Download this list", shown[columns].round(2).to_csv(index=False), f"customers_{cutoff}.csv", "text/csv"
    )

    rows = picked.selection.rows
    if rows and rows[0] < len(shown):
        customer_detail(shown.iloc[rows[0]])


def training_note(name, months):
    """When the model was saved and the last day of data it learned from."""
    try:
        info = query("SELECT model_version, trained_until, saved_at FROM model_info WHERE name = %s", [name])
    except psycopg.errors.UndefinedTable:
        info = pd.DataFrame()
    if info.empty:
        st.caption("Training details appear after the next monthly run.")
        return

    row = info.iloc[0]
    last_day = pd.Timestamp(row["trained_until"]) + pd.DateOffset(months=months, days=-1)
    st.caption(
        f"Model {row['model_version']}. Learned from data up to {last_day:%d %b %Y}. "
        f"Saved on {row['saved_at']:%d %b %Y}."
    )


def churn_health():
    st.markdown("#### How good were past churn predictions?")
    training_note("churn_model", 6)
    try:
        scores = query("SELECT * FROM churn_metrics ORDER BY cutoff")
    except psycopg.errors.UndefinedTable:
        scores = pd.DataFrame()
    if scores.empty:
        st.info("No churn prediction is 6 months old yet.")
        return

    latest = scores.iloc[-1]
    st.caption(
        f"Latest check: predictions made on {latest['cutoff']:%d %b %Y}, compared with the next 6 months. "
        f"At risk means {churn.RISK_LIMIT:.0%} or more."
    )
    cards = st.columns(4)
    cards[0].metric("Ranking score (AUC)", f"{latest['auc']:.3f}", help="1 is perfect, 0.5 is a guess", border=True)
    cards[1].metric(
        "Precision", f"{latest['precision_score']:.0%}", help="Of those marked at risk, how many left", border=True
    )
    cards[2].metric("Recall", f"{latest['recall_score']:.0%}", help="Of those who left, how many were marked", border=True)
    cards[3].metric(
        "Predicted / actual churn", f"{latest['predicted_churn']:.0%} / {latest['actual_churn']:.0%}", border=True
    )

    st.markdown("**All checks**")
    percent = ["actual_churn", "predicted_churn", "precision_score", "recall_score"]
    history = scores.assign(**{column: scores[column] * 100 for column in percent})
    st.dataframe(
        history[["cutoff", "customers", "actual_churn", "predicted_churn", "auc", "precision_score", "recall_score"]],
        hide_index=True,
        column_config={
            "cutoff": st.column_config.DateColumn("Month", format="MMM YYYY"),
            "customers": st.column_config.NumberColumn("Customers", format="localized"),
            "actual_churn": st.column_config.NumberColumn("Actual churn", format="%.0f%%"),
            "predicted_churn": st.column_config.NumberColumn("Predicted churn", format="%.0f%%"),
            "auc": st.column_config.NumberColumn("AUC", format="%.3f"),
            "precision_score": st.column_config.NumberColumn("Precision", format="%.0f%%"),
            "recall_score": st.column_config.NumberColumn("Recall", format="%.0f%%"),
        },
    )


def model_health(cutoff, version):
    spend, risk = st.tabs(["Spend model", "Churn model"])
    with spend:
        spend_health(cutoff, version)
    with risk:
        churn_health()


def spend_health(cutoff, version):
    scores = query("SELECT * FROM model_metrics WHERE model_version = %s ORDER BY cutoff", [version])
    year = scores[scores["months"] == 12]
    quarter = scores[scores["months"] == 3]

    st.markdown("#### How good were past predictions?")
    training_note("clv_model", 12)
    if year.empty:
        st.info("No prediction is 12 months old yet.")
    else:
        latest = year.iloc[-1]
        st.caption(f"Predictions made on {latest['cutoff']:%d %b %Y}, checked after 12 months. Model {version}.")
        cards = st.columns(4)
        cards[0].metric("Ranking score (Spearman)", f"{latest['spearman']:.3f}", help="1 is a perfect order", border=True)
        cards[1].metric("Revenue from predicted top 10%", f"{latest['top10_share']:.0%}", border=True)
        cards[2].metric("Average error per customer", insights.rupees(latest["mae"]), border=True)
        cards[3].metric("Predicted / actual total", f"{latest['total_ratio']:.2f}", help="1.00 is exact", border=True)

    if len(quarter) > 1:
        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown("**Ranking score after 3 months**")
            st.plotly_chart(charts.trend_line(quarter, "spearman", ".2f", "Spearman"), config={"displayModeBar": False})
        with right.container(border=True):
            st.markdown("**Top 10% revenue share after 3 months**")
            st.plotly_chart(charts.trend_line(quarter, "top10_share", ".0%", "Share"), config={"displayModeBar": False})

    st.markdown("#### Has the data changed?")
    drift = query("SELECT kind, measure, change, warning FROM drift_checks WHERE cutoff = %s", [cutoff])
    if drift.empty:
        st.info("Not enough history to check this month.")
    else:
        warnings = int(drift["warning"].sum())
        limit = monitor.DRIFT_LIMIT
        if warnings:
            st.warning(f"{warnings} measures changed more than {limit:.0%} from last year.")
        else:
            st.success(f"No measure changed more than {limit:.0%} from last year.")
        drift["measure"] = drift["measure"].map(MEASURES).fillna(drift["measure"])
        for column, kind, title in zip(st.columns(2), ["drift", "monthly_drift"], ["Last 12 months", "Last month"]):
            part = drift[drift["kind"] == kind]
            if not part.empty:
                with column.container(border=True):
                    st.markdown(f"**{title} against a year earlier**")
                    st.plotly_chart(charts.change_bars(part, limit), config={"displayModeBar": False})

    st.markdown("#### History")
    left, right = st.columns(2)
    left.markdown("**Retraining**")
    left.dataframe(
        query(
            "SELECT run_at, decision, current_mae, challenger_mae FROM retrain_runs ORDER BY run_at DESC LIMIT 10"
        ),
        hide_index=True,
        column_config={
            "run_at": st.column_config.DatetimeColumn("When (UTC)", format="DD MMM YYYY, HH:mm"),
            "decision": "Decision",
            "current_mae": st.column_config.NumberColumn("Current error (₹)", format="%.0f"),
            "challenger_mae": st.column_config.NumberColumn("New model error (₹)", format="%.0f"),
        },
    )
    right.markdown("**Monthly runs**")
    right.dataframe(
        query("SELECT started_at, cutoff, status, customers FROM pipeline_runs ORDER BY started_at DESC LIMIT 10"),
        hide_index=True,
        column_config={
            "started_at": st.column_config.DatetimeColumn("When (UTC)", format="DD MMM YYYY, HH:mm"),
            "cutoff": st.column_config.DateColumn("Month", format="MMM YYYY"),
            "status": "Status",
            "customers": "Customers",
        },
    )


def retention_view():
    st.markdown("#### Do new customers come back?")
    try:
        table = query(
            "SELECT cohort, month_number, share, cutoff FROM retention "
            "WHERE cutoff = (SELECT MAX(cutoff) FROM retention)"
        )
    except psycopg.errors.UndefinedTable:
        table = pd.DataFrame()
    if table.empty or not (table["month_number"] > 0).any():
        st.info("No retention numbers yet. They appear after the next monthly run.")
        return

    st.caption(
        "Customers are grouped by the quarter of their first order. "
        "Each box shows the share of the group that bought in that month. "
        f"Uses all orders before {table['cutoff'].iloc[0]:%d %b %Y}."
    )
    average = table.groupby("month_number")["share"].mean()
    shown = [month for month in (1, 6, 12) if month in average.index]
    for card, month in zip(st.columns(len(shown)), shown):
        label = f"Bought {month} month{'s' if month > 1 else ''} later"
        card.metric(label, f"{average[month]:.0%}", help="Average of all groups that reached this month", border=True)

    with st.container(border=True):
        st.plotly_chart(charts.retention_heatmap(table), config={"displayModeBar": False})


def churn_view(table, cutoff):
    st.markdown("#### Who may not come back?")
    try:
        risk = query("SELECT customer_id, churn_risk FROM churn_predictions WHERE cutoff = %s", [cutoff])
    except psycopg.errors.UndefinedTable:
        risk = pd.DataFrame()
    if risk.empty:
        st.info("No churn risk for this month yet. It appears after the next monthly run.")
        return

    scored = table.merge(risk, on="customer_id")
    at_risk = scored[scored["churn_risk"] >= churn.RISK_LIMIT]
    st.caption(
        "Churn risk is the chance of no order in the next 6 months. "
        f"A customer is at risk from {churn.RISK_LIMIT:.0%}."
    )
    cards = st.columns(3)
    cards[0].metric(
        "Customers at risk", f"{len(at_risk):,}", f"{len(at_risk) / len(scored):.0%} of active customers",
        delta_color="off", delta_arrow="off", border=True,
    )
    cards[1].metric(
        "Their predicted spend", insights.rupees(at_risk["predicted_spend"].sum()),
        help="Predicted spend of these customers in the next 12 months", border=True,
    )
    cards[2].metric("Average risk, all customers", f"{scored['churn_risk'].mean():.0%}", border=True)

    segments = st.pills("Segment", sorted(at_risk["segment"].unique()), selection_mode="multi", key="churn_segments")
    shown = at_risk[at_risk["segment"].isin(segments)] if segments else at_risk
    shown = shown.sort_values("predicted_spend", ascending=False)
    if shown.empty:
        st.info("No customer is at risk.")
        return

    st.caption(f"{len(shown):,} customers, highest predicted spend first. Contact these first.")
    columns = ["customer_id", "segment", "churn_risk", "predicted_spend", "days_since_last_order"]
    view = shown[columns].assign(churn_risk=shown["churn_risk"] * 100).round({"churn_risk": 0, "predicted_spend": 0})
    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "customer_id": "Customer",
            "segment": "Segment",
            "churn_risk": st.column_config.ProgressColumn("Churn risk", format="%.0f%%", min_value=0, max_value=100),
            "predicted_spend": st.column_config.NumberColumn("Next 12 months (₹)", format="localized"),
            "days_since_last_order": "Days since last order",
        },
    )
    st.download_button("Download at-risk list", view.to_csv(index=False), f"at_risk_{cutoff}.csv", "text/csv")


def password_ok():
    expected = io.secret("UPLOAD_PASSWORD")
    if not expected:
        st.info("Uploads are switched off. Set UPLOAD_PASSWORD to turn them on.")
        return False
    given = st.text_input("Password", type="password")
    if not given:
        return False
    if not hmac.compare_digest(given.encode(), expected.encode()):
        st.error("Wrong password.")
        return False
    return True


def upload_data():
    st.markdown("#### Add new data")
    if not password_ok():
        return

    st.caption(
        "Name each file after its table, for example orders.csv or orders_2026_01.csv. "
        "Upload orders together with their order items. Rows with an ID already in the database are skipped."
    )
    files = st.file_uploader("CSV files", type="csv", accept_multiple_files=True)
    left, right = st.columns([1, 5])
    check_only = left.button("Check files", disabled=not files)
    save = right.button("Add to database", type="primary", disabled=not files)
    if not (check_only or save):
        return

    for file in files:
        file.seek(0)
    try:
        with st.spinner("Checking the files against the database. This takes about a minute."):
            with io.connect(autocommit=True) as connection:
                result = upload.add_files(
                    connection, [(file.name, file) for file in files], pd.Timestamp.today().normalize(), save
                )
    except ValueError as error:
        st.error(f"Nothing was added. {error}")
        return

    st.dataframe(
        result,
        hide_index=True,
        column_config={"table": "Table", "rows_in_files": "Rows in files", "new_rows": "New rows"},
    )
    if not result["new_rows"].sum():
        st.info("Every row is already in the database.")
    elif save:
        st.cache_data.clear()
        st.success("Added. New predictions appear after the next monthly run.")
    else:
        st.success("The files passed every check. Nothing has been added yet.")


def chosen_month(months):
    """The month picked in the sidebar. It is kept while the sidebar is hidden."""
    month = st.session_state.get("month")
    st.session_state["month"] = month if month in months else months[0]
    return st.session_state["month"]


def main():
    st.set_page_config(page_title="Customer Lifetime Value", page_icon="📈", layout="wide")
    st.html(PAGE_STYLE)
    st.title("Customer Lifetime Value")

    months = list(query("SELECT DISTINCT cutoff FROM predictions ORDER BY cutoff DESC")["cutoff"])
    if not months:
        st.info("No predictions yet. Run the monthly pipeline first.")
        return

    cutoff = chosen_month(months)
    table, version = load_month(cutoff)
    period = st.empty()
    first, second, third, fourth, fifth, sixth = st.tabs(
        ["Overview", "Customers", "Retention", "Churn", "Model health", "Upload data"], key="tab", on_change="rerun"
    )
    if not third.open:
        end = pd.Timestamp(cutoff) + pd.DateOffset(months=12, days=-1)
        period.caption(f"Expected spend from {cutoff:%d %b %Y} to {end:%d %b %Y}, using the 12 months before.")
        st.sidebar.selectbox("Prediction month", months, format_func=lambda day: f"{day:%B %Y}", key="month")
        st.sidebar.caption(f"Model: {version}")
        if st.sidebar.button("Refresh data"):
            st.cache_data.clear()
            st.rerun()

    with first:
        overview(table)
    with second:
        customers(table, cutoff)
    with third:
        retention_view()
    with fourth:
        churn_view(table, cutoff)
    with fifth:
        model_health(cutoff, version)
    with sixth:
        upload_data()


main()
