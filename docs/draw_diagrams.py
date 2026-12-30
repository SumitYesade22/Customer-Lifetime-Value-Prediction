"""Draw the diagrams used in README.md. Run with: python docs/draw_diagrams.py

The function names are typed here by hand. Update them when the code changes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FOLDER = Path(__file__).resolve().parent
INK = "#1f2933"
MUTED = "#5b6673"
LINE = "#6b7787"

COLORS = {
    "run": ("#dbeafe", "#2563eb", "pipelines and scripts"),
    "io": ("#fef3c7", "#d97706", "load and save (io.py)"),
    "code": ("#dcfce7", "#16a34a", "logic (src/clv)"),
    "app": ("#f3e8ff", "#9333ea", "dashboard (app)"),
    "book": ("#f1f5f9", "#64748b", "notebooks"),
}


def canvas(width, height):
    figure = plt.figure(figsize=(width, height), dpi=160)
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set_xlim(0, width)
    axes.set_ylim(0, height)
    axes.axis("off")
    return figure, axes


def box(axes, x, y, width, height, kind):
    face, edge, _ = COLORS[kind]
    axes.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.09",
                                  facecolor=face, edgecolor=edge, linewidth=1.4))


def write(axes, x, y, text, size=11, color=INK, **options):
    axes.text(x, y, text, fontsize=size, color=color, va="center", **options)


def arrow(axes, start, end, style="-|>"):
    axes.annotate("", xy=end, xytext=start,
                  arrowprops=dict(arrowstyle=style, color=LINE, linewidth=1.5, shrinkA=2, shrinkB=2))


def save(figure, name):
    figure.savefig(FOLDER / name, facecolor="white")
    plt.close(figure)


def call_tree(name, title, rows, kinds):
    """One box per function. An arrow goes from the caller to each function it calls."""
    row_height, box_height, box_width, indent = 0.5, 0.36, 3.5, 0.5
    width, height = 10.2, len(rows) * row_height + 1.25
    figure, axes = canvas(width, height)
    write(axes, 0.3, height - 0.3, title, size=14, fontweight="bold")

    x_legend = 0.3
    for kind in kinds:
        box(axes, x_legend, height - 0.78, 0.22, 0.18, kind)
        write(axes, x_legend + 0.3, height - 0.69, COLORS[kind][2], size=9.5, color=MUTED)
        x_legend += 0.3 + 0.085 * len(COLORS[kind][2]) + 0.3

    parents = {}
    for number, (depth, label, kind, note) in enumerate(rows):
        x = 0.3 + depth * indent
        middle = height - 1.25 - number * row_height
        box(axes, x, middle - box_height / 2, box_width, box_height, kind)
        write(axes, x + 0.12, middle, label, size=10.5, family="DejaVu Sans Mono")
        write(axes, max(x + box_width + 0.18, 5.95), middle, note, size=10.5, color=MUTED)
        if depth:
            parent_x, parent_middle = parents[depth - 1]
            stem = parent_x + 0.2
            axes.plot([stem, stem], [parent_middle - box_height / 2, middle], color=LINE, linewidth=1.2)
            arrow(axes, (stem - 0.03, middle), (x + 0.02, middle))
        parents[depth] = (x, middle)
    save(figure, name)


def system_design():
    figure, axes = canvas(12, 7.8)
    write(axes, 0.3, 7.45, "System design", size=15, fontweight="bold")

    def node(x, y, width, height, kind, title, *lines):
        box(axes, x, y, width, height, kind)
        top = y + height - 0.27
        write(axes, x + width / 2, top, title, size=11.5, ha="center", fontweight="bold")
        for number, line in enumerate(lines, start=1):
            write(axes, x + width / 2, top - 0.27 * number, line, size=9.5, color=MUTED, ha="center")

    def label(x, y, text, **options):
        write(axes, x, y, text, size=9.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
              **{"ha": "center", **options})

    node(0.3, 5.9, 2.4, 1.1, "code", "Laptop", "notebooks 01 to 15", "src/clv and tests")
    node(3.5, 5.9, 2.0, 1.1, "run", "GitHub", "code")
    node(6.4, 5.9, 2.5, 1.1, "run", "GitHub Actions", "tests.yml", "tests, then Docker build")
    node(9.7, 5.9, 2.0, 1.1, "run", "Docker Hub", "dashboard image")

    node(0.3, 3.5, 2.6, 1.2, "run", "GitHub Actions", "monthly.yml", "3rd of every month")
    node(0.3, 1.5, 2.6, 1.2, "run", "GitHub Actions", "retrain.yml", "every quarter")
    node(4.3, 1.3, 3.7, 3.6, "io", "Neon Postgres")
    for number, (title, detail) in enumerate([
        ("input", "7 raw tables (orders, ...)"),
        ("results", "predictions, churn_predictions,"),
        ("", "retention, customer_features"),
        ("checks", "drift_checks, model_metrics,"),
        ("", "churn_metrics"),
        ("models", "saved_models, model_info"),
        ("history", "pipeline_runs, retrain_runs"),
    ]):
        y = 4.15 - number * 0.4
        write(axes, 4.5, y, title, size=10, fontweight="bold")
        write(axes, 5.35, y, detail, size=9.2, color=MUTED)

    node(9.1, 3.3, 2.6, 1.3, "app", "Azure Container Apps", "Streamlit dashboard", "scales to zero")
    node(9.1, 0.8, 2.6, 0.9, "code", "Business user", "reads, uploads CSV")

    arrow(axes, (2.7, 6.45), (3.5, 6.45))
    label(3.1, 6.68, "push")
    arrow(axes, (5.5, 6.45), (6.4, 6.45))
    label(5.95, 6.68, "starts")
    arrow(axes, (8.9, 6.45), (9.7, 6.45))
    label(9.3, 6.68, "image")
    arrow(axes, (10.6, 5.9), (10.4, 4.6))
    label(10.55, 5.25, "new tag, set by hand")
    arrow(axes, (1.5, 5.9), (4.6, 4.9))
    label(2.9, 5.42, "one time: upload_to_db.py,\nupload_models.py")
    arrow(axes, (2.9, 4.1), (4.3, 3.7), "<|-|>")
    label(3.6, 4.25, "data in,\nresults out")
    arrow(axes, (2.9, 2.1), (4.3, 2.5), "<|-|>")
    label(3.6, 1.9, "compare\nmodels")
    arrow(axes, (8.0, 3.6), (9.1, 3.9), "<|-|>")
    label(8.55, 3.3, "reads results,\nadds uploads")
    arrow(axes, (10.4, 1.7), (10.4, 3.3), "<|-|>")
    write(axes, 0.3, 0.4, "The same Python code (src/clv) runs in the monthly job, the retraining job and the dashboard.",
          size=10, color=MUTED)
    save(figure, "system_design.png")


MONTHLY = [
    (0, "monthly_run.main()", "run", "GitHub Actions runs it on the 3rd of each month"),
    (1, "io.connect(), create_tables()", "io", "open Neon, add missing tables"),
    (1, "run_with_saved_models()", "run", "load CLV, segment and churn models"),
    (2, "run()", "run", "the steps below, for one month"),
    (3, "store.load_raw_tables()", "io", "7 raw tables"),
    (3, "prepare_tables()", "run", ""),
    (4, "clean.clean_all()", "code", "fix and check the raw data"),
    (4, "clean.build_sales()", "code", "one table of sales and refunds"),
    (3, "predict_month()", "run", "spend in the next 12 months"),
    (4, "features.build_features()", "code", "only rows before the cutoff"),
    (4, "segment.assign_segments()", "code", "one of 4 segments"),
    (4, "train.predict()", "code", "LightGBM model"),
    (3, "store.save_month()", "io", "customer_features, predictions"),
    (3, "retention.retention_table()", "code", "who bought again, by cohort"),
    (3, "store.save_retention()", "io", "retention"),
    (3, "predict_churn_month()", "run", "risk of no order in 6 months"),
    (4, "churn.churn_features()", "code", "calls build_features(), adds 2 features"),
    (4, "churn.predict_churn()", "code", "logistic regression"),
    (3, "store.save_churn()", "io", "churn_predictions"),
    (3, "report()", "run", "monitoring"),
    (4, "monitor.drift()", "code", "features against last year"),
    (4, "monitor.monthly_drift()", "code", "last month against last year"),
    (4, "monitor.check_3_months()", "code", "ranking check, calls evaluate.score()"),
    (4, "monitor.check_year()", "code", "full check, calls evaluate.score()"),
    (4, "store.save_drift(), save_scores()", "io", "drift_checks, model_metrics"),
    (4, "monitor.check_churn()", "code", "churn risk of 6 months ago"),
    (4, "store.save_churn_scores()", "io", "churn_metrics"),
    (3, "store.log_run()", "io", "pipeline_runs: success or failed"),
]

TRAINING = [
    (0, "first models", "book", "made once, in notebooks"),
    (1, "07_segments.ipynb", "book", "K-Means, saves segment_model.joblib"),
    (1, "08_models.ipynb", "book", "LightGBM, saves clv_model.joblib"),
    (0, "upload_models.main()", "run", "run by hand, one time"),
    (1, "train_churn_model()", "run", "if not saved yet, or with --train-churn"),
    (2, "clean.clean_all(), build_sales()", "code", "same cleaning as the monthly run"),
    (2, "churn.training_rows()", "code", "every month with a finished 6 month window"),
    (3, "churn.churn_features()", "code", "6 features, calls build_features()"),
    (3, "churn.churn_target()", "code", "1 = no order in 6 months"),
    (2, "churn.train_churn()", "code", "logistic regression"),
    (2, "io.save_model()", "io", "churn_model.joblib"),
    (1, "upload()", "run", "CLV, segment and churn models"),
    (2, "store.save_model()", "io", "saved_models table in Neon"),
    (0, "retrain.main()", "run", "every quarter, spend model only"),
    (1, "run()", "run", "stops early if it is too soon to compare"),
    (2, "too_early()", "run", "has the model seen the judging year?"),
    (2, "compare_models()", "run", "old and new model on unseen data"),
    (3, "features.build_dataset()", "code", "features and target"),
    (3, "train.train_model()", "code", "the new model"),
    (3, "evaluate.score()", "code", "error and ranking"),
    (2, "is_better()", "run", "error 2% lower, ranking not worse"),
    (2, "final_model(), deploy()", "run", "only with --deploy, old model kept"),
    (2, "store.log_retrain()", "io", "retrain_runs: the decision"),
]

DASHBOARD = [
    (0, "dashboard.main()", "app", "runs when someone opens the page"),
    (1, "query()", "app", "all tabs read through it, 10 minute cache"),
    (2, "io.connect(), load_query()", "io", "SELECT from Neon"),
    (1, "load_month()", "app", "one row per customer"),
    (2, "insights.customer_table()", "code", "join prediction and history"),
    (1, "overview()", "app", "Overview tab"),
    (2, "insights.segment_summary()", "code", "totals per segment"),
    (2, "charts.segment_bars(), revenue_curve()", "app", "Overview charts"),
    (1, "customers()", "app", "Customers tab"),
    (2, "customer_detail()", "app", "one customer"),
    (1, "retention_view()", "app", "Retention tab"),
    (2, "charts.retention_heatmap()", "app", "cohort heatmap"),
    (1, "churn_view()", "app", "Churn tab, customers at risk"),
    (1, "model_health()", "app", "Model health tab"),
    (2, "spend_health()", "app", "spend scores and data drift"),
    (3, "charts.trend_line(), change_bars()", "app", "past scores and drift"),
    (2, "churn_health()", "app", "churn AUC, precision, recall"),
    (1, "upload_data()", "app", "Upload data tab"),
    (2, "password_ok()", "app", "checks the upload password"),
    (2, "upload.add_files()", "code", "all files or nothing"),
    (3, "upload.read_files()", "code", "which table is each CSV?"),
    (3, "upload.find_new_rows()", "code", "cleaning rules, only new IDs"),
    (3, "io.add_rows()", "io", "add to the raw tables"),
]


if __name__ == "__main__":
    system_design()
    call_tree("monthly_run_flow.png", "Monthly run: which function calls which", MONTHLY, ["run", "code", "io"])
    call_tree("training_flow.png", "Training and retraining", TRAINING, ["book", "run", "code", "io"])
    call_tree("dashboard_flow.png", "Dashboard", DASHBOARD, ["app", "code", "io"])
