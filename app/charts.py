"""Plotly charts for the dashboard."""

import plotly.graph_objects as go

BLUE = "#257de0"
RED = "#ec4647"
GREY = "#b8bec8"
GRID = "#eceff3"


def style(figure, height=300):
    figure.update_layout(
        height=height,
        margin=dict(l=0, r=10, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font_size=13),
        bargap=0.35,
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def segment_bars(summary, column, labels, hover):
    figure = go.Figure(go.Bar(
        x=summary[column],
        y=summary["segment"],
        orientation="h",
        marker=dict(color=BLUE, cornerradius=4),
        text=labels,
        textposition="outside",
        cliponaxis=False,
        customdata=labels,
        hovertemplate=f"<b>%{{y}}</b><br>{hover}: %{{customdata}}<extra></extra>",
    ))
    figure.update_xaxes(visible=False, range=[0, summary[column].max() * 1.3])
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return style(figure, 240)


def revenue_curve(curve):
    figure = go.Figure()
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dot"), hoverinfo="skip")
    figure.add_scatter(
        x=curve["customers"], y=curve["revenue"], mode="lines",
        line=dict(color=BLUE, width=2), fill="tozeroy", fillcolor="rgba(37,125,224,0.10)",
        hovertemplate="Top %{x:.0%} of customers<br>bring %{y:.0%} of predicted revenue<extra></extra>",
    )
    figure.update_xaxes(tickformat=".0%", title="Customers, biggest spenders first")
    figure.update_yaxes(tickformat=".0%", title="Predicted revenue")
    return style(figure, 320)


def trend_line(table, column, number_format, name):
    figure = go.Figure(go.Scatter(
        x=table["cutoff"], y=table[column], mode="lines+markers",
        line=dict(color=BLUE, width=2), marker=dict(size=8),
        hovertemplate=f"%{{x|%b %Y}}<br>{name}: %{{y:{number_format}}}<extra></extra>",
    ))
    figure.update_xaxes(tickformat="%b %y", showgrid=False)
    figure.update_yaxes(tickformat=number_format, rangemode="tozero")
    return style(figure, 260)


def change_bars(table, limit):
    """Change from last year, with the warning limit on both sides."""
    figure = go.Figure(go.Bar(
        x=table["change"],
        y=table["measure"],
        orientation="h",
        marker=dict(color=[RED if warning else BLUE for warning in table["warning"]], cornerradius=4),
        hovertemplate="<b>%{y}</b><br>change: %{x:+.1%}<extra></extra>",
    ))
    for side in (-limit, limit):
        figure.add_vline(x=side, line=dict(color=RED, width=1, dash="dot"))
    widest = max(table["change"].abs().max(), limit) * 1.25
    figure.update_xaxes(tickformat="+.0%", range=[-widest, widest])
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return style(figure, 380)


def retention_heatmap(table):
    """Share of each cohort that bought again, by month after the first order."""
    later = table[table["month_number"] > 0]
    grid = later.pivot(index="cohort", columns="month_number", values="share")
    labels = grid.map(lambda share: "" if share != share else f"{share:.0%}")
    figure = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=grid.index,
        colorscale=[[0, "#f3f7fd"], [1, BLUE]], zmin=0, showscale=False,
        xgap=2, ygap=2, hoverongaps=False,
        text=labels.values, texttemplate="%{text}",
        hovertemplate="<b>%{y}</b><br>%{x} months after the first order: %{z:.1%}<extra></extra>",
    ))
    figure.update_xaxes(dtick=1, title="Months after the first order", showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return style(figure, 28 * len(grid) + 80)
