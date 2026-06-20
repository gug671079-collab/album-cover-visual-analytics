from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


CHART_COLORS = [
    "#1F77B4",
    "#E45756",
    "#59A14F",
    "#F2CF5B",
    "#B279A2",
    "#4C78A8",
    "#FF9DA6",
    "#9C755F",
]


def feature_boxplot(
    data: pd.DataFrame,
    feature: str,
    feature_label: str,
    genres: list[str],
) -> go.Figure:
    filtered = data[data["genre"].isin(genres)]
    figure = px.box(
        filtered,
        x="genre",
        y=feature,
        color="genre",
        points=False,
        labels={"genre": "音乐风格", feature: feature_label},
        color_discrete_sequence=CHART_COLORS,
    )
    figure.update_layout(showlegend=False, margin=dict(l=30, r=20, t=20, b=30))
    return figure


def feature_mean_bar(
    data: pd.DataFrame,
    feature: str,
    feature_label: str,
    genres: list[str],
) -> go.Figure:
    summary = (
        data[data["genre"].isin(genres)]
        .groupby("genre", as_index=False)[feature]
        .mean()
        .sort_values(feature, ascending=False)
    )
    figure = px.bar(
        summary,
        x="genre",
        y=feature,
        color=feature,
        labels={"genre": "音乐风格", feature: feature_label},
        color_continuous_scale=["#DCEAF7", "#2F6B9A"],
    )
    figure.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=30, r=20, t=20, b=30),
    )
    return figure
