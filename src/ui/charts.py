"""Plotly charts for probability gauges, per-model comparison, and video timelines."""

from __future__ import annotations

from typing import Mapping, Sequence

import plotly.graph_objects as go


def build_probability_gauge(
    p_fake: float,
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
    threshold: float = 0.50,
) -> go.Figure:
    """Create a Plotly gauge showing fused fake probability and uncertain band."""
    pct = float(p_fake) * 100.0
    bar_color = "#DC2626" if p_fake > uncertain_high else ("#16A34A" if p_fake < uncertain_low else "#D97706")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34}},
            title={"text": "P(Fake)", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(128, 128, 128, 0.08)",
                "borderwidth": 1,
                "bordercolor": "rgba(128, 128, 128, 0.25)",
                "steps": [
                    {"range": [0, uncertain_low * 100], "color": "rgba(22, 163, 74, 0.18)"},
                    {"range": [uncertain_low * 100, uncertain_high * 100], "color": "rgba(217, 119, 6, 0.20)"},
                    {"range": [uncertain_high * 100, 100], "color": "rgba(220, 38, 38, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#64748B", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=18, r=18, t=38, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_model_bar_chart(
    probs_by_model: Mapping[str, float],
    threshold: float = 0.50,
) -> go.Figure:
    """Create a horizontal bar chart comparing per-model ``p_fake`` predictions."""
    names = list(probs_by_model.keys())
    vals = [float(probs_by_model[n]) * 100.0 for n in names]
    colors = ["#DC2626" if v >= threshold * 100.0 else "#16A34A" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(
        x=threshold * 100.0,
        line_dash="dash",
        line_color="#64748B",
        annotation_text=f"Threshold ({threshold:.0%})",
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis=dict(title="P(Fake) %", range=[0, 112], gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(autorange="reversed"),
        height=max(200, 56 * len(names) + 70),
        margin=dict(l=10, r=28, t=26, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_video_timeline_chart(
    timestamps_sec: Sequence[float],
    frame_indices: Sequence[int],
    scores: Sequence[float],
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
    threshold: float = 0.50,
) -> go.Figure:
    """Plot per-frame ``p_fake`` across sampled video timestamps."""
    y_vals = [float(s) * 100.0 for s in scores]
    hover_text = [
        f"Frame #{idx} ({t:.2f}s)<br>P(Fake): {s:.1%}"
        for idx, t, s in zip(frame_indices, timestamps_sec, scores)
    ]

    fig = go.Figure()
    fig.add_hrect(
        y0=uncertain_low * 100.0,
        y1=uncertain_high * 100.0,
        fillcolor="rgba(217, 119, 6, 0.12)",
        line_width=0,
        annotation_text="Uncertain band",
        annotation_position="top left",
    )
    fig.add_hline(
        y=threshold * 100.0,
        line_dash="dash",
        line_color="#64748B",
    )
    fig.add_trace(
        go.Scatter(
            x=list(timestamps_sec),
            y=y_vals,
            mode="lines+markers",
            name="P(Fake)",
            line={"color": "#2563EB", "width": 2.5},
            marker={
                "size": 8,
                "color": [
                    "#DC2626" if s > uncertain_high else ("#16A34A" if s < uncertain_low else "#D97706")
                    for s in scores
                ],
            },
            text=hover_text,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        xaxis=dict(title="Time (seconds)", gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="P(Fake) %", range=[0, 105], gridcolor="rgba(128,128,128,0.18)"),
        height=320,
        margin=dict(l=14, r=14, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig
