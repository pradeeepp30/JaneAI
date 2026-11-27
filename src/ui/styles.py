"""Theme-adaptive custom CSS styles supporting both Streamlit light and dark modes."""

from __future__ import annotations

import streamlit as st

APP_CSS = """
<style>
/* Clean layout spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}

/* Header banner */
.dfd-header {
    padding: 1rem 1.25rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(14, 165, 233, 0.04));
    margin-bottom: 1rem;
}
.dfd-header h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.dfd-header p {
    margin: 0;
    opacity: 0.82;
    font-size: 0.94rem;
}

/* Verdict card */
.verdict-card {
    padding: 1.1rem 1.25rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.05);
    margin-bottom: 0.85rem;
}
.verdict-card--fake {
    border-left: 5px solid #DC2626;
    background: rgba(220, 38, 38, 0.08);
}
.verdict-card--real {
    border-left: 5px solid #16A34A;
    background: rgba(22, 163, 74, 0.08);
}
.verdict-card--uncertain {
    border-left: 5px solid #D97706;
    background: rgba(217, 119, 6, 0.09);
}

.verdict-badge {
    display: inline-block;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}
.verdict-badge--fake {
    background: rgba(220, 38, 38, 0.18);
    color: #EF4444;
    border: 1px solid rgba(220, 38, 38, 0.35);
}
.verdict-badge--real {
    background: rgba(22, 163, 74, 0.18);
    color: #22C55E;
    border: 1px solid rgba(22, 163, 74, 0.35);
}
.verdict-badge--uncertain {
    background: rgba(217, 119, 6, 0.18);
    color: #F59E0B;
    border: 1px solid rgba(217, 119, 6, 0.35);
}

.verdict-score {
    font-size: 2rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0.15rem 0 0.3rem 0;
}
.verdict-meta {
    font-size: 0.88rem;
    opacity: 0.82;
}

/* Subtle info callout */
.dfd-note {
    padding: 0.7rem 0.95rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.24);
    background: rgba(128, 128, 128, 0.06);
    font-size: 0.88rem;
    margin: 0.6rem 0;
}

/* Metric pill */
.metric-pill {
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.04);
}
</style>
"""


def inject_custom_css() -> None:
    """Inject theme-safe CSS into the Streamlit app."""
    st.markdown(APP_CSS, unsafe_allow_html=True)
