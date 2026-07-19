"""Shared Streamlit UI styles and components."""

from __future__ import annotations

import streamlit as st

from config import THEME


CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Source+Sans+3:wght@400;600&display=swap');

html, body, [class*="css"] {{
  font-family: 'Source Sans 3', sans-serif;
}}
h1, h2, h3, .brand-title {{
  font-family: 'Orbitron', sans-serif !important;
  letter-spacing: 0.04em;
}}
.stApp {{
  background:
    radial-gradient(1200px 600px at 10% -10%, #12324a 0%, transparent 55%),
    radial-gradient(900px 500px at 100% 0%, #0d3a36 0%, transparent 50%),
    linear-gradient(180deg, {THEME['bg']} 0%, #071018 100%);
}}
.brand-hero {{
  padding: 1.2rem 0 0.4rem 0;
}}
.brand-hero .brand-title {{
  font-size: 1.85rem;
  color: {THEME['primary']};
  margin: 0;
}}
.brand-hero .brand-sub {{
  color: {THEME['muted']};
  margin-top: 0.25rem;
  font-size: 0.95rem;
}}
.metric-strip {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.75rem;
  margin: 0.75rem 0 1.25rem 0;
}}
.metric-tile {{
  background: linear-gradient(160deg, rgba(19,32,51,0.95), rgba(11,20,32,0.9));
  border: 1px solid rgba(0,194,168,0.25);
  border-radius: 10px;
  padding: 0.9rem 1rem;
}}
.metric-tile .label {{
  color: {THEME['muted']};
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}}
.metric-tile .value {{
  color: {THEME['text']};
  font-family: 'Orbitron', sans-serif;
  font-size: 1.45rem;
  margin-top: 0.25rem;
}}
.login-panel {{
  max-width: 420px;
  margin: 4rem auto;
  padding: 2rem;
  background: rgba(19,32,51,0.92);
  border: 1px solid rgba(0,194,168,0.35);
  border-radius: 14px;
}}
.anomaly-row {{
  background: rgba(231, 76, 60, 0.15) !important;
}}
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #0d1a28 0%, #0a121c 100%);
  border-right: 1px solid rgba(0,194,168,0.2);
}}
div[data-testid="stDataFrame"] td {{
  font-size: 0.85rem;
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def brand_header(subtitle: str = "Satellite Thermal Anomaly Detection") -> None:
    st.markdown(
        f"""
        <div class="brand-hero">
          <p class="brand-title">ISRO THERMAL WATCH</p>
          <p class="brand-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_strip(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="metric-tile">
                  <div class="label">{label}</div>
                  <div class="value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_title(title: str, caption: str = "") -> None:
    st.markdown(f"### {title}")
    if caption:
        st.caption(caption)
