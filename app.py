"""
ISRO Thermal Watch — Satellite Thermal Anomaly Detection
Streamlit application entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.auth import current_user, logout_user, require_auth
from src.database import get_db
from src.pages_ui import PAGES, render_login
from src.sample_data import ensure_sample_data
from src.ui import brand_header, inject_css
from src.utils import logger

st.set_page_config(
    page_title="ISRO Thermal Watch",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_css()
    ensure_sample_data()
    get_db()  # init DB + seed users

    if not require_auth():
        render_login()
        return

    user = current_user() or {}
    with st.sidebar:
        brand_header("Mission console")
        st.caption(f"Signed in as **{user.get('full_name', user.get('username'))}** ({user.get('role')})")
        st.markdown("---")
        page_names = list(PAGES.keys())
        if user.get("role") != "admin":
            page_names = [p for p in page_names if p != "Administration"]
        page = st.radio("Navigation", page_names, label_visibility="collapsed")
        st.markdown("---")
        if st.button("Logout", use_container_width=True):
            logout_user()
            st.rerun()

    try:
        PAGES[page]()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Page render error on %s", page)
        st.error(f"An unexpected error occurred: {exc}")
        st.info("Please verify your inputs or contact an administrator.")


if __name__ == "__main__":
    main()
