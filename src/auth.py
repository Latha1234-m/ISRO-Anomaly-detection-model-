"""User authentication and session helpers."""

from __future__ import annotations

from typing import Optional

import bcrypt
import streamlit as st

from src.database import get_db
from src.utils import logger


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:  # noqa: BLE001
        return False


def authenticate(username: str, password: str) -> tuple[bool, Optional[dict], str]:
    if not username or not password:
        return False, None, "Username and password are required."

    db = get_db()
    user = db.get_user(username.strip())
    if not user:
        logger.warning("Failed login for unknown user: %s", username)
        return False, None, "Invalid username or password."

    if not verify_password(password, user["password_hash"]):
        logger.warning("Failed login for user: %s", username)
        return False, None, "Invalid username or password."

    logger.info("User logged in: %s", username)
    db.write_app_log("INFO", f"User login: {username}")
    return True, user, "Login successful."


def login_user(user: dict) -> None:
    st.session_state["authenticated"] = True
    st.session_state["user"] = {
        "id": user["id"],
        "username": user["username"],
        "full_name": user.get("full_name") or user["username"],
        "role": user.get("role", "analyst"),
    }


def logout_user() -> None:
    username = st.session_state.get("user", {}).get("username", "unknown")
    logger.info("User logged out: %s", username)
    try:
        get_db().write_app_log("INFO", f"User logout: {username}")
    except Exception:  # noqa: BLE001
        pass
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def require_auth() -> bool:
    return bool(st.session_state.get("authenticated"))


def current_user() -> Optional[dict]:
    return st.session_state.get("user")


def is_admin() -> bool:
    user = current_user()
    return bool(user and user.get("role") == "admin")
