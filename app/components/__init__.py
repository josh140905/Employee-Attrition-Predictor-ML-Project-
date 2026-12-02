"""TypeScript components for the dashboard (source: app/frontend/src, compiled: ./bundles).

The compiled bundles are committed, so running or deploying the app does not need Node.
Rebuild after editing the TypeScript:  cd app/frontend && npm ci && npm run build
"""
from pathlib import Path

import streamlit as st

_DIR = Path(__file__).resolve().parent
_CSS = (_DIR / "components.css").read_text(encoding="utf-8")


def register(name: str):
    js = (_DIR / "bundles" / f"{name}.js").read_text(encoding="utf-8")
    return st.components.v2.component(f"retainiq_{name}", css=_CSS, js=js)
