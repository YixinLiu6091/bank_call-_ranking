"""Small HTML building blocks: page header, KPI cards, text cards, notices."""

from __future__ import annotations

import html

import streamlit as st

from dashboard.theme import CSS


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="subtitle">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", accent: bool = False, help_text: str | None = None) -> None:
    title = f' title="{html.escape(help_text)}"' if help_text else ""
    st.markdown(
        f'<div class="kpi{" accent" if accent else ""}"{title}><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True)


def kpi_row(items: list[dict], columns: int | None = None) -> None:
    cols = st.columns(columns or len(items), gap="small")
    for col, item in zip(cols, items):
        with col:
            kpi(**item)


def card(title: str, body_html: str) -> None:
    """A white card; `body_html` is trusted markup written in this package."""
    st.markdown(f'<div class="card"><h4>{html.escape(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def notice(text: str, kind: str = "info") -> None:
    cls = "notice" if kind == "info" else "warning-note"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def tag(kind: str) -> str:
    return f'<span class="tag {kind}">{"PRIMARY" if kind == "primary" else "EXPLORATORY"}</span>'


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title)
    if caption:
        st.caption(caption)
