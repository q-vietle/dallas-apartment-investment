"""Shared dashboard helpers: data access (PostgreSQL first), palette, chart styling."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import db  # noqa: E402
from src.config import FOCUS, NAMES, PROCESSED  # noqa: E402

# Reference categorical palette, fixed order (dataviz skill, light mode). Colour follows
# the market, never its rank, so filters never repaint a surviving series.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKET_COLOR = {k: SERIES[i] for i, k in enumerate(FOCUS)}
OTHER = "#b4b4b4"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0, "#c2393a"], [0.5, "#efefef"], [1, "#1b64be"]]
GOOD, BAD = "#008a17", "#c2393a"

pio.templates["research"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=TEXT),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(showgrid=False, linecolor="#c8c8c8", ticks="outside", tickcolor="#c8c8c8", zeroline=False,
               tickfont=dict(color=TEXT2)),
    yaxis=dict(gridcolor=GRID, zeroline=True, zerolinecolor="#c8c8c8", tickfont=dict(color=TEXT2)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
    hoverlabel=dict(bgcolor="white", font_color=TEXT),
))
pio.templates.default = "research"


@st.cache_data(ttl=3600, show_spinner=False)
def load(table: str, schema: str = "mart") -> pd.DataFrame:
    """Read a table from PostgreSQL; fall back to the parquet copy if the DB is down."""
    if db_up():   # checked once a minute: a refused connection costs ~4 s, too slow to retry per table
        try:
            df = db.read(table, schema)
            # NULL-only numeric columns come back as object dtype; coerce so they format as numbers
            for c in df.columns[df.dtypes == object]:
                if df[c].isna().all():
                    df[c] = df[c].astype(float)
            return df
        except Exception:
            pass
    base = PROCESSED if schema == "mart" else ROOT / "data" / "interim"
    return pd.read_parquet(base / f"{table}.parquet")


@st.cache_data(ttl=60, show_spinner=False)
def db_up() -> bool:
    return db.available()


def source_label() -> str:
    return "PostgreSQL" if db_up() else "local parquet (PostgreSQL unreachable)"


def header(title: str, subtitle: str):
    st.title(title)
    st.caption(subtitle)


def color(key: str) -> str:
    return MARKET_COLOR.get(key, OTHER)


def name(key: str) -> str:
    return NAMES.get(key, key)


def fmt_pct(x, d=1, sign=False):
    if pd.isna(x):
        return "–"
    return f"{x:+.{d}f}%" if sign else f"{x:.{d}f}%"


def fmt_money(x, d=1):
    if pd.isna(x):
        return "–"
    sign = "−" if x < 0 else ""
    if abs(x) >= 1e6:
        return f"{sign}${abs(x) / 1e6:,.{d}f}M"
    return f"{sign}${abs(x):,.0f}"


def style_fig(fig: go.Figure, height=380, ytitle=None, xtitle=None, ysuffix=None):
    fig.update_layout(height=height)
    if ytitle is not None:
        fig.update_yaxes(title=ytitle)
    if xtitle is not None:
        fig.update_xaxes(title=xtitle)
    if ysuffix:
        fig.update_yaxes(ticksuffix=ysuffix)
    return fig


def market_lines(df: pd.DataFrame, y: str, keys: list[str], hover_fmt=".1f", suffix="",
                 emphasize="DAL", label_ends=True) -> go.Figure:
    """One line per market; the emphasised market drawn thicker and on top, ends labelled."""
    fig = go.Figure()
    order = [k for k in keys if k != emphasize] + ([emphasize] if emphasize in keys else [])
    for k in order:
        g = df[df.key == k].dropna(subset=[y]).sort_values("date")
        if g.empty:
            continue
        fig.add_scatter(x=g.date, y=g[y], name=name(k), mode="lines",
                        line=dict(color=color(k), width=3 if k == emphasize else 2),
                        hovertemplate=f"%{{y:{hover_fmt}}}{suffix}")
    if label_ends and len(order) <= 6:
        fig.update_layout(legend=dict(traceorder="normal"))
    return fig
