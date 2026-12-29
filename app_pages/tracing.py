import os
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

# the LangSmith project where all the runs of the agent are traced
PROJECT_NAME = os.getenv("LANGSMITH_PROJECT", "my_nlp_project")

CYAN, VIOLET, AMBER, ROSE, MINT = "#22D3EE", "#A78BFA", "#FBBF24", "#FB7185", "#34D399"
CARD, BORDER, TEXT, MUTED = "#111827", "#233044", "#E6EDF8", "#8B9AB5"

STYLE = f"""
<style>
.stMainBlockContainer {{ max-width: 1040px; }}   /* this page only: a bit wider */
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:8px; }}
.card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:14px; padding:14px 16px;
         transition:border-color .2s, transform .2s; }}
.card:hover {{ border-color:{CYAN}; transform:translateY(-2px); }}
.label {{ color:{MUTED}; font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; }}
.value {{ color:{TEXT}; font-size:1.55rem; font-weight:700; margin-top:4px; white-space:nowrap; }}
.row {{ display:flex; justify-content:space-between; align-items:baseline; color:{MUTED}; font-size:.8rem; }}
.track {{ position:relative; height:8px; border-radius:8px; background:{BORDER}; margin:12px 0 8px; }}
.fill {{ position:absolute; height:100%; border-radius:8px; }}
</style>
"""


def to_float(value):
    """LangSmith can return numbers, text or durations; None stays None."""
    if value is None:
        return None
    if isinstance(value, timedelta):
        return value.total_seconds()
    return float(value)


def num(v):
    return "–" if v is None else f"{v:,.0f}"


def money(v):
    return "–" if v is None else f"${v:,.4f}"


def secs(v):
    return "–" if v is None else f"{v:,.2f} s"


@st.cache_data(ttl=60, show_spinner="Loading the LangSmith stats...")
def get_stats(project_name: str):
    return Client().get_run_stats(project_names=[project_name])


def kpi_row(items):
    cards = "".join(
        f'<div class="card" style="border-top:3px solid {color}">'
        f'<div class="label">{label}</div><div class="value">{value}</div></div>'
        for label, value, color in items
    )
    st.html(f'{STYLE}<div class="grid">{cards}</div>')


def donut(title, prompt, completion, fmt):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        total = (prompt or 0) + (completion or 0)
        if not total:
            st.caption("Nothing recorded yet.")
            return
        df = pd.DataFrame({"part": ["Prompt", "Completion"], "value": [prompt or 0, completion or 0]})
        df["shown"] = df["value"].map(fmt)
        df["share"] = df["value"] / total

        ring = alt.Chart(df).mark_arc(innerRadius=62, outerRadius=88, cornerRadius=5, padAngle=0.03).encode(
            theta=alt.Theta("value:Q"),
            color=alt.Color("part:N", title=None,
                            scale=alt.Scale(domain=["Prompt", "Completion"], range=[CYAN, VIOLET]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("part:N", title="Part"), alt.Tooltip("shown:N", title="Value"),
                     alt.Tooltip("share:Q", title="Share", format=".1%")],
        )
        base = alt.Chart(pd.DataFrame({"t": [fmt(total)]}))
        center = base.mark_text(fontSize=21, fontWeight="bold", color=TEXT, dy=-5).encode(text="t:N")
        sub = base.mark_text(fontSize=11, color=MUTED, dy=15).encode(text=alt.value("total"))
        st.altair_chart((ring + center + sub).properties(height=240, background="transparent"), width="stretch")


def percentile_card(title, p50, p99, fmt, color):
    """Typical value (median) drawn against the worst 1%."""
    if p50 is None and p99 is None:
        body = f'<div class="value">–</div><div class="row">Nothing recorded yet.</div>'
    else:
        width = min(100, 100 * (p50 or 0) / p99) if p99 else 0
        body = (
            f'<div class="value">{fmt(p50)}</div>'
            f'<div class="track"><div class="fill" style="width:{width:.1f}%;background:{color}"></div></div>'
            f'<div class="row"><span>median (p50)</span><span>worst 1% (p99): <b>{fmt(p99)}</b></span></div>'
        )
    return f'<div class="card"><div class="label">{title}</div>{body}</div>'


def gauge(title, value, color, note):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if value is None:
            st.caption("Nothing recorded yet.")
            return
        value = min(max(value, 0.0), 1.0)
        df = pd.DataFrame({"part": ["a", "b"], "value": [value, 1 - value], "order": [0, 1]})
        ring = alt.Chart(df).mark_arc(innerRadius=52, outerRadius=68, cornerRadius=4).encode(
            theta=alt.Theta("value:Q"),
            order="order:Q",
            color=alt.Color("part:N", legend=None,
                            scale=alt.Scale(domain=["a", "b"], range=[color, BORDER])),
            tooltip=alt.value(None),
        )
        center = alt.Chart(pd.DataFrame({"t": [f"{value:.1%}"]})).mark_text(
            fontSize=20, fontWeight="bold", color=TEXT).encode(text="t:N")
        st.altair_chart((ring + center).properties(height=160, background="transparent"), width="stretch")
        st.caption(note)


# ------------------------------ page ------------------------------
left, right = st.columns([4, 1], vertical_alignment="bottom")
left.title("Tracing")
#left.caption(f"LangSmith project: {PROJECT_NAME}")
if right.button("Refresh", icon=":material/refresh:", width="stretch"):
    get_stats.clear()
    st.rerun()

try:
    stats = get_stats(PROJECT_NAME)
except Exception as e:
    st.error(f"Could not load the stats from LangSmith: {e}")
    st.stop()

if not stats or not stats.get("run_count"):
    st.info("No stats yet for this project. Ask the agent a question, then refresh.")
    st.stop()


def get(key):
    return to_float(stats.get(key))


last_run = stats.get("last_run_start_time")
if isinstance(last_run, datetime):
    last_run = last_run.isoformat()

kpi_row([
    ("Runs", num(get("run_count")), CYAN),
    ("Total tokens", num(get("total_tokens")), VIOLET),
    ("Total cost", money(get("total_cost")), MINT),
    ("Median latency", secs(get("latency_p50")), AMBER),
    ("Last run", str(last_run)[5:16].replace("T", " ") if last_run else "–", ROSE),
])

st.subheader("Usage")
a, b = st.columns(2)
with a:
    donut("Tokens", get("prompt_tokens"), get("completion_tokens"), num)
with b:
    donut("Cost", get("prompt_cost"), get("completion_cost"), money)

st.subheader("Performance")
cards = (
    percentile_card("Time to full answer", get("latency_p50"), get("latency_p99"), secs, CYAN)
    + percentile_card("Time to first token", get("first_token_p50"), get("first_token_p99"), secs, VIOLET)
    + percentile_card("Tokens per run", get("median_tokens"), get("tokens_p99"), num, MINT)
    + percentile_card("Cost per run", get("cost_p50"), get("cost_p99"), money, AMBER)
    + percentile_card("Prompt tokens per run", get("prompt_tokens_p50"), get("prompt_tokens_p99"), num, CYAN)
    + percentile_card("Completion tokens per run", get("completion_tokens_p50"), get("completion_tokens_p99"), num, VIOLET)
)
st.html(f'{STYLE}<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr))">{cards}</div>')

st.subheader("Health")
a, b = st.columns(2)
error_rate = get("error_rate")
with a:
    gauge("Success rate", None if error_rate is None else 1 - error_rate,
          MINT if not error_rate else AMBER if error_rate < 0.1 else ROSE,
          ":material/check_circle: No errors" if not error_rate else ":material/warning: Some runs failed")
with b:
    gauge("Streaming rate", get("streaming_rate"), CYAN, "Share of runs that streamed their answer")

st.subheader("Details")
details = {
    "Token details": ["prompt_token_details", "completion_token_details"],
    "Cost details": ["prompt_cost_details", "completion_cost_details"],
    "Feedback": ["feedback_stats"],
    "Run facets": ["run_facets"],
}
for tab, (label, keys) in zip(st.tabs(list(details)), details.items()):
    with tab:
        found = {k: stats[k] for k in keys if stats.get(k)}
        if found:
            st.json(found, expanded=2)
        else:
            st.caption("Nothing recorded yet.")
with st.expander("All the raw stats"):
    st.json(stats)