"""
LLM Comparison — Advanced Analytics Dashboard
==============================================
A professional, dynamic Streamlit dashboard for the `llm_comparison_dataset.csv`
data (Model, Provider, Context Window, Speed, Latency, Benchmarks, Price, etc).

Expected location:
    <your-project>/
        dataset/llm_comparison_dataset.csv
        streamlit_testing.py

Run with:
    streamlit run streamlit_testing.py
"""

import glob
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="LLM Comparison Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Professional UI styling
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
        html, body, [class*="css"]  { font-family: 'Inter', 'Segoe UI', sans-serif; }

        .main { background-color: #0e1117; }

        .dashboard-header {
            padding: 1.6rem 2rem;
            border-radius: 16px;
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
            color: white;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.25);
        }
        .dashboard-header h1 { margin: 0; font-size: 1.9rem; font-weight: 700; }
        .dashboard-header p { margin: 0.3rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }

        div[data-testid="stMetric"] {
            background: rgba(127, 127, 127, 0.08);
            border: 1px solid rgba(127, 127, 127, 0.18);
            border-radius: 14px;
            padding: 0.9rem 1rem 0.6rem 1rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.06);
        }
        div[data-testid="stMetricLabel"] { font-weight: 600; opacity: 0.85; }

        .chart-card {
            background: rgba(127, 127, 127, 0.06);
            border: 1px solid rgba(127, 127, 127, 0.16);
            border-radius: 16px;
            padding: 1rem 1.1rem 0.3rem 1.1rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 16px rgba(0,0,0,0.05);
        }
        .chart-card h4 {
            margin: 0 0 0.2rem 0;
            font-size: 1.02rem;
            font-weight: 700;
        }
        .chart-card p.subtitle {
            margin: 0 0 0.4rem 0;
            font-size: 0.82rem;
            opacity: 0.65;
        }

        section[data-testid="stSidebar"] { border-right: 1px solid rgba(127,127,127,0.15); }

        .stTabs [data-baseweb="tab"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def chart_card_start(title: str, subtitle: str = ""):
    sub = f"<p class='subtitle'>{subtitle}</p>" if subtitle else ""
    st.markdown(f"<div class='chart-card'><h4>{title}</h4>{sub}", unsafe_allow_html=True)


def chart_card_end():
    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Data loading — looks in ./dataset first, falls back to a sidebar uploader
# ----------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def find_dataset_file():
    candidates = glob.glob(os.path.join("dataset", "*.csv"))
    if not candidates:
        return None
    preferred = [c for c in candidates if "llm" in os.path.basename(c).lower()]
    return preferred[0] if preferred else candidates[0]


data_path = find_dataset_file()

with st.sidebar:
    st.markdown("## ⚙️ Dashboard Controls")
    st.caption("Everything below drives the charts on the right.")

    if data_path is None:
        st.warning("No CSV found in `dataset/`. Upload one to continue.")
        uploaded = st.file_uploader("Upload LLM comparison CSV", type=["csv"])
        if uploaded is None:
            st.stop()
        df_raw = pd.read_csv(uploaded)
    else:
        st.success(f"Loaded `{os.path.basename(data_path)}` from `dataset/`")
        df_raw = load_data(data_path)

# ----------------------------------------------------------------------
# Derived / friendly columns
# ----------------------------------------------------------------------
df_raw = df_raw.copy()
df_raw["Open-Source Label"] = df_raw["Open-Source"].map({1: "Open-Source", 0: "Closed-Source"})
rating_map = {1: "Low", 2: "Medium", 3: "High"}
df_raw["Quality Tier"] = df_raw["Quality Rating"].map(rating_map)
df_raw["Speed Tier"] = df_raw["Speed Rating"].map(rating_map)
df_raw["Price Tier"] = df_raw["Price Rating"].map(rating_map)

numeric_cols = [
    "Context Window",
    "Speed (tokens/sec)",
    "Latency (sec)",
    "Benchmark (MMLU)",
    "Benchmark (Chatbot Arena)",
    "Price / Million Tokens",
    "Training Dataset Size",
    "Compute Power",
    "Energy Efficiency",
    "Quality Rating",
    "Speed Rating",
    "Price Rating",
]

# ----------------------------------------------------------------------
# Sidebar — filters + chart settings
# ----------------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.markdown("### 🔍 Filters")

    all_providers = sorted(df_raw["Provider"].unique())
    sel_providers = st.multiselect("Provider", all_providers, default=all_providers)

    source_choice = st.radio(
        "License type", ["All", "Open-Source only", "Closed-Source only"], horizontal=False
    )

    search_model = st.text_input("Search model name", "")

    ctx_min, ctx_max = int(df_raw["Context Window"].min()), int(df_raw["Context Window"].max())
    context_range = st.slider(
        "Context window (tokens)", ctx_min, ctx_max, (ctx_min, ctx_max), step=1000
    )

    price_min, price_max = float(df_raw["Price / Million Tokens"].min()), float(
        df_raw["Price / Million Tokens"].max()
    )
    price_range = st.slider(
        "Price / million tokens ($)", price_min, price_max, (price_min, price_max)
    )

    mmlu_min, mmlu_max = int(df_raw["Benchmark (MMLU)"].min()), int(df_raw["Benchmark (MMLU)"].max())
    mmlu_range = st.slider("MMLU benchmark score", mmlu_min, mmlu_max, (mmlu_min, mmlu_max))

    quality_sel = st.multiselect(
        "Quality tier", ["Low", "Medium", "High"], default=["Low", "Medium", "High"]
    )

    if st.button("↺ Reset all filters", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("### 🎨 Chart Settings")

    plot_theme = st.selectbox(
        "Plot theme", ["plotly_dark", "plotly", "ggplot2", "seaborn", "simple_white"], index=0
    )
    top_n = st.slider("Top N models (for ranked charts)", 5, 30, 12)

    x_axis = st.selectbox(
        "Scatter — X axis", numeric_cols, index=numeric_cols.index("Price / Million Tokens")
    )
    y_axis = st.selectbox(
        "Scatter — Y axis", numeric_cols, index=numeric_cols.index("Benchmark (MMLU)")
    )
    size_axis = st.selectbox(
        "Scatter — bubble size", numeric_cols, index=numeric_cols.index("Compute Power")
    )

    radar_models = st.multiselect(
        "Radar chart — models to compare (max 6)",
        sorted(df_raw["Model"].unique()),
        default=sorted(df_raw["Model"].unique())[:3],
        max_selections=6,
    )

    show_table = st.checkbox("Show filtered data table", value=True)

px.defaults.template = plot_theme

# ----------------------------------------------------------------------
# Apply filters
# ----------------------------------------------------------------------
df = df_raw[df_raw["Provider"].isin(sel_providers)]
if source_choice == "Open-Source only":
    df = df[df["Open-Source"] == 1]
elif source_choice == "Closed-Source only":
    df = df[df["Open-Source"] == 0]
if search_model.strip():
    df = df[df["Model"].str.contains(search_model.strip(), case=False)]
df = df[
    (df["Context Window"] >= context_range[0]) & (df["Context Window"] <= context_range[1])
]
df = df[
    (df["Price / Million Tokens"] >= price_range[0])
    & (df["Price / Million Tokens"] <= price_range[1])
]
df = df[(df["Benchmark (MMLU)"] >= mmlu_range[0]) & (df["Benchmark (MMLU)"] <= mmlu_range[1])]
df = df[df["Quality Tier"].isin(quality_sel)]

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="dashboard-header">
        <h1>🤖 LLM Comparison — Advanced Analytics Dashboard</h1>
        <p>Benchmark, pricing, speed and efficiency insights across models & providers · fully filter-driven</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No models match the current filters. Loosen a filter in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------
# KPI cards
# ----------------------------------------------------------------------
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Models shown", len(df))
c2.metric("Providers", df["Provider"].nunique())
c3.metric("Avg MMLU", f"{df['Benchmark (MMLU)'].mean():.1f}")
c4.metric("Avg Price / M tok", f"${df['Price / Million Tokens'].mean():.2f}")
c5.metric("Avg Latency", f"{df['Latency (sec)'].mean():.2f}s")
c6.metric("Open-Source %", f"{(df['Open-Source'].mean() * 100):.0f}%")

st.write("")

# ----------------------------------------------------------------------
# Row 1 — Provider benchmark bar + license split donut
# ----------------------------------------------------------------------
row1_col1, row1_col2 = st.columns((2, 1))

with row1_col1:
    chart_card_start("Average MMLU Benchmark by Provider", "Higher is better · reacts to sidebar filters")
    by_provider = (
        df.groupby("Provider", as_index=False)["Benchmark (MMLU)"]
        .mean()
        .sort_values("Benchmark (MMLU)", ascending=False)
    )
    fig_bar = px.bar(
        by_provider,
        x="Provider",
        y="Benchmark (MMLU)",
        color="Provider",
        text_auto=".1f",
    )
    fig_bar.update_layout(showlegend=False, height=380, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_bar, use_container_width=True)
    chart_card_end()

with row1_col2:
    chart_card_start("License Split", "Open vs closed source")
    donut_df = df["Open-Source Label"].value_counts().reset_index()
    donut_df.columns = ["License", "Count"]
    fig_donut = px.pie(
        donut_df,
        names="License",
        values="Count",
        hole=0.55,
        color="License",
        color_discrete_map={"Open-Source": "#22c55e", "Closed-Source": "#f97316"},
    )
    fig_donut.update_layout(height=380, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_donut, use_container_width=True)
    chart_card_end()

# ----------------------------------------------------------------------
# Row 2 — Dynamic scatter (axes controlled from sidebar) + Radar comparison
# ----------------------------------------------------------------------
row2_col1, row2_col2 = st.columns((3, 2))

with row2_col1:
    chart_card_start(
        f"{y_axis} vs {x_axis}",
        f"Bubble size = {size_axis} · axes are configurable from the sidebar",
    )
    fig_scatter = px.scatter(
        df,
        x=x_axis,
        y=y_axis,
        size=size_axis,
        color="Provider",
        hover_name="Model",
        hover_data=["Open-Source Label", "Quality Tier"],
        size_max=40,
    )
    fig_scatter.update_layout(height=440, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_scatter, use_container_width=True)
    chart_card_end()

with row2_col2:
    chart_card_start("Model Radar Comparison", "Ratings normalized 1–3 · pick models in the sidebar")
    if len(radar_models) == 0:
        st.info("Select at least one model in the sidebar to populate the radar chart.")
    else:
        radar_categories = ["Quality Rating", "Speed Rating", "Price Rating"]
        fig_radar = go.Figure()
        for m in radar_models:
            row = df_raw[df_raw["Model"] == m]
            if row.empty:
                continue
            row = row.iloc[0]
            values = [row[c] for c in radar_categories]
            values.append(values[0])
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=values,
                    theta=radar_categories + [radar_categories[0]],
                    fill="toself",
                    name=m,
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 3])),
            height=440,
            margin=dict(t=10, l=10, r=10, b=10),
            template=plot_theme,
        )
        st.plotly_chart(fig_radar, use_container_width=True)
    chart_card_end()

# ----------------------------------------------------------------------
# Row 3 — Top-N dual-benchmark line chart + Price distribution box plot
# ----------------------------------------------------------------------
row3_col1, row3_col2 = st.columns(2)

with row3_col1:
    chart_card_start(
        f"Top {top_n} Models — MMLU vs Chatbot Arena",
        "Ranked by MMLU · Chatbot Arena scaled to the same axis for shape comparison",
    )
    top_models = df.sort_values("Benchmark (MMLU)", ascending=False).head(top_n)
    arena_min, arena_max = df["Benchmark (Chatbot Arena)"].min(), df["Benchmark (Chatbot Arena)"].max()
    mmlu_lo, mmlu_hi = df["Benchmark (MMLU)"].min(), df["Benchmark (MMLU)"].max()
    denom = (arena_max - arena_min) or 1
    arena_scaled = (top_models["Benchmark (Chatbot Arena)"] - arena_min) / denom * (mmlu_hi - mmlu_lo) + mmlu_lo
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=top_models["Model"], y=top_models["Benchmark (MMLU)"], mode="lines+markers", name="MMLU"
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=top_models["Model"], y=arena_scaled, mode="lines+markers", name="Chatbot Arena (scaled)"
        )
    )
    fig_line.update_layout(
        height=400, margin=dict(t=10, l=10, r=10, b=10), template=plot_theme, xaxis_tickangle=-40
    )
    st.plotly_chart(fig_line, use_container_width=True)
    chart_card_end()

with row3_col2:
    chart_card_start("Price Distribution by Provider", "Box plot · outliers highlighted")
    fig_box = px.box(df, x="Provider", y="Price / Million Tokens", color="Provider", points="outliers")
    fig_box.update_layout(showlegend=False, height=400, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_box, use_container_width=True)
    chart_card_end()

# ----------------------------------------------------------------------
# Row 4 — Correlation heatmap + Treemap
# ----------------------------------------------------------------------
row4_col1, row4_col2 = st.columns((2, 2))

with row4_col1:
    chart_card_start("Feature Correlation Heatmap", "Pearson correlation across numeric metrics")
    corr = df[numeric_cols].corr()
    fig_heat = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig_heat.update_layout(height=440, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_heat, use_container_width=True)
    chart_card_end()

with row4_col2:
    chart_card_start("Provider → Model Footprint", "Size = Training dataset size · color = Quality rating")
    fig_tree = px.treemap(
        df,
        path=["Provider", "Model"],
        values="Training Dataset Size",
        color="Quality Rating",
        color_continuous_scale="Viridis",
    )
    fig_tree.update_layout(height=440, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_tree, use_container_width=True)
    chart_card_end()

# ----------------------------------------------------------------------
# Row 5 — Speed vs Latency + Energy efficiency histogram
# ----------------------------------------------------------------------
row5_col1, row5_col2 = st.columns(2)

with row5_col1:
    chart_card_start("Speed vs Latency", "Colored by Speed tier")
    fig_speed = px.scatter(
        df,
        x="Latency (sec)",
        y="Speed (tokens/sec)",
        color="Speed Tier",
        hover_name="Model",
    )
    fig_speed.update_layout(height=380, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_speed, use_container_width=True)
    chart_card_end()

with row5_col2:
    chart_card_start("Energy Efficiency Distribution", "Histogram across filtered models")
    fig_hist = px.histogram(df, x="Energy Efficiency", nbins=20, color="Open-Source Label")
    fig_hist.update_layout(height=380, margin=dict(t=10, l=10, r=10, b=10))
    st.plotly_chart(fig_hist, use_container_width=True)
    chart_card_end()

# ----------------------------------------------------------------------
# Data table + download
# ----------------------------------------------------------------------
if show_table:
    st.markdown("### 📋 Filtered Dataset")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_llm_comparison.csv",
        mime="text/csv",
    )

st.caption("Built with Streamlit + Plotly · all charts respond live to the sidebar controls.")