
import os
import streamlit as st
import pandas as pd

# ----------------------------------
# 1. Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Padel AI Analyzer",
    page_icon="🎾",
    layout="wide"
)

st.title("Padel AI Player Analyzer")
st.caption("Player movement and performance analysis")

# ----------------------------------
# 2. File Paths
# ----------------------------------

STATS_PATH = "outputs/player_statistics/player_statistics.csv"

DISTANCE_PATH = "outputs/player_comparison/distance_comparison.png"
SPEED_PATH = "outputs/player_comparison/speed_comparison.png"
COVERAGE_PATH = "outputs/player_comparison/coverage_comparison.png"

TRAJECTORY_PATH = "outputs/position_analysis/player_trajectories.jpg"
HEATMAP_PATH = "outputs/position_analysis/player_heatmap.jpg"

TOPDOWN_PATH = "outputs/top_down/top_down_visualization.jpg"

# ----------------------------------
# 3. Load Statistics
# ----------------------------------

if not os.path.exists(STATS_PATH):
    st.error("Player statistics not found. Run player_statistics.py first.")
    st.stop()

df = pd.read_csv(STATS_PATH)

if df.empty:
    st.error("No player statistics available.")
    st.stop()

# ----------------------------------
# 4. Overview Metrics
# ----------------------------------

st.header("Match Analysis Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Players Analyzed",
    len(df)
)

col2.metric(
    "Total Distance",
    f"{df['distance_meters'].sum():.2f} m"
)

col3.metric(
    "Highest Average Speed",
    f"{df['average_speed_mps'].max():.2f} m/s"
)

col4.metric(
    "Total Position Records",
    int(df["position_records"].sum())
)

st.divider()

# ----------------------------------
# 5. Player Statistics
# ----------------------------------

st.header("Player Performance Statistics")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

# ----------------------------------
# 6. Player Selection
# ----------------------------------

st.header("Individual Player Analysis")

selected_player = st.selectbox(
    "Select a player",
    df["player"].tolist()
)

player = df[
    df["player"] == selected_player
].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Distance Covered",
    f"{player['distance_meters']:.2f} m"
)

col2.metric(
    "Average Speed",
    f"{player['average_speed_mps']:.2f} m/s"
)

col3.metric(
    "Court Coverage",
    f"{player['court_coverage_percent']:.1f}%"
)

st.divider()

# ----------------------------------
# 7. Player Comparison Charts
# ----------------------------------

st.header("Player Comparison")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    if os.path.exists(DISTANCE_PATH):
        st.subheader("Distance Comparison")
        st.image(DISTANCE_PATH, use_container_width=True)

    if os.path.exists(COVERAGE_PATH):
        st.subheader("Court Coverage Comparison")
        st.image(COVERAGE_PATH, use_container_width=True)

with chart_col2:

    if os.path.exists(SPEED_PATH):
        st.subheader("Average Speed Comparison")
        st.image(SPEED_PATH, use_container_width=True)

# ----------------------------------
# 8. Movement Analysis
# ----------------------------------

st.divider()
st.header("Player Movement Analysis")

tab1, tab2, tab3 = st.tabs([
    "Player Trajectories",
    "Player Heatmap",
    "Top-Down Court"
])

with tab1:

    if os.path.exists(TRAJECTORY_PATH):
        st.image(
            TRAJECTORY_PATH,
            caption="Player movement trajectories",
            use_container_width=True
        )
    else:
        st.warning("Trajectory image not found.")

with tab2:

    if os.path.exists(HEATMAP_PATH):
        st.image(
            HEATMAP_PATH,
            caption="Overall player movement heatmap",
            use_container_width=True
        )
    else:
        st.warning("Heatmap image not found.")

with tab3:

    if os.path.exists(TOPDOWN_PATH):
        st.image(
            TOPDOWN_PATH,
            caption="Top-down player movement visualization",
            use_container_width=True
        )
    else:
        st.warning("Top-down visualization not found.")

# ----------------------------------
# 9. Footer
# ----------------------------------

st.divider()

st.caption(
    "Padel AI Analyzer | Computer Vision Based Player Movement Analysis"
)
