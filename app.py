import streamlit as st
from src.data_prep import clean_and_aggregate, load_or_generate_data
from src.eda import plot_score_distribution, plot_venue_averages, summarize_innings
from src.features_viz import build_player_features, compute_pca_3d, melt_top_batters
from src.inspector import render_backend_inspector
from src.models import cluster_batters, train_score_regressor, train_win_classifier
from src.recommender import ETHICS_NOTES, recommend_similar_batters

st.set_page_config(page_title="IPL Insights", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    [data-testid="stMetric"] {
        background-color: #f8f9fb;
        border: 1px solid #e6e9ef;
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_pipeline():
    matches, deliveries, is_synthetic = load_or_generate_data()
    batter_stats, bowler_stats, merged = clean_and_aggregate(matches, deliveries)
    feat = build_player_features(deliveries)
    return matches, deliveries, is_synthetic, batter_stats, bowler_stats, merged, feat


matches, deliveries, is_synthetic, batter_stats, bowler_stats, merged, feat = load_pipeline()

st.sidebar.title("IPL Insights Controls")
top_n = st.sidebar.slider("Top batters to display", 5, 20, 10)
n_clusters = st.sidebar.slider("Player role clusters (K-Means)", 2, 5, 3)
selected_batter = st.sidebar.selectbox("Select batter for recommender", feat["batter"].tolist())

st.title("IPL Insights — Cricket Analytics & ML Dashboard")
st.caption("Interactive UI first, followed by live backend code inspection for viva.")

if is_synthetic:
    st.info("Demo Mode: Using synthetic IPL sample data. Place Kaggle matches.csv and deliveries.csv in data/ for real records.")

summary = summarize_innings(merged)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Matches Analyzed", int(matches["match_id"].nunique()))
k2.metric("Avg 1st-Innings Score", summary["mean_first_innings"])
k3.metric("Median Score", summary["median_first_innings"])
k4.metric("Balls-Runs Correlation", summary["corr_balls_runs"])

tabs = st.tabs([
    "1. Overview & Rankings",
    "2. EDA & Charts",
    "3. PCA & Plotly 3D",
    "4. ML Models & Clusters",
    "5. Recommender & Ethics",
])

with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Top {top_n} Batters")
        st.dataframe(batter_stats.head(top_n), use_container_width=True, hide_index=True)
    with c2:
        st.subheader(f"Top {top_n} Bowlers")
        st.dataframe(bowler_stats.head(top_n), use_container_width=True, hide_index=True)
    render_backend_inspector(
        clean_and_aggregate,
        "Modules I & II",
        "Member 1",
        "Uses NumPy arrays for strike rates and min-max normalization, then Pandas groupby/rank.",
    )

with tabs[1]:
    c1, c2 = st.columns(2)
    c1.pyplot(plot_score_distribution(merged))
    c2.pyplot(plot_venue_averages(merged))
    render_backend_inspector(
        summarize_innings,
        "Modules III & VIII",
        "Member 2",
        "Computes mean, median, spread, and correlation before plotting distributions.",
    )

with tabs[2]:
    _, fig_3d, var_ratio = compute_pca_3d(feat)
    st.caption(f"PCA Explained Variance Ratio (PC1, PC2, PC3): {list(var_ratio)}")
    st.plotly_chart(fig_3d, use_container_width=True)
    with st.expander("View Melted Feature Table (Module IV)"):
        st.dataframe(melt_top_batters(feat, top_n), use_container_width=True, hide_index=True)
    render_backend_inspector(
        compute_pca_3d,
        "Modules IV & IX",
        "Member 3",
        "Standardizes features, runs 3-component PCA, and plots interactive 3D clusters.",
    )

with tabs[3]:
    _, reg_metrics = train_score_regressor(merged)
    _, clf_metrics = train_win_classifier(merged)
    clustered, sil = cluster_batters(feat, n_clusters=n_clusters)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ridge Test MAE", reg_metrics["test_mae"])
    m2.metric("Ridge CV MAE", reg_metrics["cv_mae"])
    m3.metric("Win Classifier Accuracy", clf_metrics.get("toss_match_accuracy", clf_metrics.get("accuracy", 0.0)))
    m4.metric("K-Means Silhouette", sil)

    st.dataframe(
        clustered[["batter", "runs", "strike_rate", "boundary_pct", "role_cluster"]].head(top_n),
        use_container_width=True,
        hide_index=True,
    )
    render_backend_inspector(
        train_score_regressor,
        "Modules V & VI",
        "Member 4",
        "Splits data into train/test, fits Ridge regression, and checks 3-fold CV MAE.",
    )
    render_backend_inspector(
        cluster_batters,
        "Modules V & VI",
        "Member 4",
        "Groups batters with K-Means and scores separation using silhouette score.",
    )

with tabs[4]:
    st.subheader(f"Players Similar to {selected_batter}")
    st.dataframe(recommend_similar_batters(feat, selected_batter, top_k=5), use_container_width=True, hide_index=True)
    st.divider()
    for title, text in ETHICS_NOTES.items():
        st.markdown(f"**{title}:** {text}")
    render_backend_inspector(
        recommend_similar_batters,
        "Modules VII & X",
        "Member 5",
        "Scales batting features and ranks nearest players using cosine similarity.",
    )
