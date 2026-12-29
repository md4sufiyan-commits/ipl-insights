import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def build_player_features(deliveries: pd.DataFrame) -> pd.DataFrame:
    df = deliveries.copy()
    df["is_four"] = (df["batsman_runs"] == 4).astype(int)
    df["is_six"] = (df["batsman_runs"] == 6).astype(int)

    feat = (
        df.groupby("batter", as_index=False)
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
        )
    )
    feat["boundary_pct"] = np_round_series(((feat["fours"] * 4 + feat["sixes"] * 6) / feat["balls"].clip(lower=1)) * 100)
    feat["strike_rate"] = np_round_series((feat["runs"] / feat["balls"].clip(lower=1)) * 100)
    return feat


def np_round_series(s: pd.Series, decimals: int = 2) -> pd.Series:
    return s.round(decimals)


def melt_top_batters(feat: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    top = feat.sort_values("runs", ascending=False).head(top_n)
    return top.melt(id_vars="batter", value_vars=["runs", "fours", "sixes"], var_name="metric", value_name="value")


def compute_pca_3d(feat: pd.DataFrame):
    cols = ["runs", "balls", "fours", "sixes", "boundary_pct", "strike_rate"]
    scaled = StandardScaler().fit_transform(feat[cols].fillna(0))
    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(scaled)

    out = feat[["batter", "runs", "strike_rate"]].copy()
    out["pc1"], out["pc2"], out["pc3"] = coords[:, 0], coords[:, 1], coords[:, 2]
    fig = px.scatter_3d(out, x="pc1", y="pc2", z="pc3", hover_name="batter", color="runs", title="3D PCA of Batter Profiles")
    return out, fig, pca.explained_variance_ratio_.round(3)
