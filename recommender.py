import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def recommend_similar_batters(feat: pd.DataFrame, target_batter: str, top_k: int = 5) -> pd.DataFrame:
    cols = ["runs", "strike_rate", "boundary_pct", "fours", "sixes"]
    scaler = StandardScaler()
    matrix = scaler.fit_transform(feat[cols].fillna(0))
    sim = cosine_similarity(matrix)

    idx_list = feat.index[feat["batter"] == target_batter].tolist()
    if not idx_list:
        return pd.DataFrame()
    pos = feat.index.get_loc(idx_list[0])

    scores = list(enumerate(sim[pos]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    rec_positions = [i for i, _ in scores if i != pos][:top_k]
    rec_scores = [round(float(s), 3) for i, s in scores if i != pos][:top_k]

    recs = feat.iloc[rec_positions][["batter", "runs", "strike_rate", "boundary_pct"]].copy()
    recs["similarity"] = rec_scores
    return recs


ETHICS_NOTES = {
    "Data Ownership": "Uses publicly available match/ball-by-ball records; credit dataset source and avoid scraping restricted portals.",
    "Five Cs (Consent, Clarity, Consistency, Control, Consequences)": "Document missing values, small-sample bias in debut players, and reproducible random seeds.",
    "Responsible Use": "Educational analytics only—no betting tips, odds generation, or gambling links.",
}
