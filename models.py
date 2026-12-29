import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


def train_score_regressor(merged: pd.DataFrame):
    inn1 = merged[merged["inning"] == 1].copy()
    X = inn1[["balls", "total_wickets"]].fillna(0)
    y = inn1["total_runs"].fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = Ridge(alpha=1.0).fit(X_train, y_train)
    preds = model.predict(X_test)
    cv_mae = -cross_val_score(model, X, y, cv=3, scoring="neg_mean_absolute_error").mean()
    return model, {
        "test_mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "cv_mae": round(float(cv_mae), 2),
    }


def train_win_classifier(merged: pd.DataFrame):
    df = merged[merged["inning"] == 1].dropna(subset=["winner", "toss_winner"]).copy()
    df["toss_won_match"] = (df["winner"] == df["toss_winner"]).astype(int)
    X = df[["total_runs", "total_wickets"]].fillna(0)
    y = df["toss_won_match"]

    if y.nunique() < 2 or len(df) < 10:
        return None, {"accuracy": 0.0}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = LogisticRegression(max_iter=500).fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    return clf, {"toss_match_accuracy": round(float(acc), 3)}


def cluster_batters(feat: pd.DataFrame, n_clusters: int = 3):
    cols = ["runs", "strike_rate", "boundary_pct"]
    scaled = StandardScaler().fit_transform(feat[cols].fillna(0))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(scaled)
    out = feat.copy()
    out["role_cluster"] = labels
    score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else 0.0
    return out, round(float(score), 3)
