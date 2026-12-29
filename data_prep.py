import numpy as np
import pandas as pd


def load_or_generate_data(matches_path="data/matches.csv", deliveries_path="data/deliveries.csv"):
    try:
        matches = pd.read_csv(matches_path)
        deliveries = pd.read_csv(deliveries_path)
        return matches, deliveries, False
    except FileNotFoundError:
        rng = np.random.default_rng(42)
        teams = ["CSK", "MI", "RCB", "KKR", "RR", "SRH"]
        venues = ["Chennai", "Mumbai", "Bengaluru", "Kolkata", "Jaipur", "Hyderabad"]
        n_matches = 120

        matches = pd.DataFrame({
            "match_id": np.arange(1, n_matches + 1),
            "season": rng.integers(2020, 2025, n_matches),
            "venue": rng.choice(venues, n_matches),
            "team1": rng.choice(teams, n_matches),
            "team2": rng.choice(teams, n_matches),
            "toss_winner": rng.choice(teams, n_matches),
        })
        matches = matches[matches["team1"] != matches["team2"]].copy()
        matches["winner"] = np.where(rng.random(len(matches)) > 0.48, matches["toss_winner"], matches["team1"])

        rows = []
        batters = [f"Batter_{i}" for i in range(1, 25)]
        bowlers = [f"Bowler_{i}" for i in range(1, 21)]
        for mid in matches["match_id"]:
            for inning in (1, 2):
                n_balls = int(rng.integers(95, 121))
                runs = rng.choice([0, 1, 1, 2, 4, 6], size=n_balls, p=[0.35, 0.30, 0.10, 0.08, 0.11, 0.06])
                wickets = (rng.random(n_balls) < 0.05).astype(int)
                for b in range(n_balls):
                    rows.append({
                        "match_id": mid,
                        "inning": inning,
                        "over": (b // 6) + 1,
                        "batter": rng.choice(batters),
                        "bowler": rng.choice(bowlers),
                        "batsman_runs": int(runs[b]),
                        "is_wicket": int(wickets[b]),
                    })
        deliveries = pd.DataFrame(rows)
        return matches, deliveries, True


def clean_and_aggregate(matches: pd.DataFrame, deliveries: pd.DataFrame):
    matches = matches.drop_duplicates(subset=["match_id"]).copy()
    deliveries = deliveries.dropna(subset=["match_id", "batter", "bowler"]).copy()

    deliveries["batsman_runs"] = pd.to_numeric(deliveries["batsman_runs"], errors="coerce").fillna(0)
    deliveries["is_wicket"] = pd.to_numeric(deliveries["is_wicket"], errors="coerce").fillna(0)

    batter_stats = (
        deliveries.groupby("batter", as_index=False)
        .agg(runs=("batsman_runs", "sum"), balls=("batsman_runs", "count"))
    )
    runs_arr = batter_stats["runs"].to_numpy(dtype=float)
    balls_arr = np.maximum(batter_stats["balls"].to_numpy(dtype=float), 1.0)
    batter_stats["strike_rate"] = np.round((runs_arr / balls_arr) * 100.0, 2)

    r_min, r_max = runs_arr.min(), runs_arr.max()
    batter_stats["runs_norm"] = 0.0 if r_max == r_min else np.round((runs_arr - r_min) / (r_max - r_min), 3)
    batter_stats["rank"] = batter_stats["runs"].rank(ascending=False, method="min").astype(int)
    batter_stats = batter_stats.sort_values("runs", ascending=False)

    bowler_stats = (
        deliveries.groupby("bowler", as_index=False)
        .agg(wickets=("is_wicket", "sum"), balls=("batsman_runs", "count"), runs_conceded=("batsman_runs", "sum"))
    )
    overs_arr = np.maximum(bowler_stats["balls"].to_numpy(dtype=float) / 6.0, 1.0)
    bowler_stats["economy"] = np.round(bowler_stats["runs_conceded"].to_numpy(dtype=float) / overs_arr, 2)
    bowler_stats = bowler_stats.sort_values("wickets", ascending=False)

    innings_totals = (
        deliveries.groupby(["match_id", "inning"], as_index=False)
        .agg(total_runs=("batsman_runs", "sum"), total_wickets=("is_wicket", "sum"), balls=("batsman_runs", "count"))
    )
    merged = innings_totals.merge(matches, on="match_id", how="left")
    return batter_stats, bowler_stats, merged
