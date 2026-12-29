import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def summarize_innings(merged: pd.DataFrame) -> dict:
    first_inn = merged[merged["inning"] == 1]["total_runs"]
    return {
        "mean_first_innings": round(float(first_inn.mean()), 2),
        "median_first_innings": round(float(first_inn.median()), 2),
        "std_first_innings": round(float(first_inn.std()), 2),
        "corr_balls_runs": round(float(merged["balls"].corr(merged["total_runs"])), 3),
    }


def plot_score_distribution(merged: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=merged[merged["inning"] == 1], x="total_runs", bins=15, kde=True, ax=ax)
    ax.set_title("First-Innings Score Distribution")
    ax.set_xlabel("Total Runs")
    fig.tight_layout()
    return fig


def plot_venue_averages(merged: pd.DataFrame):
    venue_avg = (
        merged[merged["inning"] == 1]
        .groupby("venue", as_index=False)["total_runs"]
        .mean()
        .sort_values("total_runs", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=venue_avg, x="total_runs", y="venue", ax=ax)
    ax.set_title("Average 1st-Innings Score by Venue")
    ax.set_xlabel("Average Runs")
    fig.tight_layout()
    return fig
