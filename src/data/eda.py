"""Exploratory data analysis for MovieLens 100k.

Prints summary stats that drive downstream design decisions -- most
importantly whether users have enough interactions for the GRU to have
signal. Saves an interactions-per-user histogram to plots/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config, load_config
from src.data.load import load_all


def summarize(ratings: pd.DataFrame, items: pd.DataFrame, config: Config) -> dict:
    n_users = ratings["user_id"].nunique()
    n_items = ratings["item_id"].nunique()
    n_interactions = len(ratings)
    sparsity = 1.0 - n_interactions / (n_users * n_items)

    per_user = ratings.groupby("user_id").size()
    min_int = config.data.min_interactions_per_user
    n_cold_start = int((per_user < min_int).sum())

    summary = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_interactions": int(n_interactions),
        "sparsity": round(float(sparsity), 6),
        "rating_distribution": ratings["rating"].value_counts().sort_index().to_dict(),
        "interactions_per_user": {
            "min": int(per_user.min()),
            "max": int(per_user.max()),
            "mean": round(float(per_user.mean()), 2),
            "median": float(per_user.median()),
        },
        "n_users_below_min_interactions": n_cold_start,
        "min_interactions_threshold": min_int,
    }
    return summary


def plot_interactions_per_user(ratings: pd.DataFrame, out_path: Path) -> None:
    per_user = ratings.groupby("user_id").size()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(per_user, bins=40, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Interactions per user")
    ax.set_ylabel("Number of users")
    ax.set_title("MovieLens 100k: Interactions-per-user distribution")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[eda] Saved histogram to {out_path}")


def main(config: Config | None = None) -> dict:
    config = config or load_config()
    ratings, items = load_all(config)
    summary = summarize(ratings, items, config)

    print("[eda] Dataset summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    plot_interactions_per_user(
        ratings, config.path("plots") / "interactions_per_user.png"
    )
    return summary


if __name__ == "__main__":
    main()
