"""Loads MovieLens 100k ratings and item metadata into DataFrames.

u.data: user_id, item_id, rating, timestamp (tab-separated).
u.item: movie id + title + genre flags. Title/genres are kept only for
display purposes (Streamlit / API responses) -- they are not used as
model features in the core build, which stays purely behavior-based
(collaborative filtering on interaction sequences).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config, load_config

RATINGS_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]

GENRE_NAMES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

ITEM_COLUMNS = ["item_id", "title", "release_date", "video_release_date", "imdb_url"] + GENRE_NAMES


def load_ratings(raw_dir: str | Path) -> pd.DataFrame:
    """Load u.data into a DataFrame with columns user_id, item_id, rating, timestamp."""
    path = Path(raw_dir) / "ml-100k" / "u.data"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data.download` first."
        )
    df = pd.read_csv(path, sep="\t", names=RATINGS_COLUMNS, engine="python")
    return df


def load_items(raw_dir: str | Path) -> pd.DataFrame:
    """Load u.item into a DataFrame with item_id, title, and genre flag columns."""
    path = Path(raw_dir) / "ml-100k" / "u.item"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data.download` first."
        )
    df = pd.read_csv(
        path, sep="|", names=ITEM_COLUMNS, encoding="latin-1", engine="python"
    )
    return df


def load_all(config: Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience loader: returns (ratings_df, items_df) using config paths."""
    config = config or load_config()
    raw_dir = config.path(config.data.raw_dir)
    return load_ratings(raw_dir), load_items(raw_dir)


if __name__ == "__main__":
    ratings, items = load_all()
    print(f"ratings: {ratings.shape}, items: {items.shape}")
    print(ratings.head())
    print(items[["item_id", "title"]].head())
