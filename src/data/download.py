"""Fetches the MovieLens 100k dataset into data/raw/.

If the network isn't reachable from the build environment, prints clear
manual-placement instructions and exits gracefully instead of crashing
the rest of the pipeline.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import requests

from src.config import Config, load_config

ML_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
REQUIRED_FILES = ["u.data", "u.item", "u.user", "u.genre"]


def _already_downloaded(raw_dir: Path) -> bool:
    ml_dir = raw_dir / "ml-100k"
    return ml_dir.exists() and all((ml_dir / f).exists() for f in REQUIRED_FILES)


def download_movielens_100k(raw_dir: str | Path) -> Path:
    """Download and unzip MovieLens 100k into raw_dir/ml-100k.

    Returns the path to the ml-100k directory. Idempotent: skips the
    download if the required files are already present.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ml_dir = raw_dir / "ml-100k"

    if _already_downloaded(raw_dir):
        print(f"[download] MovieLens 100k already present at {ml_dir}")
        return ml_dir

    print(f"[download] Fetching MovieLens 100k from {ML_100K_URL} ...")
    try:
        resp = requests.get(ML_100K_URL, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(
            "[download] ERROR: could not fetch MovieLens 100k over the network "
            f"({e}).\n"
            "To proceed manually:\n"
            f"  1. Download {ML_100K_URL}\n"
            f"  2. Unzip it so that files land at {ml_dir}/u.data, "
            f"{ml_dir}/u.item, etc.\n"
            "  3. Re-run this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(raw_dir)

    if not _already_downloaded(raw_dir):
        print(
            f"[download] ERROR: extraction completed but required files are "
            f"missing under {ml_dir}. Please check the archive contents.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[download] MovieLens 100k ready at {ml_dir}")
    return ml_dir


def main(config: Config | None = None) -> None:
    config = config or load_config()
    download_movielens_100k(config.path(config.data.raw_dir))


if __name__ == "__main__":
    main()
