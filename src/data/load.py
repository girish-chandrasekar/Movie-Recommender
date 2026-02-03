from __future__ import annotations

from pathlib import Path
import pandas as pd


def _first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None


def load_ratings(raw_dir: Path) -> pd.DataFrame:
    """
    Returns columns: user_id, item_id, rating, timestamp (if available)
    Supports MovieLens 100K original files or common CSV exports.
    """
    candidates = [
        raw_dir / "ratings.csv",
        raw_dir / "u.data",
        raw_dir / "ratings.dat",
    ]
    path = _first_existing(candidates)
    if path is None:
        raise FileNotFoundError(
            "Ratings file not found. Expected ratings.csv or u.data in data/raw"
        )

    if path.name == "u.data":
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["user_id", "item_id", "rating", "timestamp"],
        )
        return df

    if path.name == "ratings.dat":
        df = pd.read_csv(
            path,
            sep="::",
            engine="python",
            header=None,
            names=["user_id", "item_id", "rating", "timestamp"],
        )
        return df

    df = pd.read_csv(path)
    # normalize column names
    col_map = {
        "userId": "user_id",
        "movieId": "item_id",
        "rating": "rating",
        "timestamp": "timestamp",
        "user_id": "user_id",
        "item_id": "item_id",
    }
    df = df.rename(columns=col_map)
    required = {"user_id", "item_id", "rating"}
    if not required.issubset(df.columns):
        raise ValueError("ratings.csv must include user_id, item_id, rating")
    return df[[c for c in ["user_id", "item_id", "rating", "timestamp"] if c in df.columns]]


def load_movies(raw_dir: Path) -> pd.DataFrame:
    """
    Returns columns: item_id, title
    """
    candidates = [
        raw_dir / "movies.csv",
        raw_dir / "u.item",
        raw_dir / "movies.dat",
    ]
    path = _first_existing(candidates)
    if path is None:
        raise FileNotFoundError(
            "Movies file not found. Expected movies.csv or u.item in data/raw"
        )

    if path.name == "u.item":
        df = pd.read_csv(
            path,
            sep="|",
            header=None,
            encoding="latin-1",
            names=[
                "item_id",
                "title",
                "release_date",
                "video_release_date",
                "imdb_url",
            ],
        )
        return df[["item_id", "title"]]

    if path.name == "movies.dat":
        df = pd.read_csv(
            path,
            sep="::",
            engine="python",
            header=None,
            names=["item_id", "title", "genres"],
        )
        return df[["item_id", "title"]]

    df = pd.read_csv(path)
    col_map = {"movieId": "item_id", "title": "title", "item_id": "item_id"}
    df = df.rename(columns=col_map)
    if not {"item_id", "title"}.issubset(df.columns):
        raise ValueError("movies.csv must include item_id and title")
    return df[["item_id", "title"]]


def load_links(raw_dir: Path) -> pd.DataFrame | None:
    path = raw_dir / "links.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    col_map = {"movieId": "item_id", "imdbId": "imdb_id", "tmdbId": "tmdb_id"}
    df = df.rename(columns=col_map)
    return df


def load_tags(raw_dir: Path) -> pd.DataFrame | None:
    path = raw_dir / "tags.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    col_map = {"userId": "user_id", "movieId": "item_id", "timestamp": "timestamp"}
    df = df.rename(columns=col_map)
    return df


def load_users(raw_dir: Path) -> pd.DataFrame | None:
    candidates = [raw_dir / "users.csv", raw_dir / "u.user", raw_dir / "users.dat"]
    path = _first_existing(candidates)
    if path is None:
        return None

    if path.name == "u.user":
        df = pd.read_csv(
            path,
            sep="|",
            header=None,
            names=["user_id", "age", "gender", "occupation", "zip_code"],
        )
        return df

    if path.name == "users.dat":
        df = pd.read_csv(
            path,
            sep="::",
            engine="python",
            header=None,
            names=["user_id", "gender", "age", "occupation", "zip_code"],
        )
        return df

    df = pd.read_csv(path)
    col_map = {"userId": "user_id", "user_id": "user_id"}
    df = df.rename(columns=col_map)
    return df
