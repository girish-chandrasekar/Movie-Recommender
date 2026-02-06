from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DIR, RAW_DIR
from src.data.load import load_ratings


@st.cache_data
def load_data():
    ratings = load_ratings(RAW_DIR)
    movies_path = PROCESSED_DIR / "movies.csv"
    if movies_path.exists():
        movies = pd.read_csv(movies_path)
    else:
        movies = pd.DataFrame(columns=["item_id", "title"])
    return ratings, movies


@st.cache_resource
def load_model(name: str):
    return joblib.load(PROCESSED_DIR / f"{name}.joblib")


def recommend(model, user_id, ratings, movies, k=10):
    seen = set(ratings[ratings["user_id"] == user_id]["item_id"].tolist())
    candidates = [i for i in ratings["item_id"].unique() if i not in seen]
    user_ids = [user_id] * len(candidates)
    preds = model.predict(user_ids, candidates)
    recs = pd.DataFrame({"item_id": candidates, "score": preds})
    recs = recs.sort_values("score", ascending=False).head(k)
    if not movies.empty:
        if "year" not in movies.columns and "title" in movies.columns:
            movies = movies.copy()
            movies["year"] = movies["title"].str.extract(r"\((\d{4})\)$")
            movies["title"] = movies["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True)
        recs = recs.merge(movies, on="item_id", how="left")
        recs = recs.rename(columns={"title": "Title", "year": "Year"})
        recs = recs[["Title", "Year", "item_id", "score"]]
    return recs


def main():
    st.set_page_config(page_title="Movie Recommender", layout="centered")
    st.title("Movie Recommender")
    st.caption("MovieLens 100K demo: baseline, item-KNN, and SVD models")

    if not PROCESSED_DIR.exists():
        st.warning("Run training first: `python scripts/train.py`")
        return

    ratings, movies = load_data()
    user_ids = sorted(ratings["user_id"].unique())

    model_name = st.selectbox("Model", ["baseline", "item_knn", "svd"], index=2)
    user_id = st.selectbox("User", user_ids)
    k = st.slider("Top K", min_value=5, max_value=20, value=10)

    if st.button("Get Recommendations"):
        model = load_model(model_name)
        recs = recommend(model, user_id, ratings, movies, k=k)
        st.dataframe(recs, use_container_width=True)


if __name__ == "__main__":
    main()
