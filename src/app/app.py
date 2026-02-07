from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DIR, RAW_DIR
from src.data.load import load_ratings


TAG_WEIGHT = 0.3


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


@st.cache_resource(show_spinner=False)
def load_tag_model():
    path = PROCESSED_DIR / "tag_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def recommend(
    model,
    user_id,
    ratings,
    movies,
    k=10,
):
    seen = set(ratings[ratings["user_id"] == user_id]["item_id"].tolist())
    candidates = [i for i in ratings["item_id"].unique() if i not in seen]
    user_ids = [user_id] * len(candidates)
    preds = model.predict(user_ids, candidates)
    recs = pd.DataFrame({"item_id": candidates, "score_collab": preds})

    tag_score_series = None
    tag_model = load_tag_model()
    if tag_model is not None:
        item_tag_matrix = tag_model["item_tag_matrix"]
        item_ids = tag_model["item_ids"]
        item_id_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
        user_ratings = ratings[ratings["user_id"] == user_id][["item_id", "rating"]]
        user_ratings = user_ratings[user_ratings["item_id"].isin(item_id_to_idx)]
        if not user_ratings.empty:
            idxs = user_ratings["item_id"].map(item_id_to_idx).to_numpy()
            weights = user_ratings["rating"].to_numpy()
            user_vec = item_tag_matrix[idxs].multiply(weights.reshape(-1, 1)).sum(axis=0)
            user_vec = normalize(np.asarray(user_vec), norm="l2")
            tag_scores = np.asarray(item_tag_matrix @ user_vec.T).ravel()
            tag_score_series = pd.Series(tag_scores, index=item_ids)

    if tag_score_series is not None:
        recs["score_tag"] = recs["item_id"].map(tag_score_series).fillna(0.0)
        collab_min = recs["score_collab"].min()
        collab_max = recs["score_collab"].max()
        if collab_max > collab_min:
            recs["score_collab_norm"] = (recs["score_collab"] - collab_min) / (collab_max - collab_min)
        else:
            recs["score_collab_norm"] = 0.0
        tag_min = recs["score_tag"].min()
        tag_max = recs["score_tag"].max()
        if tag_max > tag_min:
            recs["score_tag_norm"] = (recs["score_tag"] - tag_min) / (tag_max - tag_min)
        else:
            recs["score_tag_norm"] = 0.0

        collab_weight = 1.0 - TAG_WEIGHT
        recs["score"] = (
            collab_weight * recs["score_collab_norm"] + TAG_WEIGHT * recs["score_tag_norm"]
        )
    else:
        recs["score"] = recs["score_collab"]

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
    st.caption("MovieLens demo: baseline + SVD, with tag-hybrid scoring")

    if not PROCESSED_DIR.exists():
        st.warning("Run training first: `python scripts/train.py`")
        return

    ratings, movies = load_data()
    user_ids = sorted(ratings["user_id"].unique())

    model_name = st.selectbox("Model", ["baseline", "svd"], index=1)
    user_id = st.selectbox("User", user_ids)
    k = st.slider("Top K", min_value=5, max_value=20, value=10)
    st.caption(f"Hybrid weights: collaborative={1.0 - TAG_WEIGHT:.2f}, tags={TAG_WEIGHT:.2f}")

    if st.button("Get Recommendations"):
        model = load_model(model_name)
        recs = recommend(model, user_id, ratings, movies, k=k)
        display_cols = ["Title", "Year", "item_id", "score"]
        st.dataframe(recs[display_cols], use_container_width=True)


if __name__ == "__main__":
    main()
