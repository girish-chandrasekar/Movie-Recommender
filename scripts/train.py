import json
from pathlib import Path
import sys
# Ensure project root is on sys.path so top-level `src` package can be imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
from tqdm import tqdm

from src.config import RAW_DIR, PROCESSED_DIR, RATINGS_THRESHOLD, RANDOM_STATE
from src.data.load import load_ratings, load_movies, load_tags
from src.data.preprocess import split_by_user
from src.models.baseline import BaselineModel
from src.models.svd import SVDRecommender
from src.evaluation.evaluate import eval_regression, eval_topk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Tuning parameters (edit these values to experiment)
BASELINE_REG = 10.0

SVD_N_FACTORS = 50
SVD_N_EPOCHS = 20
SVD_LR_ALL = 0.005
SVD_REG_ALL = 0.02

TOPK_K = 10
TOPK_USER_SAMPLE = 1000  # None = all test users
TOPK_CANDIDATE_SAMPLE = 1000  # None = all unseen items

TAG_MIN_DF = 2
TAG_MAX_FEATURES = 20000


def main():
    ratings = load_ratings(RAW_DIR)
    movies = load_movies(RAW_DIR)
    if "title" in movies.columns:
        movies = movies.copy()
        movies["year"] = movies["title"].str.extract(r"\((\d{4})\)$")
        movies["title"] = movies["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True)

    split = split_by_user(ratings, test_size=0.2, random_state=RANDOM_STATE)
    train = split.train
    test = split.test

    models = {
        "baseline": BaselineModel(reg=BASELINE_REG),
        "svd": SVDRecommender(
            n_factors=SVD_N_FACTORS,
            n_epochs=SVD_N_EPOCHS,
            lr_all=SVD_LR_ALL,
            reg_all=SVD_REG_ALL,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    tags = load_tags(RAW_DIR)
    if tags is not None and not tags.empty:
        tag_df = tags[["item_id", "tag"]].dropna()
        tag_df["tag"] = tag_df["tag"].astype(str).str.lower().str.strip()
        tag_df = tag_df[tag_df["tag"] != ""]
        if not tag_df.empty:
            docs = tag_df.groupby("item_id")["tag"].apply(lambda s: " ".join(s))
            item_ids = docs.index.to_numpy()
            vectorizer = TfidfVectorizer(min_df=TAG_MIN_DF, max_features=TAG_MAX_FEATURES)
            item_tag_matrix = vectorizer.fit_transform(docs.values)
            item_tag_matrix = normalize(item_tag_matrix, norm="l2", axis=1)
            tag_model = {
                "vectorizer": vectorizer,
                "item_tag_matrix": item_tag_matrix,
                "item_ids": item_ids,
            }
            joblib.dump(tag_model, PROCESSED_DIR / "tag_model.joblib")

    with tqdm(total=len(models), desc="Training models", unit="model") as pbar:
        for name, model in models.items():
            pbar.set_description(f"Training {name}")
            model.fit(train)
            reg = eval_regression(model, test)
            precision, recall = eval_topk(
                model,
                train,
                test,
                k=TOPK_K,
                threshold=RATINGS_THRESHOLD,
                user_sample_size=TOPK_USER_SAMPLE,
                candidate_sample_size=TOPK_CANDIDATE_SAMPLE,
                random_state=RANDOM_STATE,
            )
            results[name] = {
                "rmse": reg["rmse"],
                "mae": reg["mae"],
                f"precision@{TOPK_K}": precision,
                f"recall@{TOPK_K}": recall,
            }
            joblib.dump(model, PROCESSED_DIR / f"{name}.joblib")
            pbar.update(1)

    (PROCESSED_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    movies.to_csv(PROCESSED_DIR / "movies.csv", index=False)


if __name__ == "__main__":
    main()
