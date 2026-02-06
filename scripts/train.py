import json
from pathlib import Path
import sys
# Ensure project root is on sys.path so top-level `src` package can be imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
from tqdm import tqdm

from src.config import RAW_DIR, PROCESSED_DIR, RATINGS_THRESHOLD, RANDOM_STATE
from src.data.load import load_ratings, load_movies
from src.data.preprocess import split_by_user
from src.models.baseline import BaselineModel
from src.models.knn import ItemKNN
from src.models.svd import SVDRecommender
from src.evaluation.evaluate import eval_regression, eval_topk

# Tuning parameters (edit these values to experiment)
BASELINE_REG = 10.0

KNN_K = 40
KNN_MIN_SUPPORT = 1
KNN_SIM_NAME = "cosine"
KNN_USER_BASED = False  # False = item-item, True = user-user

SVD_N_FACTORS = 50
SVD_N_EPOCHS = 20
SVD_LR_ALL = 0.005
SVD_REG_ALL = 0.02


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
        "item_knn": ItemKNN(
            k=KNN_K,
            min_support=KNN_MIN_SUPPORT,
            sim_options={"name": KNN_SIM_NAME, "user_based": KNN_USER_BASED},
        ),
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

    with tqdm(total=len(models), desc="Training models", unit="model") as pbar:
        for name, model in models.items():
            pbar.set_description(f"Training {name}")
            model.fit(train)
            reg = eval_regression(model, test)
            precision, recall = eval_topk(model, train, test, k=10, threshold=RATINGS_THRESHOLD)
            results[name] = {
                "rmse": reg["rmse"],
                "mae": reg["mae"],
                "precision@10": precision,
                "recall@10": recall,
            }
            joblib.dump(model, PROCESSED_DIR / f"{name}.joblib")
            pbar.update(1)

    (PROCESSED_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    movies.to_csv(PROCESSED_DIR / "movies.csv", index=False)


if __name__ == "__main__":
    main()
