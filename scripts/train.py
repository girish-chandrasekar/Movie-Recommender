import json
from pathlib import Path
import sys
# Ensure project root is on sys.path so top-level `src` package can be imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib

from src.config import RAW_DIR, PROCESSED_DIR, RATINGS_THRESHOLD, RANDOM_STATE
from src.data.load import load_ratings, load_movies
from src.data.preprocess import split_by_user
from src.models.baseline import BaselineModel
from src.models.knn import ItemKNN
from src.models.svd import SVDRecommender
from src.evaluation.evaluate import eval_regression, eval_topk


def main():
    ratings = load_ratings(RAW_DIR)
    movies = load_movies(RAW_DIR)

    split = split_by_user(ratings, test_size=0.2, random_state=RANDOM_STATE)
    train = split.train
    test = split.test

    models = {
        "baseline": BaselineModel(),
        "item_knn": ItemKNN(k=40),
        "svd": SVDRecommender(n_components=50, random_state=RANDOM_STATE),
    }

    results = {}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        model.fit(train)
        reg = eval_regression(model, test)
        precision, recall = eval_topk(model, train, test, k=10, threshold=RATINGS_THRESHOLD)
        results[name] = {"rmse": reg["rmse"], "mae": reg["mae"], "precision@10": precision, "recall@10": recall}
        joblib.dump(model, PROCESSED_DIR / f"{name}.joblib")

    (PROCESSED_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    movies.to_csv(PROCESSED_DIR / "movies.csv", index=False)


if __name__ == "__main__":
    main()
