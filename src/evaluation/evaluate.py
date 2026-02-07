import numpy as np
import pandas as pd
from .metrics import rmse, mae, precision_recall_at_k


def eval_regression(model, test: pd.DataFrame):
    preds = model.predict(test["user_id"], test["item_id"])
    y_true = test["rating"].to_numpy()
    return {"rmse": rmse(y_true, preds), "mae": mae(y_true, preds)}


def eval_topk(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int,
    threshold: float,
    user_sample_size: int | None = None,
    candidate_sample_size: int | None = None,
    random_state: int = 42,
):
    """
    Approximate Top-K by sampling users and candidate items.
    - user_sample_size: evaluate on a subset of users (None = all users in test)
    - candidate_sample_size: sample unseen items per user (None = all unseen items)
    """
    rng = np.random.default_rng(random_state)
    all_items = train["item_id"].unique()
    rows = []

    test_users = test["user_id"].unique()
    if user_sample_size is not None and user_sample_size < len(test_users):
        test_users = rng.choice(test_users, size=user_sample_size, replace=False)

    train_groups = train.groupby("user_id")
    for user_id in test_users:
        if user_id not in train_groups.groups:
            continue
        user_train = train_groups.get_group(user_id)
        seen = set(user_train["item_id"].tolist())
        candidates = [i for i in all_items if i not in seen]
        if not candidates:
            continue
        if candidate_sample_size is not None and candidate_sample_size < len(candidates):
            candidates = rng.choice(candidates, size=candidate_sample_size, replace=False)
        user_ids = [user_id] * len(candidates)
        preds = model.predict(user_ids, candidates)
        for item_id, pred in zip(candidates, preds):
            rows.append({"user_id": user_id, "item_id": item_id, "pred": pred})

    pred_df = pd.DataFrame(rows)
    return precision_recall_at_k(test, pred_df, k=k, threshold=threshold)
