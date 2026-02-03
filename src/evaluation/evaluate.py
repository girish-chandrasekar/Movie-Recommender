import pandas as pd
from .metrics import rmse, mae, precision_recall_at_k


def eval_regression(model, test: pd.DataFrame):
    preds = model.predict(test["user_id"], test["item_id"])
    y_true = test["rating"].to_numpy()
    return {"rmse": rmse(y_true, preds), "mae": mae(y_true, preds)}


def eval_topk(model, train: pd.DataFrame, test: pd.DataFrame, k: int, threshold: float):
    # candidate items per user = all items not in train
    all_items = train["item_id"].unique()
    rows = []
    for user_id, user_train in train.groupby("user_id"):
        seen = set(user_train["item_id"].tolist())
        candidates = [i for i in all_items if i not in seen]
        if not candidates:
            continue
        user_ids = [user_id] * len(candidates)
        preds = model.predict(user_ids, candidates)
        for item_id, pred in zip(candidates, preds):
            rows.append({"user_id": user_id, "item_id": item_id, "pred": pred})

    pred_df = pd.DataFrame(rows)
    return precision_recall_at_k(test, pred_df, k=k, threshold=threshold)
