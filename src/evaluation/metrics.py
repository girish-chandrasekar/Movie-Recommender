import numpy as np
import pandas as pd


def rmse(y_true, y_pred):
    mask = ~np.isnan(y_pred)
    return np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))


def mae(y_true, y_pred):
    mask = ~np.isnan(y_pred)
    return np.mean(np.abs(y_true[mask] - y_pred[mask]))


def precision_recall_at_k(test: pd.DataFrame, predictions: pd.DataFrame, k: int, threshold: float):
    """
    test: columns user_id, item_id, rating
    predictions: columns user_id, item_id, pred
    """
    precisions = []
    recalls = []

    for user_id, user_test in test.groupby("user_id"):
        user_preds = predictions[predictions["user_id"] == user_id]
        if user_preds.empty:
            continue
        top_k = user_preds.sort_values("pred", ascending=False).head(k)
        relevant = user_test[user_test["rating"] >= threshold]
        if len(relevant) == 0:
            continue
        hit_count = top_k["item_id"].isin(relevant["item_id"]).sum()
        precisions.append(hit_count / k)
        recalls.append(hit_count / len(relevant))

    if not precisions:
        return 0.0, 0.0
    return float(np.mean(precisions)), float(np.mean(recalls))
