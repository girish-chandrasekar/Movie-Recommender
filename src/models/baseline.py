import numpy as np
import pandas as pd


class BaselineModel:
    """Global mean + user/item bias baseline."""

    def __init__(self, reg: float = 10.0):
        self.reg = reg
        self.global_mean = None
        self.user_bias = None
        self.item_bias = None

    def fit(self, ratings: pd.DataFrame):
        self.global_mean = ratings["rating"].mean()

        user_group = ratings.groupby("user_id")["rating"]
        item_group = ratings.groupby("item_id")["rating"]

        user_mean = user_group.mean()
        item_mean = item_group.mean()

        # simple shrinkage
        user_count = user_group.count()
        item_count = item_group.count()

        self.user_bias = (user_mean - self.global_mean) * (user_count / (user_count + self.reg))
        self.item_bias = (item_mean - self.global_mean) * (item_count / (item_count + self.reg))
        return self

    def predict(self, user_ids, item_ids):
        preds = np.full(len(user_ids), self.global_mean, dtype=float)
        for i, (u, m) in enumerate(zip(user_ids, item_ids)):
            if self.user_bias is not None and u in self.user_bias.index:
                preds[i] += self.user_bias.loc[u]
            if self.item_bias is not None and m in self.item_bias.index:
                preds[i] += self.item_bias.loc[m]
        return preds
