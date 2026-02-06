import numpy as np
import pandas as pd
from surprise import Dataset, KNNBasic, Reader


class ItemKNN:
    """
    Item-item KNN using Surprise's KNNBasic.

    Tuning parameters (adjust in scripts/train.py):
    - k: number of nearest neighbors
    - min_support: minimum common items for similarity
    - sim_options: similarity config (e.g., {'name': 'cosine', 'user_based': False})
    """

    def __init__(
        self,
        k: int = 40,
        min_support: int = 1,
        sim_options: dict | None = None,
    ):
        self.k = k
        self.min_support = min_support
        self.sim_options = sim_options or {"name": "cosine", "user_based": False}
        self._algo = None
        self._trainset = None

    def fit(self, ratings: pd.DataFrame):
        ratings = ratings.copy()
        ratings["user_id"] = ratings["user_id"].astype(str)
        ratings["item_id"] = ratings["item_id"].astype(str)
        rating_min = float(ratings["rating"].min())
        rating_max = float(ratings["rating"].max())
        reader = Reader(rating_scale=(rating_min, rating_max))
        data = Dataset.load_from_df(
            ratings[["user_id", "item_id", "rating"]],
            reader,
        )
        self._trainset = data.build_full_trainset()
        self._algo = KNNBasic(
            k=self.k,
            min_support=self.min_support,
            sim_options=self.sim_options,
        )
        self._algo.fit(self._trainset)
        return self

    def predict(self, user_ids, item_ids):
        preds = np.zeros(len(user_ids), dtype=float)
        if self._trainset is None or self._algo is None:
            raise ValueError("Model not fitted. Call fit() before predict().")

        raw_users = self._trainset._raw2inner_id_users
        raw_items = self._trainset._raw2inner_id_items

        for i, (u, m) in enumerate(zip(user_ids, item_ids)):
            u_raw = str(u)
            m_raw = str(m)
            if u_raw not in raw_users or m_raw not in raw_items:
                preds[i] = np.nan
                continue
            preds[i] = self._algo.predict(u_raw, m_raw).est
        return preds
