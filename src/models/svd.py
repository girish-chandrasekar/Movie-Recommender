import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD


class SVDRecommender:
    """
    Regularized matrix factorization using Surprise's SVD.

    Tuning parameters (adjust in scripts/train.py):
    - n_factors: latent dimensions
    - n_epochs: training epochs
    - lr_all: learning rate
    - reg_all: regularization strength
    """

    def __init__(
        self,
        n_factors: int = 50,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.random_state = random_state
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
        self._algo = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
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
