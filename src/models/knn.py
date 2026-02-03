import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ItemKNN:
    def __init__(self, k: int = 30):
        self.k = k
        self.user_to_idx = None
        self.item_to_idx = None
        self.idx_to_item = None
        self.ratings_matrix = None
        self.similarity = None

    def fit(self, ratings: pd.DataFrame):
        users = ratings["user_id"].unique()
        items = ratings["item_id"].unique()
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {m: i for i, m in enumerate(items)}
        self.idx_to_item = {i: m for m, i in self.item_to_idx.items()}

        rows = ratings["user_id"].map(self.user_to_idx).to_numpy()
        cols = ratings["item_id"].map(self.item_to_idx).to_numpy()
        data = ratings["rating"].to_numpy()

        self.ratings_matrix = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
        # item-item cosine
        self.similarity = cosine_similarity(self.ratings_matrix.T)
        return self

    def predict(self, user_ids, item_ids):
        preds = np.zeros(len(user_ids), dtype=float)
        for i, (u, m) in enumerate(zip(user_ids, item_ids)):
            if u not in self.user_to_idx or m not in self.item_to_idx:
                preds[i] = np.nan
                continue
            uidx = self.user_to_idx[u]
            midx = self.item_to_idx[m]
            sims = self.similarity[midx]
            # top k similar items excluding the item itself
            top_idx = np.argsort(sims)[::-1]
            top_idx = top_idx[top_idx != midx][: self.k]
            user_ratings = self.ratings_matrix[uidx, top_idx].toarray().ravel()
            sim_scores = sims[top_idx]

            mask = user_ratings > 0
            if not mask.any():
                preds[i] = np.nan
                continue
            preds[i] = np.dot(user_ratings[mask], sim_scores[mask]) / np.sum(sim_scores[mask])
        return preds
