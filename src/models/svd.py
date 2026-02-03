import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class SVDRecommender:
    def __init__(self, n_components: int = 50, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.user_to_idx = None
        self.item_to_idx = None
        self.U = None
        self.S = None
        self.Vt = None

    def fit(self, ratings: pd.DataFrame):
        users = ratings["user_id"].unique()
        items = ratings["item_id"].unique()
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {m: i for i, m in enumerate(items)}

        rows = ratings["user_id"].map(self.user_to_idx).to_numpy()
        cols = ratings["item_id"].map(self.item_to_idx).to_numpy()
        data = ratings["rating"].to_numpy()

        mat = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
        svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        self.U = svd.fit_transform(mat)
        self.S = svd.singular_values_
        self.Vt = svd.components_
        return self

    def predict(self, user_ids, item_ids):
        preds = np.zeros(len(user_ids), dtype=float)
        for i, (u, m) in enumerate(zip(user_ids, item_ids)):
            if u not in self.user_to_idx or m not in self.item_to_idx:
                preds[i] = np.nan
                continue
            uidx = self.user_to_idx[u]
            midx = self.item_to_idx[m]
            preds[i] = np.dot(self.U[uidx] * self.S, self.Vt[:, midx])
        return preds
