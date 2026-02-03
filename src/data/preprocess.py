from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class SplitData:
    train: pd.DataFrame
    test: pd.DataFrame


def split_by_user(ratings: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> SplitData:
    """
    Per-user split to keep at least one rating in train.
    """
    train_rows = []
    test_rows = []
    rng = np.random.default_rng(random_state)

    for user_id, group in ratings.groupby("user_id"):
        if len(group) <= 1:
            train_rows.append(group)
            continue
        idx = group.index.to_numpy()
        n_test = max(1, int(len(group) * test_size))
        test_idx = rng.choice(idx, size=n_test, replace=False)
        test_rows.append(group.loc[test_idx])
        train_rows.append(group.drop(test_idx))

    train = pd.concat(train_rows).reset_index(drop=True)
    test = pd.concat(test_rows).reset_index(drop=True)
    return SplitData(train=train, test=test)


def build_user_item_matrix(ratings: pd.DataFrame):
    users = ratings["user_id"].unique()
    items = ratings["item_id"].unique()
    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {m: i for i, m in enumerate(items)}

    rows = ratings["user_id"].map(user_to_idx).to_numpy()
    cols = ratings["item_id"].map(item_to_idx).to_numpy()
    data = ratings["rating"].to_numpy()

    return rows, cols, data, user_to_idx, item_to_idx
