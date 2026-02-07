# Movie Recommender (MovieLens 100K)

End-to-end DS/ML project: data loading, EDA, multiple recommender models, evaluation, and a Streamlit demo app.

## 1) Project Structure

```
.
├── data/
│   ├── raw/            # put MovieLens files here
│   └── processed/      # auto-generated models/metrics
├── notebooks/
├── scripts/
│   └── train.py
├── src/
│   ├── app/
│   │   └── app.py
│   ├── data/
│   │   ├── load.py
│   │   └── preprocess.py
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   └── metrics.py
│   ├── models/
│   │   ├── baseline.py
│   │   └── svd.py
│   └── config.py
├── requirements.txt
└── README.md
```

## 2) Place Data

Put MovieLens files into `data/raw/`.

Supported file names:
- `ratings.csv` (columns: user_id, item_id, rating[, timestamp])
- `movies.csv` (columns: item_id, title)
- Original MovieLens 100K files: `u.data`, `u.item`, `u.user`

## 3) Install Dependencies

```
pip install -r requirements.txt
```

## 4) Train + Evaluate

```
python scripts/train.py
```

This writes:
- `data/processed/*.joblib` (models)
- `data/processed/metrics.json`
- `data/processed/movies.csv` (includes `item_id`, `title`, `year`)

Note: Movie titles are normalized by removing the trailing `(YYYY)` and writing the year to a separate `year` column.
Top-K metrics are computed using user and candidate sampling for scalability on large datasets.

### Tuning Parameters

Edit model tuning parameters in `/Users/girish/Projects/movie-recommender-ml/scripts/train.py`:
- Baseline: `BASELINE_REG`
- SVD: `SVD_N_FACTORS`, `SVD_N_EPOCHS`, `SVD_LR_ALL`, `SVD_REG_ALL`
- Top-K eval sampling: `TOPK_K`, `TOPK_USER_SAMPLE`, `TOPK_CANDIDATE_SAMPLE`

## 5) Run the App

```
streamlit run src/app/app.py
```

### Hybrid Tags + Collaborative

If `tags.csv` is present, the app blends collaborative scores with a TF-IDF tag profile.
The tag model is built during training and stored in `data/processed/tag_model.joblib`.
Adjust the hybrid weight in `/Users/girish/Projects/movie-recommender-ml/src/app/app.py` (`TAG_WEIGHT`).
No external APIs are required to run the app.
