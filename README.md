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
│   │   ├── knn.py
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
- `data/processed/movies.csv`

## 5) Run the App

```
streamlit run src/app/app.py
```
