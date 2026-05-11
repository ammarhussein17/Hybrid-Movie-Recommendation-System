# CineMatch — Hybrid Movie Recommendation System

CineMatch is a hybrid movie recommendation system that combines Content-Based Filtering and Collaborative Filtering to recommend movies based on user preferences.

## Project Features

- Load and clean MovieLens-style data.
- Build Content-Based recommendations using TF-IDF and cosine similarity.
- Build Collaborative Filtering recommendations using SVD matrix factorization.
- Combine both models using a weighted hybrid score.
- Evaluate models using RMSE, MAE, Precision, Recall, and F1-Score.
- Run an interactive Streamlit interface.

## Folder Structure

```text
project/
│-- app.py
│-- README.md
│-- requirements.txt
└-- data/
    │-- ratings.csv
    │-- movies.csv
    └-- tags.csv        optional
```

The app also supports the original MovieLens 100K format:

```text
project/
└-- data/
    │-- u.data
    └-- u.item
```

## Dataset Files

For CSV format, the required columns are:

### ratings.csv

```text
userId, movieId, rating
```

### movies.csv

```text
movieId, title, genres
```

### tags.csv optional

```text
userId, movieId, tag
```

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the App

Start the Streamlit application:

```bash
streamlit run app.py
```

## How the Hybrid Model Works

The final score is calculated using weighted averaging:

```text
Hybrid Score = alpha * Collaborative Score + (1 - alpha) * Content-Based Score
```

- alpha = 0 means Content-Based only.
- alpha = 1 means Collaborative Filtering only.
- alpha = 0.6 gives more weight to Collaborative Filtering.

## Evaluation

The app evaluates:

- Collaborative Filtering using SVD
- Content-Based Filtering using TF-IDF
- Hybrid Model using weighted averaging

Metrics used:

- RMSE
- MAE
- Precision
- Recall
- F1-Score

## Notes

If Streamlit cannot find the dataset, make sure the files are placed inside the `data` folder or directly next to `app.py`.
