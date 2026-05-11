"""
🎬 CineMatch — Hybrid Movie Recommendation System
Run: streamlit run app.py

Folder structure:
project/
│-- app.py
│-- requirements.txt
└-- data/
    │-- ratings.csv
    │-- movies.csv
    └-- tags.csv        optional

Also supports MovieLens 100K original files:
└-- data/
    │-- u.data
    └-- u.item
"""

from pathlib import Path
import warnings
from math import sqrt

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# =========================
# 1) PATHS
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def first_existing(*paths):
    for p in paths:
        if p.exists():
            return p
    return paths[0]


RATINGS_CSV = first_existing(
    DATA_DIR / "ratings.csv",
    BASE_DIR / "ratings.csv",
    DATA_DIR / "ratings_clean.csv",
)

MOVIES_CSV = first_existing(
    DATA_DIR / "movies.csv",
    BASE_DIR / "movies.csv",
    DATA_DIR / "movies_clean.csv",
)

TAGS_CSV = first_existing(
    DATA_DIR / "tags.csv",
    BASE_DIR / "tags.csv",
)

U_DATA = first_existing(
    DATA_DIR / "u.data",
    BASE_DIR / "u.data",
)

U_ITEM = first_existing(
    DATA_DIR / "u.item",
    BASE_DIR / "u.item",
)


# =========================
# 2) PAGE CONFIG
# =========================
st.set_page_config(
    page_title="CineMatch — Hybrid Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.stApp { background: linear-gradient(135deg, #0f0c29 0%, #302b63 55%, #24243e 100%); color: #f8fafc; }
section[data-testid="stSidebar"] { background: rgba(10,8,30,0.97) !important; }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
.big-title { font-size: 3rem; font-weight: 900; background: linear-gradient(135deg,#a78bfa,#ec4899,#f59e0b); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.sub-title { color:#cbd5e1; margin-bottom: 1.5rem; }
.metric-card { background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.1); border-radius:16px; padding:18px; text-align:center; }
.metric-val { font-size:1.55rem; font-weight:800; color:#c4b5fd; }
.metric-lbl { font-size:.75rem; color:#94a3b8; text-transform:uppercase; letter-spacing:.08em; }
.movie-card { background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.10); border-radius:18px; padding:20px; margin-bottom:16px; }
.movie-card:hover { transform: translateY(-3px); box-shadow: 0 18px 45px rgba(0,0,0,.35); }
.card-title { font-size:1.05rem; font-weight:800; color:#f8fafc; margin-bottom:8px; }
.genre-pill { display:inline-block; background:rgba(139,92,246,.22); border:1px solid rgba(139,92,246,.38); color:#ddd6fe; border-radius:999px; padding:3px 10px; font-size:.72rem; margin:2px 3px 2px 0; }
.score-bar-bg { background:rgba(255,255,255,.10); border-radius:999px; height:8px; margin-top:10px; }
.score-bar-fill { height:8px; border-radius:999px; background:linear-gradient(90deg,#8b5cf6,#ec4899); }
.small-note { color:#94a3b8; font-size:.85rem; }
.stButton > button { background:linear-gradient(135deg,#7c3aed,#db2777) !important; color:white !important; border:none !important; border-radius:12px !important; padding:.65rem 1.2rem !important; font-weight:800 !important; width:100% !important; }
</style>
""",
    unsafe_allow_html=True,
)


# =========================
# 3) DATA LOADING
# =========================
def _make_content_features(movies: pd.DataFrame, tags: pd.DataFrame | None = None) -> pd.DataFrame:
    movies = movies.copy()

    movies["title"] = movies["title"].fillna("Unknown Title").astype(str)
    movies["genres"] = movies["genres"].fillna("(no genres listed)").astype(str)

    if tags is not None and len(tags) > 0 and {"movieId", "tag"}.issubset(tags.columns):
        tags = tags.dropna(subset=["tag"]).copy()
        tags["tag"] = tags["tag"].astype(str).str.lower().str.strip()
        tags_agg = (
            tags.groupby("movieId")["tag"]
            .apply(lambda x: " ".join(x))
            .reset_index()
            .rename(columns={"tag": "all_tags"})
        )
        movies = movies.merge(tags_agg, on="movieId", how="left")
    else:
        movies["all_tags"] = ""

    movies["all_tags"] = movies["all_tags"].fillna("")

    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)")[0]
    movies["year"] = pd.to_numeric(movies["year"], errors="coerce")
    median_year = movies["year"].median()
    movies["year"] = movies["year"].fillna(median_year if not np.isnan(median_year) else 2000).astype(int)

    movies["clean_title"] = movies["title"].str.replace(r"\(\d{4}\)", "", regex=True).str.strip()
    movies["genres_list"] = movies["genres"].apply(
        lambda x: [] if x == "(no genres listed)" else [g.strip() for g in x.split("|") if g.strip()]
    )
    movies["genres_str"] = movies["genres_list"].apply(lambda g: " ".join(g) if g else "unknown")

    movies["content_soup"] = (
        movies["genres_str"] + " " + movies["clean_title"] + " " + movies["all_tags"]
    ).str.lower().str.strip()

    return movies


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load either CSV MovieLens format or original MovieLens 100K format."""

    if RATINGS_CSV.exists() and MOVIES_CSV.exists():
        ratings = pd.read_csv(RATINGS_CSV)
        movies = pd.read_csv(MOVIES_CSV)
        tags = pd.read_csv(TAGS_CSV) if TAGS_CSV.exists() else None
        dataset_name = "MovieLens CSV format"

        required_ratings = {"userId", "movieId", "rating"}
        required_movies = {"movieId", "title", "genres"}
        if not required_ratings.issubset(ratings.columns):
            raise ValueError("ratings.csv must contain the columns: userId, movieId, rating")
        if not required_movies.issubset(movies.columns):
            raise ValueError("movies.csv must contain the columns: movieId, title, genres")

    elif U_DATA.exists() and U_ITEM.exists():
        ratings = pd.read_csv(
            U_DATA,
            sep="\t",
            names=["userId", "movieId", "rating", "timestamp"],
            engine="python",
        )

        genre_cols = [
            "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
            "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
            "Romance", "Sci-Fi", "Thriller", "War", "Western",
        ]
        item_cols = ["movieId", "title", "release_date", "video_release_date", "IMDb_URL"] + genre_cols
        items = pd.read_csv(U_ITEM, sep="|", names=item_cols, encoding="latin-1", engine="python")

        def collect_genres(row):
            gs = [g for g in genre_cols if row.get(g, 0) == 1 and g != "unknown"]
            return "|".join(gs) if gs else "(no genres listed)"

        movies = items[["movieId", "title"] + genre_cols].copy()
        movies["genres"] = items.apply(collect_genres, axis=1)
        movies = movies[["movieId", "title", "genres"]]
        tags = None
        dataset_name = "MovieLens 100K original format"

    else:
        raise FileNotFoundError(
            "Dataset not found. Create a folder named data next to app.py and put ratings.csv and movies.csv inside it "
            "or put the MovieLens 100K files u.data and u.item inside it."
        )

    ratings = ratings.copy()
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")
    ratings = ratings[(ratings["rating"] >= 0.5) & (ratings["rating"] <= 5.0)]

    movies = movies.copy()
    movies = movies.dropna(subset=["movieId"])
    movies["movieId"] = movies["movieId"].astype(int)
    movies = movies.drop_duplicates(subset=["movieId"], keep="last")

    # Keep only ratings for movies that exist in movies table
    valid_movies = set(movies["movieId"])
    ratings = ratings[ratings["movieId"].isin(valid_movies)].reset_index(drop=True)

    movies = _make_content_features(movies, tags)
    movies = movies[movies["movieId"].isin(ratings["movieId"].unique())].reset_index(drop=True)

    return ratings, movies, dataset_name


# =========================
# 4) MODELS
# =========================
def build_cf_model(ratings_train: pd.DataFrame, n_components: int = 50) -> pd.DataFrame:
    user_movie = ratings_train.pivot_table(index="userId", columns="movieId", values="rating")
    user_means = user_movie.mean(axis=1)
    centered = user_movie.sub(user_means, axis=0).fillna(0)

    max_components = max(1, min(centered.shape) - 1)
    n_components = min(n_components, max_components)

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(centered)
    reconstructed = np.dot(user_factors, svd.components_)

    pred_df = pd.DataFrame(reconstructed, index=user_movie.index, columns=user_movie.columns)
    pred_df = pred_df.add(user_means, axis=0)
    pred_df = pred_df.clip(0.5, 5.0)
    return pred_df


@st.cache_resource(show_spinner=False)
def build_models(_ratings: pd.DataFrame, _movies: pd.DataFrame):
    tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=7000,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(_movies["content_soup"])
    idx_of = pd.Series(_movies.index, index=_movies["movieId"]).to_dict()
    pred_df = build_cf_model(_ratings, n_components=50)
    return tfidf, tfidf_matrix, idx_of, pred_df


def content_scores(fav_id: int, movies: pd.DataFrame, tfidf_matrix, idx_of: dict) -> pd.Series:
    if fav_id not in idx_of:
        return pd.Series(dtype=float)
    fav_index = idx_of[fav_id]
    scores = linear_kernel(tfidf_matrix[fav_index], tfidf_matrix).flatten()
    return pd.Series(scores, index=movies["movieId"].values)


def normalize_series(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(0.0, index=s.index)
    return (s - mn) / (mx - mn)


def hybrid_recommend(
    user_id: int,
    fav_id: int,
    n: int,
    alpha: float,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tfidf_matrix,
    idx_of: dict,
    pred_df: pd.DataFrame,
) -> pd.DataFrame:
    cb = content_scores(fav_id, movies, tfidf_matrix, idx_of)
    if cb.empty:
        return pd.DataFrame()

    cb_norm = normalize_series(cb)

    if user_id in pred_df.index:
        cf = pred_df.loc[user_id]
        cf_norm = normalize_series(cf)
    else:
        cf_norm = pd.Series(dtype=float)

    watched = set(ratings.loc[ratings["userId"] == user_id, "movieId"]) | {fav_id}

    records = []
    for mid in movies["movieId"].values:
        if mid in watched:
            continue

        cb_score = float(cb_norm.get(mid, 0.0))
        cf_score = float(cf_norm.get(mid, 0.0))
        hybrid_score = alpha * cf_score + (1 - alpha) * cb_score

        records.append(
            {
                "movieId": mid,
                "cb_score": cb_score,
                "cf_score": cf_score,
                "hybrid_score": hybrid_score,
            }
        )

    if not records:
        return pd.DataFrame()

    recs = pd.DataFrame(records).sort_values("hybrid_score", ascending=False).head(n)
    recs = recs.merge(
        movies[["movieId", "title", "genres", "genres_list", "genres_str", "year"]],
        on="movieId",
        how="left",
    )

    recs["score_pct"] = (normalize_series(recs["hybrid_score"]) * 100).round(1)
    return recs.reset_index(drop=True)


# =========================
# 5) EVALUATION
# =========================
def get_user_favorites(train_df: pd.DataFrame) -> dict:
    train_sorted = train_df.sort_values(["userId", "rating"], ascending=[True, False])
    return train_sorted.groupby("userId")["movieId"].first().to_dict()


def regression_and_classification_metrics(y_true, y_pred, threshold: float = 4.0) -> dict:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.5, 5.0)

    y_true_bin = (y_true >= threshold).astype(int)
    y_pred_bin = (y_pred >= threshold).astype(int)

    return {
        "RMSE": sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "Precision": precision_score(y_true_bin, y_pred_bin, zero_division=0),
        "Recall": recall_score(y_true_bin, y_pred_bin, zero_division=0),
        "F1": f1_score(y_true_bin, y_pred_bin, zero_division=0),
    }


@st.cache_data(show_spinner=False)
def evaluate_system(_ratings: pd.DataFrame, _movies: pd.DataFrame, alpha: float) -> pd.DataFrame:
    train_df, test_df = train_test_split(_ratings, test_size=0.2, random_state=42)

    # Models trained on train split only
    pred_df = build_cf_model(train_df, n_components=50)

    tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=7000,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(_movies["content_soup"])
    idx_of = pd.Series(_movies.index, index=_movies["movieId"]).to_dict()
    fav_by_user = get_user_favorites(train_df)

    global_mean = float(train_df["rating"].mean())
    user_means = train_df.groupby("userId")["rating"].mean().to_dict()

    cb_cache = {}
    y_true, cf_pred, cb_pred, hybrid_pred = [], [], [], []

    for row in test_df.itertuples(index=False):
        user = int(row.userId)
        movie = int(row.movieId)
        actual = float(row.rating)

        if movie not in idx_of:
            continue

        # CF prediction
        if user in pred_df.index and movie in pred_df.columns:
            cf_rating = float(pred_df.loc[user, movie])
        else:
            cf_rating = float(user_means.get(user, global_mean))

        # CB prediction based on the user's favorite movie from train
        fav_id = fav_by_user.get(user)
        if fav_id in idx_of:
            if fav_id not in cb_cache:
                cb_cache[fav_id] = content_scores(fav_id, _movies, tfidf_matrix, idx_of)
            sim = float(cb_cache[fav_id].get(movie, 0.0))
            cb_rating = 0.5 + 4.5 * sim
        else:
            cb_rating = global_mean

        hybrid_rating = alpha * cf_rating + (1 - alpha) * cb_rating

        y_true.append(actual)
        cf_pred.append(cf_rating)
        cb_pred.append(cb_rating)
        hybrid_pred.append(hybrid_rating)

    results = []
    for model_name, preds in [
        ("Collaborative Filtering - SVD", cf_pred),
        ("Content-Based - TF-IDF", cb_pred),
        (f"Hybrid Model - alpha={alpha:.2f}", hybrid_pred),
    ]:
        m = regression_and_classification_metrics(y_true, preds)
        m["Model"] = model_name
        results.append(m)

    return pd.DataFrame(results)[["Model", "RMSE", "MAE", "Precision", "Recall", "F1"]]


@st.cache_data(show_spinner=False)
def evaluate_alpha_grid(
    _ratings: pd.DataFrame,
    _movies: pd.DataFrame,
    alphas: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
) -> pd.DataFrame:
    train_df, test_df = train_test_split(_ratings, test_size=0.2, random_state=42)

    pred_df = build_cf_model(train_df, n_components=50)

    tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=7000,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(_movies["content_soup"])
    idx_of = pd.Series(_movies.index, index=_movies["movieId"]).to_dict()
    fav_by_user = get_user_favorites(train_df)

    global_mean = float(train_df["rating"].mean())
    user_means = train_df.groupby("userId")["rating"].mean().to_dict()

    cb_cache = {}
    y_true, cf_pred, cb_pred = [], [], []

    for row in test_df.itertuples(index=False):
        user = int(row.userId)
        movie = int(row.movieId)
        actual = float(row.rating)

        if movie not in idx_of:
            continue

        if user in pred_df.index and movie in pred_df.columns:
            cf_rating = float(pred_df.loc[user, movie])
        else:
            cf_rating = float(user_means.get(user, global_mean))

        fav_id = fav_by_user.get(user)
        if fav_id in idx_of:
            if fav_id not in cb_cache:
                cb_cache[fav_id] = content_scores(fav_id, _movies, tfidf_matrix, idx_of)
            sim = float(cb_cache[fav_id].get(movie, 0.0))
            cb_rating = 0.5 + 4.5 * sim
        else:
            cb_rating = global_mean

        y_true.append(actual)
        cf_pred.append(cf_rating)
        cb_pred.append(cb_rating)

    y_true = np.array(y_true, dtype=float)
    cf_pred = np.array(cf_pred, dtype=float)
    cb_pred = np.array(cb_pred, dtype=float)

    rows = []
    for alpha in alphas:
        hybrid_pred = alpha * cf_pred + (1 - alpha) * cb_pred
        metrics = regression_and_classification_metrics(y_true, hybrid_pred)
        metrics["Alpha"] = alpha
        rows.append(metrics)

    result = pd.DataFrame(rows)[["Alpha", "RMSE", "MAE", "Precision", "Recall", "F1"]]
    return result.sort_values(["RMSE", "F1"], ascending=[True, False]).reset_index(drop=True)


# =========================
# 6) UI HELPERS
# =========================
def genre_html(genres_list):
    if not genres_list:
        return "<span class='genre-pill'>Unknown</span>"
    return "".join(f"<span class='genre-pill'>{g}</span>" for g in genres_list)


def alpha_label(alpha: float) -> str:
    if alpha >= 0.75:
        return "Mostly Collaborative"
    if alpha <= 0.25:
        return "Mostly Content-Based"
    return "Balanced Hybrid"


# =========================
# 7) MAIN APP
# =========================
def main():
    ratings = None
    movies = None
    dataset_name = ""

    try:
        with st.spinner("Loading dataset..."):
            ratings, movies, dataset_name = load_data()

    except Exception as e:
        st.error("❌ Dataset loading failed")
        st.exception(e)
        st.info(
            "Solution: Create a folder named data next to app.py and put the dataset files inside it.\n\n"
            "If you are using CSV files:\n"
            "- data/ratings.csv\n"
            "- data/movies.csv\n"
            "- data/tags.csv optional\n\n"
            "Or if you are using the original MovieLens 100K format:\n"
            "- data/u.data\n"
            "- data/u.item"
        )
        return

    if ratings is None or movies is None:
        st.error("❌ ratings or movies were not loaded correctly.")
        return

    if ratings.empty or movies.empty:
        st.error("❌ The dataset is empty. Make sure the files contain data.")
        return

    with st.spinner("Building recommendation models..."):
        tfidf, tfidf_matrix, idx_of, pred_df = build_models(ratings, movies)

    all_users = sorted(ratings["userId"].unique())
    all_movies = movies[["movieId", "title"]].drop_duplicates().sort_values("title")
    all_genres = sorted({g for gl in movies["genres_list"] for g in gl})

    with st.sidebar:
        st.markdown("# 🎬 CineMatch")
        st.caption("Hybrid Movie Recommendation System")

        st.markdown("### 👤 User")
        user_id = st.selectbox("Select User ID", all_users)

        st.markdown("### 🎥 Favorite Movie")
        search = st.text_input("Search movie", placeholder="Toy Story, Matrix, Batman...")
        filtered_movies = all_movies
        if search.strip():
            filtered_movies = all_movies[all_movies["title"].str.contains(search, case=False, na=False)]
            if filtered_movies.empty:
                st.warning("No movies found. Showing all movies instead.")
                filtered_movies = all_movies

        fav_title = st.selectbox("Select movie", filtered_movies["title"].tolist())
        fav_id = int(filtered_movies.loc[filtered_movies["title"] == fav_title, "movieId"].iloc[0])

        st.markdown("### ⚙️ Settings")
        n_recs = st.slider("Number of recommendations", 5, 30, 10)
        alpha = st.slider(
            "Hybrid weight alpha",
            0.0,
            1.0,
            0.60,
            0.05,
            help="0 = Content-Based only, 1 = Collaborative only",
        )
        st.info(f"Mode: {alpha_label(alpha)}")

        genre_filter = st.multiselect("Filter by genre", all_genres)
        run = st.button("🚀 Get Recommendations")

    st.markdown("<div class='big-title'>🎬 CineMatch</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>Hybrid Recommender = Content-Based TF-IDF + Collaborative SVD + Weighted Average</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-card'><div class='metric-val'>{len(ratings):,}</div><div class='metric-lbl'>Ratings</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div class='metric-val'>{ratings['userId'].nunique():,}</div><div class='metric-lbl'>Users</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><div class='metric-val'>{movies['movieId'].nunique():,}</div><div class='metric-lbl'>Movies</div></div>", unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='metric-card'><div class='metric-val'>α={alpha:.2f}</div><div class='metric-lbl'>{alpha_label(alpha)}</div></div>", unsafe_allow_html=True)

    st.caption(f"Dataset loaded: {dataset_name} | Data folder: {DATA_DIR}")
    st.divider()

    with st.expander("📈 Run Evaluation Metrics", expanded=False):
        st.write("This evaluates CF, Content-Based, and Hybrid models using an 80/20 train-test split.")
        if st.button("Calculate RMSE / MAE / Precision / Recall / F1"):
            with st.spinner("Evaluating models..."):
                eval_df = evaluate_system(ratings, movies, alpha)
            st.dataframe(eval_df.style.format({
                "RMSE": "{:.4f}",
                "MAE": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
            }), use_container_width=True)

        st.write("You can also test several alpha values and choose the best validation setting.")
        if st.button("Tune Alpha Values"):
            with st.spinner("Testing alpha values..."):
                alpha_df = evaluate_alpha_grid(ratings, movies)
            st.dataframe(alpha_df.style.format({
                "Alpha": "{:.2f}",
                "RMSE": "{:.4f}",
                "MAE": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
            }), use_container_width=True, hide_index=True)
            best_alpha = float(alpha_df.iloc[0]["Alpha"])
            st.success(f"Best alpha by RMSE: {best_alpha:.2f}")

    if not run:
        st.info("Select a User and Favorite Movie from the sidebar, then click Get Recommendations.")
        st.stop()

    recs = hybrid_recommend(
        user_id=user_id,
        fav_id=fav_id,
        n=n_recs,
        alpha=alpha,
        movies=movies,
        ratings=ratings,
        tfidf_matrix=tfidf_matrix,
        idx_of=idx_of,
        pred_df=pred_df,
    )

    if genre_filter:
        recs = recs[recs["genres_list"].apply(lambda gl: any(g in gl for g in genre_filter))]

    if recs.empty:
        st.warning("No recommendations found. Try another movie/user or remove genre filter.")
        st.stop()

    st.subheader(f"Top {len(recs)} Recommendations for User #{user_id}")
    st.caption(f"Based on favorite movie: {fav_title}")

    col_a, col_b = st.columns(2)
    for rank, row in enumerate(recs.itertuples(index=False), start=1):
        crown = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "🎬"
        bar = max(4, int(row.score_pct))
        html = f"""
        <div class='movie-card'>
            <div class='card-title'>{crown} #{rank} — {row.title}</div>
            <div class='small-note'>Year: {row.year}</div>
            <div>{genre_html(row.genres_list)}</div>
            <div class='score-bar-bg'><div class='score-bar-fill' style='width:{bar}%;'></div></div>
            <div class='small-note'>Hybrid: {row.hybrid_score:.4f} | CF: {row.cf_score:.4f} | CB: {row.cb_score:.4f}</div>
        </div>
        """
        (col_a if rank % 2 else col_b).markdown(html, unsafe_allow_html=True)

    with st.expander("📊 Recommendation Table"):
        table = recs[["title", "genres_str", "year", "cf_score", "cb_score", "hybrid_score", "score_pct"]].copy()
        table.columns = ["Title", "Genres", "Year", "CF Score", "CB Score", "Hybrid Score", "Score %"]
        st.dataframe(table, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
