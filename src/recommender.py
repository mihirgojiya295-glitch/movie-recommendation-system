"""Movie recommendation system with matrix factorisation from scratch.

Implements collaborative filtering the way production systems do:
- latent factor model: rating ~= user_bias + movie_bias + user . movie
- trained with stochastic gradient descent + L2 regularisation
- popularity baseline for comparison
- ranking evaluation: Precision@K, Recall@K, NDCG@K
- content-based cold-start fallback using genre preferences
- similar-movie search via embedding cosine similarity

No ML libraries; NumPy only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

GENRES = ["action", "comedy", "drama", "sci-fi", "romance", "thriller"]
MOVIE_TITLES = [
    "Shadow Protocol", "Laugh Factory", "The Last Letter", "Star Voyage",
    "Heartstrings", "Silent Witness", "Iron Horizon", "Campus Chaos",
    "Broken Compass", "Neon Galaxy", "Summer Rain", "The Final Clue",
    "Velocity Zero", "Family Matters", "Ocean of Tears", "Robot Dreams",
    "Midnight City", "Love in Paris", "Hidden Truth", "Dragon Empire",
    "Office Party", "The Quiet Room", "Time Loop", "Winter Song",
    "Dark Alley", "Heroes United", "Cooking Rivals", "Lost Kingdom",
    "Echoes of Tomorrow", "Paper Hearts",
]


def generate_dataset(n_users: int = 300, n_movies: int = 120,
                     ratings_per_user: int = 40, seed: int = 42):
    """Synthetic ratings generated from hidden user/movie latent factors."""
    rng = np.random.default_rng(seed)
    latent = 8
    user_factors = rng.normal(0, 0.7, (n_users, latent))
    movie_factors = rng.normal(0, 0.7, (n_movies, latent))
    user_bias = rng.normal(0, 0.35, n_users)
    movie_bias = rng.normal(0, 0.45, n_movies)
    movie_genres = [GENRES[i % len(GENRES)] for i in range(n_movies)]
    titles = [f"{MOVIE_TITLES[i % len(MOVIE_TITLES)]} {i // len(MOVIE_TITLES) + 1}"
              if i >= len(MOVIE_TITLES) else MOVIE_TITLES[i]
              for i in range(n_movies)]

    rows = []
    for user in range(n_users):
        movies = rng.choice(n_movies, ratings_per_user, replace=False)
        for movie in movies:
            true_rating = (3.4 + user_bias[user] + movie_bias[movie]
                           + user_factors[user] @ movie_factors[movie]
                           + rng.normal(0, 0.45))
            rows.append((user, int(movie), float(np.clip(round(true_rating), 1, 5))))
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])
    movies = pd.DataFrame({"movie_id": range(n_movies), "title": titles,
                           "genre": movie_genres})
    return ratings, movies


def train_test_split(ratings: pd.DataFrame, test_ratio: float = 0.2,
                     seed: int = 42):
    shuffled = ratings.sample(frac=1, random_state=seed).reset_index(drop=True)
    split = int(len(shuffled) * (1 - test_ratio))
    return shuffled.iloc[:split], shuffled.iloc[split:]


class MatrixFactorization:
    def __init__(self, n_factors: int = 12, lr: float = 0.02,
                 regularisation: float = 0.03, epochs: int = 45, seed: int = 42):
        self.n_factors, self.lr = n_factors, lr
        self.regularisation, self.epochs, self.seed = regularisation, epochs, seed

    def fit(self, ratings: pd.DataFrame, n_users: int, n_movies: int):
        rng = np.random.default_rng(self.seed)
        self.global_mean_ = ratings["rating"].mean()
        self.user_bias_ = np.zeros(n_users)
        self.movie_bias_ = np.zeros(n_movies)
        self.user_factors_ = rng.normal(0, 0.1, (n_users, self.n_factors))
        self.movie_factors_ = rng.normal(0, 0.1, (n_movies, self.n_factors))
        users = ratings["user_id"].to_numpy()
        movies = ratings["movie_id"].to_numpy()
        values = ratings["rating"].to_numpy(float)
        self.loss_history_ = []
        for epoch in range(self.epochs):
            order = rng.permutation(len(values))
            squared_error = 0.0
            for index in order:
                user, movie, rating = users[index], movies[index], values[index]
                prediction = (self.global_mean_ + self.user_bias_[user]
                              + self.movie_bias_[movie]
                              + self.user_factors_[user] @ self.movie_factors_[movie])
                error = rating - prediction
                squared_error += error ** 2
                self.user_bias_[user] += self.lr * (
                    error - self.regularisation * self.user_bias_[user])
                self.movie_bias_[movie] += self.lr * (
                    error - self.regularisation * self.movie_bias_[movie])
                user_factor = self.user_factors_[user].copy()
                movie_factor = self.movie_factors_[movie].copy()
                self.user_factors_[user] += self.lr * (
                    error * movie_factor
                    - self.regularisation * user_factor)
                self.movie_factors_[movie] += self.lr * (
                    error * user_factor
                    - self.regularisation * movie_factor)
            if epoch % 15 == 0 or epoch == self.epochs - 1:
                self.loss_history_.append(
                    round(float(math.sqrt(squared_error / len(values))), 3))
        return self

    def predict(self, user: int, movie: int) -> float:
        score = (self.global_mean_ + self.user_bias_[user]
                 + self.movie_bias_[movie]
                 + self.user_factors_[user] @ self.movie_factors_[movie])
        return float(np.clip(score, 1, 5))

    def predict_all(self, user: int) -> np.ndarray:
        scores = (self.global_mean_ + self.user_bias_[user] + self.movie_bias_
                  + self.movie_factors_ @ self.user_factors_[user])
        return np.clip(scores, 1, 5)

    def recommend(self, user: int, seen: set[int], top_k: int = 10) -> list[int]:
        scores = self.predict_all(user)
        ranked = np.argsort(-scores)
        return [int(movie) for movie in ranked if movie not in seen][:top_k]

    def similar_movies(self, movie: int, top_k: int = 5) -> list[int]:
        factors = self.movie_factors_
        norms = np.linalg.norm(factors, axis=1) + 1e-9
        similarities = factors @ factors[movie] / (norms * norms[movie])
        ranked = np.argsort(-similarities)
        return [int(m) for m in ranked if m != movie][:top_k]


def rating_metrics(model: MatrixFactorization, test: pd.DataFrame) -> dict:
    predictions = np.array([model.predict(u, m) for u, m in
                            zip(test["user_id"], test["movie_id"])])
    errors = test["rating"].to_numpy(float) - predictions
    return {"rmse": round(float(np.sqrt(np.mean(errors ** 2))), 3),
            "mae": round(float(np.mean(np.abs(errors))), 3)}


def popularity_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    movie_means = train.groupby("movie_id")["rating"].mean()
    global_mean = train["rating"].mean()
    predictions = test["movie_id"].map(movie_means).fillna(global_mean).to_numpy()
    errors = test["rating"].to_numpy(float) - predictions
    return {"rmse": round(float(np.sqrt(np.mean(errors ** 2))), 3),
            "mae": round(float(np.mean(np.abs(errors))), 3)}


def ranking_metrics(model: MatrixFactorization, train: pd.DataFrame,
                    test: pd.DataFrame, top_k: int = 10) -> dict:
    seen_by_user = train.groupby("user_id")["movie_id"].apply(set).to_dict()
    liked_by_user = (test[test["rating"] >= 4]
                     .groupby("user_id")["movie_id"].apply(set).to_dict())
    precisions, recalls, ndcgs = [], [], []
    for user, liked in liked_by_user.items():
        if not liked:
            continue
        recommended = model.recommend(user, seen_by_user.get(user, set()), top_k)
        hits = [1 if movie in liked else 0 for movie in recommended]
        precisions.append(sum(hits) / top_k)
        recalls.append(sum(hits) / len(liked))
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal = sum(1 / math.log2(rank + 2)
                    for rank in range(min(len(liked), top_k)))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    return {f"precision@{top_k}": round(float(np.mean(precisions)), 3),
            f"recall@{top_k}": round(float(np.mean(recalls)), 3),
            f"ndcg@{top_k}": round(float(np.mean(ndcgs)), 3),
            "users_evaluated": len(precisions)}


def cold_start_recommendations(movies: pd.DataFrame, train: pd.DataFrame,
                               favourite_genres: list[str],
                               top_k: int = 10) -> pd.DataFrame:
    """For a brand-new user: popular movies in their favourite genres."""
    stats = train.groupby("movie_id")["rating"].agg(["mean", "count"])
    catalogue = movies.join(stats, on="movie_id").fillna({"mean": 0, "count": 0})
    catalogue["genre_boost"] = catalogue["genre"].isin(favourite_genres).astype(int)
    # Bayesian average shrinks low-count movies toward the global mean
    global_mean = train["rating"].mean()
    catalogue["score"] = (
        (catalogue["count"] * catalogue["mean"] + 10 * global_mean)
        / (catalogue["count"] + 10) + 0.5 * catalogue["genre_boost"])
    return catalogue.sort_values("score", ascending=False).head(top_k)
