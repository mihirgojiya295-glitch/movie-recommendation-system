"""Train the recommender and show recommendations.

Examples:
    python main.py
    python main.py --user 7
    python main.py --cold-start sci-fi action
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from recommender import (MatrixFactorization, cold_start_recommendations,  # noqa: E402
                         generate_dataset, popularity_baseline, ranking_metrics,
                         rating_metrics, train_test_split)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", type=int, default=7)
    parser.add_argument("--cold-start", nargs="+", metavar="GENRE")
    args = parser.parse_args()

    ratings, movies = generate_dataset()
    train, test = train_test_split(ratings)
    print(f"Dataset: {len(ratings)} ratings, {ratings['user_id'].nunique()} users, "
          f"{ratings['movie_id'].nunique()} movies")

    if args.cold_start:
        picks = cold_start_recommendations(movies, train, args.cold_start)
        print(f"\nCold-start picks for genres {args.cold_start}:")
        for _, row in picks.iterrows():
            print(f"  {row['title']:<28} {row['genre']:<10} score {row['score']:.2f}")
        return

    model = MatrixFactorization().fit(
        train, ratings["user_id"].nunique(), ratings["movie_id"].nunique())
    print("Training RMSE history:", model.loss_history_)
    results = {
        "matrix_factorization": rating_metrics(model, test),
        "popularity_baseline": popularity_baseline(train, test),
        "ranking": ranking_metrics(model, train, test),
    }
    print("Evaluation:", json.dumps(results, indent=2))
    Path(__file__).parent.joinpath("results.json").write_text(
        json.dumps(results, indent=2))

    seen = set(train[train["user_id"] == args.user]["movie_id"])
    print(f"\nTop recommendations for user {args.user}:")
    for movie_id in model.recommend(args.user, seen, top_k=10):
        movie = movies.iloc[movie_id]
        print(f"  {movie['title']:<28} {movie['genre']:<10} "
              f"predicted {model.predict(args.user, movie_id):.2f}/5")

    favourite = int(train[train["user_id"] == args.user]
                    .sort_values("rating", ascending=False).iloc[0]["movie_id"])
    print(f"\nBecause user {args.user} liked '{movies.iloc[favourite]['title']}':")
    for movie_id in model.similar_movies(favourite):
        print(f"  {movies.iloc[movie_id]['title']} ({movies.iloc[movie_id]['genre']})")


if __name__ == "__main__":
    main()
