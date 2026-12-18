import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from recommender import (MatrixFactorization, cold_start_recommendations,  # noqa: E402
                         generate_dataset, popularity_baseline, ranking_metrics,
                         rating_metrics, train_test_split)


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ratings, cls.movies = generate_dataset(
            n_users=150, n_movies=80, ratings_per_user=30)
        cls.train, cls.test = train_test_split(cls.ratings)
        cls.model = MatrixFactorization(epochs=40).fit(cls.train, 150, 80)

    def test_beats_popularity_baseline(self):
        model_rmse = rating_metrics(self.model, self.test)["rmse"]
        baseline_rmse = popularity_baseline(self.train, self.test)["rmse"]
        self.assertLess(model_rmse, baseline_rmse)

    def test_ranking_metrics_reasonable(self):
        metrics = ranking_metrics(self.model, self.train, self.test)
        self.assertGreater(metrics["precision@10"], 0.06)
        self.assertGreater(metrics["ndcg@10"], 0.12)

    def test_recommendations_exclude_seen(self):
        seen = set(self.train[self.train["user_id"] == 3]["movie_id"])
        recommended = self.model.recommend(3, seen, top_k=10)
        self.assertEqual(len(recommended), 10)
        self.assertTrue(seen.isdisjoint(recommended))

    def test_cold_start_prefers_favourite_genre(self):
        picks = cold_start_recommendations(
            self.movies, self.train, ["sci-fi"], top_k=10)
        self.assertGreaterEqual((picks["genre"] == "sci-fi").sum(), 5)


if __name__ == "__main__":
    unittest.main()
