# Movie Recommendation System — Matrix Factorisation from Scratch

A collaborative-filtering recommender implemented manually in NumPy — the latent-factor approach behind production recommendation systems — with ranking evaluation and a cold-start solution.

## How it works

```
predicted rating = global mean + user bias + movie bias + (user factors · movie factors)
```

- **Matrix factorisation** trained with stochastic gradient descent + L2 regularisation
- Dataset: 12,000 ratings, 300 users, 120 movies, generated from hidden latent factors
- **Popularity baseline** for honest comparison
- **Ranking evaluation**: Precision@10, Recall@10, NDCG@10 over the full catalogue
- **Cold start**: new users get Bayesian-average popular picks boosted by favourite genres
- **Similar movies** via embedding cosine similarity

## Results (held-out test set)

| Model | RMSE | MAE |
|---|---|---|
| Popularity baseline | 1.242 | 1.043 |
| **Matrix factorisation** | **0.728** | **0.567** |

Ranking: Precision@10 **0.091** (≈2.4× random from an 80-movie unseen catalogue), Recall@10 **0.246**, NDCG@10 **0.171**.

## How to run

```bash
pip install -r requirements.txt
python main.py --user 7
python main.py --cold-start sci-fi action
```

Example output includes top-10 personalised recommendations with predicted ratings, plus "because you liked…" similar movies from the learned embeddings.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests verify the model beats the popularity baseline, ranking quality, seen-item exclusion, and cold-start genre preference.

## Concepts used

Collaborative filtering · latent factors / embeddings · SGD · regularisation · biases · RMSE/MAE · Precision@K · Recall@K · NDCG · cold start · cosine similarity

## Future improvements

- Implicit-feedback ALS and neural collaborative filtering
- Hybrid content + collaborative model
- Online learning from new ratings

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
