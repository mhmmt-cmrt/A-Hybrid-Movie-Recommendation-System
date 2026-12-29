# A Hybrid Movie Recommendation System

A movie recommender built on the MovieLens 1M dataset. It combines **user-based** and **item-based collaborative filtering**, reduces popularity bias with a penalty, and uses **Simulated Annealing** to choose a final list of 10 movies with a high total score, many genres and a short total runtime.

This project was developed for the Recommender Systems course at Atatürk University. Code comments, program output and chart labels are in Turkish.

## How it works

```mermaid
flowchart TD
    A[MovieLens 1M] --> B[70/30 split per user]
    B --> C[User-based v2]
    B --> D[Item-based v3]
    C -->|top 10| E[Hybrid v1]
    D -->|top 10| E
    E --> F[10 movies + 2 niche movies]
    C -->|all predictions| G[Movies scored by both models]
    D -->|all predictions| G
    G --> H[Pool of 100 movies]
    H --> I[Simulated Annealing]
    I --> J[Hybrid v2: 10 movies]
```

**1. Data split.** 70% of each user's ratings are used for training and 30% for testing (`seed=42`). Both models only use movies with at least 100 training ratings.

**2. User-based model (v2).** Finds similar users with Pearson correlation. For each movie, it takes up to 40 of the most similar users who rated it and predicts the rating with the Resnick formula. At least 5 neighbour ratings are needed for a prediction.

**3. Item-based model (v3).** Compares each candidate movie with the movies the user has already rated. It uses up to 40 of the most similar ones and a mean-centred formula.

**4. Popularity penalty.** Both models subtract a penalty so that well-known movies do not fill the list:

`penalized_rating = predicted_rating − 0.4 × popularity`

`popularity` is the number of ratings a movie has, scaled to 0–1.

**5. Hybrid v1.** Merges the top 10 lists of the two models. Scores are scaled to 0–1 and weighted by the inverse of each model's RMSE, so the model with the lower error counts more. Two niche movies (20–99 training ratings) are added to the end of the list.

**6. Hybrid v2.** Takes the movies that both models scored, computes a weighted average score and keeps the best 100. Simulated Annealing then picks 10 of them by maximizing:

`objective = 0.5 × total score + 0.3 × genre diversity − 0.2 × total runtime`

All three terms are normalized before they are combined.

## Results

Unless stated otherwise, the results are for 1,000 randomly selected users.

### Prediction and ranking quality

| Model | RMSE ↓ | MAE ↓ | NDCG@10 ↑ | MAP@10 ↑ |
|---|---|---|---|---|
| User-based v2 | 0.9134 | 0.7193 | 0.7603 | 0.7473 |
| Item-based v3 | **0.8852** | **0.7014** | **0.7799** | **0.7693** |
| Hybrid v1 | – | – | 0.7759 | 0.7663 |

- Item-based v3 is the most accurate model. Hybrid v1 is better than the user-based model and slightly behind the item-based one.
- NDCG and MAP are averaged over the 832 users with at least 10 test movies and at least one movie they liked (4 or 5 stars).
- Hybrid v1 has no RMSE or MAE because its scores are on a 0–1 scale, not a 1–5 scale.

### Effect of Simulated Annealing

Average values of the 10-movie lists. Hybrid v2 finds about four more genres and a list about 2.5 hours shorter than hybrid v1, with the same total score.

| Method | Total score ↑ | Unique genres ↑ | Total runtime (min) ↓ |
|---|---|---|---|
| User-based v2 | 44.85 | 9.2 | 1099 |
| Item-based v3 | 45.19 | 8.8 | 1043 |
| Hybrid v1 | 45.19 | 9.2 | 1062 |
| **Hybrid v2 (SA)** | **45.19** | **13.0** | **912** |

These averages cover the 994 users for whom all four lists could be compared.

![Total score, unique genres and total runtime of the four methods](grafik_2_sa_etkisi.png)

### Popularity and variety

| Method | Average ratings per recommended movie | Distinct movies recommended |
|---|---|---|
| User-based without penalty | 804 | 355 |
| User-based v2 | 464 | 407 |
| Item-based without penalty | 695 | 271 |
| Item-based v3 | 384 | 275 |
| Hybrid v1 | 420 | 357 |
| Hybrid v1 + niche | 359 | 596 |
| Hybrid v2 (SA) | 442 | 267 |

The penalty moves recommendations towards less popular movies. A penalty of 0.4 was chosen because it lowers popularity clearly while accuracy stays almost the same. `bias.py` compares the values from 0 to 0.8.

![Ranking quality, popularity and variety of the models](grafik_1_model_karsilastirmasi.png)

## Project structure

| File | Purpose |
|---|---|
| `hybrid_recommender.py` | **Main script.** Runs both models and prints the hybrid v1 and v2 lists |
| `user_based_recommender_v2.py` | User-based model |
| `item_based_recommender_v3.py` | Item-based model |
| `simulated_annealing.py` | Selects 10 movies from the candidate pool |
| `niche_recommender.py` | Finds two niche movies for the user |
| `evaluation_metrics.py` | RMSE, MAE, NDCG and AP functions |
| `list_comparison.py` | Compares the four lists for one user |
| `model_comparison.py` | Compares all models on 1,000 users and draws the charts above |
| `bias.py` | Tests different popularity penalties |
| `correlation_threshold.py` | Tests different correlation thresholds |
| `dataset1m/durations.dat` | Movie runtimes in minutes |

Earlier versions are kept for reference: `user_based_recommender.py`, `item_based_recommender.py` and `item_based_recommender_v2.py`. The original plan is in `muhammet_comert_project_proposal.pdf`.

## Getting started

### 1. Install

```bash
git clone https://github.com/mhmmt-cmrt/A-Hybrid-Movie-Recommendation-System.git
cd A-Hybrid-Movie-Recommendation-System
pip install pandas numpy scikit-learn matplotlib
```

### 2. Add the dataset

The `dataset1m` folder already contains `durations.dat`. The MovieLens files are not included because their license does not allow redistribution without permission. Download `ml-1m.zip` from [GroupLens](https://grouplens.org/datasets/movielens/1m/) and copy `movies.dat` and `ratings.dat` into the same folder:

```text
dataset1m/
├── durations.dat   (already in this repository)
├── movies.dat      (from ml-1m.zip)
└── ratings.dat     (from ml-1m.zip)
```

The original files have no header row, but the code expects one. Run this once from the project folder:

```python
from pathlib import Path

headers = {
    "movies.dat": "movieId::title::genres\n",
    "ratings.dat": "userId::movieId::rating::timestamp\n",
}
for name, header in headers.items():
    path = Path("dataset1m") / name
    text = path.read_text(encoding="latin-1")
    if not text.startswith(header.strip()):
        path.write_text(header + text, encoding="latin-1")
```

### 3. Run

```bash
python hybrid_recommender.py       # recommendations for one user
python list_comparison.py          # compares the four lists for the same user
python model_comparison.py         # 1,000-user comparison, takes a few minutes
python bias.py                     # effect of the popularity penalty
python correlation_threshold.py    # effect of the correlation threshold
```

The default user is 25. To get recommendations for another user, change `rasgele_kullanici_id` in `hybrid_recommender.py`.

## Example output

Hybrid v2 list for user 25:

| Movie | Genres | Score | Runtime (min) |
|---|---|---|---|
| Seven Samurai (1954) | Action, Drama | 4.77 | 207 |
| Sunset Blvd. (1950) | Film-Noir | 4.73 | 110 |
| A Close Shave (1995) | Animation, Comedy, Thriller | 4.69 | 30 |
| It Happened One Night (1934) | Comedy | 4.67 | 105 |
| Three Colors: Red (1994) | Drama | 4.65 | 99 |
| City Lights (1931) | Comedy, Drama, Romance | 4.65 | 87 |
| The Third Man (1949) | Mystery, Thriller | 4.62 | 93 |
| The Great Escape (1963) | Adventure, War | 4.57 | 172 |
| The Usual Suspects (1995) | Crime, Thriller | 4.54 | 106 |
| Nosferatu (1922) | Horror | 4.53 | 94 |

Total score: 46.43, unique genres: 12, total runtime: 1103 minutes.

## Limitations

- The hybrid weights come from each user's test RMSE, so the hybrid results may be slightly optimistic.
- Total score is based on the models' own predictions, not on real user feedback.
- Hybrid v2 recommends the fewest distinct movies across all users (267).
- The accuracy of the niche movies was not measured separately.

## Dataset and references

- F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context," *ACM Transactions on Interactive Intelligent Systems*, vol. 5, no. 4, 2015. https://doi.org/10.1145/2827872
- P. Resnick et al., "GroupLens: An Open Architecture for Collaborative Filtering of Netnews," *CSCW '94*, 1994. https://doi.org/10.1145/192844.192905
- A. N. Nikolakopoulos, X. Ning, C. Desrosiers and G. Karypis, "Trust Your Neighbors: A Comprehensive Survey of Neighborhood-Based Methods for Recommender Systems," 2021. https://arxiv.org/abs/2109.04584
- R. Burke, "Hybrid Web Recommender Systems," *The Adaptive Web*, Springer, 2007. https://doi.org/10.1007/978-3-540-72079-9_12
- S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, "Optimization by Simulated Annealing," *Science*, vol. 220, no. 4598, 1983. https://doi.org/10.1126/science.220.4598.671
- H. Abdollahpouri, R. Burke and B. Mobasher, "Managing Popularity Bias in Recommender Systems with Personalized Re-ranking," 2019. https://arxiv.org/abs/1901.07555

Most movie runtimes come from [OMDb](https://www.omdbapi.com/). 14 were found by web search and one is a median estimate. The MovieLens data has its own terms of use. Read the README in the dataset before using or sharing it.

## Author

**Muhammet Cömert**, Department of Computer Engineering, Atatürk University
