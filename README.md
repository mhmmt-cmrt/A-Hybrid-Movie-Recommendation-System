# A Hybrid Movie Recommendation System

**English** | [Türkçe](README.tr.md)

A movie recommender that combines **user-based** and **item-based collaborative filtering** on the MovieLens 1M dataset. It also applies a popularity penalty, so that well-known movies do not dominate the list, and adds a few niche movies to the final recommendations.

> **Status:** under development. The user-based, item-based and hybrid models work. Metaheuristic optimization is planned and is not in this repository yet.

## How it works

```mermaid
flowchart LR
    A[MovieLens 1M] --> B[70/30 split per user]
    B --> C[User-based model]
    B --> D[Item-based model]
    C --> E[Hybrid score]
    D --> E
    E --> F[Top 10]
    F --> G[+ 2 niche movies]
```

1. **Split.** Each user's ratings are split into 70% training and 30% test data (`seed=42`). Movies with fewer than 100 training ratings are left out of the similarity matrices.
2. **User-based model.** Finds users who rated many of the same movies, keeps those with the highest Pearson correlation, and predicts ratings with a similarity-weighted average. A popularity penalty is then subtracted:

   `score(u, i) = predicted_rating(u, i) − λ · popularity(i)`

   `popularity` is scaled to 0–1. In the code, λ is the `bias` parameter (default `0.4`).
3. **Item-based model.** Takes the target user's five most recent movies rated 4 or higher and finds movies with similar rating patterns. Version 2 ranks candidates by predicted rating and average correlation:

   `final_score = 0.7 · normalized_rating + 0.3 · normalized_correlation`
4. **Hybrid model.** Scales the scores of both top-10 lists to 0–1 and adds them, weighting each model by the inverse of its RMSE. The model with the lower error counts more. For the item-based list it uses the average correlation as the score.
5. **Niche movies.** Adds the two movies with the most 5-star ratings among those with fewer than 100 training ratings.

## Project structure

| File | Purpose |
|---|---|
| `hybrid_recommender.py` | **Main script.** Runs both models and builds the hybrid list |
| `user_based_recommender.py` | User-based model with the popularity penalty |
| `item_based_recommender_v2.py` | Item-based model used by the hybrid script |
| `item_based_recommender.py` | First item-based version, ranked by correlation only |
| `bias.py` | Compares λ values and plots RMSE and NDCG@10 |
| `evaluation_metrics.py` | RMSE and NDCG@K functions |
| `hybrid_model.py` | Early prototype; needs separate CSV files in `datasetSmall/` |
| `muhammet_comert_project_proposal.pdf` | Project proposal |

## Getting started

### 1. Install

```bash
git clone https://github.com/mhmmt-cmrt/A-Hybrid-Movie-Recommendation-System.git
cd A-Hybrid-Movie-Recommendation-System
pip install pandas numpy scikit-learn matplotlib
```

### 2. Add the dataset

The dataset is not included in this repository. Download `ml-1m.zip` from [GroupLens](https://grouplens.org/datasets/movielens/1m/) and place two files from it like this:

```text
A-Hybrid-Movie-Recommendation-System/
└── dataset1m/
    ├── movies.dat
    └── ratings.dat
```

The original files have no header row, but the code expects one. Run this once from the project folder to add it:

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
python hybrid_recommender.py          # hybrid recommendations
python user_based_recommender.py      # user-based model only
python item_based_recommender_v2.py   # item-based model only
python bias.py                        # effect of the popularity penalty
```

The target user is 25 by default. To change it in `hybrid_recommender.py`, update `rasgele_kullanici` and every `hedef_kullanici` argument to the same user ID.

## Results

All results are for **user 25** with the default settings.

| Model | RMSE ↓ | NDCG@10 ↑ | Test movies predicted |
|---|---|---|---|
| User-based (λ = 0.4) | 1.2560 | 0.7777 | 9 of 26 |
| Item-based v2 | 1.1033 | 0.5008 | 25 of 26 |

The two models are scored on different numbers of movies, so these values are not a direct comparison. The resulting hybrid weights are 0.468 (user-based) and 0.532 (item-based).

**Effect of the popularity penalty (user-based model)**

| λ | RMSE | NDCG@10 |
|---|---|---|
| 0.0 | 1.2910 | 0.8887 |
| 0.2 | 1.2694 | 0.7777 |
| 0.4 | 1.2560 | 0.7777 |
| 0.6 | 1.2512 | 0.7777 |
| 0.8 | 1.2551 | 0.7777 |

**Top 5 hybrid recommendations**

| # | Movie | Genres | Hybrid score |
|---|---|---|---|
| 1 | The Adventures of Rocky and Bullwinkle (2000) | Animation, Children's, Comedy | 0.532 |
| 2 | Big Momma's House (2000) | Comedy | 0.468 |
| 3 | Vampires (1998) | Horror | 0.462 |
| 4 | Message in a Bottle (1999) | Romance | 0.432 |
| 5 | The Bank Dick (1940) | Comedy | 0.400 |

## Limitations

- Results cover a single user, so they do not show how the models perform in general.
- For user 25, only one similar user passes the correlation threshold. The user-based list therefore depends on one person's ratings.
- The hybrid list is not evaluated with its own RMSE or NDCG yet.

## Roadmap

- [x] User-based model with a popularity penalty
- [x] Item-based model (v1 and v2)
- [x] Hybrid model and niche recommendations
- [x] RMSE and NDCG@10
- [ ] Metaheuristic optimization of the model parameters and re-ranking

## Dataset and references

- F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context," *ACM Transactions on Interactive Intelligent Systems*, vol. 5, no. 4, 2015. https://doi.org/10.1145/2827872
- H. Abdollahpouri, R. Burke and B. Mobasher, "Managing Popularity Bias in Recommender Systems with Personalized Re-ranking," 2019. https://arxiv.org/abs/1901.07555

The MovieLens data has its own terms of use. Read the README in the dataset before using or sharing it.

## Author

**Muhammet Cömert**, Department of Computer Engineering, Atatürk University
