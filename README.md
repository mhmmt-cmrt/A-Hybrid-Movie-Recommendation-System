# A-Hybrid-Movie-Recommendation-System-Based-on-User-Based-and-Item-Based-Collaborative-Filtering

## Overview

This project aims to develop a hybrid movie recommendation system using **User-Based Collaborative Filtering** and **Item-Based Collaborative Filtering** techniques.

The main objective is to combine the strengths of both approaches and improve recommendation performance through a **metaheuristic optimization algorithm**.

The optimization algorithm will be used to search for suitable model parameters and improve the effectiveness of the recommendation process.

## Project Objectives

- Implement a User-Based Collaborative Filtering model.
- Implement an Item-Based Collaborative Filtering model.
- Develop a hybrid recommendation approach by combining both models.
- Apply a metaheuristic optimization algorithm to improve model performance.
- Evaluate and compare the recommendation models using appropriate evaluation metrics.
- Investigate the impact of parameter optimization on recommendation accuracy.

## Methodology

### 1. User-Based Collaborative Filtering

User-Based Collaborative Filtering generates recommendations based on similarities between users.

The system identifies users with similar rating preferences and uses their ratings to predict the preferences of other users.

### 2. Item-Based Collaborative Filtering

Item-Based Collaborative Filtering focuses on similarities between items rather than users.

The system identifies movies with similar rating patterns and recommends movies based on the items a user has previously rated.

### 3. Hybrid Recommendation Model

The hybrid approach combines User-Based and Item-Based Collaborative Filtering.

The purpose of this approach is to benefit from both user similarities and item similarities to generate more effective recommendations.

### 4. Metaheuristic Optimization

A metaheuristic optimization algorithm will be integrated into the recommendation system.

The optimization process aims to identify suitable parameter values and improve the performance of the hybrid model.

The selected optimization algorithm and its configuration will be documented as the project progresses.

## Dataset

This project uses the **MovieLens dataset** provided by GroupLens Research.

The dataset contains user ratings and movie information, which makes it suitable for developing and evaluating collaborative filtering recommendation systems.

Dataset source: [GroupLens Research – MovieLens](https://grouplens.org/datasets/movielens/)

## Evaluation Metrics

The recommendation models will be evaluated using appropriate performance metrics, including:

- **RMSE (Root Mean Squared Error):** Measures the difference between actual and predicted ratings.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted ratings.

These metrics will help compare the performance of individual models and the proposed hybrid approach.

## Technologies

The project is developed using Python.

The libraries and tools used in this project will be listed here as development progresses.

## Project Structure

```text
Hybrid-Movie-Recommendation-System/
│
├── dataset/
│   └── README.md
│
├── src/
│   ├── user_based_recommender.py
│   ├── item_based_recommender.py
|   ├── item_based_recommender_v2.py
│   ├── hybrid_model.py
│   └── optimization.py
│
├── evaluation/
│   └── evaluation.py
│
├── results/
│
├── requirements.txt
│
└── README.md
```

*Note: The project structure may change during development.*

## Project Status

<ins>Currently under development.</ins>

The project is being developed in stages, starting with individual collaborative filtering models, followed by hybrid integration and metaheuristic optimization.

## Future Work

- Experiment with different similarity measures.
- Investigate different parameter configurations.
- Integrate and evaluate metaheuristic optimization techniques.
- Compare individual and hybrid recommendation models.
- Analyze the effect of optimization on recommendation performance.

## Author

**Muhammet Cömert**

Computer Engineering
