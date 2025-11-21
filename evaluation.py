import numpy as np
from sklearn.metrics import silhouette_score
from .kmeans import kmeans_from_scratch

def calculate_wcss(X, max_k=10, init='random', random_state=None):
    wcss = []
    for k in range(1, max_k+1):
        centers, labels, inertia = kmeans_from_scratch(X, k, init=init, random_state=random_state)
        wcss.append(inertia)
    return wcss

def evaluate_silhouette(X, max_k=10, init='random', random_state=None):
    scores = []
    ks = list(range(2, max_k+1))
    for k in ks:
        centers, labels, inertia = kmeans_from_scratch(X, k, init=init, random_state=random_state)
        score = silhouette_score(X, labels)
        scores.append(score)
    return ks, scores
