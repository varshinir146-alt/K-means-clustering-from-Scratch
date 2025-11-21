import numpy as np

def initialize_random(X, k, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    idx = np.random.choice(len(X), k, replace=False)
    return X[idx].astype(float)

def kmeans_from_scratch(X, k, init='random', max_iters=300, tol=1e-6, random_state=None):
    X = np.asarray(X, dtype=float)
    if init == 'random':
        centers = initialize_random(X, k, random_state=random_state)
    else:
        centers = initialize_random(X, k, random_state=random_state)

    for i in range(max_iters):
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)
        new_centers = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
            for j in range(k)
        ])
        if np.allclose(centers, new_centers, atol=tol):
            centers = new_centers
            break
        centers = new_centers

    inertia = np.sum((np.linalg.norm(X - centers[labels], axis=1))**2)
    return centers, labels, inertia
