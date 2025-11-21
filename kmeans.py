import numpy as np

def initialize_random(X, k, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    idx = np.random.choice(len(X), k, replace=False)
    return X[idx]

def initialize_kmeans_pp(X, k, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    centers = []
    centers.append(X[np.random.randint(0, len(X))])
    for _ in range(1, k):
        dist_sq = np.array([min([np.inner(x-c, x-c) for c in centers]) for x in X])
        probs = dist_sq / dist_sq.sum()
        cumulative_probs = probs.cumsum()
        r = np.random.rand()
        next_center = X[np.searchsorted(cumulative_probs, r)]
        centers.append(next_center)
    return np.array(centers)

def kmeans_from_scratch(X, k, init='random', max_iters=300, tol=1e-6, random_state=None):
    # Initialize centers
    if init == 'kmeans++':
        centers = initialize_kmeans_pp(X, k, random_state=random_state)
    else:
        centers = initialize_random(X, k, random_state=random_state)

    for i in range(max_iters):
        # Assign step
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)

        # Update step
        new_centers = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                                for j in range(k)])

        # Check convergence
        if np.allclose(centers, new_centers, atol=tol):
            break
        centers = new_centers

    # Compute inertia (WCSS)
    inertia = np.sum((np.linalg.norm(X - centers[labels], axis=1))**2)
    return centers, labels, inertia
