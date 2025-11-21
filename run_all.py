"""
Example script to run the full pipeline on a demo dataset.
Adjust to load your provided dataset if needed.
"""
import numpy as np
from sklearn.datasets import make_blobs
from kmeans import kmeans_from_scratch
from evaluation import calculate_wcss, evaluate_silhouette
from visuals import plot_elbow, plot_silhouette, plot_clusters

def main():
    # Generate demo data (replace with your dataset if provided)
    X, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.60, random_state=42)

    # Choose initialization strategy: 'random' or 'kmeans++'
    init = 'kmeans++'

    # Elbow
    wcss = calculate_wcss(X, max_k=10, init=init, random_state=42)
    plot_elbow(wcss, save_path='elbow.png')

    # Silhouette
    ks, sil_scores = evaluate_silhouette(X, max_k=10, init=init, random_state=42)
    plot_silhouette(ks, sil_scores, save_path='silhouette.png')

    # Best k by silhouette
    best_k = ks[np.argmax(sil_scores)]
    centers, labels, inertia = kmeans_from_scratch(X, best_k, init=init, random_state=42)
    plot_clusters(X, labels, centers, save_path='clusters.png')

    print(f"Best k by silhouette: {best_k}")
    print(f"Inertia: {inertia}")

if __name__ == '__main__':
    main()
