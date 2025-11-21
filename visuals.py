import matplotlib.pyplot as plt
import numpy as np

def plot_elbow(wcss, save_path=None):
    plt.figure()
    plt.plot(range(1, len(wcss)+1), wcss, marker='o')
    plt.title("Elbow Method (WCSS vs k)")
    plt.xlabel("k")
    plt.ylabel("WCSS")
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_silhouette(ks, scores, save_path=None):
    plt.figure()
    plt.plot(ks, scores, marker='o')
    plt.title("Silhouette Score vs k")
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_clusters(X, labels, centers, save_path=None):
    plt.figure()
    plt.scatter(X[:,0], X[:,1], c=labels, s=30)
    plt.scatter(centers[:,0], centers[:,1], c='red', marker='x', s=200)
    plt.title("K-Means Clustering")
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
