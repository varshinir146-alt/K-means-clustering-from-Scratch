# Iris K-Means Project (NumPy implementation)

Contents:
- kmeans_numpy.py : K-Means implementation using NumPy only
- run_iris.py     : Script that loads Iris, standardizes, runs k=2..6, computes WCSS & silhouette,
                    selects best k by silhouette, performs PCA, and produces plots.
- iris_elbow.png
- iris_silhouette.png
- iris_pca_clusters_k{best_k}.png
- analysis.txt : short written justification and cluster vs true-label counts
- screenshots: your uploaded screenshots included for reference

To run:
1. Install dependencies: pip install numpy scikit-learn matplotlib
2. Execute: python run_iris.py
