import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from kmeans_numpy import kmeans_from_scratch

def run_iris_pipeline(out_dir):
    data = load_iris()
    X = data.data
    y = data.target

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    ks = list(range(2,7))
    wcss = []
    sil_scores = []
    labels_for_k = {}
    centers_for_k = {}

    for k in ks:
        centers, labels, inertia = kmeans_from_scratch(Xs, k, init='random', random_state=42)
        wcss.append(inertia)
        sil = silhouette_score(Xs, labels)
        sil_scores.append(sil)
        labels_for_k[k] = labels
        centers_for_k[k] = centers

    # Save elbow
    plt.figure()
    plt.plot(ks, wcss, marker='o')
    plt.xlabel('k')
    plt.ylabel('WCSS (inertia)')
    plt.title('Elbow Method (Iris)')
    plt.savefig(out_dir + '/iris_elbow.png', bbox_inches='tight')
    plt.close()

    # Silhouette
    plt.figure()
    plt.plot(ks, sil_scores, marker='o')
    plt.xlabel('k')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Scores (Iris)')
    plt.savefig(out_dir + '/iris_silhouette.png', bbox_inches='tight')
    plt.close()

    best_k = ks[int(np.argmax(sil_scores))]
    best_labels = labels_for_k[best_k]
    best_centers = centers_for_k[best_k]

    # PCA
    pca = PCA(n_components=2, random_state=42)
    Xp = pca.fit_transform(Xs)
    centers_pca = pca.transform(best_centers)

    plt.figure(figsize=(6,5))
    plt.scatter(Xp[:,0], Xp[:,1], c=best_labels, cmap='tab10', s=40, edgecolor='k')
    plt.scatter(centers_pca[:,0], centers_pca[:,1], c='red', marker='x', s=100)
    plt.title(f'Iris clustering (k={best_k}) - PCA projection')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.savefig(out_dir + f'/iris_pca_clusters_k{best_k}.png', bbox_inches='tight')
    plt.close()

    # cluster counts vs true labels
    import numpy as _np
    mapping = {}
    for cluster in range(best_k):
        counts = _np.bincount(y[best_labels==cluster], minlength=3)
        mapping[cluster] = counts.tolist()

    with open(out_dir + '/analysis.txt', 'w') as af:
        af.write('Iris K-Means clustering analysis\n')
        af.write('=================================\n\n')
        af.write('Experimented k values: ' + str(ks) + '\n')
        af.write('WCSS per k: ' + str(wcss) + '\n')
        af.write('Silhouette scores per k (2..6): ' + str(sil_scores) + '\n')
        af.write('Chosen k (by max silhouette): ' + str(best_k) + '\n\n')
        af.write('Cluster -> true-label counts (labels 0=setosa,1=versicolor,2=virginica):\n')
        for c, counts in mapping.items():
            af.write(f'  Cluster {c}: ' + str(counts) + '\n')
        af.write('\nInterpretation:\n')
        af.write('The chosen k groups points that mostly align with species; setosa is usually perfectly separated.\n')
        af.write('Versicolor and virginica may mix depending on the clustering boundaries. Silhouette score was used\n')
        af.write('to select the k with best average cluster separation.\n')
        af.write('\nNotes:\n- Algorithm implemented uses NumPy only for core K-Means logic.\n- PCA was used to reduce to 2 dimensions for plotting.\n')

    return {
        'elbow': out_dir + '/iris_elbow.png',
        'silhouette': out_dir + '/iris_silhouette.png',
        'pca_clusters': out_dir + f'/iris_pca_clusters_k{best_k}.png',
        'analysis': out_dir + '/analysis.txt',
        'best_k': int(best_k)
    }

if __name__ == '__main__':
    out = run_iris_pipeline('.')
    print('Generated:', out)
