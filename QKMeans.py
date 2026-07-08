
# 0. Adjust parameters
NUM_CLUSTERS = [2, 3, 4]  # Number of clusters for K-Means (Experiment with 2, 3, 4)
MAX_ITER = [5, 10, 20]         # Maximum number of iterations for the algorithm (Experiment with 5, 10, 20)
FEATURE_X_INDEX = 2    # Index of the feature for the x-axis (0 to 3 for Iris)
FEATURE_Y_INDEX = 3    # Index of the feature for the y-axis (0 to 3 for Iris)

# 1. Import any other required libraries (e.g., numpy, scikit-learn)
import numpy as np
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plot
from sklearn.preprocessing import StandardScaler

iris = load_iris()
data = iris.data

for num_clusters in NUM_CLUSTERS:
    for max_iter in MAX_ITER:

        kmeans = KMeans(n_clusters=num_clusters, max_iter=max_iter, random_state=0, init='random', n_init=1)
        kmeans.fit(data)

        petal_length = data[:, FEATURE_X_INDEX]
        petal_width = data[:, FEATURE_Y_INDEX]

        labels = kmeans.labels_
        centers = kmeans.cluster_centers_

        plot.figure(figsize=(10, 10))

        plot.scatter(petal_length, petal_width, c=labels, cmap='viridis', 
                s=50, alpha=0.7, edgecolor='k')
    
        plot.scatter(centers[:, 2], centers[:, 3], c='red', marker='X', 
                s=200, edgecolor='black', label='Centroids')
    
        plot.xlabel('Petal Length')
        plot.ylabel('Petal Width')
        plot.title(f'K-Means Clustering (clusters={num_clusters}, max_iter={max_iter})')
        plot.legend()
        plot.tight_layout()
        plot.savefig(f'kmeans_clusters_{num_clusters},_max_iter_{max_iter}.png', dpi=150, bbox_inches='tight')
        plot.close()