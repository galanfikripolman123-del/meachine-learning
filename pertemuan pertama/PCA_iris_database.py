from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

# ======================
# 1. Load dataset Iris
# ======================
data = load_iris()
X = data.data

# ======================
# 2. PCA (reduksi dimensi)
# ======================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# ======================
# 3. Visualisasi
# ======================
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=data.target)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA pada Iris Dataset")
plt.show()