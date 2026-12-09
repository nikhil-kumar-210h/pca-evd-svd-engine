from src.pca_engine import CustomPCA
import numpy as np
import pandas as pd
data = pd.read_csv("data/fashion-mnist_train.csv")
X = data.drop("label", axis=1).values
pca_evd = CustomPCA(n_components=84, method="evd").fit(X)
pca_svd = CustomPCA(n_components=84, method="svd").fit(X)

Z = pca_svd.transform(X[:5])
X_recon = pca_svd.inverse_transform(Z)

print("Z shape:", Z.shape)
print("Recon shape:", X_recon.shape)
assert np.allclose(
    pca_evd.explained_variance_ratio_,
    pca_svd.explained_variance_ratio_
), "EVD and SVD results do not match!"

print("EVD and SVD eigenvalues match successfully!")