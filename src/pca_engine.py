import numpy as np 

class CustomPCA:
    def __init__(self,n_components,method="svd"):
        self.n_components = n_components
        self.method = method
        self.mean_ = None
        self.explained_variance_ratio_ = None
        self.components_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_
        if self.method == "evd":
            sigma = np.cov(X_centered, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(sigma)
            sorted_indices = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[sorted_indices]
            eigenvectors = eigenvectors[:, sorted_indices]

        elif self.method == "svd":
            U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
            eigenvalues = (S ** 2) / (X.shape[0] - 1)
            eigenvectors = Vt.T
        else:
            raise ValueError("Invalid method. Choose 'evd' or 'svd'.")

        self.explained_variance_ratio_ = eigenvalues[:self.n_components] / np.sum(eigenvalues)
        self.components_ = eigenvectors[:, :self.n_components]
        
        return self
    
    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("Model must be fitted before calling transform.")
        X_centered = X - self.mean_
        return X_centered @ self.components_

    def inverse_transform(self, Z):
        if self.components_ is None:
            raise RuntimeError("Model must be fitted before calling inverse_transform.")
        return Z @ self.components_.T + self.mean_