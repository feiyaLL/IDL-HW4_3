import numpy as np


class Softmax:
    def __init__(self, dim=-1):
        self.dim = dim

    def forward(self, Z):
        if self.dim > len(Z.shape) or self.dim < -len(Z.shape):
            raise ValueError("Dimension to apply softmax to is greater than the number of dimensions in Z")
        
        # Numerical stability: subtract max along dim
        Z_shifted = Z - np.max(Z, axis=self.dim, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        self.A = exp_Z / np.sum(exp_Z, axis=self.dim, keepdims=True)
        return self.A

    def backward(self, dLdA):
        # Move softmax dim to last position
        A = np.moveaxis(self.A, self.dim, -1)
        dLdA_moved = np.moveaxis(dLdA, self.dim, -1)
        
        # Save original shape, flatten to 2D
        orig_shape = A.shape
        C = orig_shape[-1]
        A_flat = A.reshape(-1, C)
        dLdA_flat = dLdA_moved.reshape(-1, C)
        
        # Compute gradient for each sample
        batch_size = A_flat.shape[0]
        dLdZ_flat = np.zeros_like(A_flat)
        
        for i in range(batch_size):
            a = A_flat[i].reshape(-1, 1)  # (C, 1)
            J = np.diagflat(a) - a @ a.T   # (C, C)
            dLdZ_flat[i] = dLdA_flat[i] @ J
        
        # Reshape back and move dim back
        dLdZ = dLdZ_flat.reshape(orig_shape)
        dLdZ = np.moveaxis(dLdZ, -1, self.dim)
        
        return dLdZ