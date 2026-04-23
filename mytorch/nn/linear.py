import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        self.W = np.zeros((out_features, in_features))
        self.b = np.zeros(out_features)

    def init_weights(self, W, b):
        self.W = W
        self.b = b

    def forward(self, A):
        self.A = A
        self.input_shape = A.shape
        A_flat = A.reshape(-1, A.shape[-1])
        Z_flat = A_flat @ self.W.T + self.b
        Z = Z_flat.reshape(*self.input_shape[:-1], -1)
        return Z

    def backward(self, dLdZ):
        dLdZ_flat = dLdZ.reshape(-1, dLdZ.shape[-1])
        A_flat = self.A.reshape(-1, self.A.shape[-1])
        
        self.dLdW = dLdZ_flat.T @ A_flat
        self.dLdb = dLdZ_flat.sum(axis=0)
        dLdA_flat = dLdZ_flat @ self.W
        
        self.dLdA = dLdA_flat.reshape(self.input_shape)
        return self.dLdA