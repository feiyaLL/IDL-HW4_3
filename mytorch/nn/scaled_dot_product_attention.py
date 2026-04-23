import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    def __init__(self):
        self.eps = 1e10  # DO NOT MODIFY
        self.softmax = Softmax(dim=-1)
        
    def forward(self, Q, K, V, mask=None):
        self.Q = Q
        self.K = K
        self.V = V
        
        # d_k is the last dimension of Q
        self.d_k = Q.shape[-1]
        
        # Scaled dot product: Q @ K^T / sqrt(d_k)
        scaled_dot_product = Q @ np.swapaxes(K, -2, -1) / np.sqrt(self.d_k)
        
        # Apply mask before softmax if provided
        if mask is not None:
            scaled_dot_product = np.where(mask, -self.eps, scaled_dot_product)

        # Compute attention scores
        self.attention_scores = self.softmax.forward(scaled_dot_product)

        # Calculate final output
        output = self.attention_scores @ V

        return output
    
    def backward(self, d_output):
        # Gradient for V: A^T @ d_output
        d_V = np.swapaxes(self.attention_scores, -2, -1) @ d_output
        
        # Gradient for attention scores
        d_attention_scores = d_output @ np.swapaxes(self.V, -2, -1)
        
        # Backprop through softmax
        d_scaled_dot_product = self.softmax.backward(d_attention_scores)
        
        # Scale by 1/sqrt(d_k)
        d_scaled_dot_product = d_scaled_dot_product / np.sqrt(self.d_k)
        
        # Gradient for Q and K
        d_Q = d_scaled_dot_product @ self.K
        d_K = np.swapaxes(d_scaled_dot_product, -2, -1) @ self.Q
        
        return d_Q, d_K, d_V