from .linear import Linear
from .scaled_dot_product_attention import ScaledDotProductAttention
import numpy as np

class MultiHeadAttention:
    def __init__(self, embed_dim, num_heads):
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.attention = ScaledDotProductAttention()
        
        self.q_proj   = Linear(embed_dim, embed_dim)
        self.k_proj   = Linear(embed_dim, embed_dim)
        self.v_proj   = Linear(embed_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def init_weights(self, Wq, bq, Wk, bk, Wv, bv, Wo, bo):
        self.q_proj.init_weights(Wq, bq)
        self.k_proj.init_weights(Wk, bk)
        self.v_proj.init_weights(Wv, bv)
        self.out_proj.init_weights(Wo, bo)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        self.N = query.shape[0]
        self.L = query.shape[1]
        self.S = key.shape[1]
        self.E = query.shape[2]
        
        # Project inputs
        q = self.q_proj.forward(query)
        k = self.k_proj.forward(key)
        v = self.v_proj.forward(value)

        # Reshape for multiple heads
        q = self._split_heads(q)  # (N, num_heads, L, E // num_heads)
        k = self._split_heads(k)  # (N, num_heads, S, E // num_heads)
        v = self._split_heads(v)  # (N, num_heads, S, E // num_heads)

        # Combine padding and causal masks
        mask = self._merge_masks(key_padding_mask, attn_mask)

        # Apply attention
        attn_output = self.attention.forward(q, k, v, mask)

        # Merge heads
        attn_output = self._concat_heads(attn_output)  # (N, L, E)

        # Final projection
        output = self.out_proj.forward(attn_output)

        return output

    def backward(self, d_output):
        # Backpropagate through output projection
        d_attn_output = self.out_proj.backward(d_output)

        # Undo head merging: split back into heads
        d_attn_output = self._split_heads(d_attn_output)

        # Backpropagate through attention
        d_q, d_k, d_v = self.attention.backward(d_attn_output)

        # Merge head gradients
        d_q = self._concat_heads(d_q)
        d_k = self._concat_heads(d_k)
        d_v = self._concat_heads(d_v)

        # Backpropagate through input projections
        d_q = self.q_proj.backward(d_q)
        d_k = self.k_proj.backward(d_k)
        d_v = self.v_proj.backward(d_v)

        return d_q, d_k, d_v

    def _merge_masks(self, key_padding_mask, attn_mask):
        if key_padding_mask is None and attn_mask is None:
            return None
        
        # key_padding_mask: (N, S) -> (N, 1, 1, S)
        if key_padding_mask is not None:
            key_mask = key_padding_mask[:, np.newaxis, np.newaxis, :]  # (N, 1, 1, S)
        else:
            key_mask = np.zeros((self.N, 1, 1, self.S), dtype=bool)
        
        # attn_mask: (L, S) -> (1, 1, L, S)
        if attn_mask is not None:
            attention_mask = attn_mask[np.newaxis, np.newaxis, :, :]  # (1, 1, L, S)
        else:
            attention_mask = np.zeros((1, 1, self.L, self.S), dtype=bool)
        
        # Combine masks with OR
        combined_mask = key_mask | attention_mask
        
        return combined_mask

    def _split_heads(self, x):
        # (N, seq_len, E) -> (N, seq_len, num_heads, E // num_heads)
        x = x.reshape(x.shape[0], x.shape[1], self.num_heads, self.E // self.num_heads)
        # (N, seq_len, num_heads, E // num_heads) -> (N, num_heads, seq_len, E // num_heads)
        x = np.swapaxes(x, 1, 2)
        return x

    def _concat_heads(self, x):
        # (N, num_heads, seq_len, E // num_heads) -> (N, seq_len, num_heads, E // num_heads)
        x = np.swapaxes(x, 1, 2)
        # (N, seq_len, num_heads, E // num_heads) -> (N, seq_len, E)
        x = x.reshape(x.shape[0], x.shape[1], self.embed_dim)
        return x