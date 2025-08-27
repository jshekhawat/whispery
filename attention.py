import math
import numpy as np

def softmax(x, axis=-1):
    # Stable softmax
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def scaled_dot_attention(Q: np.ndarray,
                         K: np.ndarray,
                         V: np.ndarray,
                         mask: np.ndarray | None = None) -> np.ndarray:
    """Compute scaled dot-product attention."""
    d_k = Q.shape[-1]
    scores = Q @ K.T / math.sqrt(d_k)

    #mask
    if mask is not None:
        scores += mask  

    probs = softmax(scores, axis=1)
    output = probs @ V 
    return output

def causal_mask(T_q: int, T_k: int | None = None) -> np.ndarray:
    """for decoding only?"""
    if T_k is None:
        T_k = T_q
    m = np.triu(np.ones((T_q, T_k), dtype=np.float32), k=1)
    return np.where(m == 1.0, -1e9, 0.0)  


class MultiHeadAttention:
    def __init__(self, num_heads: int, d_model: int):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        # Initialize weights
        self.Wq = np.random.randn(d_model, d_model) * 0.2
        self.Wk = np.random.randn(d_model, d_model) * 0.2
        self.Wv = np.random.randn(d_model, d_model) * 0.2
        self.Wo = np.random.randn(d_model, d_model) * 0.2

    def split_heads(self, x: np.ndarray) -> np.ndarray:
        """Split the last dimension into (num_heads, d_k)."""
        T = x.shape[0]
        x = x.reshape(T, self.num_heads, self.d_k)
        return x.transpose(1, 0, 2) 

    def combine_heads(self, x: np.ndarray) -> np.ndarray:
        """Combine heads back to original shape."""
        x = x.transpose(1, 0, 2) 
        T = x.shape[0]
        return x.reshape(T, self.d_model) 

    def __call__(self,
                 Q: np.ndarray,
                 K: np.ndarray,
                 V: np.ndarray,
                 mask: np.ndarray | None = None) -> np.ndarray:
        
        Q_proj = Q @ self.Wq
        K_proj = K @ self.Wk
        V_proj = V @ self.Wv

        # Split into multiple heads
        Q_split = self.split_heads(Q_proj)
        K_split = self.split_heads(K_proj)
        V_split = self.split_heads(V_proj)

        if mask is not None:
            mask = np.expand_dims(mask, axis=0)
        
        out_h = scaled_dot_attention(Q_split, K_split, V_split, mask)
        out = self.combine_heads(out_h) 
        out = out @ self.Wo
        return out