from audio import load_wav_mono, log_mel_spectrogram, CharTokenizer
import matplotlib.pyplot as plt
from encoding import get_positional_encoding
import numpy as np

from model import scaled_dot_attention, causal_mask

#wav = load_wav_mono("./outputs/voice_Connor_Ryan_20250505_124836.wav")
#spectr = log_mel_spectrogram(wav)

# posenc = get_positional_encoding(50, 8)

# plt.figure(figsize=(8, 5))
# plt.imshow(posenc, aspect='auto', origin='lower')
# plt.title("Positional Encoding: 0–50 positions × 8 dims")
# plt.xlabel("Embedding dimension")
# plt.ylabel("Position index")
# plt.colorbar(label="Value")
# plt.tight_layout()
# plt.show()

np.random.seed(42)
X = np.array([[1, 0, 1, 0],
                  [0, 2, 0, 2],
                  [1, 1, 1, 1]], dtype=float)


d = X.shape[1]
Wq = np.random.randn(d, d) * 0.2
Wk = np.random.randn(d, d) * 0.2
Wv = np.random.randn(d, d) * 0.2


Q = X @ Wq  # (T, d)
K = X @ Wk  # (T, d)
V = X @ Wv  # (T, d)

print("Q shape:", Q.shape, "K shape:", K.shape, "V shape:", V.shape)

out = scaled_dot_attention(Q, K, V)
print("Output shape:", out.shape)


m = causal_mask(T_q=X.shape[0])
out_masked = scaled_dot_attention(Q, K, V, mask=m)
print("Masked output shape:", out_masked.shape)
print("Masked output:", out_masked)