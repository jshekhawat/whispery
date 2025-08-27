import numpy as np


def get_positional_encoding(max_len: int, dim: int) -> np.ndarray:
    positions = np.arange(max_len)[:, np.newaxis]

    dims = np.arange(dim)[np.newaxis, :]
    rates = 1 / np.power(10000, (2*(dims // 2))/ dim)

    angles = positions * rates

    pe = np.zeros_like(angles)
    #sin for evens, cos for odds
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])

    return pe.astype(np.float32)
