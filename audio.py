
import math
import numpy as np
from dataclasses import dataclass
from typing import List
from scipy.io import wavfile
from scipy.signal import stft, resample_poly, get_window

TARGET_SR = 16000
N_FFT = 400
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 80
FMIN = 0.0
FMAX = 8000.0

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)

def mel_to_hz(m):
    return 700.0 * (10**(m / 2595.0) - 1.0)

def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)

    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center > left:
            fb[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)

    enorm = 2.0 / (hz[2:n_mels + 2] - hz[:n_mels])
    fb *= enorm[:, None]
    return fb

def load_wav_mono(path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    sr, audio = wavfile.read(path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.dtype != np.float32:
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        else:
            audio = audio.astype(np.float32)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        up, down = target_sr // g, sr // g
        audio = resample_poly(audio, up, down).astype(np.float32)
    return audio

def stft_mag(x: np.ndarray, n_fft=N_FFT, hop=HOP_LENGTH, win_length=WIN_LENGTH) -> np.ndarray:
    window = get_window("hann", win_length, fftbins=True)
    _, _, Zxx = stft(x, fs=TARGET_SR, nperseg=win_length, noverlap=win_length - hop, nfft=n_fft, window=window, boundary=None, padded=False)
    return np.abs(Zxx)

def log_mel_spectrogram(x: np.ndarray,
                        sr: int = TARGET_SR,
                        n_fft: int = N_FFT,
                        hop: int = HOP_LENGTH,
                        win_length: int = WIN_LENGTH,
                        n_mels: int = N_MELS,
                        fmin: float = FMIN,
                        fmax: float = FMAX,
                        eps: float = 1e-10) -> np.ndarray:
    mag = stft_mag(x, n_fft=n_fft, hop=hop, win_length=win_length)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    mel = np.dot(fb, mag)
    log_mel = np.log(mel + eps).astype(np.float32)
    log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-6)
    return log_mel

PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"

@dataclass
class CharTokenizer:
    vocab: List[str]
    stoi: dict
    itos: dict

    @classmethod
    def basic_english(cls):
        base_chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?'-/()[]{}\"")
        tokens = [PAD, BOS, EOS, UNK] + base_chars
        stoi = {tok: i for i, tok in enumerate(tokens)}
        itos = {i: tok for tok, i in stoi.items()}
        return cls(tokens, stoi, itos)

    def encode(self, text: str) -> List[int]:
        ids = [self.stoi[BOS]]
        for ch in text:
            ids.append(self.stoi.get(ch, self.stoi[UNK]))
        ids.append(self.stoi[EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            tok = self.itos.get(i, UNK)
            if tok in (BOS, EOS, PAD):
                continue
            out.append(tok)
        return "".join(out)
