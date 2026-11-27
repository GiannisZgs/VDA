"""SimVowels and SimCoupled at demo scale, and their Fourier-band decomposition.

The two generators follow the DecVAE simulation scripts (scripts/simulations/simulated_vowels.py and
simulated_coupled.py of https://github.com/GiannisZgs/DecVAE, Apache-2.0) with the same constants; only
the number of sequences is smaller, so that the demo runs on a CPU in minutes.

Each sequence is 4 s at 16 kHz and is made of 40 segments of 0.1 s. Every segment carries its own
value of the generative factors (the vowel in SimVowels; the coupling lag and the gain in SimCoupled),
so a segment is the unit the demo encodes: one segment = one input x.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, lfilter

F_S = 16000
SEGMENT_LEN = 1600            # 0.1 s
N_SEGMENTS = 40               # 4 s sequences

# ------------------------------------------------------------------ SimVowels
FORMANTS = {                  # canonical F1, F2, F3 (Hz) of the five vowels
    'a': [710, 1100, 2540],
    'e': [550, 1770, 2490],
    'I': [400, 1920, 2560],
    'aw': [590, 880, 2540],
    'u': [310, 870, 2250],
}
VOWELS = list(FORMANTS)
FORMANT_BANDWIDTHS = [200, 200, 200]
AMPLITUDES = [1.0, 0.5, 0.3]
F0_BASE = 120
NUM_FFT_BINS = 2048
SNR_DB_VOWELS = 15
# vocal tract length factors of the training speakers (one value per speaker: the range midpoint)
SPEAKER_RANGES = [(0.7, 0.73), (0.78, 0.81), (0.82, 0.85), (0.86, 0.89), (0.94, 0.97),
                  (1.02, 1.05), (1.1, 1.13), (1.14, 1.17), (1.18, 1.21), (1.26, 1.29)]


def _bandpass(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return lfilter(b, a, data)


def _add_noise(signal, snr_db, rng):
    signal = signal / np.max(np.abs(signal))
    noise_power = np.mean(signal ** 2) / 10 ** (snr_db / 10)
    return signal + rng.normal(0, np.sqrt(noise_power), signal.shape)


def _vowel_segment(vowel, vt_factor, rng):
    """One 0.1 s vowel: formant-filtered noise convolved with a pulse-train excitation, plus noise."""
    freqs = [f / vt_factor for f in FORMANTS[vowel]]
    f0 = F0_BASE / vt_factor
    white = rng.normal(0, 1, SEGMENT_LEN)
    sig = np.zeros(SEGMENT_LEN)
    for f, amp, bw in zip(freqs, AMPLITUDES, FORMANT_BANDWIDTHS):
        sig += amp * _bandpass(white, f - bw / 2, f + bw / 2, F_S)
    pulses = np.zeros(SEGMENT_LEN)
    step = int(F_S / f0)
    for i in range(0, SEGMENT_LEN, step):
        n = min(step, SEGMENT_LEN - i)
        pulses[i:i + n] = rng.normal(0, 1, n)
    pulses = _bandpass(pulses, 65, F_S / 2 - 1, F_S)
    spec = np.fft.fft(sig, n=NUM_FFT_BINS) * np.fft.fft(pulses, n=NUM_FFT_BINS)
    return _add_noise(np.fft.ifft(spec).real[:SEGMENT_LEN], SNR_DB_VOWELS, rng)


@dataclass
class SimData:
    name: str
    segments: np.ndarray          # (N, 1600) waveforms, one row per 0.1 s segment
    factors: dict                 # factor name -> (N,) integer labels
    factor_levels: dict           # factor name -> list of level names
    sequence: np.ndarray          # (N,) index of the 4 s sequence the segment comes from


def sim_vowels(n_sequences=60, seed=0) -> SimData:
    """SimVowels: 5 vowels, 10 speakers (vocal tract length); one vowel per 0.1 s segment."""
    rng = np.random.default_rng(seed)
    pick = random.Random(seed)
    segs, vowel, speaker, seq = [], [], [], []
    for s in range(n_sequences):
        spk = s % len(SPEAKER_RANGES)                     # every speaker gets the same number of sequences
        vt = float(np.mean(SPEAKER_RANGES[spk]))
        for _ in range(N_SEGMENTS):
            v = pick.randrange(len(VOWELS))
            segs.append(_vowel_segment(VOWELS[v], vt, rng))
            vowel.append(v); speaker.append(spk); seq.append(s)
    vt_levels = [f"vt {np.mean(r):.3f}" for r in SPEAKER_RANGES]
    return SimData("SimVowels", np.array(segs, dtype=np.float32),
                   {"vowel": np.array(vowel), "speaker": np.array(speaker)},
                   {"vowel": VOWELS, "speaker": vt_levels}, np.array(seq))


# ------------------------------------------------------------------ SimCoupled
AR_COEFS = [1.0, -0.95 * np.sqrt(2), 0.9025]   # x(t) = 0.95 sqrt(2) x(t-1) - 0.9025 x(t-2) + w1(t)
X_STD_DING = 3.28
COUPLING = 0.5
SIGMA_Y = 1.0 / X_STD_DING
SNR_DB_COUPLED = 10
BURN_IN = 1024
LAG_LEVELS = [2, 4, 8, 16, 32]
GAIN_LEVELS_DB = [-4, -2, 0, 2, 4]
GAIN_JITTER_DB = 1.0
CORR_SIGMA = 1.0


def _joint_class_probs(n, sigma):
    if sigma is None:
        return np.full((n, n), 1.0 / n ** 2)
    i, j = np.meshgrid(range(n), range(n), indexing="ij")
    p = np.exp(-(i - j) ** 2 / (2 * sigma ** 2))
    return p / p.sum()


def sim_coupled(n_sequences=60, seed=2026, correlated=True) -> SimData:
    """SimCoupled: m = x + y with y(t) = c x(t - k) + noise; factors: coupling lag k and gain (5 levels each)."""
    rng = np.random.default_rng(seed)
    probs = _joint_class_probs(len(LAG_LEVELS), CORR_SIGMA if correlated else None)
    n = SEGMENT_LEN * N_SEGMENTS
    segs, lag, gain, seq = [], [], [], []
    for s in range(n_sequences):
        x = lfilter([1.0], AR_COEFS, rng.normal(size=BURN_IN + n)) / X_STD_DING
        flat = rng.choice(probs.size, size=N_SEGMENTS, p=probs.ravel())
        for t, (lc, gc) in enumerate(zip(flat // probs.shape[1], flat % probs.shape[1])):
            a = BURN_IN + t * SEGMENT_LEN
            k = LAG_LEVELS[lc]
            y = COUPLING * x[a - k:a - k + SEGMENT_LEN] + SIGMA_Y * rng.normal(size=SEGMENT_LEN)
            m = x[a:a + SEGMENT_LEN] + y
            m = m / m.std()
            noise = rng.normal(size=SEGMENT_LEN) * 10 ** (-SNR_DB_COUPLED / 20)
            g_db = GAIN_LEVELS_DB[gc] + rng.uniform(-GAIN_JITTER_DB, GAIN_JITTER_DB)
            segs.append(10 ** (g_db / 20) * (m + noise))
            lag.append(lc); gain.append(gc); seq.append(s)
    return SimData("SimCoupled", np.array(segs, dtype=np.float32),
                   {"lag": np.array(lag), "gain": np.array(gain)},
                   {"lag": [f"k={k}" for k in LAG_LEVELS], "gain": [f"{g:+d} dB" for g in GAIN_LEVELS_DB]},
                   np.array(seq))


# ------------------------------------------------------------------ decomposition and features
BAND_EDGES = np.array([0.0, 1000.0, 2200.0, F_S / 2])   # low / mid / high band (Hz)


def equal_power_bands(segments: np.ndarray, n_bands: int = 3) -> np.ndarray:
    """Band edges (Hz) that split the average power spectrum of the data into n_bands equal parts."""
    P = (np.abs(np.fft.rfft(segments, axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(segments.shape[1], 1 / F_S)
    c = np.cumsum(P) / P.sum()
    inner = [float(f[np.searchsorted(c, q / n_bands)]) for q in range(1, n_bands)]
    return np.array([0.0] + inner + [F_S / 2])


def fourier_decompose(segments: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Split each segment into band components with ideal (zero-phase) band-pass filters in the FFT
    domain. The components are exactly orthogonal and sum exactly to the segment: (C, N, 1600)."""
    X = np.fft.rfft(segments, axis=1)
    f = np.fft.rfftfreq(segments.shape[1], 1 / F_S)
    comps = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        keep = (f >= lo) & ((f < hi) | (hi == edges[-1]))
        comps.append(np.fft.irfft(X * keep, n=segments.shape[1], axis=1))
    return np.stack(comps).astype(np.float32)


N_FEATURE_BINS = 100          # 80 Hz per bin from 0 to 8 kHz


def log_spectrum(signals: np.ndarray, floor: float) -> np.ndarray:
    """Log power spectrum in 100 bins of 80 Hz: the input features of the encoder, (..., 100)."""
    P = np.abs(np.fft.rfft(signals, axis=-1)) ** 2
    P = P[..., :N_FEATURE_BINS * 8].reshape(*P.shape[:-1], N_FEATURE_BINS, 8).mean(-1)
    return np.log10(P + floor)


def features(data: SimData, edges: np.ndarray = BAND_EDGES):
    """Decompose every segment and compute the encoder inputs.

    Returns x (N, 100) for the originals, xc (C, N, 100) for the components (standardized together,
    per frequency bin) and the components' waveforms (C, N, 1600).
    """
    import torch
    comps = fourier_decompose(data.segments, edges)
    floor = 1e-6 * float((np.abs(np.fft.rfft(data.segments, axis=1)) ** 2).mean())
    fx, fc = log_spectrum(data.segments, floor), log_spectrum(comps, floor)
    allf = np.concatenate([fx[None], fc]).reshape(-1, fx.shape[-1])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    as_t = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    return as_t(fx), as_t(fc), comps
