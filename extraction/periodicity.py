"""Single-frame fundamental-frequency estimate shared by pitch tracking and quality checks."""

import numpy as np

# Children's squeals exceed adult speech pitch; a 600 Hz ceiling reported them an octave low.
F0_MIN_HZ = 50.0
F0_MAX_HZ = 2000.0
VOICING_THRESHOLD = 0.35
MIN_VOICED_RMS = 0.005
# The shortest lag within this fraction of the best peak is the period; later ones are multiples.
_PEAK_TOLERANCE = 0.9


def estimate_f0(frame: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (f0_hz, periodicity in [0, 1]), or (0.0, 0.0) when no period is found.

    Periodicity describes the signal only: a fan or a television can be periodic too.
    """
    samples = np.asarray(frame, dtype=np.float64)
    samples = samples - np.mean(samples)
    n = len(samples)
    max_lag = min(int(sr / F0_MIN_HZ), n - 2)
    min_lag = int(sr / F0_MAX_HZ)
    if max_lag <= min_lag or float(np.sqrt(np.mean(samples**2))) <= MIN_VOICED_RMS:
        return 0.0, 0.0

    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(samples, size)
    corr = np.fft.irfft(np.abs(spectrum) ** 2, size)[: max_lag + 2]
    # Normalise by the energy of the two overlapping segments, so long lags are not penalised.
    energy = np.concatenate([[0.0], np.cumsum(samples**2)])
    lags = np.arange(max_lag + 2)
    overlap = np.sqrt(energy[n - lags] * (energy[n] - energy[lags]))
    nac = corr / np.maximum(overlap, 1e-12)

    candidates = np.arange(max(min_lag, 1), max_lag + 1)
    is_peak = (nac[candidates] > nac[candidates - 1]) & (nac[candidates] >= nac[candidates + 1])
    peaks = candidates[is_peak & (nac[candidates] > VOICING_THRESHOLD)]
    if len(peaks) == 0:
        return 0.0, 0.0
    lag = int(peaks[nac[peaks] >= _PEAK_TOLERANCE * np.max(nac[peaks])][0])

    before, peak, after = (float(nac[lag + offset]) for offset in (-1, 0, 1))
    curvature = before - 2.0 * peak + after
    shift = 0.5 * (before - after) / curvature if abs(curvature) > 1e-12 else 0.0
    return float(sr / (lag + shift)), min(peak, 1.0)


def periodic_fraction(audio: np.ndarray, sr: int, frame_len: int = 2048) -> float:
    """Fraction of up to 50 evenly spaced frames that contain a detectable period."""
    if len(audio) < frame_len:
        return 0.0
    count = min(50, len(audio) // frame_len)
    starts = np.linspace(0, len(audio) - frame_len, count).astype(int)
    return float(np.mean([estimate_f0(audio[s : s + frame_len], sr)[0] > 0 for s in starts]))
