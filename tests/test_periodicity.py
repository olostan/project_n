"""Pitch checks against synthetic signals with known fundamentals."""

import subprocess
import sys

import numpy as np
import pytest

from extraction.audio_pitch import extract_pitch_features
from extraction.periodicity import estimate_f0, periodic_fraction

SR = 48000


def _harmonic(f0: float, seconds: float = 5.0, harmonics: int = 8) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, harmonics + 1))
    noise = np.random.default_rng(0).normal(0, 1e-3, len(t))
    return np.asarray(0.2 * tone + noise, dtype=np.float32)


@pytest.mark.parametrize("f0", [80, 120, 250, 400, 550, 650, 800, 1000, 1500, 1900])
@pytest.mark.parametrize("harmonics", [1, 8])
def test_f0_has_no_octave_errors(f0: int, harmonics: int) -> None:
    pitch = extract_pitch_features(_harmonic(f0, harmonics=harmonics))[:490, 0]
    assert np.mean(np.abs(pitch / f0 - 1) < 0.02) > 0.98


def test_noise_and_silence_are_unvoiced() -> None:
    noise = np.random.default_rng(1).normal(0, 0.1, SR).astype(np.float32)
    assert periodic_fraction(noise, SR) < 0.05
    assert periodic_fraction(np.zeros(SR, dtype=np.float32), SR) == 0.0
    assert estimate_f0(np.zeros(2048), SR) == (0.0, 0.0)
    assert periodic_fraction(np.zeros(10), SR) == 0.0


def test_audio_path_does_not_load_video_or_model_libraries() -> None:
    code = (
        "import sys, extraction.local_audio; "
        "print([m for m in ('cv2', 'mediapipe', 'mlx') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr
