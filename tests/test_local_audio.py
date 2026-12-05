"""Synthetic tests for the standalone local audio path."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from extraction import local_audio
from models.contracts import AUDIO_SAMPLE_RATE_HZ, RAW_AUDIO_SAMPLES


def test_local_audio_does_not_require_server_or_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROJECT_N_SYNTHETIC_ONLY", raising=False)
    source = tmp_path / "synthetic.wav"
    sf.write(source, np.zeros((RAW_AUDIO_SAMPLES + 100, 2)), AUDIO_SAMPLE_RATE_HZ)

    def fake_extract(block: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        assert len(block) == RAW_AUDIO_SAMPLES
        return np.zeros((500, 512), dtype=np.float32), {}

    monkeypatch.setattr(local_audio, "extract_acoustic_latent", fake_extract)
    result = local_audio.extract_local_audio(source, tmp_path / "private")
    manifest = json.loads((result / "manifest.json").read_text())
    assert manifest["complete_windows"] == 1
    assert manifest["channels"] == 2
    assert manifest["discarded_tail_samples"] == 100
    assert manifest["source_attribution"] == "unknown"
    assert len(list(result.glob("*.npy"))) == 2
    assert np.load(result / "00000000-000.npy", allow_pickle=False).shape == (500, 512)


def test_local_audio_rejects_checkout(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    source = tmp_path / "synthetic.wav"
    source.touch()
    with pytest.raises(ValueError, match="outside Git"):
        local_audio.extract_local_audio(source, tmp_path / "private")
