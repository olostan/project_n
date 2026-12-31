"""Unattended local audio baseline; no server, vault, model activation or network."""

import argparse
import hashlib
import json
import stat
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from extraction.audio_pipeline import extract_acoustic_latent
from extraction.periodicity import F0_MAX_HZ, F0_MIN_HZ
from models.contracts import AUDIO_SAMPLE_RATE_HZ, RAW_AUDIO_SAMPLES


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _outside_checkout(path: Path) -> None:
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError("Private research input and output must be outside Git checkouts.")


def extract_local_audio(source: Path, data_root: Path) -> Path:
    """Persist complete audio feature windows and manifest; no padded tail or source labels."""
    source = source.resolve(strict=True)
    data_root = data_root.expanduser().resolve()
    _outside_checkout(source)
    _outside_checkout(data_root)
    if not source.is_file():
        raise ValueError("Select a local audio file.")
    data_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if stat.S_IMODE(data_root.stat().st_mode) & 0o077:
        raise ValueError("Choose a private directory or set its permissions to 0700.")

    digest = _digest(source)
    with sf.SoundFile(str(source)) as audio:
        if audio.format not in {"WAV", "WAVEX", "FLAC"} or audio.samplerate != AUDIO_SAMPLE_RATE_HZ:
            raise ValueError("Initial baseline accepts 48 kHz WAV or FLAC audio.")
        window_count, tail = divmod(audio.frames, RAW_AUDIO_SAMPLES)
        if window_count == 0:
            raise ValueError("At least one complete five-second audio window is required.")

        # A unique run directory allows repeated experiments on the same recording.
        # Only publish the result directory once every window and the manifest exist.
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=data_root) as staging:
            stage = Path(staging) / "result"
            stage.mkdir(mode=0o700)
            for index in range(window_count):
                block = audio.read(RAW_AUDIO_SAMPLES, dtype="float32", always_2d=True)
                if len(block) != RAW_AUDIO_SAMPLES or not np.isfinite(block).all():
                    raise ValueError("Incomplete or invalid audio window.")
                for channel in range(audio.channels):
                    features, _ = extract_acoustic_latent(block[:, channel])
                    if not np.isfinite(features).all():
                        raise ValueError("Nonfinite extracted features.")
                    np.save(stage / f"{index:08d}-{channel:03d}.npy", features, allow_pickle=False)

            if _digest(source) != digest:
                raise ValueError("Source changed during extraction; result discarded.")
            manifest = {
                "source_sha256": digest,
                "extractor": "audio_dsp_v2",
                "f0_range_hz": [F0_MIN_HZ, F0_MAX_HZ],
                "sample_rate_hz": audio.samplerate,
                "channels": audio.channels,
                "samples_per_window": RAW_AUDIO_SAMPLES,
                "complete_windows": window_count,
                "discarded_tail_samples": tail,
                "source_attribution": "unknown",
                "modality": "audio",
                "experimental": True,
            }
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            target = data_root / f"{digest[:16]}-{Path(staging).name.removeprefix('.staging-')}"
            stage.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    result = extract_local_audio(args.source, args.data_root)
    print(f"Local experimental extraction complete: {result}")


if __name__ == "__main__":
    main()
