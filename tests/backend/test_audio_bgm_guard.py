from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from app.services.audio_bgm_guard import (
    ANALYSIS_SR,
    analyze_and_separate_bgm,
    replace_with_clean_room_tone,
    suppress_shot_bgm_keep_foley,
)


def _make_chord_bgm(duration_s: float = 2.5, sr: int = ANALYSIS_SR) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    chord = (
        0.16 * np.sin(2 * np.pi * 220.0 * t)
        + 0.13 * np.sin(2 * np.pi * 261.63 * t)
        + 0.12 * np.sin(2 * np.pi * 329.63 * t)
        + 0.08 * np.sin(2 * np.pi * 440.0 * t)
        + 0.06 * np.sin(2 * np.pi * 659.25 * t)
    )
    beat_phase = np.mod(t, 0.5)
    kick = 0.20 * np.exp(-beat_phase * 28.0) * np.sin(2 * np.pi * 75.0 * beat_phase)
    return (chord + kick).astype(np.float32)


def _make_crisp_foley(duration_s: float = 2.5, sr: int = ANALYSIS_SR) -> np.ndarray:
    rng = np.random.default_rng(42)
    n = int(sr * duration_s)
    sig = rng.standard_normal(n).astype(np.float64) * (10.0 ** (-48.0 / 20.0))
    for onset_s, width_s in ((0.42, 0.035), (1.13, 0.025), (1.89, 0.04)):
        i0 = int(onset_s * sr)
        w = int(width_s * sr)
        burst = rng.standard_normal(w) * np.hanning(w) * 0.14
        sig[i0 : i0 + w] += burst
    return sig.astype(np.float32)


def test_detects_and_strips_sustained_pop_bgm_while_keeping_transients():
    bgm = _make_chord_bgm()
    foley = _make_crisp_foley()
    mixed = np.clip(bgm + foley, -0.95, 0.95)

    report, cleaned = analyze_and_separate_bgm(mixed, sr=ANALYSIS_SR)
    assert report["checked"] is True
    assert report["has_bgm"] is True
    assert cleaned is not None
    assert report["rms_db"] > -18.0
    assert report["output_rms_db"] <= -29.5


def test_preserves_clean_broadband_physical_foley_untouched():
    foley = _make_crisp_foley()
    report, cleaned = analyze_and_separate_bgm(foley, sr=ANALYSIS_SR)
    assert report["checked"] is True
    assert report["has_bgm"] is False
    assert cleaned is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg required")
def test_mp4_room_tone_and_bgm_suppression_roundtrip(tmp_path: Path):
    bgm_wav = tmp_path / "bgm.wav"
    sig = _make_chord_bgm(duration_s=2.0, sr=24000)
    pcm = np.round(np.clip(sig, -0.98, 0.98) * 32767.0).astype(np.int16)
    with wave.open(str(bgm_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm.tobytes())

    mp4_active = tmp_path / "active_shot.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=gray:s=320x576:r=24:d=2.0",
            "-i", str(bgm_wav),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(mp4_active),
        ],
        check=True,
    )
    mp4_static = tmp_path / "static_shot.mp4"
    shutil.copy2(mp4_active, mp4_static)

    res_active = suppress_shot_bgm_keep_foley(mp4_active, work_dir=tmp_path)
    assert res_active is not None
    assert res_active["bgm_detected"] is True

    res_static = replace_with_clean_room_tone(mp4_static, work_dir=tmp_path)
    assert res_static is not None
    assert res_static["action"] == "static_shot_room_tone_locked"
