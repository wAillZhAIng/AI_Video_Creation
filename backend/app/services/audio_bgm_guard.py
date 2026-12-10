"""Deterministic 3-Layer Zero-BGM post-shot audio guard for ambient_only product videos.

1. Static / hands-off showcase shots (`replace_with_clean_room_tone`):
   Replaces MiniMax H3's hallucinated pop/R&B audio track on static shots with subtle,
   natural -52 dBFS indoor room air matching the exact video duration.
2. Active interaction shots (`suppress_shot_bgm_keep_foley`):
   Uses pure-NumPy STFT Harmonic/Percussive Source Separation (HPSS) + spectral flatness
   and tonal-peak detection to detect non-diegetic music/singing while leaving authentic
   broadband ASMR / physical contact foley untouched. When BGM is detected, harmonic
   chords/vocals and sub-160 Hz drum kicks are stripped while high-frequency physical
   contact transients + subtle room tone are preserved.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger(__name__)

ANALYSIS_SR = 24000
OUTPUT_SR = 48000


def _probe_stream_info(video_path: Path, ffprobe_path: str = "ffprobe") -> dict[str, Any]:
    proc = subprocess.run(
        [
            ffprobe_path,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr[:240]}")
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(
        (v_stream or {}).get("duration")
        or (payload.get("format") or {}).get("duration")
        or 0.0
    )
    return {
        "duration": max(0.2, duration),
        "has_audio": a_stream is not None,
    }


def _synthesize_room_tone(num_samples: int, sr: int, *, level_dbfs: float = -52.0, seed: int = 2026) -> np.ndarray:
    """Generate warm, natural indoor room-air ambience (band-limited pink-ish air, zero tonal pitch)."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(max(64, num_samples)).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(white.size, d=1.0 / sr)
    env = np.zeros_like(freqs)
    band = (freqs >= 95.0) & (freqs <= 3400.0)
    env[band] = 1.0 / np.power(np.maximum(freqs[band], 95.0) / 95.0, 0.65)
    hi = (freqs > 2200.0) & (freqs <= 3400.0)
    env[hi] *= np.cos(0.5 * np.pi * (freqs[hi] - 2200.0) / 1200.0) ** 2
    air = np.fft.irfft(spec * env, n=white.size)[:num_samples]
    rms = float(np.sqrt(np.mean(air * air)) + 1e-12)
    target_rms = 10.0 ** (float(level_dbfs) / 20.0)
    air = air * (target_rms / rms)
    fade_n = min(int(0.018 * sr), num_samples // 4)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float64)
        air[:fade_n] *= ramp
        air[-fade_n:] *= ramp[::-1]
    return np.clip(air, -0.95, 0.95).astype(np.float32)


def _write_stereo_wav(wav_path: Path, mono_signal: np.ndarray, sr: int) -> None:
    sig = np.clip(np.asarray(mono_signal, dtype=np.float32), -0.98, 0.98)
    pcm = np.round(sig * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).reshape(-1)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(stereo.tobytes())


def _remux_video_with_wav(
    video_path: Path,
    wav_path: Path,
    *,
    duration: float,
    ffmpeg_path: str = "ffmpeg",
    work_dir: Path | None = None,
) -> None:
    tmp_dir = Path(work_dir) if work_dir else video_path.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = tmp_dir / f"{video_path.stem}_audioguard_tmp.mp4"
    try:
        subprocess.run(
            [
                ffmpeg_path,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-i",
                str(wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-ar",
                str(OUTPUT_SR),
                "-ac",
                "2",
                "-t",
                f"{duration:.6f}",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            timeout=60,
            check=True,
            shell=False,
        )
        if not out_mp4.is_file() or out_mp4.stat().st_size < 512:
            raise RuntimeError("Remuxed audio-guarded MP4 is empty")
        out_mp4.replace(video_path)
    finally:
        out_mp4.unlink(missing_ok=True)


def replace_with_clean_room_tone(
    video_path: Path,
    *,
    level_dbfs: float = -52.0,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
    work_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Replace a static showcase shot's audio stream with clean -52 dBFS natural room tone."""
    src = Path(video_path)
    if not src.is_file() or src.stat().st_size < 512:
        return None
    tmp_dir = Path(work_dir) if work_dir else src.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav_tmp = tmp_dir / f"{src.stem}_roomtone.wav"
    try:
        info = _probe_stream_info(src, ffprobe_path=ffprobe_path)
        if not info["has_audio"]:
            return {"checked": True, "action": "no_audio_stream"}
        duration = float(info["duration"])
        seed = int.from_bytes(hashlib.sha256(src.name.encode("utf-8")).digest()[:4], "big")
        n_samples = max(int(round(duration * OUTPUT_SR)), OUTPUT_SR // 4)
        tone = _synthesize_room_tone(n_samples, OUTPUT_SR, level_dbfs=level_dbfs, seed=seed)
        _write_stereo_wav(wav_tmp, tone, OUTPUT_SR)
        _remux_video_with_wav(src, wav_tmp, duration=duration, ffmpeg_path=ffmpeg_path, work_dir=tmp_dir)
        return {
            "checked": True,
            "bgm_detected": True,
            "action": "static_shot_room_tone_locked",
            "level_dbfs": float(level_dbfs),
            "duration_seconds": round(duration, 4),
        }
    except Exception as exc:
        logger.warning("Static shot room-tone replacement skipped on %s: %s", src.name, exc)
        return None
    finally:
        wav_tmp.unlink(missing_ok=True)


def _median_filter_axis(mag: np.ndarray, kernel_size: int, axis: int) -> np.ndarray:
    """Pure-NumPy 1D reflect-padded median filter along `axis` (0=freq, 1=time)."""
    k = int(kernel_size)
    if k <= 1 or mag.shape[axis] < 2:
        return mag
    if k % 2 == 0:
        k += 1
    pad = k // 2
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (pad, pad)
    padded = np.pad(mag, pad_width, mode="edge")
    windows = sliding_window_view(padded, window_shape=k, axis=axis)
    return np.median(windows, axis=-1)


def _stft(signal: np.ndarray, n_fft: int = 1024, hop: int = 256) -> tuple[np.ndarray, np.ndarray]:
    window = np.hanning(n_fft).astype(np.float32)
    sig = np.asarray(signal, dtype=np.float32)
    pad = n_fft // 2
    padded = np.pad(sig, (pad, pad), mode="reflect")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")
    remainder = (padded.size - n_fft) % hop
    if remainder != 0:
        padded = np.pad(padded, (0, hop - remainder), mode="constant")
    frames = sliding_window_view(padded, window_shape=n_fft)[::hop]
    spec = np.fft.rfft(frames * window[None, :], axis=1).T
    return spec, window


def _istft(spec: np.ndarray, window: np.ndarray, orig_len: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    time_frames = spec.shape[1]
    padded_len = n_fft + hop * max(0, time_frames - 1)
    out = np.zeros(padded_len, dtype=np.float64)
    win_sum = np.zeros(padded_len, dtype=np.float64)
    win64 = window.astype(np.float64)
    win_sq = win64 * win64
    frames_td = np.fft.irfft(spec.T, n=n_fft, axis=1)
    for idx in range(time_frames):
        start = idx * hop
        out[start : start + n_fft] += frames_td[idx] * win64
        win_sum[start : start + n_fft] += win_sq
    out /= np.maximum(win_sum, 1e-8)
    pad = n_fft // 2
    trimmed = out[pad : pad + orig_len]
    if trimmed.size < orig_len:
        trimmed = np.pad(trimmed, (0, orig_len - trimmed.size), mode="constant")
    return trimmed.astype(np.float32)


def analyze_and_separate_bgm(mono: np.ndarray, sr: int = ANALYSIS_SR) -> tuple[dict[str, Any], np.ndarray | None]:
    """Detect sustained musical harmonics/vocals vs broadband transient foley, returning (report, cleaned_mono)."""
    sig = np.asarray(mono, dtype=np.float32)
    if sig.size < sr // 5:
        return {"checked": True, "has_bgm": False, "reason": "too_short"}, None

    rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))

    win_50ms = max(64, int(0.05 * sr))
    n_win = sig.size // win_50ms
    if n_win >= 2:
        chunks = sig[: n_win * win_50ms].reshape(n_win, win_50ms)
        frame_rms = np.sqrt(np.mean(chunks.astype(np.float64) ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms)
        top_k = max(1, int(np.ceil(0.6 * n_win)))
        active_rms_db = float(np.mean(np.sort(frame_db)[-top_k:]))
        sustained_bed_ratio = float(np.mean(frame_db > -35.0))
    else:
        active_rms_db = rms_db
        sustained_bed_ratio = 0.0

    if active_rms_db <= -33.0:
        return {
            "checked": True,
            "has_bgm": False,
            "rms_db": round(rms_db, 2),
            "active_rms_db": round(active_rms_db, 2),
            "sustained_bed_ratio": round(sustained_bed_ratio, 3),
            "reason": "quiet_ambient_or_micro_foley",
        }, None

    n_fft = 1024
    hop = 256
    spec, window = _stft(sig, n_fft=n_fft, hop=hop)
    mag = np.abs(spec).astype(np.float32)
    power = (mag.astype(np.float64) ** 2) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    band_flat = (freqs >= 90.0) & (freqs <= 7200.0)
    mean_pow = np.mean(power[band_flat, :], axis=1)
    spectral_flatness = float(np.exp(np.mean(np.log(mean_pow))) / (np.mean(mean_pow) + 1e-12))

    band_tonal = (freqs >= 110.0) & (freqs <= 4400.0)
    tonal_pow = mean_pow[(freqs[band_flat] >= 110.0) & (freqs[band_flat] <= 4400.0)]
    if tonal_pow.size == 0:
        tonal_pow = np.mean(power[band_tonal, :], axis=1)
    tonal_peak_ratio = float(np.max(tonal_pow) / (np.median(tonal_pow) + 1e-12))

    h_mag = _median_filter_axis(mag, kernel_size=31, axis=1)
    p_mag = _median_filter_axis(mag, kernel_size=21, axis=0)

    h_energy = float(np.sum(h_mag[band_tonal, :].astype(np.float64) ** 2))
    p_energy = float(np.sum(p_mag[band_tonal, :].astype(np.float64) ** 2))
    harmonic_ratio = float(h_energy / (h_energy + p_energy + 1e-12))

    p_env = np.sum(p_mag[(freqs >= 60.0) & (freqs <= 5000.0), :], axis=0).astype(np.float64)
    onset = np.maximum(0.0, np.diff(p_env, prepend=p_env[:1]))
    onset_centered = onset - np.mean(onset)
    beat_periodicity = 0.0
    min_lag = max(4, int(round((60.0 / 185.0) * sr / hop)))
    max_lag = min(onset.size - 2, int(round((60.0 / 65.0) * sr / hop)))
    denom_ac = float(np.sum(onset_centered * onset_centered))
    if max_lag > min_lag and denom_ac > 1e-12:
        ac = np.correlate(onset_centered, onset_centered, mode="full")[onset.size - 1 :]
        beat_periodicity = float(np.max(ac[min_lag : max_lag + 1]) / denom_ac)

    is_tonal_music = harmonic_ratio >= 0.50 and (spectral_flatness < 0.39 or tonal_peak_ratio > 62.0)
    is_sustained_song_bed = sustained_bed_ratio >= 0.58 and active_rms_db > -26.0 and (
        harmonic_ratio >= 0.44 or spectral_flatness < 0.42
    )
    is_narrowband_melody = tonal_peak_ratio > 105.0 and active_rms_db > -30.0
    is_rhythmic_beat_loop = beat_periodicity >= 0.34 and active_rms_db > -25.0 and sustained_bed_ratio >= 0.45

    has_bgm = bool(is_tonal_music or is_sustained_song_bed or is_narrowband_melody or is_rhythmic_beat_loop)
    metrics = {
        "checked": True,
        "has_bgm": has_bgm,
        "rms_db": round(rms_db, 2),
        "active_rms_db": round(active_rms_db, 2),
        "spectral_flatness": round(spectral_flatness, 4),
        "tonal_peak_ratio": round(tonal_peak_ratio, 2),
        "harmonic_ratio": round(harmonic_ratio, 4),
        "sustained_bed_ratio": round(sustained_bed_ratio, 3),
        "beat_periodicity": round(beat_periodicity, 4),
    }
    if not has_bgm:
        return {**metrics, "reason": "clean_physical_foley"}, None

    h2 = h_mag.astype(np.float64) ** 2
    p2 = p_mag.astype(np.float64) ** 2
    total2 = h2 + p2 + 1e-12
    mask_h = h2 / total2
    mask_p = p2 / total2

    hp_curve = np.ones_like(freqs, dtype=np.float64)
    low_bins = freqs < 175.0
    hp_curve[low_bins] = 0.03 + 0.97 * np.power(np.maximum(freqs[low_bins], 0.0) / 175.0, 3.0)

    perc_atten = 0.45 if is_rhythmic_beat_loop else 0.85
    clean_mask = (0.012 * mask_h) + (perc_atten * mask_p * hp_curve[:, None])
    cleaned_spec = spec * clean_mask.astype(np.float32)
    foley_only = _istft(cleaned_spec, window, sig.size, n_fft=n_fft, hop=hop)

    foley_rms = float(np.sqrt(np.mean(foley_only.astype(np.float64) ** 2)) + 1e-12)
    max_foley_rms = 10.0 ** (-30.0 / 20.0)
    if foley_rms > max_foley_rms:
        foley_only = foley_only * float(max_foley_rms / foley_rms)

    room_air = _synthesize_room_tone(sig.size, sr, level_dbfs=-52.0, seed=sig.size % 65535)
    cleaned = np.clip(foley_only + room_air, -0.95, 0.95).astype(np.float32)
    out_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(cleaned.astype(np.float64) ** 2)) + 1e-12))
    return {
        **metrics,
        "output_rms_db": round(out_rms_db, 2),
        "reason": "bgm_harmonics_stripped_foley_preserved",
    }, cleaned


def suppress_shot_bgm_keep_foley(
    video_path: Path,
    *,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
    work_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Scan a generated shot MP4 for non-diegetic BGM/singing; strip BGM while preserving physical foley."""
    src = Path(video_path)
    if not src.is_file() or src.stat().st_size < 512:
        return None
    tmp_dir = Path(work_dir) if work_dir else src.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pcm_raw = tmp_dir / f"{src.stem}_probe24k.f32"
    wav_out = tmp_dir / f"{src.stem}_clean48k.wav"
    try:
        info = _probe_stream_info(src, ffprobe_path=ffprobe_path)
        if not info["has_audio"]:
            return {"checked": True, "bgm_detected": False, "action": "no_audio_stream"}
        duration = float(info["duration"])
        subprocess.run(
            [
                ffmpeg_path,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(ANALYSIS_SR),
                "-f",
                "f32le",
                str(pcm_raw),
            ],
            capture_output=True,
            timeout=45,
            check=True,
            shell=False,
        )
        mono = np.frombuffer(pcm_raw.read_bytes(), dtype=np.float32)
        report, cleaned_24k = analyze_and_separate_bgm(mono, sr=ANALYSIS_SR)
        if not report.get("has_bgm") or cleaned_24k is None:
            return {**report, "bgm_detected": False, "action": "kept_original"}

        x_old = np.arange(cleaned_24k.size, dtype=np.float64)
        x_new = np.linspace(0.0, max(0.0, cleaned_24k.size - 1.0), cleaned_24k.size * 2, dtype=np.float64)
        cleaned_48k = np.interp(x_new, x_old, cleaned_24k.astype(np.float64)).astype(np.float32)
        _write_stereo_wav(wav_out, cleaned_48k, OUTPUT_SR)
        _remux_video_with_wav(src, wav_out, duration=duration, ffmpeg_path=ffmpeg_path, work_dir=tmp_dir)
        return {**report, "bgm_detected": True, "action": "bgm_stripped_foley_preserved"}
    except Exception as exc:
        logger.warning("BGM guard scan skipped on %s: %s", src.name, exc)
        return None
    finally:
        pcm_raw.unlink(missing_ok=True)
        wav_out.unlink(missing_ok=True)
