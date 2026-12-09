"""Deterministic physics guardrails:
1. Layer 1 — Static Shot Frame Lock: converts hands-off static showcase shots
   into mathematically 0%-deformation smooth Ken Burns 4K-ready motion while
   preserving the H3-generated live-action frame lighting and ambient audio.
2. Layer 4 — Intact Shot OpenCV Physics Gate: detects spontaneous unphysical
   squashing/deflation spikes on intact non-deforming shots before 4K upscale
   so the pipeline can automatically re-roll a fresh seed on that single shot.
"""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_ZOOM_OUT_RE = re.compile(r"(?:拉远|后拉|缓拉|拉出|pull\s*back|zoom\s*out|dolly\s*out)", re.IGNORECASE)
_ZOOM_IN_RE = re.compile(r"(?:推进|前推|推近|拉近|缓推|push\s*in|zoom\s*in|dolly\s*in)", re.IGNORECASE)
_PAN_RIGHT_RE = re.compile(r"(?:向右(?:横移|平移|缓移|摇)|右移|pan\s*right|truck\s*right)", re.IGNORECASE)
_PAN_LEFT_RE = re.compile(r"(?:向左(?:横移|平移|缓移|摇)|左移|pan\s*left|truck\s*left)", re.IGNORECASE)


def infer_static_camera_motion(text: str) -> str:
    """Infer subtle camera motion direction from the shot description."""
    raw = str(text or "")
    if _ZOOM_OUT_RE.search(raw):
        return "zoom_out"
    if _ZOOM_IN_RE.search(raw):
        return "zoom_in"
    if _PAN_RIGHT_RE.search(raw):
        return "pan_right"
    if _PAN_LEFT_RE.search(raw):
        return "pan_left"
    return "zoom_out"


def _probe_video_meta(video_path: Path, ffprobe_path: str = "ffprobe") -> dict[str, Any]:
    import json

    proc = subprocess.run(
        [
            ffprobe_path, "-v", "error",
            "-show_streams", "-show_format", "-of", "json",
            str(video_path),
        ],
        capture_output=True, text=True, timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr[:300]}")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise RuntimeError("No video stream found")
    width = int(v_stream.get("width") or 576)
    height = int(v_stream.get("height") or 1024)
    duration = float((data.get("format") or {}).get("duration") or v_stream.get("duration") or 3.0)
    fps = 24.0
    rate = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "24/1")
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            fnum, fden = float(num), float(den)
            if fden > 0 and 10 <= fnum / fden <= 120:
                fps = round(fnum / fden, 3)
        except ValueError:
            pass
    return {
        "width": width,
        "height": height,
        "duration": max(1.0, duration),
        "fps": fps,
        "has_audio": a_stream is not None,
    }


def _select_sharpest_early_frame(video_path: Path, out_png: Path, *, max_early_frames: int = 10) -> int:
    """Pick the sharpest clean early frame (within first ~0.4s) before temporal drift starts."""
    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(str(video_path))
        best_idx = 0
        best_score = -1.0
        best_frame = None
        idx = 0
        while idx < max_early_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            # Prefer frames 2..8 over frame 0 slightly if equally sharp (avoids initial codec warm-up)
            if 1 <= idx <= 6:
                score *= 1.03
            if score > best_score:
                best_score = score
                best_idx = idx
                best_frame = frame
            idx += 1
        cap.release()
        if best_frame is not None:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_png), best_frame)
            return best_idx
    except Exception:
        logger.debug("OpenCV early frame selection unavailable; falling back to ffmpeg frame 2", exc_info=True)
    return 0


def lock_static_shot_video(
    video_path: Path,
    *,
    prompt_text: str = "",
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
    work_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Replace a hands-off static H3 clip in-place with a 0%-deformation smooth Ken Burns render.

    Preserves the live-action lighting/composition of the sharpest early H3 frame AND
    the original quiet ambient audio track. Returns receipt dict on success, or None if skipped/failed.
    """
    src = Path(video_path)
    if not src.is_file() or src.stat().st_size < 1024:
        return None
    tmp_dir = Path(work_dir) if work_dir else src.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    frame_png = tmp_dir / f"{src.stem}_static_anchor.png"
    locked_mp4 = tmp_dir / f"{src.stem}_static_locked.mp4"

    try:
        meta = _probe_video_meta(src, ffprobe_path=ffprobe_path)
        width, height = meta["width"], meta["height"]
        # Ensure even dimensions for yuv420p
        width = width - (width % 2)
        height = height - (height % 2)
        fps = int(round(meta["fps"])) or 24
        duration = float(meta["duration"])
        total_frames = max(fps, int(round(duration * fps)))
        motion = infer_static_camera_motion(prompt_text)

        frame_idx = _select_sharpest_early_frame(src, frame_png)
        if not frame_png.is_file() or frame_png.stat().st_size < 1024:
            subprocess.run(
                [ffmpeg_path, "-nostdin", "-y", "-v", "error", "-i", str(src), "-vf", "select=eq(n\\,2)", "-vframes", "1", str(frame_png)],
                capture_output=True, timeout=20, check=True,
            )
            if not frame_png.is_file():
                subprocess.run(
                    [ffmpeg_path, "-nostdin", "-y", "-v", "error", "-i", str(src), "-vframes", "1", str(frame_png)],
                    capture_output=True, timeout=20, check=True,
                )

        # Render at 2x intermediate canvas for sub-pixel smooth zoompan, then Lanczos downscale
        hi_w, hi_h = width * 2, height * 2
        denom = max(1, total_frames - 1)
        if motion == "zoom_out":
            z_expr = f"max(1.0,1.07-0.07*on/{denom})"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion == "zoom_in":
            z_expr = f"min(1.07,1.00+0.07*on/{denom})"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion == "pan_right":
            z_expr = "1.08"
            x_expr = f"min(iw-iw/zoom,(iw-iw/zoom)*on/{denom})"
            y_expr = "ih/2-(ih/zoom/2)"
        else:  # pan_left
            z_expr = "1.08"
            x_expr = f"max(0,(iw-iw/zoom)*(1-on/{denom}))"
            y_expr = "ih/2-(ih/zoom/2)"

        vf = (
            f"scale={hi_w}:{hi_h}:flags=lanczos,"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={hi_w}x{hi_h}:fps={fps},"
            f"scale={width}:{height}:flags=lanczos,format=yuv420p"
        )

        cmd = [ffmpeg_path, "-nostdin", "-y", "-v", "error", "-i", str(frame_png)]
        if meta["has_audio"]:
            cmd.extend(["-i", str(src), "-map", "0:v:0", "-map", "1:a:0?"])
        else:
            cmd.extend(["-map", "0:v:0"])
        cmd.extend([
            "-vf", vf,
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ])
        if meta["has_audio"]:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        cmd.append(str(locked_mp4))

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0 or not locked_mp4.is_file() or locked_mp4.stat().st_size < 2048:
            logger.warning("Static shot Ken Burns lock failed: %s", (proc.stderr or "")[:300])
            return None

        locked_mp4.replace(src)
        return {
            "locked": True,
            "method": "sharpest_early_frame_ken_burns",
            "camera_motion": motion,
            "source_frame_index": frame_idx,
            "duration_seconds": round(duration, 3),
            "fps": fps,
            "width": width,
            "height": height,
        }
    except Exception as exc:
        logger.warning("Static shot lock skipped due to error: %s", exc)
        return None
    finally:
        for p in (frame_png, locked_mp4):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _extract_reference_hue_ranges(ref_image_paths: Sequence[str | Path]) -> list[tuple[int, int]]:
    """Learn dominant chromatic HSV hue windows from product reference photos (ignoring white/gray/skin)."""
    import cv2
    import numpy as np

    hue_bins = np.zeros(180, dtype=np.float64)
    for raw_path in list(ref_image_paths or [])[:3]:
        p = Path(raw_path)
        if not p.is_file():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        small = cv2.resize(bgr, (180, 180))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        # Keep chromatic product pixels (S>=55, V>=60), excluding typical warm skin hues (5..22) unless dominant
        mask = (s >= 55) & (v >= 60) & (v <= 250)
        if int(mask.sum()) < 300:
            continue
        hist = np.bincount(h[mask].ravel(), minlength=180).astype(np.float64)
        hue_bins += hist

    total = float(hue_bins.sum())
    if total < 600:
        return []

    # Smooth circularly and find top peak windows (excluding generic skin-tone peak 6..20)
    ranges: list[tuple[int, int]] = []
    work = hue_bins.copy()
    work[5:22] *= 0.25  # down-weight skin hues so hands aren't tracked as the product
    for _ in range(3):
        peak = int(np.argmax(work))
        peak_val = float(work[peak])
        if peak_val / total < 0.04:
            break
        lo = max(0, peak - 14)
        hi = min(179, peak + 14)
        ranges.append((lo, hi))
        work[max(0, peak - 20):min(180, peak + 21)] = 0.0
    return ranges


def inspect_intact_shot_physics(
    video_path: str | Path,
    ref_image_paths: Sequence[str | Path] = (),
    *,
    is_static: bool = False,
    max_ar_deviation_handling: float = 0.145,
    max_ar_deviation_static: float = 0.065,
) -> dict[str, Any]:
    """Deterministic OpenCV physics check for non-deforming intact product shots.

    Measures tracked foreground product contour aspect-ratio (`h/w`) stability over time.
    Conservative by design: only flags `passed=False` when a clean interior product contour
    (not clipped by frame borders) suffers an unmistakable spontaneous squash/collapse spike.
    """
    vp = Path(video_path)
    if not vp.is_file():
        return {"checked": False, "passed": True, "reason": "video_missing"}

    try:
        import cv2
        import numpy as np
    except Exception:
        return {"checked": False, "passed": True, "reason": "opencv_unavailable"}

    hue_ranges = _extract_reference_hue_ranges(ref_image_paths)
    if not hue_ranges:
        return {"checked": False, "passed": True, "reason": "achromatic_or_no_ref_hue"}

    cap = cv2.VideoCapture(str(vp))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 8:
        cap.release()
        return {"checked": False, "passed": True, "reason": "too_few_frames"}

    step = max(1, int(round(fps * 0.25)))  # ~4 samples/sec
    W, H = 270, 480
    per_hue_series: dict[int, list[tuple[float, float, float]]] = {i: [] for i in range(len(hue_ranges))}

    for frame_idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        small = cv2.resize(bgr, (W, H))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        t = frame_idx / max(fps, 1.0)

        for idx, (h_lo, h_hi) in enumerate(hue_ranges):
            mask = cv2.inRange(hsv, (h_lo, 60, 60), (h_hi, 255, 255))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            largest = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            if area < 1400:  # too small / background noise
                continue
            x, y, bw, bh = cv2.boundingRect(largest)
            # Skip frames where contour touches the viewport edge (cropping skews h/w)
            if x <= 4 or y <= 4 or (x + bw) >= (W - 4) or (y + bh) >= (H - 4):
                continue
            if bw < 20 or bh < 20:
                continue
            ar = bh / float(bw)
            per_hue_series[idx].append((t, ar, area))

    cap.release()

    # Evaluate the best-tracked product contour (longest clean interior series)
    best_series = max(per_hue_series.values(), key=len, default=[])
    if len(best_series) < 6:
        return {"checked": False, "passed": True, "reason": "insufficient_clean_interior_samples", "samples": len(best_series)}

    ars = np.array([x[1] for x in best_series], dtype=np.float64)
    areas = np.array([x[2] for x in best_series], dtype=np.float64)
    med_ar = float(np.median(ars))
    if med_ar <= 0.1:
        return {"checked": False, "passed": True, "reason": "invalid_aspect_ratio"}

    # Check relative deviation from the shot's median shape
    rel_devs = np.abs(ars - med_ar) / med_ar
    max_dev_idx = int(np.argmax(rel_devs))
    max_dev = float(rel_devs[max_dev_idx])

    # Guard against 1-frame hand occlusion by requiring either >=2 affected samples OR gradual monotonic collapse
    threshold = max_ar_deviation_static if is_static else max_ar_deviation_handling
    # Also check adjacent-pair local squash (prevents false positive from slow 3D rotation of a flat bar!)
    # A spontaneous squishy bounce drops AR sharply then rebounds within <=1.5s, OR on static shots drifts monotonically.
    affected_indices = [i for i, d in enumerate(rel_devs) if d >= threshold]
    monotonic_drift = abs(float(ars[-1] - ars[0])) / med_ar if len(ars) >= 6 else 0.0
    # Detect bounce: median before and after peak deviate < 0.06 while peak deviates >= threshold
    has_bounce_spike = False
    if max_dev >= threshold and 0 < max_dev_idx < len(ars) - 1:
        left_med = float(np.median(ars[:max_dev_idx]))
        right_med = float(np.median(ars[max_dev_idx + 1:]))
        # Both sides return near original shape while middle squashed
        if abs(left_med - right_med) / med_ar < 0.08 and abs(ars[max_dev_idx] - min(left_med, right_med)) / med_ar >= threshold * 0.85:
            # Verify area didn't jump/drop >35% (which would indicate hand occlusion or contour merge/split)
            med_area = float(np.median(areas))
            if med_area * 0.65 <= areas[max_dev_idx] <= med_area * 1.40:
                has_bounce_spike = True

    failed = False
    violation = None
    if is_static and (max_dev >= threshold or monotonic_drift >= threshold):
        failed = True
        violation = "static_shot_sagging_or_deformation"
    elif (not is_static) and (has_bounce_spike or (len(affected_indices) >= 2 and max_dev >= threshold * 1.15)):
        # Double-check area didn't collapse/merge due to hand occlusion
        med_area = float(np.median(areas))
        if med_area * 0.65 <= areas[max_dev_idx] <= med_area * 1.40:
            failed = True
            violation = "spontaneous_intact_deformation"

    return {
        "checked": True,
        "passed": not failed,
        "violation": violation,
        "is_static": is_static,
        "samples": len(best_series),
        "median_ar": round(med_ar, 4),
        "min_ar": round(float(np.min(ars)), 4),
        "max_ar": round(float(np.max(ars)), 4),
        "max_rel_deviation": round(max_dev, 4),
        "monotonic_drift": round(monotonic_drift, 4),
        "threshold": threshold,
        "peak_time_seconds": round(best_series[max_dev_idx][0], 2),
    }
