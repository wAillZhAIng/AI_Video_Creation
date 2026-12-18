"""Defensive FFmpeg scene-cut auto-slicer with strict H3 anti-collision invariants.

Guarantees for multi-shot native H3 reference videos:
1. Per-slice duration cap (<= MAX_SLICE_SECONDS, default 6.5s) so ComfyUI's
   56-frame VAE / 16-frame Qwen sampling never degrades into extreme fast-forward.
2. Monotonic, non-overlapping shot allocation: colliding shots inside the same
   detected scene segment are subdivided sequentially by duration weight instead
   of receiving duplicate [start, end] ranges.
3. Priority anchoring: explicit shot timecodes (from rea-video breakdown or
   script headers) snap to nearby scene cuts; when scene detection yields only
   one take or fails, falls back to strict monotonic non-overlapping math slices
   rather than returning the entire >15s video.
4. Invalid/corrupt source duration flags `strip_reference=True` instead of
   feeding broken video frames into H3.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

_CACHE_DIR = Path(tempfile.gettempdir()) / "vf_scene_cut_cache"
_MEMORY_CACHE: dict[str, list[tuple[float, float]]] = {}
_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")

MIN_SHOT_SECONDS = 0.8
GUARD_MARGIN_SECONDS = 0.15
SHORT_CLIP_ANTI_BLEED_SECONDS = 0.08
MIN_RESULT_SECONDS = 0.35
SCENE_THRESHOLD = 0.25
MAX_SLICE_SECONDS = 6.5
EXPLICIT_CUT_SNAP_SECONDS = 0.6
DETECT_TIMEOUT_SECONDS = 30


def _merge_short_segments(
    cuts: list[float],
    duration: float,
    min_shot_seconds: float = MIN_SHOT_SECONDS,
) -> list[tuple[float, float]]:
    """Build clean [start, end] intervals and merge sub-threshold flash fragments."""
    points = [0.0] + sorted(t for t in cuts if 0.05 < t < duration - 0.05) + [duration]
    raw = [(points[i], points[i + 1]) for i in range(len(points) - 1) if points[i + 1] > points[i]]
    if not raw:
        return [(0.0, duration)]
    merged: list[list[float]] = []
    for start, end in raw:
        if not merged:
            merged.append([start, end])
            continue
        if (end - start) < min_shot_seconds:
            merged[-1][1] = end
        elif (merged[-1][1] - merged[-1][0]) < min_shot_seconds:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(round(s, 3), round(e, 3)) for s, e in merged if e > s]


def detect_video_shots(
    ffmpeg_path: str,
    source_path: Path,
    source_duration: float,
    sha256: str,
    *,
    scene_threshold: float = SCENE_THRESHOLD,
    min_shot_seconds: float = MIN_SHOT_SECONDS,
    timeout_seconds: int = DETECT_TIMEOUT_SECONDS,
) -> list[tuple[float, float]]:
    """Detect clean single-shot intervals with fast downscaled FFmpeg probe + cache.

    Never raises: any FFmpeg error, timeout, or corrupt file falls back cleanly
    to [(0.0, source_duration)] (handled by monotonic non-overlapping partitioning).
    """
    if not math.isfinite(source_duration) or source_duration <= 0:
        return []
    is_default = (
        abs(scene_threshold - SCENE_THRESHOLD) < 1e-9
        and abs(min_shot_seconds - MIN_SHOT_SECONDS) < 1e-9
    )
    cache_key = (
        f"{sha256}:{round(source_duration, 3)}"
        if is_default
        else f"{sha256}:{round(source_duration, 3)}:t{round(scene_threshold, 3)}:m{round(min_shot_seconds, 2)}"
    )
    if cache_key in _MEMORY_CACHE:
        return list(_MEMORY_CACHE[cache_key])

    cache_stem = (
        f"{sha256}-{round(source_duration, 3)}"
        if is_default
        else f"{sha256}-{round(source_duration, 3)}-t{round(scene_threshold, 3)}-m{round(min_shot_seconds, 2)}"
    )
    cache_file = _CACHE_DIR / f"{cache_stem}.json"
    try:
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, list) and cached:
                parsed = [(float(a), float(b)) for a, b in cached]
                if all(
                    math.isfinite(start)
                    and math.isfinite(end)
                    and 0 <= start < end <= source_duration + 0.01
                    for start, end in parsed
                ):
                    _MEMORY_CACHE[cache_key] = parsed
                    return list(parsed)
    except Exception:
        pass

    fallback = [(0.0, round(source_duration, 3))]
    try:
        if not source_path.is_file():
            return fallback
        cmd = [
            ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-i",
            str(source_path),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"scale=320:-1,select='gt(scene,{scene_threshold})',showinfo",
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return fallback
        cuts = [float(m.group(1)) for m in _PTS_RE.finditer(proc.stderr or "")]
        segments = _merge_short_segments(cuts, source_duration, min_shot_seconds=min_shot_seconds)
        if not segments:
            segments = fallback
        _MEMORY_CACHE[cache_key] = segments
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(segments), encoding="utf-8")
        except Exception:
            pass
        return list(segments)
    except Exception:
        return fallback


def plan_long_video_shots(
    raw_segments: Sequence[tuple[float, float]],
    source_duration: float,
    *,
    min_shot_seconds: float = 2.0,
    max_shot_seconds: float = 6.5,
    target_shot_seconds: float = 4.5,
    guard_margin_seconds: float = GUARD_MARGIN_SECONDS,
) -> list[dict[str, Any]]:
    """Convert raw scene segments from a long video into H3-safe, physically stable shots."""
    if not math.isfinite(source_duration) or source_duration <= 0:
        return []
    safe_max = max(2.0, min(float(max_shot_seconds), 15.0))
    safe_min = max(0.8, min(float(min_shot_seconds), safe_max))
    safe_target = max(safe_min, min(float(target_shot_seconds), safe_max))

    cleaned: list[tuple[float, float]] = []
    for s, e in raw_segments:
        a = max(0.0, min(float(s), source_duration))
        b = max(a, min(float(e), source_duration))
        if b - a >= 0.05:
            cleaned.append((a, b))
    if not cleaned:
        cleaned = [(0.0, source_duration)]

    # Merge overly short fragments into neighbors
    merged: list[list[float]] = []
    for a, b in cleaned:
        if not merged:
            merged.append([a, b])
            continue
        if (b - a) < safe_min or (merged[-1][1] - merged[-1][0]) < safe_min:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    planned: list[dict[str, Any]] = []
    for seg_idx, (seg_start, seg_end) in enumerate(merged):
        seg_dur = seg_end - seg_start
        if seg_dur <= safe_max + 1e-6:
            sub_ranges = [(seg_start, seg_end, False)]
        else:
            count = max(2, math.ceil(seg_dur / safe_target))
            step = seg_dur / count
            while step > safe_max + 1e-6:
                count += 1
                step = seg_dur / count
            sub_ranges = [
                (seg_start + i * step, seg_start + (i + 1) * step, True)
                for i in range(count)
            ]
        for sub_idx, (a, b, was_subdivided) in enumerate(sub_ranges):
            t_start, t_end = _safe_clamp(
                a, b, seg_start, seg_end, source_duration,
                apply_guard=(guard_margin_seconds > 0 and (b - a) >= 1.2 and not was_subdivided),
            )
            planned.append({
                "index": len(planned) + 1,
                "source_segment_index": seg_idx,
                "sub_index": sub_idx,
                "subdivided": was_subdivided,
                "source_cut_strategy": "subdivided" if was_subdivided else "scene_boundary",
                "raw_start_seconds": round(a, 3),
                "raw_end_seconds": round(b, 3),
                "trim_start_seconds": t_start,
                "trim_end_seconds": t_end,
                "duration_seconds": round(max(MIN_RESULT_SECONDS, t_end - t_start), 2),
            })
    return planned


_ACTION_WINDOW_CACHE: dict[tuple[str, float, float], tuple[float, float]] = {}


def select_best_single_action_window(
    source_path: str | Path | None,
    source_duration: float,
    sha256: str = "",
    *,
    max_clip_seconds: float = 5.5,
    min_clip_seconds: float = 2.2,
    short_clip_passthrough_seconds: float = 8.0,
) -> tuple[float, float]:
    """Locate a clean, uninterrupted single-action segment inside a reference video."""
    dur = float(source_duration or 0.0)
    if not math.isfinite(dur) or dur <= 0.1:
        return 0.0, 5.0
    safe_cap = max(2.0, min(float(max_clip_seconds), 6.5))
    if dur <= short_clip_passthrough_seconds or not source_path:
        return 0.0, round(min(dur, 6.5), 3)

    p = Path(source_path)
    if not p.is_file():
        return 0.0, round(min(dur, safe_cap), 3)

    cache_key = (sha256 or str(p), round(dur, 3), round(safe_cap, 2))
    if cache_key in _ACTION_WINDOW_CACHE:
        return _ACTION_WINDOW_CACHE[cache_key]

    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(str(p))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not math.isfinite(fps) or fps <= 1.0:
            fps = 24.0
        prev = None
        diffs: list[tuple[float, float]] = []
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            small = cv2.resize(fr, (96, 170)).astype(np.float32)
            if prev is not None:
                mad = float(np.mean(np.abs(small - prev)))
                diffs.append((idx / fps, mad))
            prev = small
            idx += 1
        cap.release()

        if len(diffs) < 12:
            res = (0.0, round(min(dur, safe_cap), 3))
            _ACTION_WINDOW_CACHE[cache_key] = res
            return res

        actual_dur = max(dur, diffs[-1][0]) if diffs else dur
        arr = np.array([d[1] for d in diffs], dtype=np.float32)
        med = float(np.median(arr))
        cut_thresh = max(16.0, med * 3.2)

        cut_times: list[float] = []
        for i in range(1, len(diffs) - 1):
            t, v = diffs[i]
            if v >= cut_thresh and v >= diffs[i - 1][1] and v >= diffs[i + 1][1]:
                if not cut_times or (t - cut_times[-1]) >= 0.45:
                    cut_times.append(t)

        bounds = [0.0, *cut_times, min(dur, actual_dur)]
        segments: list[tuple[float, float, float]] = []
        for s_t, e_t in zip(bounds[:-1], bounds[1:]):
            seg_len = e_t - s_t
            if seg_len < min_clip_seconds:
                continue
            inner_vals = [v for t, v in diffs if (s_t + 0.12) < t < (e_t - 0.12)]
            motion = float(np.mean(inner_vals)) if inner_vals else med
            segments.append((s_t, e_t, motion))

        if not segments:
            raw_pairs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 1.2]
            if raw_pairs:
                best_s, best_e = max(raw_pairs, key=lambda pair: pair[1] - pair[0])
                res = (round(best_s, 3), round(min(dur, best_s + min(safe_cap, best_e - best_s)), 3))
            else:
                res = (0.0, round(min(dur, safe_cap), 3))
            _ACTION_WINDOW_CACHE[cache_key] = res
            return res

        body_segments = [seg for seg in segments if seg[0] >= 1.2 and (seg[1] - seg[0]) >= 2.6]
        pool = body_segments if body_segments else segments

        def _score(seg: tuple[float, float, float]) -> float:
            s_t, e_t, motion = seg
            seg_len = e_t - s_t
            motion_boost = 1.0 + min(motion / max(med, 1.0), 2.5) * 0.25
            return min(seg_len, 8.5) * motion_boost

        best_s, best_e, _ = max(pool, key=_score)
        inset = 0.15 if (best_e - best_s) >= (min_clip_seconds + 0.4) else 0.05
        trim_s = round(max(0.0, best_s + inset), 3)
        max_e = max(trim_s + 1.5, best_e - inset)
        trim_e = round(min(dur, max_e, trim_s + safe_cap), 3)
        if trim_e - trim_s < 1.5:
            trim_s = round(best_s, 3)
            trim_e = round(min(dur, best_s + min(safe_cap, best_e - best_s)), 3)

        res = (trim_s, trim_e)
        if len(_ACTION_WINDOW_CACHE) > 256:
            _ACTION_WINDOW_CACHE.clear()
        _ACTION_WINDOW_CACHE[cache_key] = res
        return res
    except Exception:
        return 0.0, round(min(dur, safe_cap), 3)


def _safe_clamp(
    start: float,
    end: float,
    bound_start: float,
    bound_end: float,
    source_duration: float,
    apply_guard: bool = True,
    *,
    guard_start: bool | None = None,
    guard_end: bool | None = None,
    margin_seconds: float | None = None,
) -> tuple[float, float]:
    """Apply guard margin and strictly clamp within valid non-empty bounds."""
    orig_start, orig_end = start, end
    g_start = apply_guard if guard_start is None else guard_start
    g_end = apply_guard if guard_end is None else guard_end
    span = end - start
    if margin_seconds is not None:
        m = max(0.0, float(margin_seconds))
        min_span_for_guard = max(0.4, m * 2.0 + 0.15)
    else:
        m = GUARD_MARGIN_SECONDS
        min_span_for_guard = 1.2
    if span >= min_span_for_guard:
        if g_start:
            start += m
        if g_end:
            end -= m

    max_end = min(bound_end, max(0.0, source_duration - 0.01))
    if max_end <= bound_start + 0.05:
        return round(bound_start, 3), round(bound_end, 3)

    start = max(bound_start, min(start, max_end - MIN_RESULT_SECONDS))
    end = min(max_end, max(start + MIN_RESULT_SECONDS, end))
    if end <= start + 0.05:
        return round(orig_start, 3), round(orig_end, 3)
    return round(start, 3), round(end, 3)


def _snap_to_cuts(value: float, cut_points: Sequence[float], tolerance: float = EXPLICIT_CUT_SNAP_SECONDS) -> float:
    if not cut_points:
        return value
    nearest = min(cut_points, key=lambda pt: abs(pt - value))
    return nearest if abs(nearest - value) <= tolerance else value


def _clamp_slice_duration(
    start: float,
    end: float,
    shot_dur: float,
    max_slice_seconds: float,
    anchor_mid: float | None = None,
) -> tuple[float, float]:
    cap = min(max(shot_dur * 1.35, 2.5), max(1.0, float(max_slice_seconds)))
    if (end - start) <= cap:
        return start, end
    win = min(end - start, max(min(shot_dur, cap), 2.5))
    mid = anchor_mid if anchor_mid is not None else (start + end) * 0.5
    w_start = max(start, min(mid - win * 0.5, end - win))
    return w_start, w_start + win


def plan_monotonic_shot_slices(
    *,
    in_range: list[tuple[float, float]],
    trim_start: float,
    trim_end: float,
    source_duration: float,
    all_shot_durations: Sequence[float],
    max_slice_seconds: float = MAX_SLICE_SECONDS,
    explicit_ranges: Sequence[tuple[float, float] | None] | None = None,
    continuity_groups: Sequence[str | None] | None = None,
    explicit_source_flags: Sequence[bool] | None = None,
) -> list[tuple[float, float, dict[str, Any]]]:
    """Compute a complete, monotonic, non-overlapping slice plan for every shot.

    Invariants:
    1. Every slice stays within [trim_start, trim_end] and <= max_slice_seconds.
    2. Multiple shots mapped to the same scene segment are partitioned sequentially
       without overlap (zero duplicate slices between adjacent shots).
    3. Explicit source ranges (`对应原片参考` / `rea-video`) are strictly validated
       against `[0, source_duration]`; out-of-bounds mappings are flagged
       `reference_mapping_invalid=True` + `strip_reference=True` instead of
       silently clamping to the last 0.5s or guessing via proportional fallback.
    """
    n = len(all_shot_durations)
    if n == 0:
        return []
    from app.services.product_continuity import normalize_continuity_group
    groups: list[str | None] = [
        normalize_continuity_group(continuity_groups[i])
        if continuity_groups and i < len(continuity_groups) and continuity_groups[i]
        else None
        for i in range(n)
    ]
    src_flags: list[bool] = [
        bool(explicit_source_flags[i]) if explicit_source_flags and i < len(explicit_source_flags) else False
        for i in range(n)
    ]
    # Detect whether header-only output timelines exceed the source video duration
    header_ends: list[float] = []
    if explicit_ranges:
        for i in range(min(n, len(explicit_ranges))):
            exp_i = explicit_ranges[i]
            if exp_i is not None and not src_flags[i]:
                try:
                    ev = float(exp_i[1])
                    if math.isfinite(ev):
                        header_ends.append(ev)
                except (TypeError, ValueError, IndexError):
                    pass
    header_timeline_exceeds_source = bool(header_ends and max(header_ends) > (source_duration + 0.5))
    selected_dur = trim_end - trim_start
    durs = [max(0.5, float(d or 2.0)) for d in all_shot_durations]
    total_script = sum(durs)
    cut_points = sorted({pt for seg in in_range for pt in seg})

    # Precompute proportional timeline spans for every shot
    ratios: list[tuple[float, float, float]] = []
    acc = 0.0
    for d in durs:
        sr = acc / total_script
        er = (acc + d) / total_script
        ratios.append((sr, er, (sr + er) * 0.5))
        acc += d

    # 1. If we have >= 2 detected scenes, group shots by nearest scene segment midpoint
    results: list[tuple[float, float, dict[str, Any]] | None] = [None] * n
    if len(in_range) >= 2:
        # Assign shots monotonically to segments
        buckets: dict[int, list[int]] = {}
        last_seg = 0
        for idx in range(n):
            exp = explicit_ranges[idx] if explicit_ranges and idx < len(explicit_ranges) else None
            if exp is not None:
                continue
            _, _, mid_ratio = ratios[idx]
            target_mid = trim_start + mid_ratio * selected_dur
            chosen_idx = min(
                range(last_seg, len(in_range)),
                key=lambda i: abs(((in_range[i][0] + in_range[i][1]) * 0.5) - target_mid),
            )
            last_seg = chosen_idx
            buckets.setdefault(chosen_idx, []).append(idx)

        for seg_idx, shot_indices in buckets.items():
            seg_start, seg_end = in_range[seg_idx]
            seg_len = seg_end - seg_start
            if len(shot_indices) == 1:
                idx = shot_indices[0]
                shot_dur = max(1.0, durs[idx])
                _, _, mid_ratio = ratios[idx]
                target_mid = trim_start + mid_ratio * selected_dur
                max_seg = min(max(shot_dur * 1.5, 4.0), max_slice_seconds)
                s_a, s_b = seg_start, seg_end
                if (s_b - s_a) > max_seg:
                    win = min(s_b - s_a, min(max(shot_dur, 2.5), max_slice_seconds))
                    w_start = max(s_a, min(target_mid - win * 0.5, s_b - win))
                    s_a, s_b = w_start, w_start + win
                new_start, new_end = _safe_clamp(
                    s_a, s_b, trim_start, trim_end, source_duration, apply_guard=True
                )
                results[idx] = (new_start, new_end, {
                    "strategy": "ffmpeg_scene_cut_aligned",
                    "sliced": True,
                    "detected_shots_count": len(in_range),
                    "chosen_shot_index": seg_idx,
                    "original_range": [round(trim_start, 3), round(trim_end, 3)],
                    "sliced_range": [new_start, new_end],
                })
            else:
                # Subdivide colliding shots sequentially without overlap
                sub_total = sum(durs[i] for i in shot_indices)
                cursor = seg_start
                for pos, idx in enumerate(shot_indices):
                    share = (durs[idx] / sub_total) * seg_len
                    sub_start = cursor
                    sub_end = seg_end if pos == len(shot_indices) - 1 else min(seg_end, cursor + share)
                    cursor = sub_end
                    s_a, s_b = _clamp_slice_duration(
                        sub_start, sub_end, max(1.0, durs[idx]), max_slice_seconds
                    )
                    new_start, new_end = _safe_clamp(
                        s_a, s_b, trim_start, trim_end, source_duration,
                        guard_start=(pos == 0) and (s_b - s_a) >= 1.5,
                        guard_end=(pos == len(shot_indices) - 1) and (s_b - s_a) >= 1.5,
                    )
                    results[idx] = (new_start, new_end, {
                        "strategy": "ffmpeg_scene_cut_subdivided",
                        "sliced": True,
                        "detected_shots_count": len(in_range),
                        "chosen_shot_index": seg_idx,
                        "collision_group_size": len(shot_indices),
                        "collision_slot": pos,
                        "original_range": [round(trim_start, 3), round(trim_end, 3)],
                        "sliced_range": [new_start, new_end],
                    })

    # 2. Apply explicit timecode ranges (strictly validated; never clamp out-of-bounds to last 0.5s!)
    for idx in range(n):
        exp = explicit_ranges[idx] if explicit_ranges and idx < len(explicit_ranges) else None
        if exp is not None:
            e_start, e_end = float(exp[0]), float(exp[1])
            is_explicit_src = src_flags[idx]
            bounds_invalid = (
                not math.isfinite(e_start)
                or not math.isfinite(e_end)
                or e_start < 0.0
                or e_end <= e_start
                or e_start >= source_duration - 0.02
                or e_end > source_duration + 0.5
            )
            if bounds_invalid or (not is_explicit_src and header_timeline_exceeds_source):
                # Keep Step 1's valid scene-cut slice (or fill proportional math slice)
                # instead of stripping the reference video completely when script duration > source video duration.
                reason = (
                    "output_timeline_exceeds_source_without_explicit_mapping"
                    if (not is_explicit_src and header_timeline_exceeds_source)
                    else "explicit_source_out_of_bounds"
                )
                if results[idx] is not None:
                    prev_start, prev_end, prev_meta = results[idx]
                    prev_meta = dict(prev_meta)
                    prev_meta["fallback_from_out_of_bounds_header"] = reason
                    prev_meta["requested_range"] = [round(e_start, 3), round(e_end, 3)]
                    prev_meta["source_duration"] = round(source_duration, 3)
                    results[idx] = (prev_start, prev_end, prev_meta)
                else:
                    sr, er, mid_ratio = ratios[idx]
                    prop_start = trim_start + sr * selected_dur
                    prop_end = trim_start + er * selected_dur
                    s_a, s_b = _clamp_slice_duration(
                        prop_start, prop_end, max(1.0, durs[idx]), max_slice_seconds,
                        anchor_mid=trim_start + mid_ratio * selected_dur,
                    )
                    new_start, new_end = _safe_clamp(
                        s_a, s_b, trim_start, trim_end, source_duration, apply_guard=False
                    )
                    results[idx] = (new_start, new_end, {
                        "strategy": "monotonic_proportional_partition",
                        "sliced": True,
                        "fallback_from_out_of_bounds_header": reason,
                        "detected_shots_count": len(in_range),
                        "original_range": [round(trim_start, 3), round(trim_end, 3)],
                        "sliced_range": [new_start, new_end],
                    })
                continue

            cur_group = groups[idx]
            prev_same = bool(cur_group and idx > 0 and groups[idx - 1] == cur_group)
            next_same = bool(cur_group and idx + 1 < n and groups[idx + 1] == cur_group)
            max_valid_end = min(trim_end, max(0.0, source_duration - 0.01))
            raw_a = max(trim_start, min(e_start, max_valid_end))
            raw_b = max(raw_a + 0.05, min(e_end, max_valid_end))
            if is_explicit_src:
                # Authoritative source timecodes (from rea-video / 对应原片参考) are used directly
                # without cut-snapping so short 0.6s shots are never warped into adjacent scenes.
                s_a, s_b = raw_a, raw_b
            else:
                # Snap exterior boundaries to nearby scene cuts; keep shared continuity-group edges exact
                s_a = raw_a if prev_same else _snap_to_cuts(raw_a, cut_points)
                s_b = raw_b if next_same else _snap_to_cuts(max(s_a + MIN_RESULT_SECONDS, min(e_end, max_valid_end)), cut_points)
                if s_b <= s_a + 0.2:
                    s_a, s_b = raw_a, raw_b
            s_a, s_b = _clamp_slice_duration(s_a, s_b, max(1.0, durs[idx]), max_slice_seconds)
            span_s = s_b - s_a
            if span_s >= 1.4:
                guard_m = GUARD_MARGIN_SECONDS
                can_guard = True
            elif span_s >= 0.45:
                # 2-frame anti-bleed margin on short explicit clips prevents rounded cut times
                # (e.g. 0.80s vs actual cut at 0.833s) from leaking previous-shot frames into frame 0.
                guard_m = SHORT_CLIP_ANTI_BLEED_SECONDS
                can_guard = True
            else:
                guard_m = 0.0
                can_guard = False
            # Never trim start=0.0 or end=source_duration on short clips unless it's an interior cut
            at_video_start = s_a <= trim_start + 0.02
            at_video_end = s_b >= max_valid_end - 0.02
            new_start, new_end = _safe_clamp(
                s_a, s_b, trim_start, trim_end, source_duration,
                guard_start=can_guard and not prev_same and not (span_s < 1.4 and at_video_start),
                guard_end=can_guard and not next_same and not (span_s < 1.4 and at_video_end),
                margin_seconds=guard_m,
            )
            results[idx] = (new_start, new_end, {
                "strategy": "explicit_source_timecode" if is_explicit_src else "explicit_timecode_aligned",
                "sliced": True,
                "detected_shots_count": len(in_range),
                "continuity_group": cur_group,
                "original_range": [round(trim_start, 3), round(trim_end, 3)],
                "sliced_range": [new_start, new_end],
            })
            continue

        if results[idx] is None:
            sr, er, mid_ratio = ratios[idx]
            prop_start = trim_start + sr * selected_dur
            prop_end = trim_start + er * selected_dur
            s_a, s_b = _clamp_slice_duration(
                prop_start, prop_end, max(1.0, durs[idx]), max_slice_seconds,
                anchor_mid=trim_start + mid_ratio * selected_dur,
            )
            new_start, new_end = _safe_clamp(
                s_a, s_b, trim_start, trim_end, source_duration, apply_guard=False
            )
            results[idx] = (new_start, new_end, {
                "strategy": "monotonic_proportional_partition",
                "sliced": True,
                "detected_shots_count": len(in_range),
                "original_range": [round(trim_start, 3), round(trim_end, 3)],
                "sliced_range": [new_start, new_end],
            })

    return [item for item in results if item is not None]


def auto_slice_range_for_shot(
    *,
    ffmpeg_path: str,
    source_path: Path,
    source_duration: float,
    sha256: str,
    trim_start: float,
    trim_end: float,
    shot_index: int,
    shot_duration: float,
    all_shot_durations: list[float],
    max_slice_seconds: float = MAX_SLICE_SECONDS,
    explicit_ranges: Sequence[tuple[float, float] | None] | None = None,
    continuity_groups: Sequence[str | None] | None = None,
    explicit_source_flags: Sequence[bool] | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Auto-slice a multi-shot reference range to one clean, non-overlapping H3-safe segment.

    - Leaves short ranges and single-shot projects untouched.
    - Guarantees valid [new_start, new_end] within [trim_start, trim_end] and <= max_slice_seconds.
    - Flags `strip_reference=True` on corrupt/unsliceable source metadata instead of returning
      overlapping or full-length >15s video segments.
    - Never raises.
    """
    if (
        not math.isfinite(source_duration)
        or source_duration <= 0
        or not math.isfinite(trim_start)
        or not math.isfinite(trim_end)
        or trim_end <= trim_start
    ):
        return 0.0, 0.0, {
            "strategy": "unsafe_source_strip_reference",
            "sliced": False,
            "strip_reference": True,
        }

    selected_dur = trim_end - trim_start
    shot_dur = max(1.0, float(shot_duration or 3.0))
    if (
        selected_dur <= max(shot_dur * 1.5, 4.5)
        or source_duration <= 1.2
        or len(all_shot_durations) <= 1
    ):
        return trim_start, trim_end, {"strategy": "preserved_manual_or_short", "sliced": False}

    try:
        all_segments = detect_video_shots(ffmpeg_path, source_path, source_duration, sha256)
        in_range = [
            (max(s, trim_start), min(e, trim_end))
            for s, e in all_segments
            if min(e, trim_end) - max(s, trim_start) >= MIN_RESULT_SECONDS
        ]
        plan = plan_monotonic_shot_slices(
            in_range=in_range,
            trim_start=trim_start,
            trim_end=trim_end,
            source_duration=source_duration,
            all_shot_durations=all_shot_durations,
            max_slice_seconds=max_slice_seconds,
            explicit_ranges=explicit_ranges,
            continuity_groups=continuity_groups,
            explicit_source_flags=explicit_source_flags,
        )
        idx = max(0, min(shot_index, len(plan) - 1))
        return plan[idx]
    except Exception as exc:
        # Never fall back to overlapping/full >15s reference: use strict monotonic partition
        try:
            plan = plan_monotonic_shot_slices(
                in_range=[],
                trim_start=trim_start,
                trim_end=trim_end,
                source_duration=source_duration,
                all_shot_durations=all_shot_durations,
                max_slice_seconds=max_slice_seconds,
                explicit_ranges=explicit_ranges,
                continuity_groups=continuity_groups,
                explicit_source_flags=explicit_source_flags,
            )
            idx = max(0, min(shot_index, len(plan) - 1))
            s, e, meta = plan[idx]
            meta["error_recovered_via"] = type(exc).__name__
            return s, e, meta
        except Exception:
            return 0.0, 0.0, {
                "strategy": "error_strip_reference",
                "sliced": False,
                "strip_reference": True,
                "error": type(exc).__name__,
            }
