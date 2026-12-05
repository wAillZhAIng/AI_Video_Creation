"""Defensive FFmpeg scene-cut auto-slicer and anti-bleed guardrail for reference videos.

Prevents multi-shot reference videos (e.g., 16s commercials attached as project
defaults) from bleeding unrelated scenes into individual 2-5s shots, while
guaranteeing zero hangs, zero 422 range errors, and silent fallback on any error.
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
MIN_RESULT_SECONDS = 0.5
SCENE_THRESHOLD = 0.25
MAX_SLICE_SECONDS = 6.5
EXPLICIT_CUT_SNAP_SECONDS = 0.6
DETECT_TIMEOUT_SECONDS = 30


def _merge_short_segments(cuts: list[float], duration: float) -> list[tuple[float, float]]:
    """Build clean [start, end] intervals and merge sub-0.8s flash fragments."""
    points = [0.0] + sorted(t for t in cuts if 0.05 < t < duration - 0.05) + [duration]
    raw = [(points[i], points[i + 1]) for i in range(len(points) - 1) if points[i + 1] > points[i]]
    if not raw:
        return [(0.0, duration)]
    merged: list[list[float]] = []
    for start, end in raw:
        if not merged:
            merged.append([start, end])
            continue
        if (end - start) < MIN_SHOT_SECONDS:
            merged[-1][1] = end
        elif (merged[-1][1] - merged[-1][0]) < MIN_SHOT_SECONDS:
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
    timeout_seconds: int = DETECT_TIMEOUT_SECONDS,
) -> list[tuple[float, float]]:
    """Detect clean single-shot intervals with fast downscaled FFmpeg probe + cache.

    Never raises: any FFmpeg error, timeout, or corrupt file silently falls back
    to [(0.0, source_duration)].
    """
    if not math.isfinite(source_duration) or source_duration <= 0:
        return []
    threshold = max(0.05, min(0.95, float(scene_threshold)))
    threshold_suffix = "" if abs(threshold - SCENE_THRESHOLD) < 1e-6 else f":t{round(threshold, 3)}"
    cache_key = f"{sha256}:{round(source_duration, 3)}{threshold_suffix}"
    if cache_key in _MEMORY_CACHE:
        return list(_MEMORY_CACHE[cache_key])

    file_suffix = "" if not threshold_suffix else f"-t{round(threshold, 3)}"
    cache_file = _CACHE_DIR / f"{sha256}-{round(source_duration, 3)}{file_suffix}.json"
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
            f"scale=320:-1,select='gt(scene,{threshold})',showinfo",
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(10, int(timeout_seconds)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return fallback
        cuts = [float(m.group(1)) for m in _PTS_RE.finditer(proc.stderr or "")]
        segments = _merge_short_segments(cuts, source_duration)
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
    segments: list[tuple[float, float]],
    source_duration: float,
    *,
    min_shot_seconds: float = 2.5,
    max_shot_seconds: float = 8.0,
    target_shot_seconds: float = 5.0,
    guard_margin_seconds: float = 0.12,
) -> list[dict[str, Any]]:
    """Convert raw scene segments from a long video into H3-safe, physically stable shots.

    Guarantees:
    - Merges sub-``min_shot_seconds`` flash fragments into neighboring shots.
    - Subdivides long continuous takes exceeding ``max_shot_seconds`` (capped at 15s)
      into balanced sub-shots around ``target_shot_seconds`` to prevent physical drift.
    - Applies an interior boundary guard margin at scene cuts so adjacent transition
      frames never bleed into a shot's reference clip.
    """
    if not math.isfinite(source_duration) or source_duration <= 0:
        return []
    duration = round(float(source_duration), 3)
    safe_max = max(2.0, min(15.0, float(max_shot_seconds)))
    safe_min = max(1.0, min(safe_max, float(min_shot_seconds)))
    safe_target = max(safe_min, min(safe_max, float(target_shot_seconds)))
    safe_guard = max(0.0, min(0.5, float(guard_margin_seconds)))

    cleaned = sorted(
        (max(0.0, round(float(s), 3)), min(duration, round(float(e), 3)))
        for s, e in (segments or [(0.0, duration)])
        if math.isfinite(s) and math.isfinite(e) and min(duration, float(e)) > max(0.0, float(s)) + 0.05
    )
    if not cleaned:
        cleaned = [(0.0, duration)]

    # 1. Merge fragments shorter than safe_min with adjacent segments.
    merged: list[list[float]] = []
    for start, end in cleaned:
        if not merged:
            merged.append([start, end])
            continue
        seg_len = end - start
        prev_len = merged[-1][1] - merged[-1][0]
        if seg_len < safe_min or prev_len < safe_min:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    if len(merged) >= 2 and (merged[-1][1] - merged[-1][0]) < safe_min:
        merged[-2][1] = merged[-1][1]
        merged.pop()

    # 2. Subdivide segments exceeding safe_max into balanced windows.
    planned_raw: list[tuple[float, float, str]] = []
    single_source = len(merged) == 1
    for start, end in merged:
        seg_len = end - start
        if seg_len <= safe_max + 1e-6:
            strategy = "single_segment" if single_source else "scene_cut"
            planned_raw.append((round(start, 3), round(end, 3), strategy))
            continue
        pieces = max(2, int(math.ceil(seg_len / safe_target)))
        while (seg_len / pieces) > safe_max + 1e-6:
            pieces += 1
        step = seg_len / pieces
        for idx in range(pieces):
            sub_start = start + idx * step
            sub_end = end if idx == pieces - 1 else start + (idx + 1) * step
            planned_raw.append((round(sub_start, 3), round(sub_end, 3), "subdivided_long_take"))

    # 3. Apply interior guard margin at cut boundaries without collapsing below safe floor.
    results: list[dict[str, Any]] = []
    total_count = len(planned_raw)
    min_floor = min(duration, max(0.5, min(2.0, safe_min)))
    for idx, (raw_start, raw_end, strategy) in enumerate(planned_raw, start=1):
        trim_start, trim_end = raw_start, raw_end
        if total_count > 1 and safe_guard > 0:
            left_pad = safe_guard if idx > 1 else 0.0
            right_pad = safe_guard if idx < total_count else 0.0
            if (trim_end - trim_start) - (left_pad + right_pad) >= min_floor:
                trim_start = round(trim_start + left_pad, 3)
                trim_end = round(trim_end - right_pad, 3)
        trim_start = max(0.0, min(trim_start, max(0.0, duration - 0.05)))
        trim_end = min(duration, max(trim_start + 0.05, trim_end))
        clip_duration = round(trim_end - trim_start, 2)
        shot_duration = round(max(1.0, min(15.0, clip_duration)), 1)
        results.append({
            "index": idx,
            "raw_start_seconds": raw_start,
            "raw_end_seconds": raw_end,
            "trim_start_seconds": round(trim_start, 3),
            "trim_end_seconds": round(trim_end, 3),
            "clip_duration_seconds": clip_duration,
            "duration_seconds": shot_duration,
            "source_cut_strategy": strategy,
        })
    return results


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
) -> tuple[float, float]:
    """Apply guard margin and strictly clamp within valid non-empty bounds."""
    orig_start, orig_end = start, end
    g_start = apply_guard if guard_start is None else guard_start
    g_end = apply_guard if guard_end is None else guard_end
    if (end - start) >= 1.2:
        if g_start:
            start += GUARD_MARGIN_SECONDS
        if g_end:
            end -= GUARD_MARGIN_SECONDS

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
    groups: list[str | None] = [
        (str(continuity_groups[i]).strip() or None)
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
                reason = (
                    "output_timeline_exceeds_source_without_explicit_mapping"
                    if (not is_explicit_src and header_timeline_exceeds_source)
                    else "explicit_source_out_of_bounds"
                )
                results[idx] = (0.0, 0.0, {
                    "strategy": "reference_mapping_invalid",
                    "sliced": False,
                    "strip_reference": True,
                    "reference_mapping_invalid": True,
                    "reason": reason,
                    "requested_range": [round(e_start, 3), round(e_end, 3)],
                    "source_duration": round(source_duration, 3),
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
            can_guard = (s_b - s_a) >= 1.4
            new_start, new_end = _safe_clamp(
                s_a, s_b, trim_start, trim_end, source_duration,
                guard_start=can_guard and not prev_same,
                guard_end=can_guard and not next_same,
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
