"""Product state continuity, identity-vs-state decoupling, and per-shot reference routing.

This module implements Phase 1 + Phase 2 continuity primitives:
1. Lightweight structured per-shot product state (`state_before`, `state_after`,
   `continuity_group`, `shape_restoration_allowed`, `packaging_stage`).
2. Sequence-aware inference so continuous irreversible deformation/consumption
   beats (e.g., squeezing clay/squishy toys, slicing, melting, pouring) are
   grouped cleanly without falsely chaining independent hard-cut scenes or
   blocking natural elastic rebound.
3. Per-shot product reference image routing so unboxing shots prioritize
   packaging photos while actively deforming/deformed shots keep minimal
   identity/material anchors instead of flooding H3 with 4 intact box photos.
4. Identity-vs-state decoupled `subject_definitions` wording so H3 preserves
   color/surface/material identity without resetting deformed geometry back to
   an intact factory silhouette.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_PRODUCT_STATES = frozenset({
    "packaging",
    "unboxing",
    "intact",
    "deforming",
    "deformed",
    "consumed",
    "restoring",
})

DEFORMED_STATES = frozenset({"deforming", "deformed", "consumed"})

_GLOBAL_BLOCK_SPLIT_RE = re.compile(r"\n\s*全局一致设定\s*[：:]")

_REBOUND_RE = re.compile(
    r"(?:慢回弹|自动回弹|缓慢回弹|弹性回弹|回弹|复原|恢复原状|弹回原形|恢复饱满|恢复原样|"
    r"\brebound\b|spring\s+back|slow[- ]?rising|elastic\s+recovery|returns?\s+to\s+(?:its\s+)?original\s+shape)",
    re.IGNORECASE,
)

_FRESH_RESET_RE = re.compile(
    r"(?:全新未拆|拿出一[个颗只件]新|换一[个颗只件]新|重新展示完好|另一[个颗只件]完好|未捏过|"
    r"brand[- ]?new\s+intact|fresh\s+unopened|new\s+untouched)",
    re.IGNORECASE,
)

_DEFORM_ACTION_RE = re.compile(
    r"(?:捏扁|压扁|按扁|挤扁|捏碎|压碎|捏裂|按裂|挤裂|揉捏|捏压|按压变形|压实|压平|搓揉|揉成|捏出|"
    r"外壳(?:裂|开裂|破裂|出现裂纹|呈网状)|表皮(?:开裂|裂纹|破裂)|细密裂纹|网状裂纹|裂纹|"
    r"软泥|泥团|泥饼|扁平泥|切开|撕开|剪开|掰开|拆碎|挤出|挤压出|融化|化开|涂抹开|"
    r"\bsquish(?:ed|ing)?\b|\bcrush(?:ed|ing)?\b|\bflatten(?:ed|ing)?\b|\bdeform(?:ed|ing)?\b|"
    r"\bcrack(?:ed|ing|s)?\b|\bknead(?:ed|ing)?\b|\bsmash(?:ed|ing)?\b|\bslic(?:e|ed|ing)\b|\bmelt(?:ed|ing)?\b)",
    re.IGNORECASE,
)

_ALREADY_DEFORMED_OR_CONTINUING_RE = re.compile(
    r"(?:继续(?:捏|压|按|揉|挤|搓)|进一步(?:捏|压|按|揉|挤|压缩|压实|捏扁)|"
    r"彻底(?:捏扁|压扁|压平|变形|揉成)|完全(?:捏扁|压扁|压平|变形|坍塌)|"
    r"接着(?:捏|压|按|揉|挤)|"
    r"已经(?:捏扁|压扁|捏碎|开裂|变形)|已(?:捏扁|压扁|捏碎|变形|裂开)|"
    r"揉成一团|捏成一团|压成泥饼|扁平状态|彻底扁平|"
    r"continu(?:e|ing)\s+to\s+(?:squish|press|flatten|knead|crush)|"
    r"further\s+(?:flatten|squish|compress|deform)|already\s+(?:squished|flattened|deformed|cracked))",
    re.IGNORECASE,
)

_CONSUMED_RE = re.compile(
    r"(?:倒空|用完|喝完|吃完|完全融化|融化成液|挤干|挤空|涂抹吸收|"
    r"\bconsumed\b|\bemptied\b|\bfully\s+melted\b)",
    re.IGNORECASE,
)

_SEALED_PACKAGING_RE = re.compile(
    r"(?:未拆封|密封盒|完整礼盒|闭合礼盒|包装外观|外盒展示|盒装展示|礼盒静置|纸盒静置|"
    r"sealed\s+(?:box|package|packaging)|closed\s+(?:box|packaging))",
    re.IGNORECASE,
)

_UNBOXING_RE = re.compile(
    r"(?:开盒|开箱|拆盒|拆箱|拆封|掀开盒盖|打开盒盖|打开礼盒|打开包装|取出产品|从盒中取出|"
    r"从包装(?:中|里)?取出|拿出玩具|拿出产品|透明包装袋|透明内盒|礼盒|包装盒|外盒|纸盒|"
    r"\bunbox(?:ing)?\b|open(?:ing)?\s+(?:the\s+)?(?:box|package|packaging|lid)|"
    r"tak(?:e|ing)\s+(?:out|from)\s+(?:the\s+)?(?:box|bag|package))",
    re.IGNORECASE,
)

_BARE_PRODUCT_RE = re.compile(
    r"(?:掌心|手握|单手|双手|握持|托举|裸品|本体|捏|按压|揉捏|压扁|细节特写|材质特写|纹理特写|"
    r"\bbare\b|in\s+(?:hand|palm)|holding\s+(?:the\s+)?(?:toy|product)|close[- ]?up)",
    re.IGNORECASE,
)

_SPLIT_MARKER_RE = re.compile(r"(?:\(\s*\d+\s*/\s*\d+\s*\)|（\s*(?:拆分段\s*)?\d+\s*/\s*\d+\s*）)")

_PACKAGING_IMAGE_HINT_RE = re.compile(
    r"(?:packag|box|carton|gift|礼盒|外盒|包装|盒装|纸盒|封套|袋装)",
    re.IGNORECASE,
)
_GROUP_IMAGE_HINT_RE = re.compile(
    r"(?:套装|多件|全家福|三件|组合|合集|系列|set|bundle|group|multi|collection|3pcs|pack)",
    re.IGNORECASE,
)
_SINGLE_IMAGE_HINT_RE = re.compile(
    r"(?:单品|单个|特写|细节|材质|纹理|本体|裸品|正面|侧面|背面|front|side|back|detail|macro|single|close)",
    re.IGNORECASE,
)

_IMAGE_TRAITS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def inspect_product_image_visual_traits(image_path: str | Path | None) -> dict[str, Any]:
    """Deterministically classify studio catalog photos vs hand-action video screenshots & box infographics.

    Fast (<10ms on thumbnails/photos), zero-LLM, cached by `(path, mtime_ns)`.
    Used to prevent:
    1. Video-frame screenshots (hands + plastic bag + crushed product) from polluting
       intact/unboxing shots or double-locking `<Video 1>` backgrounds.
    2. Outer dimension-annotated packaging box graphics (`7cm x 10cm`) from being selected
       as the sole `<Picture 1>` anchor on bare deformed shots.
    """
    default = {
        "analyzed": False,
        "is_clean_studio": False,
        "is_hand_or_video_screenshot": False,
        "has_outer_box_or_annotations": False,
    }
    if not image_path:
        return default
    p = Path(image_path)
    try:
        st = p.stat()
    except OSError:
        return default
    cache_key = (str(p), int(st.st_mtime_ns))
    cached = _IMAGE_TRAITS_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    try:
        import numpy as np
        from PIL import Image

        with Image.open(p) as pil_im:
            rgb = pil_im.convert("RGB")
            w, h = rgb.size
            if w < 16 or h < 16:
                return default
            ar = h / float(w)
            small = np.asarray(rgb.resize((240, 240), Image.Resampling.BILINEAR), dtype=np.uint8)

        # Compute HSV-equivalent channels in pure NumPy (no cv2 Chinese-path issues on Windows)
        r = small[:, :, 0].astype(np.float32)
        g = small[:, :, 1].astype(np.float32)
        b = small[:, :, 2].astype(np.float32)
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin
        sat = np.where(cmax > 0, (delta / np.maximum(cmax, 1.0)) * 255.0, 0.0)
        val = cmax

        # Hue in [0, 180) matching OpenCV convention
        hue = np.zeros_like(cmax)
        nz = delta > 1e-3
        r_max = nz & (cmax == r)
        g_max = nz & (cmax == g)
        b_max = nz & (cmax == b)
        hue[r_max] = (30.0 * ((g[r_max] - b[r_max]) / delta[r_max])) % 180.0
        hue[g_max] = 30.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
        hue[b_max] = 30.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)

        # 1. Outer 6% border whiteness / uniformity
        b_px = 14
        border_mask = np.zeros((240, 240), dtype=bool)
        border_mask[:b_px, :] = True
        border_mask[-b_px:, :] = True
        border_mask[:, :b_px] = True
        border_mask[:, -b_px:] = True
        white_border_ratio = float(np.mean((val[border_mask] >= 228.0) & (sat[border_mask] <= 32.0)))

        # 2. Warm skin-tone fraction across frame (H in [4, 22], S in [35, 190], V >= 70)
        skin_mask = (hue >= 4.0) & (hue <= 22.0) & (sat >= 35.0) & (sat <= 190.0) & (val >= 70.0)
        skin_ratio = float(np.mean(skin_mask))

        # 3. Dark thin dimension lines / text annotations in outer 22% ring on white studio photos
        m_px = 52
        outer_mask = np.zeros((240, 240), dtype=bool)
        outer_mask[:m_px, :] = True
        outer_mask[-m_px:, :] = True
        outer_mask[:, :m_px] = True
        outer_mask[:, -m_px:] = True
        dark_outer_ratio = float(np.mean((val[outer_mask] < 105.0) & (sat[outer_mask] < 60.0)))

        is_clean_studio = bool(white_border_ratio >= 0.60 and skin_ratio < 0.14)
        # Only flag true video-frame screenshots (16:9 / 9:16 aspect ratio >= 1.45 without white studio border);
        # never misclassify square 1:1 / 3:4 warm-lit lamp, amber, gold, or wood product photos as "skin screenshots".
        is_hand_or_video_screenshot = bool(
            white_border_ratio < 0.35 and ar >= 1.45
        )
        has_outer_box_or_annotations = bool(is_clean_studio and dark_outer_ratio >= 0.0025)

        traits = {
            "analyzed": True,
            "is_clean_studio": is_clean_studio,
            "is_hand_or_video_screenshot": is_hand_or_video_screenshot,
            "has_outer_box_or_annotations": has_outer_box_or_annotations,
            "white_border_ratio": round(white_border_ratio, 3),
            "skin_ratio": round(skin_ratio, 3),
            "dark_outer_ratio": round(dark_outer_ratio, 4),
            "aspect_ratio": round(ar, 3),
        }
        if len(_IMAGE_TRAITS_CACHE) > 512:
            _IMAGE_TRAITS_CACHE.clear()
        _IMAGE_TRAITS_CACHE[cache_key] = traits
        return dict(traits)
    except Exception:
        return default


_NO_CONTINUITY_GROUP_VALUES = frozenset({
    "",
    "无",
    "无连续组",
    "没有",
    "独立",
    "独立镜头",
    "不连续",
    "非连续",
    "none",
    "null",
    "nil",
    "n/a",
    "na",
    "false",
    "-",
    "--",
    "—",
    "–",
    "/",
})


def normalize_continuity_group(raw: Any) -> str | None:
    """Normalize explicit continuity_group strings, converting placeholder '无'/'none' to None."""
    if raw is None:
        return None
    cleaned = str(raw).strip().strip("`'\"“”‘’()（）[]【】")
    if not cleaned:
        return None
    if cleaned.lower() in _NO_CONTINUITY_GROUP_VALUES:
        return None
    return cleaned


def strip_global_context_block(text: str) -> str:
    """Remove appended `全局一致设定：...` suffix so per-shot state inference reads only this shot."""
    raw = str(text or "")
    parts = _GLOBAL_BLOCK_SPLIT_RE.split(raw, maxsplit=1)
    return parts[0].strip()


def _normalize_single_state_token(token: str) -> str | None:
    low = (token or "").strip().lower()
    if not low:
        return None
    if low in VALID_PRODUCT_STATES:
        return low
    if any(k in low for k in ("回弹", "复原", "恢复", "rebound", "restor", "elastic")):
        return "restoring"
    if any(k in low for k in ("消耗", "融化", "倒空", "用完", "consum", "melt")):
        return "consumed"
    if any(k in low for k in ("已捏扁", "已压扁", "已变形", "已形变", "已捏碎", "彻底捏扁", "完全扁", "deformed", "flattened", "squished", "crushed")):
        return "deformed"
    if any(k in low for k in ("形变中", "捏压中", "挤压中", "揉捏中", "变形中", "捏扁中", "deforming", "squeezing", "cracking")):
        return "deforming"
    if any(k in low for k in ("开盒", "开箱", "拆封", "取出", "unbox")):
        return "unboxing"
    if any(k in low for k in ("包装", "盒装", "未拆", "密封", "packag", "sealed")):
        return "packaging"
    if any(k in low for k in ("完好", "完整", "原状", "静态", "展示", "intact", "original")):
        return "intact"
    return None


def parse_explicit_product_state(raw_state: str) -> tuple[str | None, str | None]:
    """Parse explicit `产品状态` field values such as `deforming -> deformed` or `形变中`."""
    cleaned = (raw_state or "").strip()
    if not cleaned:
        return None, None
    arrow_parts = re.split(r"\s*(?:->|→|=>|到|变为|转为)\s*", cleaned, maxsplit=1)
    if len(arrow_parts) == 2:
        before = _normalize_single_state_token(arrow_parts[0])
        after = _normalize_single_state_token(arrow_parts[1])
        return before or after, after or before
    single = _normalize_single_state_token(cleaned)
    return single, single


def infer_shot_product_state(
    visual_prompt: str,
    action: str = "",
    scene_title: str = "",
    *,
    explicit_state: str = "",
    explicit_group: str = "",
) -> dict[str, Any]:
    """Infer lightweight structured product state for a single shot."""
    shot_visual = strip_global_context_block(visual_prompt)
    combined = "\n".join(part for part in (scene_title, shot_visual, action) if part).strip()

    exp_before, exp_after = parse_explicit_product_state(explicit_state)
    exp_group = normalize_continuity_group(explicit_group)
    explicit_source = bool(exp_before or exp_after or exp_group)

    has_rebound = bool(_REBOUND_RE.search(combined))
    has_deform = bool(_DEFORM_ACTION_RE.search(combined))
    has_continuing_deform = bool(_ALREADY_DEFORMED_OR_CONTINUING_RE.search(combined))
    has_consumed = bool(_CONSUMED_RE.search(combined))
    has_sealed = bool(_SEALED_PACKAGING_RE.search(combined))
    has_unboxing = bool(_UNBOXING_RE.search(combined))
    has_bare = bool(_BARE_PRODUCT_RE.search(combined))

    if exp_before or exp_after:
        state_before = exp_before or "intact"
        state_after = exp_after or state_before
    elif has_rebound:
        state_before = "deformed" if (has_deform or has_continuing_deform) else "deforming"
        state_after = "restoring"
    elif has_consumed:
        state_before = "deforming" if has_continuing_deform else "intact"
        state_after = "consumed"
    elif has_continuing_deform:
        state_before = "deforming"
        state_after = "deformed"
    elif has_deform:
        state_before = "intact"
        state_after = "deforming"
    elif has_sealed and not has_unboxing:
        state_before = "packaging"
        state_after = "packaging"
    elif has_unboxing:
        state_before = "packaging"
        state_after = "intact"
    else:
        state_before = "intact"
        state_after = "intact"

    # Shape restoration policy:
    # - Never globally ban restoration: elastic/slow-rising products explicitly rebound.
    # - Disallow automatic intact-shape restoration only when the shot is actively
    #   deforming/deformed/consumed WITHOUT rebound/restoration cues.
    if state_after == "restoring" or has_rebound:
        shape_restoration_allowed = True
    elif state_before in DEFORMED_STATES or state_after in DEFORMED_STATES:
        shape_restoration_allowed = False
    else:
        shape_restoration_allowed = True

    # Packaging stage for per-shot product image routing
    if state_before == "packaging" and state_after == "packaging":
        packaging_stage = "sealed"
    elif state_before == "packaging" or state_after == "unboxing" or (has_unboxing and not has_deform):
        packaging_stage = "unboxing"
    elif has_unboxing and has_bare:
        packaging_stage = "mixed"
    elif has_sealed:
        packaging_stage = "sealed"
    else:
        packaging_stage = "bare"

    return {
        "state_before": state_before,
        "state_after": state_after,
        "continuity_group": exp_group,
        "shape_restoration_allowed": shape_restoration_allowed,
        "packaging_stage": packaging_stage,
        "explicit_source": explicit_source,
    }


def _extract_shot_text_fields(shot: Any) -> tuple[str, str, str]:
    if isinstance(shot, Mapping):
        return (
            str(shot.get("visual_prompt") or ""),
            str(shot.get("action") or ""),
            str(shot.get("scene_title") or ""),
        )
    return (
        str(getattr(shot, "visual_prompt", "") or ""),
        str(getattr(shot, "action", "") or ""),
        str(getattr(shot, "scene_title", "") or ""),
    )


def infer_sequence_product_states(
    shots: Sequence[Any],
    *,
    time_ranges: Sequence[Sequence[float] | None] | None = None,
    explicit_metas: Sequence[Mapping[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """Infer sequence-aware product states and continuity groups across ordered shots."""
    n = len(shots)
    if n == 0:
        return []

    states: list[dict[str, Any]] = []
    texts: list[str] = []
    for idx, shot in enumerate(shots):
        vp, act, title = _extract_shot_text_fields(shot)
        combined = "\n".join(part for part in (title, strip_global_context_block(vp), act) if part)
        texts.append(combined)

        exp = explicit_metas[idx] if explicit_metas and idx < len(explicit_metas) and explicit_metas[idx] else {}
        if isinstance(exp, Mapping) and exp.get("state_before") and exp.get("state_after") and "shape_restoration_allowed" in exp:
            # Already structured state metadata
            states.append({
                "state_before": str(exp["state_before"]),
                "state_after": str(exp["state_after"]),
                "continuity_group": normalize_continuity_group(exp.get("continuity_group")),
                "shape_restoration_allowed": bool(exp["shape_restoration_allowed"]),
                "packaging_stage": str(exp.get("packaging_stage") or "bare"),
                "explicit_source": bool(exp.get("explicit_source", False)),
            })
        else:
            states.append(
                infer_shot_product_state(
                    vp,
                    act,
                    title,
                    explicit_state=str(exp.get("explicit_state") or "") if isinstance(exp, Mapping) else "",
                    explicit_group=str(exp.get("explicit_group") or exp.get("continuity_group") or "") if isinstance(exp, Mapping) else "",
                )
            )

    auto_group_counter = 0
    for idx in range(1, n):
        prev = states[idx - 1]
        cur = states[idx]

        # Honor explicit groups without overriding user intent
        if cur.get("continuity_group"):
            if prev.get("continuity_group") == cur.get("continuity_group") and prev["state_after"] in DEFORMED_STATES:
                if cur["state_before"] == "intact":
                    cur["state_before"] = prev["state_after"]
            continue

        # Never auto-chain across explicit fresh-product resets or sealed packaging intros
        if _FRESH_RESET_RE.search(texts[idx]) or cur.get("packaging_stage") == "sealed":
            continue

        prev_deformed = prev["state_after"] in DEFORMED_STATES and not prev["shape_restoration_allowed"]
        cur_deformed = (
            cur["state_after"] in DEFORMED_STATES or cur["state_before"] in DEFORMED_STATES
        ) and not cur["shape_restoration_allowed"]
        cur_rebound_from_deform = (
            cur["state_after"] == "restoring" and prev["state_after"] in DEFORMED_STATES
        )
        if not (prev_deformed and (cur_deformed or cur_rebound_from_deform)):
            continue

        # Require an explicit continuity cue so unrelated hard-cut scenes never chain accidentally
        adjacent_time = False
        if time_ranges and idx < len(time_ranges) and time_ranges[idx - 1] and time_ranges[idx]:
            try:
                prev_end = float(time_ranges[idx - 1][1])
                cur_start = float(time_ranges[idx][0])
                adjacent_time = -0.15 <= (cur_start - prev_end) <= 0.55
            except (TypeError, ValueError, IndexError):
                adjacent_time = False

        has_split_marker = bool(_SPLIT_MARKER_RE.search(texts[idx]))
        has_continue_word = bool(_ALREADY_DEFORMED_OR_CONTINUING_RE.search(texts[idx]))
        if not (adjacent_time or has_split_marker or has_continue_word or cur_rebound_from_deform):
            continue

        group = prev.get("continuity_group")
        if not group:
            auto_group_counter += 1
            group = f"auto_cont_{auto_group_counter}"
            prev["continuity_group"] = group
        cur["continuity_group"] = group
        if cur["state_before"] == "intact":
            cur["state_before"] = prev["state_after"]

    return states


def should_decouple_product_shape(shot_state: Mapping[str, Any] | None) -> bool:
    """Return True when intact factory shape must NOT override current deformed/consumed geometry."""
    if not isinstance(shot_state, Mapping):
        return False
    if shot_state.get("shape_restoration_allowed", True):
        return False
    return (
        shot_state.get("state_before") in DEFORMED_STATES
        or shot_state.get("state_after") in DEFORMED_STATES
    )


def _classify_product_image_role(item: Mapping[str, Any]) -> str:
    purpose = str(item.get("purpose") or "other").strip().lower()
    notes = str(item.get("notes") or "")
    rel = str(item.get("relative_path") or item.get("filename") or "")
    combined = f"{purpose} {notes} {rel}"

    if purpose == "packaging" or _PACKAGING_IMAGE_HINT_RE.search(combined):
        return "packaging"
    if _GROUP_IMAGE_HINT_RE.search(combined):
        return "group"
    if purpose in {"front", "side", "back", "detail", "size"} or _SINGLE_IMAGE_HINT_RE.search(combined):
        return "single"
    return "generic"


def select_product_images_for_shot(
    images: Sequence[Mapping[str, Any]],
    *,
    shot_state: Mapping[str, Any] | None = None,
    visual_prompt: str = "",
    action: str = "",
    max_images: int = 4,
) -> list[str]:
    """Select and order per-shot product reference image IDs matched to shot context & state.

    Guarantees:
    - Deterministic ordering (stable tie-break by product image `order`).
    - Always returns at least 1 image ID whenever `images` is non-empty.
    - For deformed/deforming shots with `shape_restoration_allowed=False`, caps
      intact product photos to 1–2 identity anchors so H3 doesn't fight deformation
      with 4 intact factory box photos.
    """
    if not images:
        return []
    state = dict(shot_state) if isinstance(shot_state, Mapping) else infer_shot_product_state(visual_prompt, action)
    packaging_stage = str(state.get("packaging_stage") or "bare")
    decoupled = should_decouple_product_shape(state)
    already_deformed = state.get("state_before") in DEFORMED_STATES

    ranked: list[tuple[int, int, int, str, dict[str, Any], str]] = []
    for pos, img in enumerate(images):
        img_id = str(img.get("id") or "")
        if not img_id:
            continue
        role = _classify_product_image_role(img)
        traits = inspect_product_image_visual_traits(img.get("absolute_path") or img.get("thumbnail_path"))
        order = int(img.get("order") if img.get("order") is not None else pos)
        if packaging_stage in {"sealed", "unboxing"}:
            priority_map = {"packaging": 0, "group": 1, "generic": 2, "single": 3}
        elif decoupled:
            priority_map = {"single": 0, "generic": 1, "group": 2, "packaging": 3}
        elif packaging_stage == "bare":
            priority_map = {"single": 0, "generic": 1, "group": 2, "packaging": 3}
        else:
            priority_map = {"generic": 0, "single": 1, "packaging": 2, "group": 3}

        # Visual penalty so bare shots prefer clean unannotated product photos over dimension-annotated boxes
        visual_penalty = 0
        if traits.get("analyzed"):
            if traits.get("is_hand_or_video_screenshot"):
                visual_penalty += 20
            elif packaging_stage == "bare" and traits.get("has_outer_box_or_annotations"):
                visual_penalty += 5
        ranked.append((priority_map.get(role, 2), visual_penalty, order, role, traits, img_id))

    if not ranked:
        return []
    ranked.sort(key=lambda t: (t[0] + t[1], t[2]))

    # Filter out hand-action / video-frame screenshots whenever clean product photos exist
    no_screenshots = [item for item in ranked if not item[4].get("is_hand_or_video_screenshot")]
    base_pool = no_screenshots if no_screenshots else ranked

    # Filter out pure packaging images on bare/deformed shots when non-packaging images exist
    non_pkg = [item for item in base_pool if item[3] != "packaging"]
    if packaging_stage == "bare" and non_pkg:
        pool = non_pkg
    else:
        pool = base_pool

    cap = max(1, int(max_images))
    if decoupled:
        # Already-deformed continuation shots need only 1 material/color anchor;
        # initial intact->deforming shots keep up to 2 anchors.
        cap = min(cap, 1 if already_deformed else 2)

    return [item[5] for item in pool[:cap]]


_NO_HAND_CLAUSE_RE = re.compile(r"(?:无手部(?:入画|接触)?|无人手(?:入画|接触)?|没有手部|no\s+hands?)", re.IGNORECASE)
_ACTIVE_HAND_OR_INTERACTION_RE = re.compile(
    r"(?:按压|挤压|揉捏|捏住|捏扁|捏压|掰开|拿起|取出|托着|托举|掀开|打开|轻拨|撕开|旋转|轻按|抬起|放下|摇晃|拉扯|拉伸|拉长|"
    r"双手|右手|左手|手指|指尖|指腹|拇指|食指|手掌|掌心|单手|人手|手部|"
    r"\bsqueez\w*|\bpress\w*|\bknead\w*|\bsquish\w*|\bstretch\w*|\bhold\w*|\bhands?\b|\bfingers?\b|\bunbox\w*)",
    re.IGNORECASE,
)
_STATIC_REST_CUE_RE = re.compile(
    r"(?:静置|静立|安静|定格|收尾|摆在|摆放|陈列|无手部|无人手|静止|稳稳立|保持静止|保持固定|竖立在|轻立在|平放在|留白|"
    r"\bstill[- ]?life\b|\bmotionless\b|\bstatic\b|\bresting\b)",
    re.IGNORECASE,
)
_STATIC_TRIGGER_LABEL_RE = re.compile(r"(?:接触与形变|动作轨迹)\s*[：:]\s*")

_SQUISHY_NAME_TOKENS_RE = re.compile(
    r"(?:捏捏乐|捏捏玩具|捏捏|慢回弹|解压玩具|解压神器|解压|软胶|软泥|硅胶捏|硅胶玩具|"
    r"\bsquishy\b|\bsquish(?:ing|ed)?\b|\bstress\s*ball\b|\bslime\b|\bclay\b)",
    re.IGNORECASE,
)

_NEGATED_DEFORM_CLAUSE_RE = re.compile(
    r"(?:(?:手指|指尖|手掌|双手|人手)?(?:未施加(?:任何)?挤压力|未施加压力|未施压|不施压|无挤压力|不挤压|无挤压|未挤压|不按压|未按压|不捏压|未捏压)|"
    r"(?:蛋体|产品|玩具|本体|表面|整体)?(?:保持完好|自然静立)?(?:无任何形变|无形变|无变形|不变形|未变形|无凹陷|不凹陷|形态不变|保持不变形|无软塌|不塌陷|无自发形变|零形变)|"
    r"no\s+(?:deformation|squishing|sagging|wobbling|shape\s+change)|"
    r"zero\s+(?:deformation|squishing|sagging|wobbling|shape\s+change|self[- ]?motion)|"
    r"without\s+(?:squeezing|pressing|squishing|deforming))",
    re.IGNORECASE,
)

_ACTIVE_INTACT_DISQUALIFIER_RE = re.compile(
    r"(?:按压|挤压|揉捏|捏扁|捏压|压扁|压实|压平|捏碎|压碎|捏裂|按裂|挤裂|搓揉|轻按|轻捏|轻压|轻戳|按下去|"
    r"拉扯|拉伸|拉长|扯开|撕开|切开|剪开|掰开|拆碎|挤出|融化|化开|涂抹|"
    r"形变|变形|凹陷|回弹|复原|弹回|软弹|弹动|裂纹|开裂|破裂|"
    r"\bsqueez\w*|\bpress\w*|\bknead\w*|\bsquish\w*|\bcrush\w*|\bflatten\w*|\bdeform\w*|"
    r"\bcrack\w*|\bstretch\w*|\brebound\w*|\bpoke\w*|\bwobbl\w*|\bjiggl\w*|\bslic\w*|\bmelt\w*)",
    re.IGNORECASE,
)

_PINK_ELEPHANT_PRESSURE_RE = re.compile(
    r"(?:(?:手指|指尖|手掌|双手|人手)?(?:未施加(?:任何)?挤压力|未施加压力|未施压|不施压|无挤压力|不挤压|无挤压|未挤压|不按压|未按压|不捏压|未捏压))[，,、；;。]?",
    re.IGNORECASE,
)

_PINK_ELEPHANT_DEFORM_RE = re.compile(
    r"(?:(?:无任何形变|无形变|无变形|不变形|未变形|无凹陷|不凹陷|形态不变|保持不变形|无软塌|不塌陷|无自发形变|零形变))[，,、；;。]?",
    re.IGNORECASE,
)

_GLOBAL_SOFT_ELASTIC_DETOX_RE = re.compile(
    r"(?:(?:写实)?物理形变|"
    r"(?:材质|质地)?(?:柔软|柔韧)(?:高弹|柔弹|Q弹|富有弹性|有弹性|弹性佳|可塑)?(?:[、，,]\s*(?:大幅)?(?:捏压|按压|挤压|揉捏|捏弯|拉伸|拉扯)?(?:后|时)?可[^，,。；;\n|｜]*)?|"
    r"(?:[、]\s*)?(?:大幅)?(?:捏压|按压|挤压|揉捏|捏弯|拉伸|拉扯)(?:后|时)?可[^，,。；;\n|｜]*|"
    r"(?:高弹|柔弹|Q弹|富有弹性|有弹性|弹性佳|柔软|柔韧|可塑)|"
    r"可大幅(?:弯折|弯曲|凹陷)+(?:并(?:自动|自然|弹性)?回弹(?:复原)?)?|"
    r"(?:并)?(?:自动|自然|弹性)回弹(?:复原)?)",
    re.IGNORECASE,
)

# Conditional post-squeeze cracking/bursting/deformation clauses leaked from `全局一致设定 -> 产品外观锚点`
# e.g. "；挤压时外层半透明乳白色薄脆壳会裂开成片状，露出内部柔软粉黄蓝三色内芯"
_CONDITIONAL_CRACK_OR_DEFORM_CLAUSE_RE = re.compile(
    r"(?:[；;，,、]\s*)?"
    r"(?:当\s*)?(?:在\s*)?(?:经过\s*)?"
    r"(?:用力|双手|单手|手指|指尖|指腹|手掌|外力)?"
    r"(?:挤压|按压|捏压|揉捏|用力捏|捏扁|捏碎|压扁|压碎|捏裂|按裂|受压|施压|拉扯|拉伸|切开|掰开|撕开|戳破|捏爆)"
    r"(?:时|后|下|之后|之时|过程中|瞬间)"
    r"[^，,。；;\n|｜]*"
    r"(?:[，,]\s*(?:露出|显露|呈现|透出内部|挤出|溢出|流出|爆出|裂开|裂成|碎成|碎裂|伴随|形成|产生|变成|化为|并|且|随后|回弹|复原|恢复|不会)[^，,。；;\n|｜]*){0,3}",
    re.IGNORECASE,
)

# Unconditional hidden soft-core / marshmallow-filling spoilers in `全局一致设定`
# e.g. "，内部为柔软可塑的粉黄蓝三色软芯" / "内包黄、粉、蓝三色蓬松绵密内芯"
# (Preserves transparent resin embeds like "内部可见少量细小自然气泡，纵向密封嵌入3朵浅紫色立体仿真玫瑰花")
_HIDDEN_FILLING_CORE_CLAUSE_RE = re.compile(
    r"(?:[；;，,、]\s*)?"
    r"(?:内部(?:为|是|包裹(?:着)?|填充(?:着)?|藏有|含有)|内包(?:裹)?|内填(?:充)?|里面(?:为|是|包裹(?:着)?|填充(?:着)?))"
    r"[^，,。；;\n|｜]*?"
    r"(?:内芯|软芯|泥芯|棉芯|夹心|内馅|流心|爆浆|软泥|棉花糖质感)[^，,。；;\n|｜]*",
    re.IGNORECASE,
)

# Neutralize brittle/crackle shell wording on intact/unboxing shots ("薄脆外壳" / "薄脆壳" / "脆皮壳" -> "外壳")
_BRITTLE_CRACKLE_SHELL_OUTER_RE = re.compile(r"(?:薄脆|脆皮)(?:外)?壳")
_BRITTLE_CRACKLE_SURFACE_RE = re.compile(r"(?:薄脆|脆皮)(表皮|表层)")


def sanitize_product_name_for_rigid_shot(product_name: str) -> str:
    """Remove squishy/soft-toy lexical triggers from product names on non-deforming shots.

    MiniMax H3 does not support negative prompts, so putting tokens like `捏捏` or
    `squishy` into positive subject definitions biases the model toward spontaneous
    squashing even on hands-off static shots.
    """
    raw = str(product_name or "").strip()
    if not raw:
        return "collectible item"
    cleaned = _SQUISHY_NAME_TOKENS_RE.sub("", raw)
    cleaned = re.sub(r"[\s_\-]+", " ", cleaned).strip(" -_、，,")
    # If removing squishy words leaves only digits/punctuation (e.g. "捏捏3" -> "3"), use a neutral solid noun
    if not cleaned or re.fullmatch(r"[\d\s.#\-_/]+", cleaned):
        return f"collectible display item {cleaned}".strip() if cleaned else "collectible display item"
    return cleaned


def is_static_product_shot(
    visual_prompt: str,
    action: str = "",
    *,
    shot_state: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when a product shot is a hands-off static/resting showcase (no physical manipulation)."""
    if isinstance(shot_state, Mapping):
        if shot_state.get("state_before") in {"deforming", "unboxing", "restoring"}:
            return False
        if shot_state.get("state_after") in {"deforming", "unboxing", "restoring"}:
            return False
    combined = f"{strip_global_context_block(visual_prompt)} {strip_global_context_block(action)}".strip()
    if not combined:
        return False
    # Strip explicit "no hands" phrases before checking for hand/interaction terms.
    sanitized = _NO_HAND_CLAUSE_RE.sub(" ", combined)
    if _ACTIVE_HAND_OR_INTERACTION_RE.search(sanitized):
        return False
    return bool(_STATIC_REST_CUE_RE.search(combined))


def is_intact_non_deforming_shot(
    visual_prompt: str,
    action: str = "",
    *,
    shot_state: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when the product remains intact and undeformed (static OR gentle handling/unboxing)."""
    if isinstance(shot_state, Mapping):
        if shot_state.get("state_before") in {"deforming", "deformed", "consumed", "restoring"}:
            return False
        if shot_state.get("state_after") in {"deforming", "deformed", "consumed", "restoring"}:
            return False
        if shot_state.get("shape_restoration_allowed") is False:
            return False
    combined = f"{strip_global_context_block(visual_prompt)} {strip_global_context_block(action)}".strip()
    if not combined:
        return False
    if is_static_product_shot(visual_prompt, action, shot_state=shot_state):
        return True
    # Strip explicit negations (e.g. "未施加挤压力", "无形变") before testing for active deformation verbs
    without_negations = _NEGATED_DEFORM_CLAUSE_RE.sub(" ", combined)
    if _ACTIVE_INTACT_DISQUALIFIER_RE.search(without_negations):
        return False
    return True


def sanitize_non_deforming_shot_text(text: str) -> str:
    """Remove pink-elephant deformation triggers, cracking/core spoilers & squishy tokens from non-deforming shot text."""
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _STATIC_TRIGGER_LABEL_RE.sub("", raw)
    cleaned = _CONDITIONAL_CRACK_OR_DEFORM_CLAUSE_RE.sub("", cleaned)
    cleaned = _HIDDEN_FILLING_CORE_CLAUSE_RE.sub("", cleaned)
    cleaned = _BRITTLE_CRACKLE_SHELL_OUTER_RE.sub("外壳", cleaned)
    cleaned = _BRITTLE_CRACKLE_SURFACE_RE.sub(r"\1", cleaned)
    cleaned = _PINK_ELEPHANT_PRESSURE_RE.sub("", cleaned)
    cleaned = _PINK_ELEPHANT_DEFORM_RE.sub("轮廓挺括饱满、稳固清晰，", cleaned)
    cleaned = _GLOBAL_SOFT_ELASTIC_DETOX_RE.sub("", cleaned)
    cleaned = _SQUISHY_NAME_TOKENS_RE.sub("", cleaned)
    cleaned = re.sub(r"([，,、；;])\s*[，,、；;]+", r"\1", cleaned)
    cleaned = re.sub(r"([：:])\s*[，,、；;]+", r"\1", cleaned)
    cleaned = re.sub(r"[，,、；;]+([。！？])", r"\1", cleaned)
    cleaned = re.sub(r"[，,、；;]+(?=\s*(?:\n|$))", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def sanitize_context_for_rigid_shot(obj: Any) -> Any:
    """Recursively strip squishy trigger tokens from JSON-serializable project context on non-deforming shots."""
    if isinstance(obj, str):
        return sanitize_non_deforming_shot_text(obj)
    if isinstance(obj, list):
        return [sanitize_context_for_rigid_shot(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_context_for_rigid_shot(v) for k, v in obj.items()}
    return obj


def build_product_definition_line(
    picture_index: int,
    source: Mapping[str, Any],
    *,
    shot_state: Mapping[str, Any] | None = None,
    has_frame0_anchor: bool = False,
    static_shot: bool = False,
    intact_non_deforming: bool = False,
    has_video_reference: bool = True,
    action_only_video: bool = False,
) -> str:
    """Build `<Picture i>` definition wording, decoupling identity from shape when deforming."""
    product_id = str(source.get("product_id") or "")
    product_name = str(source.get("product_name") or "")
    purpose = str(source.get("purpose") or "other")
    visible_json = json.dumps(source.get("visible_state", {}), ensure_ascii=False)

    if should_decouple_product_shape(shot_state):
        before = str((shot_state or {}).get("state_before") or "deforming")
        after = str((shot_state or {}).get("state_after") or "deformed")
        anchor_clause = " and the anchored frame-0 guide" if has_frame0_anchor else ""
        if action_only_video and has_video_reference:
            motion_guide = (
                f"follow <Video 1>{anchor_clause} ONLY for hand-compression mechanics and physical deformation timing, "
                f"while strictly preserving this product's true color stripes/palette and material finish from <Picture {picture_index}> "
                f"(never copy <Video 1>'s background, plastic sheet, or reference object colors)"
            )
        elif has_video_reference:
            motion_guide = (
                f"follow <Video 1>{anchor_clause} and the shot action "
                f"for its current squished/deformed silhouette, creases, and physical trajectory"
            )
        else:
            motion_guide = (
                f"follow the written shot action{anchor_clause} "
                f"for its current squished/deformed silhouette, creases, and physical state"
            )
        return (
            f"<Picture {picture_index}> defines ONLY the material and visual identity "
            f"(color palette, surface texture, finish, and material feel) of product {product_id} ({product_name}), "
            f"purpose {purpose}. The product is in an active or continuing deformed state ({before} -> {after}). "
            f"DO NOT restore its intact, upright, or factory-new shape; {motion_guide}. "
            f"Do not copy incidental background people or hands, add unsupported accessories, "
            f"or transfer its appearance to another product. Declared visibility: {visible_json}"
        )

    if static_shot:
        safe_name = sanitize_product_name_for_rigid_shot(product_name)
        return (
            f"<Picture {picture_index}> defines only product {product_id} ({safe_name}), "
            f"purpose {purpose}. Preserve its evidenced shape, proportions, colors, packaging and structural details. "
            f"These photos are the appearance authority over conflicting generic descriptions. "
            f"The product is a solid, rigid collectible display object resting completely motionless on the surface "
            f"with locked geometry and fixed crisp edges throughout the entire shot. "
            f"Do not copy incidental background people or hands, add unsupported accessories, "
            f"or transfer its appearance to another product. Declared visibility: {visible_json}"
        )

    if intact_non_deforming:
        safe_name = sanitize_product_name_for_rigid_shot(product_name)
        return (
            f"<Picture {picture_index}> defines only product {product_id} ({safe_name}), "
            f"purpose {purpose}. Preserve its evidenced shape, proportions, colors, packaging and structural details. "
            f"These photos are the appearance authority over conflicting generic descriptions. "
            f"The product holds a firm, solid, rigid structure and constant silhouette throughout the shot "
            f"while following the written placement or gentle handling. "
            f"Do not copy incidental background people or hands, add unsupported accessories, "
            f"or transfer its appearance to another product. Declared visibility: {visible_json}"
        )

    restoring_note = ""
    if isinstance(shot_state, Mapping) and shot_state.get("state_after") == "restoring":
        restoring_note = " Allow natural elastic rebound toward the evidenced shape following <Video 1>."

    return (
        f"<Picture {picture_index}> defines only product {product_id} ({product_name}), "
        f"purpose {purpose}. Preserve its evidenced shape, proportions, colors, packaging and structural details. "
        f"These photos are the appearance authority over conflicting generic descriptions. "
        f"Follow the shot for actions and open/closed state.{restoring_note} "
        f"Do not copy incidental background people or hands, add unsupported accessories, "
        f"or transfer its appearance to another product. Declared visibility: {visible_json}"
    )
