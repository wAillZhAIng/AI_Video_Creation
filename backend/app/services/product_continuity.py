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
    exp_group = (explicit_group or "").strip() or None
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
                "continuity_group": (str(exp["continuity_group"]).strip() or None) if exp.get("continuity_group") else None,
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

    ranked: list[tuple[int, int, str, str]] = []
    for pos, img in enumerate(images):
        img_id = str(img.get("id") or "")
        if not img_id:
            continue
        role = _classify_product_image_role(img)
        order = int(img.get("order") if img.get("order") is not None else pos)
        if packaging_stage in {"sealed", "unboxing"}:
            priority_map = {"packaging": 0, "group": 1, "generic": 2, "single": 3}
        elif decoupled:
            priority_map = {"single": 0, "generic": 1, "group": 2, "packaging": 3}
        elif packaging_stage == "bare":
            priority_map = {"single": 0, "generic": 1, "group": 2, "packaging": 3}
        else:
            priority_map = {"generic": 0, "single": 1, "packaging": 2, "group": 3}
        ranked.append((priority_map.get(role, 2), order, role, img_id))

    if not ranked:
        return []
    ranked.sort(key=lambda t: (t[0], t[1]))

    # Filter out pure packaging images on bare/deformed shots when non-packaging images exist
    non_pkg = [item for item in ranked if item[2] != "packaging"]
    if packaging_stage == "bare" and non_pkg:
        pool = non_pkg
    else:
        pool = ranked

    cap = max(1, int(max_images))
    if decoupled:
        # Already-deformed continuation shots need only 1 material/color anchor;
        # initial intact->deforming shots keep up to 2 anchors.
        cap = min(cap, 1 if already_deformed else 2)

    return [item[3] for item in pool[:cap]]


def build_product_definition_line(
    picture_index: int,
    source: Mapping[str, Any],
    *,
    shot_state: Mapping[str, Any] | None = None,
    has_frame0_anchor: bool = False,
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
        return (
            f"<Picture {picture_index}> defines ONLY the material and visual identity "
            f"(color palette, surface texture, finish, and material feel) of product {product_id} ({product_name}), "
            f"purpose {purpose}. The product is in an active or continuing deformed state ({before} -> {after}). "
            f"DO NOT restore its intact, upright, or factory-new shape; follow <Video 1>{anchor_clause} and the shot action "
            f"for its current squished/deformed silhouette, creases, and physical trajectory. "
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
