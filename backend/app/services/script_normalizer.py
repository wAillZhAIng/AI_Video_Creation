"""Hybrid script normalizer: deterministic fast-path + Atomic Segment ID LLM fallback + 3-layer traceability.

Design invariants:
1. Known script formats take the 0ms deterministic regex fast-path and never call an LLM.
2. Unknown formats are split by Python into read-only numbered Atomic Segments with exact (start_char, end_char) offsets.
3. The LLM ONLY classifies integer segment IDs + shot time metadata; Python reconstructs 100% of text from original segments.
4. Strict validation enforces:
   - 100% legal segment IDs (no out-of-range or hallucinated IDs)
   - 100% meaningful segment coverage (no silent drops; headers/dividers may be explicitly listed in ignored_header_segments)
   - Multi-role segments allowed + deterministic secondary scan preserves explicit negative/prohibition constraints
   - Monotonic shot timeline and bounded durations
5. Cache key includes raw hash + segmenter/parser/prompt/model/schema/config versions, decoupled from render audio_mode.
6. Vast GPU rendering reads ONLY deterministic output or persisted verified cache (allow_llm_fallback=False), guaranteeing
   zero external API dependency during GPU rendering and single-item failure isolation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.script_cache import ScriptParseCache
from app.services.parser import (
    DeterministicScriptParser,
    _ASPECT_RATIO_RE,
    _BULLET_PREFIX_RE,
    _SECTION_DIVIDER_LINE,
    _split_inline_subfields,
    enforce_max_shot_duration,
    strip_music_from_audio_direction,
)
from app.services.resilience import (
    CircuitBreaker,
    filter_global_context_for_shot,
    strip_global_schedule_noise,
)

logger = logging.getLogger(__name__)

SEGMENTER_VERSION = "seg-v1"
PARSER_VERSION = "det-v3"
PROMPT_TEMPLATE_VERSION = "norm-prompt-v1"
SCHEMA_VERSION = "norm-schema-v1"

_UNPARSED_FALLBACK_WARNING = "未发现明确分镜标记，已按段落规则拆分"

# Multi-shot cue detectors (used by smart preflight guard without blocking genuine single-shot prose)
_TIME_CUE_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}(?:\.\d+)?\s*[-–—~～到至]\s*\d{1,2}:\d{2}(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:秒|s|S)\s*[-–—~～到至]\s*\d+(?:\.\d+)?\s*(?:秒|s|S)\b"
    r"|(?:第?\s*\d+\s*[-–—~～]\s*\d+\s*秒))"
)
_SHOT_CUE_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?(?:shot\s*\d+|scene\s*\d+|clip\s*\d+|画面\s*\d+|场景\s*\d+|第[一二三四五六七八九十\d]+[镜幕场段]|[一二三四五六七八九十]+[、.．]\s*[^\n]{1,24}|\d+\s*[、.．)]\s*(?:镜头|分镜|画面|特写|近景|中景|远景|开场|结尾|切))",
    re.IGNORECASE,
)
_SINGLE_SHOT_EXPLICIT_RE = re.compile(r"(?:一镜到底|单镜连续|单镜头|continuous\s+single\s+shot|one[- ]take)", re.IGNORECASE)

# Deterministic secondary safeguard for explicit prohibition / negative clauses
_EXPLICIT_NEGATIVE_CLAUSE_RE = re.compile(
    r"(?:(?:全程(?:画面)?)?(?:严禁|禁止|不得|切忌|绝对不可|绝对不要|不可出现|不要出现|严防)[^。；;\n]{2,120}"
    r"|(?:无水印|无任何水印|无背景音乐|无配乐|无音乐|无BGM|无第三方文字贴纸|NOT\s+EDIBLE|no\s+(?:background\s+)?music|no\s+watermark))",
    re.IGNORECASE,
)

_DEFAULT_CIRCUIT_BREAKER = CircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)


class ScriptParseGuardError(ValueError):
    """Raised when an ambiguous multi-shot script cannot be safely parsed without verified normalization."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(slots=True)
class AtomicSegment:
    id: int
    line_no: int
    start_char: int
    end_char: int
    text: str
    is_meaningful: bool = True


def normalize_raw_text(raw_text: str) -> str:
    return (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def compute_raw_script_sha256(raw_text: str) -> str:
    return hashlib.sha256(normalize_raw_text(raw_text).encode("utf-8")).hexdigest()


def compute_parse_cache_key(
    raw_text: str,
    *,
    model_id: str = "deterministic",
    normalization_config: dict[str, Any] | None = None,
    parser_version: str = PARSER_VERSION,
    segmenter_version: str = SEGMENTER_VERSION,
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Compute a complete, render-option-independent cache key for script normalization."""
    raw_hash = compute_raw_script_sha256(raw_text)
    cfg_norm = json.dumps(normalization_config or {}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    cfg_hash = hashlib.sha256(cfg_norm.encode("utf-8")).hexdigest()[:16]
    material = "|".join([
        raw_hash,
        segmenter_version,
        parser_version,
        prompt_template_version,
        (model_id or "deterministic").strip(),
        schema_version,
        cfg_hash,
    ])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def segment_script_atoms(raw_text: str) -> list[AtomicSegment]:
    """Deterministically split raw script into numbered read-only segments with exact Python char offsets.

    Never splits blindly on every period; only splits on newlines and explicit inline subfield delimiters
    (` – Key:`, ` | Key:`) so multi-sentence continuous action descriptions stay cohesive.
    """
    text = normalize_raw_text(raw_text)
    if not text:
        return []

    segments: list[AtomicSegment] = []
    pos = 0
    seg_id = 1
    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        line_start = pos
        line_len = len(raw_line)
        pos += line_len + 1  # +1 for '\n'

        stripped = raw_line.strip()
        if not stripped:
            continue

        # Sub-split only on explicit inline subfield boundaries (` – 字段:`)
        sub_parts = _split_inline_subfields(stripped)
        search_from = line_start
        for part in sub_parts:
            part_clean = part.strip()
            if not part_clean:
                continue
            found_idx = text.find(part_clean, search_from, line_start + line_len + 1)
            if found_idx == -1:
                found_idx = line_start
            end_idx = found_idx + len(part_clean)
            search_from = end_idx

            is_divider = bool(_SECTION_DIVIDER_LINE.match(part_clean)) or bool(re.fullmatch(r"[-=—–_*#~·\s]+", part_clean))
            segments.append(
                AtomicSegment(
                    id=seg_id,
                    line_no=line_no,
                    start_char=found_idx,
                    end_char=end_idx,
                    text=part_clean,
                    is_meaningful=not is_divider,
                )
            )
            seg_id += 1

    return segments


def detect_unparsed_multishot_risk(raw_text: str, det_parsed: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (is_risky, reasons) when deterministic parsing fell back and text looks like an unparsed multi-shot script.

    Explicitly avoids false-blocking genuine continuous single-shot scripts.
    """
    warnings = list(det_parsed.get("warnings") or [])
    if _UNPARSED_FALLBACK_WARNING not in warnings:
        return False, []

    text = normalize_raw_text(raw_text)
    if _SINGLE_SHOT_EXPLICIT_RE.search(text):
        return False, []

    reasons: list[str] = []
    time_cues = _TIME_CUE_RE.findall(text)
    shot_cues = _SHOT_CUE_RE.findall(text)
    shots = det_parsed.get("shots") or []

    if len(time_cues) >= 2:
        reasons.append(f"检测到 {len(time_cues)} 处时间轴标记，但未命中已知分镜标题格式")
    if len(shot_cues) >= 2:
        reasons.append(f"检测到 {len(shot_cues)} 处疑似镜头/场景切换标记，但未命中已知分镜标题格式")
    if len(shots) == 1 and len(text) >= 600 and (len(time_cues) >= 1 or len(shot_cues) >= 1 or len(text.splitlines()) >= 6):
        reasons.append(f"长脚本（{len(text)} 字 / {len(text.splitlines())} 行）仅拆出 1 个默认 5s 镜头，存在漏拆风险")

    return bool(reasons), reasons


def extract_explicit_negative_clauses(segments: list[AtomicSegment]) -> list[str]:
    """Deterministic secondary scan across all meaningful segments to ensure prohibition clauses are never lost."""
    found: list[str] = []
    seen: set[str] = set()
    for seg in segments:
        if not seg.is_meaningful:
            continue
        for match in _EXPLICIT_NEGATIVE_CLAUSE_RE.finditer(seg.text):
            clause = match.group(0).strip(" ，,。；;：:、")
            if clause and clause not in seen:
                seen.add(clause)
                found.append(clause)
    return found


def build_atomic_classification_messages(segments: list[AtomicSegment]) -> list[dict[str, str]]:
    """Build compact messages asking the LLM ONLY for integer segment IDs and timing metadata."""
    lines = [f"[S{s.id}] {s.text}" for s in segments if s.is_meaningful]
    seg_block = "\n".join(lines)
    system = (
        "You are a strict script structure classifier. "
        "You MUST NOT rewrite, summarize, or invent any script text. "
        "You ONLY output a valid JSON object mapping integer segment IDs (from [S1]..[SN]) into fields.\n"
        "Rules:\n"
        "1. Every meaningful segment ID MUST appear in at least one of: title_segments, ignored_header_segments, "
        "global_context_segments, global_negative_segments, or a shot's fields (header/camera/visual/lighting/audio/dialogue/negative).\n"
        "2. Do NOT silently drop any segment ID. Only pure decorative section headers (e.g. '物理规范', '分镜表') may go into ignored_header_segments.\n"
        "3. A segment ID MAY appear in multiple roles if it mixes visual action and audio/negative constraints.\n"
        "4. Preserve exact shot boundaries and start_seconds/end_seconds/duration_seconds from timestamps if present (default duration 5.0s).\n"
        "5. Output strict JSON only with keys: "
        "title_segments (int[]), ignored_header_segments (int[]), global_context_segments (int[]), "
        "global_negative_segments (int[]), aspect_ratio ('9:16'|'16:9'|'1:1'), "
        "shots ([{order:int, start_seconds:float|null, end_seconds:float|null, duration_seconds:float, "
        "scene_title:string, header_segments:int[], camera_segments:int[], visual_segments:int[], "
        "lighting_segments:int[], audio_segments:int[], dialogue_segments:int[], negative_segments:int[]}])."
    )
    user = f"Classify all meaningful segments below into strict JSON:\n\n{seg_block}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _clean_int_ids(raw_ids: Any, field_name: str, valid_ids: set[int]) -> list[int]:
    if raw_ids is None:
        return []
    if not isinstance(raw_ids, list):
        raise ScriptParseGuardError("llm_plan_invalid_type", f"字段 {field_name} 必须是整数 ID 列表")
    out: list[int] = []
    for item in raw_ids:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ScriptParseGuardError("llm_plan_invalid_id", f"字段 {field_name} 含有非整数 ID: {item!r}")
        if item not in valid_ids:
            raise ScriptParseGuardError("llm_plan_unknown_id", f"字段 {field_name} 引用了不存在的原子块 ID: {item}")
        if item not in out:
            out.append(item)
    return out


def validate_and_reconstruct_from_plan(
    raw_text: str,
    segments: list[AtomicSegment],
    plan: dict[str, Any],
    *,
    max_shot_seconds: float | None = 8.0,
    target_subshot_seconds: float = 5.0,
    model_id: str = "llm-atomic",
) -> dict[str, Any]:
    """Strictly validate an LLM Atomic Segment ID plan and reconstruct 100% original text in Python."""
    if not isinstance(plan, dict):
        raise ScriptParseGuardError("llm_plan_not_dict", "LLM 返回结果不是合法 JSON 对象")

    seg_by_id = {s.id: s for s in segments}
    meaningful_ids = {s.id for s in segments if s.is_meaningful}
    all_valid_ids = set(seg_by_id.keys())
    if not meaningful_ids:
        raise ScriptParseGuardError("empty_script", "脚本文本为空")

    title_ids = _clean_int_ids(plan.get("title_segments"), "title_segments", all_valid_ids)
    ignored_ids = _clean_int_ids(plan.get("ignored_header_segments"), "ignored_header_segments", all_valid_ids)
    global_ctx_ids = _clean_int_ids(plan.get("global_context_segments"), "global_context_segments", all_valid_ids)
    global_neg_ids = _clean_int_ids(plan.get("global_negative_segments"), "global_negative_segments", all_valid_ids)

    raw_shots = plan.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ScriptParseGuardError("llm_plan_no_shots", "LLM 分类结果缺少有效 shots 列表")

    assigned_ids: set[int] = set(title_ids) | set(ignored_ids) | set(global_ctx_ids) | set(global_neg_ids)

    # Guard against placing long body content into ignored_header_segments
    for iid in ignored_ids:
        if len(seg_by_id[iid].text) > 48:
            raise ScriptParseGuardError(
                "llm_plan_ignored_content",
                f"原子块 S{iid} 超过 48 字却被标记为忽略标题，疑似误丢正文",
            )

    aspect_ratio = str(plan.get("aspect_ratio") or "").strip()
    if aspect_ratio not in {"9:16", "16:9", "1:1"}:
        ar_m = _ASPECT_RATIO_RE.search(raw_text)
        aspect_ratio = ar_m.group(1) if ar_m else "9:16"

    def _join(ids: list[int], sep: str = "\n") -> str:
        return sep.join(_BULLET_PREFIX_RE.sub("", seg_by_id[i].text).strip() for i in ids if i in seg_by_id).strip()

    title_text = _join(title_ids, " ") or "未命名项目"
    global_context_raw = _join(global_ctx_ids, "\n")
    clean_global_context = strip_global_schedule_noise(global_context_raw) if global_context_raw else ""

    # Deterministic secondary safeguard for negative constraints across ALL meaningful segments
    neg_parts: list[str] = []
    if global_neg_ids:
        neg_parts.append(_join(global_neg_ids, "；"))
    for clause in extract_explicit_negative_clauses(segments):
        if not any(clause in existing for existing in neg_parts):
            neg_parts.append(clause)
    global_negative = "；".join(p.strip("；;。") for p in neg_parts if p.strip()).strip()

    shot_dicts: list[dict[str, Any]] = []
    shot_time_ranges: list[list[float] | None] = []
    shot_segment_map: list[dict[str, Any]] = []
    prev_start: float | None = None

    for idx, sh in enumerate(raw_shots, start=1):
        if not isinstance(sh, dict):
            raise ScriptParseGuardError("llm_plan_bad_shot", f"第 {idx} 个 shot 不是对象")
        h_ids = _clean_int_ids(sh.get("header_segments"), f"shots[{idx}].header_segments", all_valid_ids)
        cam_ids = _clean_int_ids(sh.get("camera_segments"), f"shots[{idx}].camera_segments", all_valid_ids)
        vis_ids = _clean_int_ids(sh.get("visual_segments"), f"shots[{idx}].visual_segments", all_valid_ids)
        lig_ids = _clean_int_ids(sh.get("lighting_segments"), f"shots[{idx}].lighting_segments", all_valid_ids)
        aud_ids = _clean_int_ids(sh.get("audio_segments"), f"shots[{idx}].audio_segments", all_valid_ids)
        dlg_ids = _clean_int_ids(sh.get("dialogue_segments"), f"shots[{idx}].dialogue_segments", all_valid_ids)
        neg_ids = _clean_int_ids(sh.get("negative_segments"), f"shots[{idx}].negative_segments", all_valid_ids)

        shot_all_ids = set(h_ids) | set(cam_ids) | set(vis_ids) | set(lig_ids) | set(aud_ids) | set(dlg_ids) | set(neg_ids)
        if not shot_all_ids:
            raise ScriptParseGuardError("llm_plan_empty_shot", f"第 {idx} 个镜头未关联任何原子块")
        assigned_ids |= shot_all_ids

        start_s = sh.get("start_seconds")
        end_s = sh.get("end_seconds")
        dur_raw = sh.get("duration_seconds")
        tr: list[float] | None = None
        duration = 5.0
        if isinstance(start_s, (int, float)) and isinstance(end_s, (int, float)):
            a_v, b_v = round(float(start_s), 3), round(float(end_s), 3)
            if b_v <= a_v:
                raise ScriptParseGuardError("llm_plan_bad_timeline", f"第 {idx} 镜时间轴非法: {a_v} -> {b_v}")
            if prev_start is not None and a_v + 1e-6 < prev_start:
                raise ScriptParseGuardError("llm_plan_non_monotonic", f"第 {idx} 镜起始时间倒退: {a_v} < {prev_start}")
            prev_start = a_v
            tr = [a_v, b_v]
            duration = max(0.25, min(60.0, round(b_v - a_v, 3)))
        elif isinstance(dur_raw, (int, float)) and float(dur_raw) > 0:
            duration = max(0.25, min(60.0, round(float(dur_raw), 3)))

        cam_text = _join(cam_ids, " ")
        vis_text = _join(vis_ids, "\n")
        lig_text = _join(lig_ids, " ")
        aud_text = _join(aud_ids, "；")
        dlg_text = _join(dlg_ids, " ")
        header_text = _join(h_ids, " ")

        visual_parts: list[str] = []
        if cam_text:
            visual_parts.append(f"摄影与构图：{cam_text}")
        if vis_text:
            visual_parts.append(f"视觉与动作：{vis_text}")
        if lig_text:
            visual_parts.append(f"照明与氛围：{lig_text}")
        if not visual_parts:
            fallback_vis = header_text or dlg_text or aud_text
            if fallback_vis:
                visual_parts.append(fallback_vis)
        base_visual = "\n".join(visual_parts).strip()

        scoped_global = (
            filter_global_context_for_shot(clean_global_context, shot_order=idx, shot_text=base_visual)
            if clean_global_context
            else ""
        )
        full_visual = f"{base_visual}\n全局一致设定：{scoped_global}".strip() if scoped_global else base_visual

        shot_neg_parts: list[str] = []
        if neg_ids:
            shot_neg_parts.append(_join(neg_ids, "；"))
        if global_negative and global_negative not in "；".join(shot_neg_parts):
            shot_neg_parts.append(global_negative)
        negative_prompt = "；".join(p.strip("；;。") for p in shot_neg_parts if p.strip()).strip()

        scene_title = str(sh.get("scene_title") or "").strip()[:180] or f"镜头 {idx}"
        shot_dicts.append({
            "order": idx,
            "scene_title": scene_title,
            "narration": vis_text or base_visual,
            "dialogue": dlg_text,
            "visual_prompt": full_visual,
            "negative_prompt": negative_prompt,
            "action": vis_text or base_visual,
            "camera_move": cam_text[:180],
            "location": scene_title,
            "lighting": lig_text[:180],
            "audio_direction": aud_text,
            "duration_seconds": duration,
            "aspect_ratio": aspect_ratio,
        })
        shot_time_ranges.append(tr)
        shot_segment_map.append({
            "order": idx,
            "header_segments": h_ids,
            "camera_segments": cam_ids,
            "visual_segments": vis_ids,
            "lighting_segments": lig_ids,
            "audio_segments": aud_ids,
            "dialogue_segments": dlg_ids,
            "negative_segments": neg_ids,
        })

    # 100% meaningful segment coverage check (zero silent drops)
    missing_ids = sorted(meaningful_ids - assigned_ids)
    if missing_ids:
        raise ScriptParseGuardError(
            "llm_plan_incomplete_coverage",
            f"原子块覆盖不完整，遗漏了 {len(missing_ids)} 个原文片段: {missing_ids[:10]}",
            details={"missing_segment_ids": missing_ids},
        )

    warnings: list[str] = []
    if max_shot_seconds is not None and max_shot_seconds > 0:
        shot_dicts, shot_time_ranges, split_count = enforce_max_shot_duration(
            shot_dicts,
            shot_time_ranges,
            max_seconds=float(max_shot_seconds),
            target_seconds=float(target_subshot_seconds),
        )
        if split_count:
            warnings.append(f"已自动将 {split_count} 个超长分镜拆分为 <= {max_shot_seconds:g}s 子镜")

    return {
        "parser": f"llm-atomic:{model_id}",
        "parse_mode": "llm_atomic",
        "title": title_text[:180],
        "metadata": {
            "项目标题": title_text[:180],
            **({"全局设定": clean_global_context} if clean_global_context else {}),
        },
        "shots": shot_dicts,
        "shot_time_ranges": shot_time_ranges,
        "warnings": warnings,
        "trace": {
            "raw_script_sha256": compute_raw_script_sha256(raw_text),
            "segmenter_version": SEGMENTER_VERSION,
            "parser_version": PARSER_VERSION,
            "schema_version": SCHEMA_VERSION,
            "segment_count": len(segments),
            "meaningful_segment_count": len(meaningful_ids),
            "coverage_ratio": 1.0,
            "global_context_segments": global_ctx_ids,
            "global_negative_segments": global_neg_ids,
            "ignored_header_segments": ignored_ids,
            "shot_segment_map": shot_segment_map,
            "segments": [asdict(s) for s in segments],
        },
    }


def apply_effective_render_rules(
    normalized_parsed: dict[str, Any],
    *,
    audio_mode: str = "ambient_only",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the 3rd layer (Effective Render Prompt) from a Normalized Script without mutating the cached copy.

    Returns (effective_parsed, cleaning_audit).
    """
    effective = copy.deepcopy(normalized_parsed)
    cleaning_audit: list[dict[str, Any]] = []
    mode = audio_mode if audio_mode in {"ambient_only", "mute", "auto"} else "ambient_only"

    if mode in {"ambient_only", "mute"}:
        music_guard = (
            "严禁生成任何背景音乐、配乐、人声或声音；画面保持安静"
            if mode == "mute"
            else "严禁生成任何背景音乐、配乐、哼唱或人声歌唱；仅保留真实物理环境音与动作音效"
        )
        for shot in effective.get("shots") or []:
            orig_audio = str(shot.get("audio_direction") or "")
            orig_dlg = str(shot.get("dialogue") or "")
            if mode == "mute":
                new_audio = ""
                new_dlg = ""
            else:
                new_audio = strip_music_from_audio_direction(orig_audio)
                new_dlg = orig_dlg
            shot["audio_direction"] = new_audio
            shot["dialogue"] = new_dlg

            existing_neg = str(shot.get("negative_prompt") or "").strip()
            guard_added = False
            if music_guard not in existing_neg:
                shot["negative_prompt"] = f"{existing_neg}；{music_guard}".strip("；")
                guard_added = True

            if new_audio != orig_audio or new_dlg != orig_dlg or guard_added:
                cleaning_audit.append({
                    "shot_order": shot.get("order"),
                    "audio_mode": mode,
                    "audio_stripped": new_audio != orig_audio,
                    "dialogue_muted": new_dlg != orig_dlg,
                    "music_guard_added": guard_added,
                })

    effective["effective_audio_mode"] = mode
    effective["effective_cleaning_audit"] = cleaning_audit
    return effective, cleaning_audit


def _extract_json_object(content: str) -> dict[str, Any]:
    raw = (content or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ScriptParseGuardError("llm_invalid_json", "LLM 未返回合法 JSON 对象")


class LLMNormalizerClient:
    """Bounded, circuit-broken cloud text LLM client for Atomic Segment ID classification."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        model_id: str,
        connect_timeout: float = 5.0,
        read_timeout: float = 25.0,
        max_attempts: int = 2,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.api_url = api_url.strip()
        self.api_key = api_key.strip()
        self.model_id = model_id.strip()
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.max_attempts = max(1, min(int(max_attempts), 2))
        self.circuit_breaker = circuit_breaker or _DEFAULT_CIRCUIT_BREAKER

    @classmethod
    def from_env(cls) -> LLMNormalizerClient | None:
        api_url = (os.getenv("SCRIPT_NORMALIZER_API_URL") or os.getenv("DASHSCOPE_API_URL") or "").strip()
        api_key = (os.getenv("SCRIPT_NORMALIZER_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "").strip()
        model_id = (os.getenv("SCRIPT_NORMALIZER_MODEL") or "qwen-plus").strip()
        if not (api_url and api_key):
            return None
        return cls(api_url=api_url, api_key=api_key, model_id=model_id)

    def classify_segments(self, segments: list[AtomicSegment]) -> dict[str, Any]:
        if not self.circuit_breaker.allow():
            raise ScriptParseGuardError(
                "llm_circuit_open",
                "脚本归一化 LLM 接口处于熔断冷却期，已跳过云端调用",
            )

        messages = build_atomic_classification_messages(segments)
        body = {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 1200,
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(
            connect=self.connect_timeout,
            read=self.read_timeout,
            write=10.0,
            pool=5.0,
        )

        last_err: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(self.api_url, json=body, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                data = resp.json()
                content = str(data["choices"][0]["message"]["content"] or "")
                plan = _extract_json_object(content)
                self.circuit_breaker.record_success()
                return plan
            except Exception as exc:
                last_err = exc
                logger.warning("LLM script normalization attempt %d/%d failed: %s", attempt, self.max_attempts, exc)
                if attempt >= self.max_attempts:
                    self.circuit_breaker.record_failure()
        raise ScriptParseGuardError("llm_request_failed", f"LLM 脚本归一化失败: {last_err}")


def get_cached_parse(
    session: Session,
    raw_text: str,
    *,
    cache_key: str | None = None,
) -> ScriptParseCache | None:
    """Lookup verified ready ScriptParseCache entry by exact cache_key or latest ready raw_script_sha256."""
    if cache_key:
        row = session.scalar(
            select(ScriptParseCache).where(
                ScriptParseCache.cache_key == cache_key,
                ScriptParseCache.status == "ready",
            )
        )
        if row:
            return row

    raw_hash = compute_raw_script_sha256(raw_text)
    return session.scalar(
        select(ScriptParseCache)
        .where(
            ScriptParseCache.raw_script_sha256 == raw_hash,
            ScriptParseCache.status == "ready",
            ScriptParseCache.segmenter_version == SEGMENTER_VERSION,
            ScriptParseCache.schema_version == SCHEMA_VERSION,
        )
        .order_by(ScriptParseCache.updated_at.desc())
        .limit(1)
    )


def upsert_cached_parse(
    session: Session,
    *,
    raw_text: str,
    normalized_parsed: dict[str, Any],
    model_id: str,
    parse_mode: str,
    status: str = "ready",
    error_message: str | None = None,
    cache_key: str | None = None,
) -> ScriptParseCache:
    """Short-transaction idempotent upsert into script_parse_cache."""
    raw_hash = compute_raw_script_sha256(raw_text)
    key = cache_key or compute_parse_cache_key(raw_text, model_id=model_id)
    shots = list(normalized_parsed.get("shots") or [])
    total_dur = round(sum(float(s.get("duration_seconds") or 0.0) for s in shots), 2)
    warnings = list(normalized_parsed.get("warnings") or [])

    existing = session.scalar(select(ScriptParseCache).where(ScriptParseCache.cache_key == key))
    if existing:
        existing.parse_mode = parse_mode
        existing.status = status
        existing.shot_count = len(shots)
        existing.total_duration_seconds = total_dur
        existing.normalized_json = normalized_parsed
        existing.warnings_json = warnings
        existing.error_message = error_message
        session.flush()
        return existing

    row = ScriptParseCache(
        cache_key=key,
        raw_script_sha256=raw_hash,
        parser_version=PARSER_VERSION,
        segmenter_version=SEGMENTER_VERSION,
        prompt_template_version=PROMPT_TEMPLATE_VERSION,
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        parse_mode=parse_mode,
        status=status,
        shot_count=len(shots),
        total_duration_seconds=total_dur,
        normalized_json=normalized_parsed,
        warnings_json=warnings,
        error_message=error_message,
    )
    session.add(row)
    session.flush()
    return row


def resolve_script_parse(
    session: Session | None,
    raw_text: str,
    *,
    max_shot_seconds: float | None = 8.0,
    target_subshot_seconds: float = 5.0,
    allow_llm_fallback: bool = False,
    llm_client: LLMNormalizerClient | None = None,
    strict_multishot_guard: bool = True,
) -> dict[str, Any]:
    """Resolve raw script into a verified Normalized Script using deterministic fast-path -> cache -> optional LLM.

    During Vast GPU rendering, callers MUST keep allow_llm_fallback=False so GPU execution has zero external API dependency.
    """
    text = normalize_raw_text(raw_text)
    if not text:
        raise ScriptParseGuardError("empty_script", "脚本文本为空")

    det_parsed = DeterministicScriptParser().parse(
        text,
        max_shot_seconds=max_shot_seconds,
        target_subshot_seconds=target_subshot_seconds,
    )
    raw_hash = compute_raw_script_sha256(text)
    has_explicit_headers = _UNPARSED_FALLBACK_WARNING not in (det_parsed.get("warnings") or [])

    # 1. Deterministic fast-path (0ms, zero LLM)
    if has_explicit_headers:
        det_parsed["parse_mode"] = "deterministic"
        det_parsed["cache_key"] = compute_parse_cache_key(text, model_id="deterministic")
        det_parsed["raw_script_sha256"] = raw_hash
        return det_parsed

    # 2. Persistent verified cache lookup (zero LLM)
    if session is not None:
        cached = get_cached_parse(session, text)
        if cached and isinstance(cached.normalized_json, dict) and cached.normalized_json.get("shots"):
            norm = copy.deepcopy(cached.normalized_json)
            if max_shot_seconds is not None and max_shot_seconds > 0:
                shots, ranges, split_count = enforce_max_shot_duration(
                    norm["shots"],
                    norm.get("shot_time_ranges"),
                    max_seconds=float(max_shot_seconds),
                    target_seconds=float(target_subshot_seconds),
                )
                norm["shots"] = shots
                norm["shot_time_ranges"] = ranges
                if split_count:
                    norm.setdefault("warnings", []).append(
                        f"已自动将 {split_count} 个超长分镜拆分为 <= {max_shot_seconds:g}s 子镜"
                    )
            norm["parse_mode"] = cached.parse_mode or "llm_atomic"
            norm["cache_key"] = cached.cache_key
            norm["raw_script_sha256"] = raw_hash
            norm["cache_hit"] = True
            return norm

    # 3. Check whether this unparsed text looks like a risky multi-shot script vs genuine single-shot prose
    is_risky, risk_reasons = detect_unparsed_multishot_risk(text, det_parsed)

    # 4. Optional LLM Atomic Segment ID classification (NEVER called during GPU rendering)
    if allow_llm_fallback and is_risky:
        client = llm_client or LLMNormalizerClient.from_env()
        if client is not None:
            segments = segment_script_atoms(text)
            plan = client.classify_segments(segments)
            reconstructed = validate_and_reconstruct_from_plan(
                text,
                segments,
                plan,
                max_shot_seconds=max_shot_seconds,
                target_subshot_seconds=target_subshot_seconds,
                model_id=client.model_id,
            )
            ck = compute_parse_cache_key(text, model_id=client.model_id)
            reconstructed["cache_key"] = ck
            reconstructed["raw_script_sha256"] = raw_hash
            reconstructed["cache_hit"] = False
            if session is not None:
                upsert_cached_parse(
                    session,
                    raw_text=text,
                    normalized_parsed=reconstructed,
                    model_id=client.model_id,
                    parse_mode="llm_atomic",
                    status="ready",
                    cache_key=ck,
                )
            return reconstructed

    # 5. Smart Preflight Guard (blocks ambiguous unparsed multi-shot scripts; allows true single-shot prose)
    if strict_multishot_guard and is_risky:
        raise ScriptParseGuardError(
            "feishu_script_parse_ambiguous",
            "检测到未兼容的多镜头脚本格式且缺少已校验的归一化缓存，已隔离避免误拆浪费算力：" + "；".join(risk_reasons),
            details={"reasons": risk_reasons, "raw_script_sha256": raw_hash},
        )

    det_parsed["parse_mode"] = "deterministic_fallback"
    det_parsed["cache_key"] = compute_parse_cache_key(text, model_id="deterministic")
    det_parsed["raw_script_sha256"] = raw_hash
    if risk_reasons:
        det_parsed.setdefault("warnings", []).extend(risk_reasons)
    return det_parsed


def inspect_script_preview(session: Session | None, raw_text: str) -> dict[str, Any]:
    """Non-throwing preview summary for UI generation picker (shot count, duration, mode, status, warnings)."""
    try:
        parsed = resolve_script_parse(
            session,
            raw_text,
            max_shot_seconds=8.0,
            target_subshot_seconds=5.0,
            allow_llm_fallback=False,
            strict_multishot_guard=True,
        )
        shots = parsed.get("shots") or []
        total_dur = round(sum(float(s.get("duration_seconds") or 0.0) for s in shots), 2)
        return {
            "parsed_shot_count": len(shots),
            "parsed_total_duration_seconds": total_dur,
            "parse_mode": parsed.get("parse_mode") or "deterministic",
            "parse_status": "ready",
            "parse_warnings": list(parsed.get("warnings") or []),
            "raw_script_sha256": parsed.get("raw_script_sha256") or compute_raw_script_sha256(raw_text),
        }
    except ScriptParseGuardError as exc:
        return {
            "parsed_shot_count": 1,
            "parsed_total_duration_seconds": 5.0,
            "parse_mode": "unparsed",
            "parse_status": "needs_normalization",
            "parse_warnings": [exc.message],
            "raw_script_sha256": compute_raw_script_sha256(raw_text),
        }
    except Exception as exc:
        return {
            "parsed_shot_count": 0,
            "parsed_total_duration_seconds": 0.0,
            "parse_mode": "error",
            "parse_status": "error",
            "parse_warnings": [str(exc)],
            "raw_script_sha256": compute_raw_script_sha256(raw_text),
        }
