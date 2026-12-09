from __future__ import annotations

import re
import math
from dataclasses import asdict, dataclass
from app.services.resilience import filter_global_context_for_shot, strip_global_schedule_noise


FIELD_LINE = re.compile(r"^\s*([^：:]{1,20})[：:]\s*(.*)$")

_TIME_TOKEN = r"(?:\d{1,2}:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?)"
_TIME_RANGE_INNER = rf"({_TIME_TOKEN})\s*(?:秒|s|S)?\s*[-–—~～到至]\s*({_TIME_TOKEN})\s*(?:秒|s|S)?"
_SINGLE_DUR_INNER = r"(\d+(?:\.\d+)?)\s*(?:秒|s|S)"

_SHOT_PAREN_FIRST = re.compile(
    rf"^(?:分镜|镜头)\s*(\d+)\s*[（(]\s*(?:{_TIME_RANGE_INNER}|{_SINGLE_DUR_INNER})\s*[)）]\s*(?:([：:])\s*)?(.*)$"
)
_SHOT_COLON_FIRST = re.compile(r"^(?:分镜|镜头)\s*(\d+)\s*[：:]\s*(.*)$")
_BRACKET_TIME_HEADER = re.compile(
    rf"^(?:【\s*{_TIME_RANGE_INNER}\s*】|\[\s*{_TIME_RANGE_INNER}\s*\]|[（(]\s*{_TIME_RANGE_INNER}\s*[)）])\s*(?:([：:\-–—|｜])\s*)?(.*)$"
)
_TRAILING_TIME_PAREN = re.compile(
    rf"[（(]\s*(?:{_TIME_RANGE_INNER}|{_SINGLE_DUR_INNER})\s*[)）]\s*$"
)
_LEADING_TIME_RANGE = re.compile(rf"^{_TIME_RANGE_INNER}(?:\s+(.*))?$")

_SCRIPT_TITLE_LINE = re.compile(r"^\s*脚本\s*[一二三四五六七八九十百千\d]+\s*[：:]\s*(.+)$")
_GLOBAL_HEADER_LINE = re.compile(r"^\s*(?:【\s*(?:全局设定|全局锚点|全局规则|通用设定)\s*】|(?:全局设定|全局锚点)\s*[：:])\s*(.*)$")
_STANDALONE_GLOBAL_SECTION_RE = re.compile(
    r"^\s*(物理与硬性规范|硬性规范|产品规范|场景设定|人物设定|角色设定|技术参数与禁止项|技术参数|拍摄规范)(?:\s+(.*))?$"
)
_POSTAMBLE_HEADER_LINE = re.compile(
    r"^\s*(?:\d{1,2}\s+)?(?:全片约束|最终质量控制|质量控制|禁止事项|全片禁止|全局禁止|音频约束)(?:[（(][^）)]*[)）])?\s*$"
    r"|^\s*【\s*(?:全片约束|最终质量控制|质量控制|禁止事项|全片禁止|全局禁止)\s*】\s*$"
)
_SECTION_DIVIDER_LINE = re.compile(r"^\s*(?:【[^】]*(?:分镜|镜头|脚本)[^】]*】|-{3,}|={3,})\s*$")
_ASPECT_RATIO_RE = re.compile(r"(?<![0-9.])(9:16|16:9|1:1)(?![0-9.])")
_ASPECT_CONTEXT_RE = re.compile(r"(?:画幅|画面比例|竖屏|横屏|方屏|正方形|aspect|ratio)", re.IGNORECASE)
_NON_ASPECT_1TO1_RE = re.compile(r"(?:光比|还原|复刻|对比度|配比|比例还原)")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-–—•*▪▫]\s+)")
_INLINE_SUBFIELD_SPLIT_RE = re.compile(
    r"\s+[–—\-|｜]\s+(?=[^：:\s–—\-|｜0-9，。！？；“”\"'()（）]{1,16}\s*[：:])"
)

_LEGACY_META_KEYS = {"项目标题", "内容类型", "统一主角", "统一画面风格"}
_NEGATIVE_KEYS = ("负面提示词", "禁止项", "质量与禁止项", "禁止事项", "禁止")
_AUDIO_KEYS = (
    "声音提示",
    "同步音效",
    "声音",
    "音效",
    "音频",
    "音频与文字",
    "音频与字幕",
    "音频约束",
    "声音设计",
    "音效设计",
    "声效",
    "音乐",
    "背景音乐",
    "配乐",
    "背景配乐",
    "BGM",
    "bgm",
    "音轨",
)
_MUSIC_PHRASE_RE = re.compile(
    r"(?:\d+\s*bpm|背景音乐|背景配乐|配乐|纯音乐|轻音乐|电子音乐|流行音乐|背景音轨|音乐|"
    r"bgm|soundtrack|score|background\s+music|electronic\s+music|pop\s+music|chorus|melody|synth(?:wave)?|"
    r"流行电音|电音|电子流行|电子乐|复古合成器|独立民谣|嘻哈|摇滚|爵士|"
    r"流行女声|女声配乐|男声配乐|人声演唱|歌唱|哼唱|"
    r"副歌|前奏|间奏|尾奏|主歌|曲风|旋律|鼓点|节拍|律动感|律动|踩点|"
    r"高潮推进|节奏推进|节奏高昂|节奏紧凑|音乐高潮|音乐节奏|音乐节拍|音乐起奏|音乐延续|音乐收尾|音乐收束|"
    r"无背景音乐|无配乐|无音乐|无bgm|no\s+(?:background\s+)?music|no\s+bgm)",
    re.IGNORECASE,
)
_MUSIC_PAREN_RE = re.compile(
    r"[（(][^）)]*(?:bpm|配乐|背景音乐|音乐|电音|副歌|踩点|节拍|旋律|bgm|流行女声|电子流行|无音乐|无配乐|no\s+music)[^）)]*[)）]",
    re.IGNORECASE,
)
_MUSIC_LINK_SPLIT_RE = re.compile(
    r"^.*?(?:bpm|配乐|背景音乐|音乐|电音|bgm|流行女声|电子流行|独立节奏|副歌|高潮|踩点|旋律|鼓点|律动).*?(?:伴随(?:着)?|配合(?:着)?|搭配(?:着)?|混合(?:着)?|叠加(?:着)?|衔接(?:着)?|同步|留出(?:最后)?(?:约)?\d+(?:\.\d+)?\s*(?:秒|s)?(?:的)?)(.+)$",
    re.IGNORECASE,
)
_PURE_NO_MUSIC_PREFIX_RE = re.compile(
    r"^(?:(?:纯粹|完全|全程)?(?:无背景音乐|无配乐|无音乐|无bgm)(?:的|、|，|,|；|;)?|"
    r"留出(?:最后)?(?:约)?\d+(?:\.\d+)?\s*(?:秒|s)?(?:的)?|"
    r"(?:并|同时)?(?:配合|搭配|伴随|叠加|混合)(?:着)?|"
    r"同步(?!音效))\s*",
    re.IGNORECASE,
)


def strip_music_from_audio_direction(text: str) -> str:
    """Remove BGM/music directives (including negated ones like '无BGM') while keeping pure foley/ambience."""
    raw = (text or "").strip()
    if not raw:
        return ""
    kept: list[str] = []
    for part in re.split(r"[。；，,;\n]+", raw):
        clause = part.strip(" 。；，,;、")
        if not clause:
            continue
        clause = _PURE_NO_MUSIC_PREFIX_RE.sub("", clause).strip(" 。；，,;、")
        if not clause:
            continue
        if _MUSIC_PHRASE_RE.search(clause):
            linked = _MUSIC_LINK_SPLIT_RE.match(clause)
            if linked:
                tail = _PURE_NO_MUSIC_PREFIX_RE.sub("", linked.group(1)).strip(" 。；，,;、")
                if tail and not _MUSIC_PHRASE_RE.search(tail):
                    kept.append(tail)
            continue
        kept.append(clause)
    return "，".join(dict.fromkeys(kept))
_DIALOGUE_KEYS = ("台词", "对话")
_STATE_KEYS = ("产品状态", "物品状态", "形变状态")
_CONTINUITY_KEYS = ("连续组", "连续动作组", "接续组")
_SOURCE_REF_KEYS = ("对应原片参考", "原片参考", "原片时间", "原片时间段", "参考原片", "参考片段", "source_time_range")
_SOURCE_RANGE_EXTRACT_RE = re.compile(_TIME_RANGE_INNER)
_CAMERA_KEYS = ("摄影与构图", "运镜", "运镜/衔接", "运镜与衔接", "运镜与光线", "景别与运镜")
_LIGHTING_KEYS = ("照明与氛围", "光线", "光线与产品细节", "光线/产品细节", "光线与音效", "运镜与光线")
_VISUAL_PRIORITY_KEYS = ("画面提示词", "画面", "提示词")
_RICH_VISUAL_KEYS = (
    "摄影与构图",
    "视觉与动作",
    "照明与氛围",
    "景别与机位",
    "景别/机位",
    "景别与运镜",
    "画面主体",
    "画面主体与动作轨迹",
    "动作轨迹",
    "运镜",
    "运镜/衔接",
    "运镜与衔接",
    "运镜与光线",
    "光线",
    "光线与产品细节",
    "光线/产品细节",
    "光线与音效",
    "产品细节",
    "产品一致性细节",
)


@dataclass(slots=True)
class _HeaderSpec:
    order: int
    title: str
    duration_seconds: float
    inline_body: str = ""
    source_start_seconds: float | None = None
    source_end_seconds: float | None = None


@dataclass(slots=True)
class ParsedShot:
    order: int
    scene_title: str
    narration: str = ""
    dialogue: str = ""
    visual_prompt: str = ""
    negative_prompt: str = ""
    action: str = ""
    camera_move: str = ""
    location: str = ""
    lighting: str = ""
    audio_direction: str = ""
    duration_seconds: float = 5.0
    aspect_ratio: str = "9:16"


def _parse_time_token(token: str | None) -> float | None:
    if token is None:
        return None
    raw = token.strip()
    if not raw:
        return None
    if ":" in raw:
        parts = raw.split(":")
        try:
            if len(parts) == 2:
                return round(int(parts[0]) * 60 + float(parts[1]), 3)
            if len(parts) == 3:
                return round(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]), 3)
        except ValueError:
            return None
        return None
    try:
        return round(float(raw), 3)
    except ValueError:
        return None


def _compute_duration(start_s: str | None, end_s: str | None, single_s: str | None, default: float = 5.0) -> float:
    a_v = _parse_time_token(start_s)
    b_v = _parse_time_token(end_s)
    if a_v is not None and b_v is not None:
        diff = round(b_v - a_v, 3)
        if diff > 0:
            return max(0.25, min(60.0, diff))
    s_v = _parse_time_token(single_s)
    if s_v is not None and s_v > 0:
        return max(0.25, min(60.0, s_v))
    return default


def _split_inline_subfields(line: str) -> list[str]:
    parts = [seg.strip() for seg in _INLINE_SUBFIELD_SPLIT_RE.split(line) if seg.strip()]
    return parts or [line]


def _clean_header_candidate(line: str) -> str:
    cleaned = line.strip()
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned)
    cleaned = _BULLET_PREFIX_RE.sub("", cleaned)
    if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
        cleaned = cleaned[2:-2].strip()
    elif cleaned.startswith("**"):
        cleaned = cleaned[2:].replace("**", "", 1).strip()
    return cleaned


def _match_shot_header(line: str, *, fallback_order: int = 1) -> _HeaderSpec | None:
    candidate = _clean_header_candidate(line)
    if not candidate:
        return None

    m_paren = _SHOT_PAREN_FIRST.match(candidate)
    if m_paren:
        order = int(m_paren.group(1))
        duration = _compute_duration(m_paren.group(2), m_paren.group(3), m_paren.group(4))
        has_colon = bool(m_paren.group(5))
        rest = (m_paren.group(6) or "").strip()
        title = f"镜头 {order}"
        inline_body = ""
        if rest:
            if has_colon and (len(rest) > 24 or any(p in rest for p in ("。", "；", "，", ","))):
                inline_body = rest
            elif len(rest) > 32:
                inline_body = rest
            else:
                title = rest
        src_s = _parse_time_token(m_paren.group(2))
        src_e = _parse_time_token(m_paren.group(3))
        if src_s is not None and src_e is not None and src_e <= src_s:
            src_s, src_e = None, None
        return _HeaderSpec(order=order, title=title, duration_seconds=duration, inline_body=inline_body, source_start_seconds=src_s, source_end_seconds=src_e)

    m_colon = _SHOT_COLON_FIRST.match(candidate)
    if m_colon:
        order = int(m_colon.group(1))
        tail = (m_colon.group(2) or "").strip()
        duration = 5.0
        inline_body = ""
        src_s: float | None = None
        src_e: float | None = None
        m_trail = _TRAILING_TIME_PAREN.search(tail)
        if m_trail:
            duration = _compute_duration(m_trail.group(1), m_trail.group(2), m_trail.group(3))
            a_v, b_v = _parse_time_token(m_trail.group(1)), _parse_time_token(m_trail.group(2))
            if a_v is not None and b_v is not None and b_v > a_v:
                src_s, src_e = a_v, b_v
            tail = tail[: m_trail.start()].strip()
        else:
            m_lead = _LEADING_TIME_RANGE.match(tail)
            if m_lead:
                duration = _compute_duration(m_lead.group(1), m_lead.group(2), None)
                a_v, b_v = _parse_time_token(m_lead.group(1)), _parse_time_token(m_lead.group(2))
                if a_v is not None and b_v is not None and b_v > a_v:
                    src_s, src_e = a_v, b_v
                tail = (m_lead.group(3) or "").strip()
        if tail and (len(tail) > 36 and any(p in tail for p in ("。", "；", "，"))):
            inline_body = tail
            title = f"镜头 {order}"
        else:
            title = tail or f"分镜 {order}"
        return _HeaderSpec(order=order, title=title, duration_seconds=duration, inline_body=inline_body, source_start_seconds=src_s, source_end_seconds=src_e)

    m_bracket = _BRACKET_TIME_HEADER.match(candidate)
    if m_bracket:
        start_tok = m_bracket.group(1) or m_bracket.group(3) or m_bracket.group(5)
        end_tok = m_bracket.group(2) or m_bracket.group(4) or m_bracket.group(6)
        a_v, b_v = _parse_time_token(start_tok), _parse_time_token(end_tok)
        if a_v is not None and b_v is not None and b_v > a_v:
            order = max(1, int(fallback_order))
            duration = _compute_duration(start_tok, end_tok, None)
            rest = (m_bracket.group(8) or "").strip()
            title = f"镜头 {order}"
            inline_body = ""
            if rest:
                if FIELD_LINE.match(rest) or len(rest) > 24 or any(p in rest for p in ("。", "；", "，", ",", "：", ":")):
                    inline_body = rest
                else:
                    title = rest
            return _HeaderSpec(
                order=order,
                title=title,
                duration_seconds=duration,
                inline_body=inline_body,
                source_start_seconds=a_v,
                source_end_seconds=b_v,
            )

    return None


def _extract_global_setting(preamble_lines: list[str]) -> tuple[dict[str, str], str, str, str]:
    metadata: dict[str, str] = {}
    global_lines: list[str] = []
    negative_parts: list[str] = []
    aspect_ratio = "9:16"
    in_global_section = False

    for raw_line in preamble_lines:
        stripped = raw_line.strip()
        if not stripped or _SECTION_DIVIDER_LINE.match(stripped):
            continue

        ar_match = _ASPECT_RATIO_RE.search(stripped)
        if ar_match:
            cand_ar = ar_match.group(1)
            if cand_ar != "1:1" or (_ASPECT_CONTEXT_RE.search(stripped) and not _NON_ASPECT_1TO1_RE.search(stripped)):
                aspect_ratio = cand_ar

        title_match = _SCRIPT_TITLE_LINE.match(stripped)
        if title_match and not in_global_section:
            metadata.setdefault("项目标题", title_match.group(1).strip())
            continue

        g_match = _GLOBAL_HEADER_LINE.match(stripped)
        if g_match:
            in_global_section = True
            rest = g_match.group(1).strip()
            if rest:
                _classify_global_line(rest, global_lines, negative_parts)
            continue

        sec_match = _STANDALONE_GLOBAL_SECTION_RE.match(stripped)
        if sec_match:
            in_global_section = True
            sec_heading = sec_match.group(1).strip()
            sec_rest = (sec_match.group(2) or "").strip()
            if sec_rest:
                _classify_global_line(f"{sec_heading}：{sec_rest}", global_lines, negative_parts)
            continue

        field = FIELD_LINE.match(_BULLET_PREFIX_RE.sub("", stripped))
        if field:
            key = field.group(1).strip()
            val = field.group(2).strip()
            if key in _LEGACY_META_KEYS and not in_global_section:
                metadata[key] = val
                continue
            in_global_section = True
            if any(nk in key for nk in _NEGATIVE_KEYS):
                if val:
                    negative_parts.append(val)
                continue
            if key in {"总时长", "画幅", "画幅比例", "画幅与画质"}:
                # Keep style/quality hints if mixed in, drop duration declaration so per-shot prompts don't cite total duration.
                cleaned = re.sub(r"总时长\s*[：:]?\s*\d+(?:\.\d+)?\s*(?:秒|s|S)?\s*[｜|，,。；;]?\s*", "", stripped)
                if cleaned and any(ch in cleaned for ch in ("风格", "质感", "景深", "光影", "音效", "视角")):
                    _classify_global_line(cleaned, global_lines, negative_parts)
                continue
            if any(ak in key for ak in ("音频", "音乐", "配乐", "BGM", "bgm")):
                continue
            if val:
                _classify_global_line(f"{key}：{val}", global_lines, negative_parts)
            continue

        if in_global_section:
            _classify_global_line(stripped, global_lines, negative_parts)

    global_context = "\n".join(global_lines).strip()
    global_negative = "；".join(dict.fromkeys(p.strip("；;。") for p in negative_parts if p.strip())).strip()
    if global_context:
        metadata["全局设定"] = global_context
    return metadata, global_context, global_negative, aspect_ratio


def _classify_global_line(line: str, global_lines: list[str], negative_parts: list[str]) -> None:
    cleaned = re.sub(r"总时长\s*[：:]?\s*\d+(?:\.\d+)?\s*(?:秒|s|S)?\s*[｜|，,。；;]?\s*", "", line).strip()
    cleaned = re.sub(r"共\s*\d+\s*个?(?:镜头|分镜)\s*[，,。；;]?\s*", "", cleaned).strip()
    cleaned = _MUSIC_PAREN_RE.sub("", cleaned).strip(" ，,。；;|｜")
    if not cleaned:
        return
    if _MUSIC_PHRASE_RE.search(cleaned) and not cleaned.startswith(("人物", "服装", "产品", "车辆", "场景", "禁止", "严禁")):
        return
    # Split trailing prohibition clause if present in an inline global paragraph
    neg_match = re.search(r"(?:质量与禁止项|禁止项|严禁出现|严禁|禁止出现|禁止)[：:]?([^。\n]+)", cleaned)
    if neg_match and not cleaned.startswith(("人物", "服装", "产品", "车辆", "场景")):
        neg_clause = neg_match.group(0).strip(" ，,。；;")
        if neg_clause:
            negative_parts.append(neg_clause)
        before = cleaned[: neg_match.start()].strip(" ，,。；;|｜")
        if before:
            global_lines.append(before)
        return
    if cleaned.startswith(("禁止", "严禁")):
        negative_parts.append(cleaned)
        return
    global_lines.append(cleaned)


class ScriptParser:
    def parse(self, raw_text: str) -> dict:
        raise NotImplementedError


class DeterministicScriptParser(ScriptParser):
    """Rule-based parser that remains usable without a text model."""

    def parse(self, raw_text: str, *, max_shot_seconds: float | None = None, target_subshot_seconds: float = 5.0) -> dict:
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            raise ValueError("脚本文本为空")
        lines = text.split("\n")
        preamble_lines: list[str] = []
        postamble_lines: list[str] = []
        blocks: list[tuple[_HeaderSpec, list[str]]] = []
        current: tuple[_HeaderSpec, list[str]] | None = None
        in_postamble = False

        for line in lines:
            next_order = len(blocks) + (2 if current else 1)
            header = _match_shot_header(line, fallback_order=next_order)
            if header:
                in_postamble = False
                if current:
                    blocks.append(current)
                initial_lines = [header.inline_body] if header.inline_body else []
                current = (header, initial_lines)
                continue
            if current and _POSTAMBLE_HEADER_LINE.match(_clean_header_candidate(line)):
                blocks.append(current)
                current = None
                in_postamble = True
                postamble_lines.append(line)
                continue
            if in_postamble:
                postamble_lines.append(line)
            elif current:
                current[1].append(line)
            else:
                preamble_lines.append(line)
        if current:
            blocks.append(current)

        has_explicit_headers = bool(blocks)
        if has_explicit_headers:
            metadata, global_context, global_negative, aspect_ratio = _extract_global_setting(preamble_lines)
            if postamble_lines:
                _, _, post_negative, _ = _extract_global_setting(postamble_lines)
                if post_negative:
                    global_negative = "；".join(
                        dict.fromkeys(p for p in [global_negative, post_negative] if p)
                    )
        else:
            metadata, global_context, global_negative, aspect_ratio = {}, "", "", "9:16"
            blocks = self._fallback_blocks(text)

        clean_global_context = strip_global_schedule_noise(global_context)
        shot_dicts = []
        output_time_ranges = []
        source_time_ranges = []
        shot_time_ranges = []
        shot_time_range_sources = []
        explicit_metas = []
        for i, (header, block_lines) in enumerate(blocks):
            shot = self._parse_block(
                header,
                block_lines,
                i + 1,
                global_context=clean_global_context,
                global_negative=global_negative,
                aspect_ratio=aspect_ratio,
            )
            shot_dicts.append(asdict(shot))
            out_tr = (
                [header.source_start_seconds, header.source_end_seconds]
                if header.source_start_seconds is not None and header.source_end_seconds is not None
                else None
            )
            src_tr = self._extract_block_source_time_range(block_lines)
            output_time_ranges.append(out_tr)
            source_time_ranges.append(src_tr)
            if src_tr is not None:
                shot_time_ranges.append(src_tr)
                shot_time_range_sources.append("explicit_source")
            elif out_tr is not None:
                shot_time_ranges.append(out_tr)
                shot_time_range_sources.append("output_header")
            else:
                shot_time_ranges.append(None)
                shot_time_range_sources.append("none")
            explicit_metas.append(self._extract_block_continuity_meta(block_lines))

        warnings = [] if has_explicit_headers else ["未发现明确分镜标记，已按段落规则拆分"]
        if max_shot_seconds is not None and max_shot_seconds > 0:
            shot_dicts, shot_time_ranges, split_count, explicit_metas, split_extra = enforce_max_shot_duration(
                shot_dicts,
                shot_time_ranges,
                max_seconds=float(max_shot_seconds),
                target_seconds=float(target_subshot_seconds),
                explicit_metas=explicit_metas,
                extra_timelines={
                    "source_time_ranges": source_time_ranges,
                    "output_time_ranges": output_time_ranges,
                    "shot_time_range_sources": shot_time_range_sources,
                },
            )
            source_time_ranges = split_extra["source_time_ranges"]
            output_time_ranges = split_extra["output_time_ranges"]
            shot_time_range_sources = split_extra["shot_time_range_sources"]
            if split_count:
                warnings.append(f"已自动将 {split_count} 个超长分镜拆分为 <= {max_shot_seconds:g}s 子镜")

        from app.services.product_continuity import infer_sequence_product_states

        shot_continuity = infer_sequence_product_states(
            shot_dicts,
            time_ranges=shot_time_ranges,
            explicit_metas=explicit_metas,
        )

        return {
            "parser": "deterministic-v1",
            "title": metadata.get("项目标题", "未命名项目"),
            "metadata": metadata,
            "shots": shot_dicts,
            "shot_time_ranges": shot_time_ranges,
            "source_time_ranges": source_time_ranges,
            "output_time_ranges": output_time_ranges,
            "shot_time_range_sources": shot_time_range_sources,
            "shot_continuity": shot_continuity,
            "warnings": warnings,
        }

    def _fallback_blocks(self, text: str) -> list[tuple[_HeaderSpec, list[str]]]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if not paragraphs:
            paragraphs = [text]
        blocks: list[tuple[_HeaderSpec, list[str]]] = []
        for index, paragraph in enumerate(paragraphs, start=1):
            spec = _HeaderSpec(order=index, title=f"段落 {index}", duration_seconds=5.0)
            blocks.append((spec, [f"剧情：{paragraph}"]))
        return blocks

    def _parse_block(
        self,
        header: _HeaderSpec,
        lines: list[str],
        fallback_order: int,
        *,
        global_context: str = "",
        global_negative: str = "",
        aspect_ratio: str = "9:16",
    ) -> ParsedShot:
        order = int(header.order or fallback_order)
        title = (header.title or f"分镜 {order}").strip()[:180]
        duration = float(header.duration_seconds or 5.0)
        fields: dict[str, list[str]] = {}
        field_order: list[str] = []
        active_key = "剧情"
        fields[active_key] = []
        for raw_line in lines:
            line = raw_line.strip()
            if not line or _SECTION_DIVIDER_LINE.match(line):
                continue
            for segment in _split_inline_subfields(line):
                unbulleted = _BULLET_PREFIX_RE.sub("", segment.strip())
                if not unbulleted:
                    continue
                match = FIELD_LINE.match(unbulleted)
                if match:
                    active_key = match.group(1).strip()
                    if active_key not in fields:
                        fields[active_key] = []
                        field_order.append(active_key)
                    val = match.group(2).strip()
                    if val:
                        fields[active_key].append(val)
                else:
                    if active_key not in field_order:
                        field_order.append(active_key)
                    fields.setdefault(active_key, []).append(unbulleted)

        def value(*keys: str) -> str:
            for key in keys:
                if fields.get(key):
                    return "\n".join(fields[key]).strip()
            return ""

        narration = value("剧情", "旁白", "叙述")
        explicit_visual = value(*_VISUAL_PRIORITY_KEYS)
        if explicit_visual:
            visual = explicit_visual
        else:
            rich_parts: list[str] = []
            for key in field_order:
                if (
                    key in _AUDIO_KEYS
                    or key in _DIALOGUE_KEYS
                    or key in _STATE_KEYS
                    or key in _CONTINUITY_KEYS
                    or key in _SOURCE_REF_KEYS
                    or any(nk in key for nk in _NEGATIVE_KEYS)
                ):
                    continue
                joined = "\n".join(fields.get(key) or []).strip()
                if not joined:
                    continue
                if key == "剧情":
                    rich_parts.append(joined)
                else:
                    rich_parts.append(f"{key}：{joined}")
            visual = "\n".join(rich_parts).strip() or narration or title

        if not narration:
            narration = value("视觉与动作", "画面主体与动作轨迹", "动作轨迹", "画面主体") or visual

        action = value("视觉与动作", "动作轨迹", "画面主体与动作轨迹", "动作", "剧情") or narration
        audio = value(*_AUDIO_KEYS) or value("光线与音效")
        dialogue = value(*_DIALOGUE_KEYS)

        neg_items: list[str] = []
        shot_neg = value(*_NEGATIVE_KEYS)
        if shot_neg:
            neg_items.append(shot_neg)
        if global_negative and global_negative not in shot_neg:
            neg_items.append(global_negative)
        negative = "；".join(neg_items).strip()

        camera = value(*_CAMERA_KEYS)[:180] or self._first_match(
            visual, ["缓慢推进", "平稳横移", "镜头推进", "推近", "固定镜头", "固定机位", "摇镜", "跟拍", "追随", "俯拍", "甩镜"]
        )
        lighting = value(*_LIGHTING_KEYS)[:180] or self._first_match(
            visual, ["暖冷混合照明", "暖色室内灯光", "写实电影灯光", "自然光", "柔光", "日光", "路灯"]
        )

        scoped_global = filter_global_context_for_shot(global_context, shot_order=order, shot_text=visual) if global_context else ""
        full_visual = f"{visual}\n全局一致设定：{scoped_global}".strip() if scoped_global else visual

        return ParsedShot(
            order=order,
            scene_title=title,
            narration=narration,
            dialogue=dialogue,
            visual_prompt=full_visual,
            negative_prompt=negative,
            action=action,
            camera_move=camera,
            location=title,
            lighting=lighting,
            audio_direction=audio,
            duration_seconds=duration,
            aspect_ratio=aspect_ratio,
        )

    @staticmethod
    def _extract_block_source_time_range(lines: list[str]) -> list[float] | None:
        """Extract authoritative original reference-video timecode from `对应原片参考` / `原片时间` fields."""
        for raw_line in lines:
            line = raw_line.strip()
            if not line or _SECTION_DIVIDER_LINE.match(line):
                continue
            for segment in _split_inline_subfields(line):
                unbulleted = _BULLET_PREFIX_RE.sub("", segment.strip())
                match = FIELD_LINE.match(unbulleted) if unbulleted else None
                if not match:
                    continue
                key = match.group(1).strip()
                val = match.group(2).strip()
                if not val:
                    continue
                if key in _SOURCE_REF_KEYS or ("原片" in key and any(w in key for w in ("参考", "时间", "对应", "片段"))):
                    rm = _SOURCE_RANGE_EXTRACT_RE.search(val)
                    if rm:
                        a_v = _parse_time_token(rm.group(1))
                        b_v = _parse_time_token(rm.group(2))
                        if a_v is not None and b_v is not None and b_v > a_v and a_v >= 0.0:
                            return [a_v, b_v]
        return None

    @staticmethod
    def _extract_block_continuity_meta(lines: list[str]) -> dict[str, str]:
        explicit_state = ""
        explicit_group = ""
        for raw_line in lines:
            line = raw_line.strip()
            if not line or _SECTION_DIVIDER_LINE.match(line):
                continue
            for segment in _split_inline_subfields(line):
                unbulleted = _BULLET_PREFIX_RE.sub("", segment.strip())
                match = FIELD_LINE.match(unbulleted) if unbulleted else None
                if not match:
                    continue
                key = match.group(1).strip()
                val = match.group(2).strip()
                if not val:
                    continue
                if key in _STATE_KEYS and not explicit_state:
                    explicit_state = val
                elif key in _CONTINUITY_KEYS and not explicit_group:
                    explicit_group = val
        return {"explicit_state": explicit_state, "explicit_group": explicit_group}

    @staticmethod
    def _first_match(text: str, candidates: list[str]) -> str:
        return next((candidate for candidate in candidates if candidate in text), "")


def enforce_max_shot_duration(
    shots: list[dict],
    time_ranges: list[list[float] | None] | None = None,
    *,
    max_seconds: float = 8.0,
    target_seconds: float = 5.0,
    explicit_metas: list[dict | None] | None = None,
    extra_timelines: dict[str, list] | None = None,
):
    """Deterministically subdivide any shot exceeding `max_seconds` into H3-safe sub-shots."""
    safe_max = max(2.0, float(max_seconds))
    safe_target = max(2.0, min(float(target_seconds), safe_max))
    ranges = list(time_ranges) if time_ranges is not None else [None] * len(shots)
    while len(ranges) < len(shots):
        ranges.append(None)
    metas = list(explicit_metas) if explicit_metas is not None else None
    if metas is not None:
        while len(metas) < len(shots):
            metas.append({})

    extra_in = {k: list(v) for k, v in (extra_timelines or {}).items()}
    for k, vals in extra_in.items():
        while len(vals) < len(shots):
            vals.append(None)
    extra_out: dict[str, list] = {k: [] for k in extra_in}

    out_shots: list[dict] = []
    out_ranges: list[list[float] | None] = []
    out_metas: list[dict] = []
    split_count = 0

    def _split_range(r, part_i: int, parts: int):
        if isinstance(r, (list, tuple)) and len(r) == 2 and r[1] > r[0]:
            span = (r[1] - r[0]) / parts
            return [round(r[0] + part_i * span, 3), round(r[0] + (part_i + 1) * span, 3)]
        return None

    for idx, shot in enumerate(shots):
        dur = float(shot.get("duration_seconds") or 5.0)
        tr = ranges[idx]
        meta = dict(metas[idx] or {}) if metas is not None else {}
        if dur <= safe_max + 1e-6:
            cloned = dict(shot)
            cloned["order"] = len(out_shots) + 1
            out_shots.append(cloned)
            out_ranges.append(tr)
            if metas is not None:
                out_metas.append(meta)
            for k in extra_in:
                extra_out[k].append(extra_in[k][idx])
            continue

        split_count += 1
        parts = max(2, math.ceil(dur / safe_target))
        sub_dur = round(dur / parts, 2)
        while sub_dur > safe_max + 1e-6:
            parts += 1
            sub_dur = round(dur / parts, 2)

        from app.services.product_continuity import normalize_continuity_group
        split_group = normalize_continuity_group(meta.get("explicit_group") or meta.get("continuity_group")) or f"split_shot_{idx + 1}"
        for part_i in range(parts):
            cloned = dict(shot)
            cloned["order"] = len(out_shots) + 1
            base_title = str(shot.get("scene_title") or f"镜头 {idx + 1}").strip()
            cloned["scene_title"] = f"{base_title} ({part_i + 1}/{parts})"[:180]
            cloned["duration_seconds"] = round(dur - sub_dur * (parts - 1), 2) if part_i == parts - 1 else sub_dur
            out_shots.append(cloned)
            out_ranges.append(_split_range(tr, part_i, parts))
            if metas is not None:
                part_meta = dict(meta)
                part_meta["explicit_group"] = split_group
                out_metas.append(part_meta)
            for k in extra_in:
                val = extra_in[k][idx]
                if k.endswith("_ranges"):
                    extra_out[k].append(_split_range(val, part_i, parts))
                else:
                    extra_out[k].append(val)

    if extra_timelines is not None and metas is not None:
        return out_shots, out_ranges, split_count, out_metas, extra_out
    if metas is not None:
        return out_shots, out_ranges, split_count, out_metas
    return out_shots, out_ranges, split_count
