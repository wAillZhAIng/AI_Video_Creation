"""Production resilience, self-healing recovery, risk-tier routing, and fair scheduling.

Covers:
1. ComfyUI process boot fingerprinting (`comfy_boot_token`) to distinguish genuinely
   in-flight jobs from jobs lost to a ComfyUI crash/restart without double-submitting.
2. GPU OOM detection, ComfyUI `/free` VRAM reclamation, and tiered parameter downgrade.
3. Zero-GPU deterministic high-risk shot routing (tight hand-product / transparent
   material close-ups -> same-engine 20-step + high-res + `ref_image_size="max"`).
4. Phase-aware execution watchdog (load grace vs progress-stall timeout) and batch
   circuit breaker for optional enhancements (e.g. Klein keyframe generation).
5. Weighted Fair Scheduling with Starvation Cap (WRR 4:1 + Max-Age Aging Promotion)
   so repair tasks never starve while keeping normal batch intake moving.
6. Multi-shot global schedule prompt sanitization so per-shot prompts stay focused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence
from urllib.parse import urlparse

import httpx


# ---------------------------------------------------------------------------
# 1. ComfyUI Boot Fingerprint (unknown-state reconciliation without double-submit)
# ---------------------------------------------------------------------------

def _read_local_comfy_process_token() -> str | None:
    """Return a deterministic `pid:<pid>:start:<ticks>` token for a local ComfyUI process."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    best: tuple[int, str] | None = None
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
            except OSError:
                continue
            lower = cmdline.lower()
            if "comfyui" in lower and "main.py" in lower and "python" in lower:
                try:
                    stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                    # Field 22 (0-based index 19 after closing ')') is starttime in clock ticks
                    rparen = stat_text.rfind(")")
                    if rparen == -1:
                        continue
                    fields = stat_text[rparen + 2:].split()
                    starttime = fields[19] if len(fields) > 19 else "0"
                    pid = int(entry.name)
                    token = f"pid:{pid}:start:{starttime}"
                    if best is None or pid < best[0]:
                        best = (pid, token)
                except (OSError, ValueError, IndexError):
                    continue
    except OSError:
        return None
    return best[1] if best else None


async def fetch_comfy_boot_token(base_url: str, *, timeout: float = 4.0) -> str | None:
    """Identify the current ComfyUI runtime instance for crash/restart detection."""
    parsed = urlparse((base_url or "").strip())
    host = (parsed.hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        local_token = _read_local_comfy_process_token()
        if local_token:
            return local_token
    if not base_url:
        return None
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/system_stats")
            if resp.status_code != 200:
                return None
            data = resp.json() if resp.content else {}
            sys_info = data.get("system") if isinstance(data, dict) else {}
            if isinstance(sys_info, dict):
                # Prefer explicit PID or Comfy session markers if exposed
                pid = sys_info.get("pid") or sys_info.get("process_id")
                started = sys_info.get("start_time") or sys_info.get("boot_time")
                if pid or started:
                    return f"remote:pid:{pid}:start:{started}"
    except Exception:
        return None
    return None


def fetch_comfy_boot_token_sync(base_url: str, *, timeout: float = 3.0) -> str | None:
    """Synchronous variant for startup/worker reconciliation."""
    parsed = urlparse((base_url or "").strip())
    host = (parsed.hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        local_token = _read_local_comfy_process_token()
        if local_token:
            return local_token
    if not base_url:
        return None
    try:
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            resp = client.get(f"{base_url.rstrip('/')}/system_stats")
            if resp.status_code != 200:
                return None
            data = resp.json() if resp.content else {}
            sys_info = data.get("system") if isinstance(data, dict) else {}
            if isinstance(sys_info, dict):
                pid = sys_info.get("pid") or sys_info.get("process_id")
                started = sys_info.get("start_time") or sys_info.get("boot_time")
                if pid or started:
                    return f"remote:pid:{pid}:start:{started}"
    except Exception:
        return None
    return None


def has_comfy_restarted(recorded_token: str | None, current_token: str | None) -> bool:
    """Return True only when both boot tokens are valid and prove a process restart."""
    if not recorded_token or not current_token:
        return False
    return str(recorded_token).strip() != str(current_token).strip()


# ---------------------------------------------------------------------------
# 2. GPU OOM Detection, VRAM Reclamation & Tiered Downgrade Ladder
# ---------------------------------------------------------------------------

_OOM_PATTERNS = (
    "out of memory",
    "outofmemoryerror",
    "cuda out of memory",
    "cudnn_status_alloc_failed",
    "cublas_status_alloc_failed",
    "allocation on device",
    "tried to allocate",
    "hip out of memory",
    "not enough memory",
)


def is_oom_error(message: str | None) -> bool:
    text = (message or "").lower()
    return any(pattern in text for pattern in _OOM_PATTERNS)


async def free_comfy_vram(base_url: str, *, timeout: float = 6.0) -> bool:
    """Best-effort ComfyUI `/free` call to flush cached models and VRAM after OOM."""
    if not base_url:
        return False
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            resp = await client.post(
                f"{base_url.rstrip('/')}/free",
                json={"unload_models": True, "free_memory": True},
            )
            return resp.status_code < 400
    except Exception:
        return False


def _base_safe_dimensions(width: int, height: int) -> tuple[int, int]:
    if width > height:
        return 1024, 576
    if width == height:
        return 768, 768
    return 576, 1024


def next_oom_downgrade_params(current_params: dict[str, Any]) -> dict[str, Any] | None:
    """Compute the next lighter ComfyUI H3 execution tier after a GPU OOM.

    Ladder:
      Stage 1: Drop `ref_image_size="max"` -> `"match"` and clamp resolution to 576x1024 (or orientation equivalent).
      Stage 2: Drop `steps` (>4) -> `4` (Fast 4-Step) + safe base resolution + tighten ref video slice <= 5.0s.
      Stage 3: Strip `motion_references` (keep product `<Picture>` refs) as last-resort OOM rescue.
      Stage 4+: Return None (exhausted).
    """
    params = dict(current_params or {})
    stage = int(params.get("oom_downgrade_stage") or 0)
    width = int(params.get("width") or 576)
    height = int(params.get("height") or 1024)
    steps = int(params.get("steps") or 4)
    ref_image_size = str(params.get("ref_image_size") or "match")
    safe_w, safe_h = _base_safe_dimensions(width, height)

    if stage < 1 and (ref_image_size == "max" or (width * height) > (safe_w * safe_h)):
        return {
            "oom_downgrade_stage": 1,
            "width": safe_w,
            "height": safe_h,
            "steps": steps,
            "ref_image_size": "match",
            "max_ref_slice_seconds": 5.0,
            "strip_motion_references": False,
            "reason": "oom_stage1_drop_resolution_and_max_ref_image",
        }

    if stage < 2 and steps > 4:
        return {
            "oom_downgrade_stage": 2,
            "width": safe_w,
            "height": safe_h,
            "steps": 4,
            "ref_image_size": "match",
            "max_ref_slice_seconds": 5.0,
            "strip_motion_references": False,
            "reason": "oom_stage2_drop_to_fast4_and_tight_slice",
        }

    if stage < 3 and params.get("has_motion_references", True):
        return {
            "oom_downgrade_stage": 3,
            "width": safe_w,
            "height": safe_h,
            "steps": 4,
            "ref_image_size": "match",
            "max_ref_slice_seconds": 0.0,
            "strip_motion_references": True,
            "reason": "oom_stage3_strip_motion_reference_video",
        }

    return None


# ---------------------------------------------------------------------------
# 3. Deterministic Zero-GPU High-Risk Shot Classifier (Same-Engine Routing)
# ---------------------------------------------------------------------------

_HIGH_RISK_INTERACTION_RE = re.compile(
    r"(?:手指|手握|双手|右手|左手|握持|握住|拿取|拿起|捏|挤压|按压|倾倒|倒入|倒出|倒冰|倒咖啡|吸饮|吸吮|含住|佩戴|戴上|涂抹|拧开|插拔|开合|特写|极近景|微观)",
    re.IGNORECASE,
)
_HIGH_RISK_MATERIAL_RE = re.compile(
    r"(?:透明|玻璃|高硼硅|空心|液柱|液体|水流|冰块|冰粒|碎冰|折射|镜面|精密|镂空|半透明)",
    re.IGNORECASE,
)
_GLOBAL_SPEC_SPLIT_RE = re.compile(r"(?:全局一致设定[：:]|01\s*整体设定)")


def classify_shot_risk(
    *,
    visual_prompt: str = "",
    action: str = "",
    scene_title: str = "",
    camera_move: str = "",
    has_product: bool = True,
    base_width: int = 576,
    base_height: int = 1024,
) -> dict[str, Any]:
    """Classify a shot into 'high' vs 'standard' distortion/clipping risk without GPU cost.

    IMPORTANT: Keep `recommended_ref_image_size="match"` even for high-risk shots.
    Using `"max"` in MiniMax H3 disables reference downscaling up to 2048px short edge,
    which floods 3D attention with ~20x product-image tokens vs the 576x1024 canvas and
    causes oversized floating product stickers / duplicated geometry. High-risk shots
    upgrade sampling to 20-step (no 4-step LoRA blur) while keeping `"match"` scale.
    """
    local_visual = _GLOBAL_SPEC_SPLIT_RE.split(visual_prompt or "", maxsplit=1)[0]
    local_action = _GLOBAL_SPEC_SPLIT_RE.split(action or "", maxsplit=1)[0]
    combined = "\n".join(filter(None, [scene_title, local_visual, local_action, camera_move]))
    reasons: list[str] = []
    if _HIGH_RISK_INTERACTION_RE.search(combined):
        reasons.append("tight_hand_object_interaction")
    if _HIGH_RISK_MATERIAL_RE.search(combined):
        reasons.append("complex_transparent_or_fine_material")

    is_high = bool(has_product and reasons)
    if base_width > base_height:
        hi_w, hi_h = 1024, 576
    elif base_width == base_height:
        hi_w, hi_h = 1024, 1024
    else:
        hi_w, hi_h = 576, 1024

    return {
        "tier": "high" if is_high else "standard",
        "reasons": reasons,
        "recommended_steps": 20 if is_high else 4,
        "recommended_ref_image_size": "match",
        "recommended_width": hi_w if is_high else base_width,
        "recommended_height": hi_h if is_high else base_height,
    }


# ---------------------------------------------------------------------------
# 4. Phase-Aware Watchdog & Circuit Breaker (for optional enhancements e.g. Klein)
# ---------------------------------------------------------------------------

@dataclass
class PhaseWatchdog:
    """Two-phase liveness detector replacing brittle fixed wall-clock timeouts.

    - Phase A (Queue/Load grace): Allows cold-start model loading up to `load_grace_seconds`
      as long as the job enters ComfyUI queue within `queue_entry_timeout_seconds`.
    - Phase B (Active execution stall): Once sampling/execution starts, triggers ONLY if
      no progress step/node update arrives for `progress_stall_seconds`.
    """

    queue_entry_timeout_seconds: float = 20.0
    load_grace_seconds: float = 180.0
    progress_stall_seconds: float = 45.0
    started_at: float = field(default_factory=time.monotonic)
    entered_queue_at: float | None = None
    execution_started_at: float | None = None
    last_progress_at: float | None = None
    last_progress_signature: Any = None

    def mark_queued(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if self.entered_queue_at is None:
            self.entered_queue_at = ts

    def mark_progress(self, signature: Any, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if self.entered_queue_at is None:
            self.entered_queue_at = ts
        if self.execution_started_at is None:
            self.execution_started_at = ts
        if signature != self.last_progress_signature or self.last_progress_at is None:
            self.last_progress_signature = signature
            self.last_progress_at = ts

    def check_timeout(self, *, service_healthy: bool = True, now: float | None = None) -> tuple[bool, str | None]:
        ts = time.monotonic() if now is None else now
        if not service_healthy and (ts - self.started_at) >= self.queue_entry_timeout_seconds:
            return True, "service_unhealthy_timeout"
        if self.entered_queue_at is None:
            if (ts - self.started_at) >= self.queue_entry_timeout_seconds:
                return True, "queue_entry_timeout"
            return False, None
        if self.execution_started_at is None:
            if (ts - self.entered_queue_at) >= self.load_grace_seconds:
                return True, "model_load_grace_timeout"
            return False, None
        last_beat = self.last_progress_at if self.last_progress_at is not None else self.execution_started_at
        if (ts - last_beat) >= self.progress_stall_seconds:
            return True, "execution_progress_stall_timeout"
        return False, None


@dataclass
class CircuitBreaker:
    """Batch-level circuit breaker for optional enhancement stages (e.g. Klein keyframe)."""

    failure_threshold: int = 2
    cooldown_seconds: float = 1800.0
    consecutive_failures: int = 0
    opened_at: float | None = None

    def allow(self, now: float | None = None) -> bool:
        if self.opened_at is None:
            return True
        ts = time.monotonic() if now is None else now
        if (ts - self.opened_at) >= self.cooldown_seconds:
            self.opened_at = None
            self.consecutive_failures = 0
            return True
        return False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self, now: float | None = None) -> bool:
        """Record failure; return True if circuit is now open."""
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.opened_at = time.monotonic() if now is None else now
            return True
        return False


# ---------------------------------------------------------------------------
# 5. Weighted Fair Scheduler with Starvation Cap (WRR 4:1 + Max-Age Aging)
# ---------------------------------------------------------------------------

def pick_next_weighted_slot(
    *,
    normal_items: Sequence[Any],
    repair_items: Sequence[Any],
    normal_streak: int,
    now: datetime | None = None,
    normal_weight: int = 4,
    max_repair_wait_seconds: float = 3600.0,
) -> tuple[str | None, Any | None, int]:
    """Select the next queue slot between Normal and Repair queues without starving Repair.

    Rules:
    1. Aging promotion: if the oldest repair item has waited >= `max_repair_wait_seconds`,
       promote it immediately (resets `normal_streak` to 0).
    2. WRR 4:1: if repair items exist and (`normal_streak >= normal_weight` or no normal items),
       run the oldest repair item (resets `normal_streak` to 0).
    3. Otherwise run the next normal item (increments `normal_streak`).
    """
    current_time = now or datetime.now(timezone.utc)
    if repair_items:
        oldest_repair = repair_items[0]
        created = getattr(oldest_repair, "created_at", None)
        if created is None and isinstance(oldest_repair, dict):
            created = oldest_repair.get("created_at")
        if isinstance(created, datetime):
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            waited = (current_time - created).total_seconds()
            if waited >= max_repair_wait_seconds:
                return "repair", oldest_repair, 0
        if not normal_items or normal_streak >= max(1, normal_weight):
            return "repair", oldest_repair, 0
    if normal_items:
        return "normal", normal_items[0], normal_streak + 1
    return None, None, 0


# ---------------------------------------------------------------------------
# 6. Multi-Shot Global Schedule & Boilerplate Prompt Sanitizer
# ---------------------------------------------------------------------------

_GLOBAL_NOISE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:0?[1-4]\s*(?:整体设定|锁定层|替换层|逐镜头提示词|全片约束))"
    r"|(?:[1-9]\.\s*(?:原视频基础参数|原视频复刻要求|复刻原则|人物替换|产品与道具替换|场景与光线替换|摄影机机位适配))"
    r"|(?:镜头总数量|视频画幅及分辨率|镜头切换时间点|原视频整体节奏|复刻原则|原视频是唯一的镜头与动作参考依据|原视频为唯一|一切构图与动作节点|视频（)"
    r"|(?:-\s*(?:分镜顺序保持一致|景别保持一致|摄影机机位高度保持一致|运镜轨迹保持一致|人物动作保持一致|动作因果关系保持一致|音效节奏保持一致|不增加、不删减、不重新设计镜头))"
    r"|(?:\d{2}:\d{2}\s*[-–—]\s*\d{2}:\d{2}\s*/)"
    r")",
    re.IGNORECASE,
)
_INLINE_TIMELINE_LIST_RE = re.compile(
    r"镜头切换时间点[：:].*?(?:\n|$)",
    re.IGNORECASE,
)
_SHOT_SCOPE_TAG_RE = re.compile(
    r"[（(]\s*镜头\s*(\d+)(?:\s*[-–—~至]\s*(\d+))?\s*[）)]"
)
_PACKAGING_PROP_RE = re.compile(r"(?:包装|收纳盒|翻盖盒|礼盒|黑盒|纸盒|海绵槽|EVA海绵|开箱)", re.IGNORECASE)
_SHOT_MENTIONS_BOX_RE = re.compile(r"(?:盒|箱|包装|海绵|开箱)", re.IGNORECASE)
_REMOTE_CLAUSE_RE = re.compile(r"配套[^。；;\n]*?遥控器[^。；;\n]*")
_REF_IMAGE_CALLOUT_RE = re.compile(r"严格(?:按照|遵循)参考图[\d、,，\s及原片]*[—\-–：:]*")


def strip_global_schedule_noise(text: str, *, max_chars: int = 900) -> str:
    """Remove multi-shot schedule tables and meta-layer boilerplate from global context."""
    raw = (text or "").strip()
    if not raw:
        return ""
    raw = _INLINE_TIMELINE_LIST_RE.sub("", raw)
    kept: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _GLOBAL_NOISE_LINE_RE.match(stripped):
            continue
        if len(re.findall(r"\b\d{1,2}:\d{2}\s*[-–—]\s*\d{1,2}:\d{2}\b", stripped)) >= 2:
            continue
        if len(re.findall(r"镜头\s*\d+", stripped)) >= 2:
            continue
        kept.append(stripped)
    result = "\n".join(kept).strip()
    if max_chars > 0 and len(result) > max_chars:
        result = result[:max_chars].rsplit("\n", 1)[0].strip() or result[:max_chars].strip()
    return result


_NO_PRODUCT_OR_BLACKOUT_RE = re.compile(
    r"(?:无产品出镜|无产品展示|纯黑定格|全黑定格|纯黑收尾|全黑收尾|纯黑画幅|全黑画幅|黑屏收尾|黑底收尾|极简纯黑)",
    re.IGNORECASE,
)


def is_no_product_or_blackout_shot(text: str) -> bool:
    """Return True when a shot explicitly specifies a blackout / no-product outro."""
    return bool(_NO_PRODUCT_OR_BLACKOUT_RE.search(text or ""))


def filter_global_context_for_shot(global_context: str, *, shot_order: int, shot_text: str = "") -> str:
    """Filter global context to prevent cross-shot character/packaging/prop leakage.

    1. Lines tagged with a specific shot range like `(镜头1)` or `（镜头2-4）` are kept ONLY
       when `shot_order` falls within that range.
    2. Packaging/box prop clauses (`黑盒内嵌黑EVA海绵槽`, `包装及辅助道具`) are dropped unless
       `shot_text` actually mentions a box/packaging/unboxing, preventing boxes from appearing
       on bicycles or in outdoor riding shots.
    3. Remote-control clauses (`配套...遥控器`) are dropped unless `shot_text` mentions `遥控`.
    """
    if is_no_product_or_blackout_shot(shot_text):
        return ""
    raw = (global_context or "").strip()
    if not raw:
        return ""
    shot_has_box = bool(_SHOT_MENTIONS_BOX_RE.search(shot_text or ""))
    shot_has_remote = "遥控" in (shot_text or "")
    kept: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m_scope = _SHOT_SCOPE_TAG_RE.search(stripped)
        if m_scope:
            start_s = int(m_scope.group(1))
            end_s = int(m_scope.group(2) or start_s)
            if not (start_s <= shot_order <= end_s):
                continue
        cleaned = _REF_IMAGE_CALLOUT_RE.sub("", stripped).strip()
        if not shot_has_remote and _REMOTE_CLAUSE_RE.search(cleaned):
            cleaned = _REMOTE_CLAUSE_RE.sub("", cleaned).strip(" ；;，,")
        if not shot_has_box and _PACKAGING_PROP_RE.search(cleaned):
            # Split by semicolon to keep non-packaging props (e.g. bicycle) while dropping box clauses
            prefix_match = re.match(r"^([^：:]+[：:])\s*(.*)$", cleaned)
            prefix = prefix_match.group(1) if prefix_match else ""
            body = prefix_match.group(2) if prefix_match else cleaned
            kept_clauses = [c.strip() for c in re.split(r"[；;]+", body) if c.strip() and not _PACKAGING_PROP_RE.search(c)]
            if not kept_clauses:
                continue
            cleaned = f"{prefix}{'；'.join(kept_clauses)}" if prefix and not _PACKAGING_PROP_RE.search(prefix) else "；".join(kept_clauses)
        if cleaned:
            kept.append(cleaned)
    return "\n".join(kept).strip()
