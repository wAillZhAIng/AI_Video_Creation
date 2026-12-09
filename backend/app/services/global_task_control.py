"""Supreme-authority global task pause/resume control across all background workers and task tables."""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import models as m

logger = logging.getLogger(__name__)

_STATE_LOCK = threading.RLock()
_CACHE: dict[str, tuple[float, bool]] = {}

PAUSE_MARKER_MESSAGE = "已被最高权限一键暂停"

STUDIO_TERMINAL = {"completed", "failed", "cancelled"}
PRODUCTION_TERMINAL = {"completed", "failed", "cancelled"}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state_file(settings) -> Path:
    media_root = Path(getattr(settings, "media_root", "data/media"))
    return media_root.parent / "global_task_control.json"


def _default_state() -> dict[str, Any]:
    return {
        "paused": False,
        "paused_at": None,
        "resumed_at": None,
        "reason": None,
        "last_action": None,
        "last_summary": {},
        "paused_snapshot": {},
    }


def _read_state(settings) -> dict[str, Any]:
    path = _state_file(settings)
    with _STATE_LOCK:
        if not path.is_file():
            return _default_state()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return _default_state()
            state = _default_state()
            state.update(raw)
            if not isinstance(state.get("paused_snapshot"), dict):
                state["paused_snapshot"] = {}
            if not isinstance(state.get("last_summary"), dict):
                state["last_summary"] = {}
            return state
        except (OSError, ValueError):
            return _default_state()


def _write_state(settings, state: dict[str, Any]) -> None:
    path = _state_file(settings)
    with _STATE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        _CACHE[str(path)] = (mtime, bool(state.get("paused")))


def is_globally_paused(settings) -> bool:
    """Fast mtime-cached check used by every background worker loop."""
    if settings is None:
        return False
    path = _state_file(settings)
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        _CACHE.pop(key, None)
        return False
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    state = _read_state(settings)
    paused = bool(state.get("paused"))
    _CACHE[key] = (mtime, paused)
    return paused


def release_global_pause_gate_only(settings, *, reason: str = "new_task_enqueued") -> bool:
    """Lift only the master worker gate so newly enqueued tasks run immediately while previously paused tasks stay paused."""
    if settings is None or not is_globally_paused(settings):
        return False
    state = _read_state(settings)
    if not state.get("paused"):
        return False
    state["paused"] = False
    state["reason"] = None
    state["last_action"] = reason
    # Intentionally preserve paused_snapshot so previously paused batches remain paused until explicit resume-all.
    _write_state(settings, state)
    return True


def _feishu_models() -> dict[str, Any]:
    names = (
        "FeishuGenerationBatch",
        "FeishuGenerationQueueItem",
        "FeishuRepairItem",
        "FeishuSyncJob",
    )
    found: dict[str, Any] = {}
    for name in names:
        cls = getattr(m, name, None)
        if cls is not None:
            found[name] = cls
    return found


def _cancelled_feishu_studio_run_ids(session: Session) -> set[str]:
    """Identify StudioRuns belonging strictly to cancelled Feishu queue/repair items so resume-all never revives cancelled batches."""
    feishu = _feishu_models()
    cancelled_ids: set[str] = set()
    active_ids: set[str] = set()
    for key in ("FeishuGenerationQueueItem", "FeishuRepairItem"):
        cls = feishu.get(key)
        if cls is None:
            continue
        for run_id, st in session.execute(select(cls.studio_run_id, cls.status).where(cls.studio_run_id.is_not(None))):
            if not run_id:
                continue
            if st == "cancelled":
                cancelled_ids.add(str(run_id))
            else:
                active_ids.add(str(run_id))
    return cancelled_ids - active_ids


async def _interrupt_and_clear_comfyui(settings) -> dict[str, Any]:
    if getattr(settings, "h3_demo_mode", False):
        return {"attempted": False, "interrupted": False, "cleared": False, "reason": "demo_mode"}
    base = str(getattr(settings, "comfyui_base_url", "") or "").rstrip("/")
    if not base:
        return {"attempted": False, "interrupted": False, "cleared": False, "reason": "no_comfyui_url"}
    cleared = False
    interrupted = False
    error = None
    try:
        async with httpx.AsyncClient(timeout=4.0, trust_env=False) as client:
            try:
                resp_clear = await client.post(f"{base}/queue", json={"clear": True})
                cleared = resp_clear.status_code < 400
            except httpx.HTTPError as exc:
                error = f"clear:{type(exc).__name__}"
            try:
                resp_int = await client.post(f"{base}/interrupt", json={})
                interrupted = resp_int.status_code < 400
            except httpx.HTTPError as exc:
                error = f"{error};interrupt:{type(exc).__name__}" if error else f"interrupt:{type(exc).__name__}"
    except Exception as exc:
        error = type(exc).__name__
    return {
        "attempted": True,
        "interrupted": interrupted,
        "cleared": cleared,
        "error": error,
    }


def _bucket_counts(statuses: list[str], *, active_set: set[str], queued_set: set[str], paused_set: set[str], exc_set: set[str]) -> dict[str, int]:
    return {
        "active": sum(1 for s in statuses if s in active_set),
        "queued": sum(1 for s in statuses if s in queued_set),
        "paused": sum(1 for s in statuses if s in paused_set),
        "exceptions": sum(1 for s in statuses if s in exc_set),
    }


def collect_task_counts(session: Session) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}

    cancelled_feishu_runs = _cancelled_feishu_studio_run_ids(session)
    studio_statuses = [
        st for rid, st in session.execute(select(m.StudioRun.id, m.StudioRun.status))
        if rid not in cancelled_feishu_runs
    ]
    by_category["studio_runs"] = _bucket_counts(
        studio_statuses,
        active_set={"running", "rendering", "retrying"},
        queued_set={"queued", "waiting_review"},
        paused_set={"paused"},
        exc_set={"exceptions", "completed_with_errors"},
    )

    gen_statuses = list(session.scalars(select(m.GenerationJob.status)))
    by_category["generation_jobs"] = _bucket_counts(
        gen_statuses,
        active_set={"running", "submitting"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set={"unknown"},
    )

    qr_statuses = list(session.scalars(select(m.QualityRender.status)))
    by_category["quality_renders"] = _bucket_counts(
        qr_statuses,
        active_set={"running"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set={"unknown"},
    )

    ar_statuses = list(session.scalars(select(m.AssemblyRender.status)))
    by_category["assembly_renders"] = _bucket_counts(
        ar_statuses,
        active_set={"running", "cancelling"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set=set(),
    )

    fc_statuses = list(session.scalars(select(m.FinalComposition.status)))
    by_category["final_compositions"] = _bucket_counts(
        fc_statuses,
        active_set={"running"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set=set(),
    )

    pr_statuses = list(session.scalars(select(m.ProductionRun.status)))
    by_category["production_runs"] = _bucket_counts(
        pr_statuses,
        active_set={"running"},
        queued_set={"queued", "waiting_review", "waiting_service_verification"},
        paused_set={"paused"},
        exc_set=set(),
    )

    pv_statuses = list(session.scalars(select(m.ProductionVisual.status)))
    by_category["production_visuals"] = _bucket_counts(
        pv_statuses,
        active_set={"running", "submitting"},
        queued_set={"queued"},
        paused_set={"paused", "studio_paused"},
        exc_set={"unknown"},
    )

    cb_rows = list(session.execute(select(m.CharacterBatch.status, m.CharacterBatch.paused)))
    by_category["character_batches"] = {
        "active": sum(1 for st, pz in cb_rows if not pz and st == "running"),
        "queued": sum(1 for st, pz in cb_rows if not pz and st == "queued"),
        "paused": sum(1 for st, pz in cb_rows if (pz or st == "paused") and st not in {"completed", "failed", "cancelled"}),
        "exceptions": 0,
    }

    cg_statuses = list(session.scalars(select(m.CharacterGenerationJob.status)))
    by_category["character_generation_jobs"] = _bucket_counts(
        cg_statuses,
        active_set={"submitting", "submitted", "running", "cancelling"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set={"unknown"},
    )

    mp_statuses = list(session.scalars(select(m.MediaProcessTask.status)))
    by_category["media_process_tasks"] = _bucket_counts(
        mp_statuses,
        active_set={"running"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set={"unknown"},
    )

    sp_statuses = list(session.scalars(select(m.ScreenplayGenerationJob.status)))
    by_category["screenplay_generation_jobs"] = _bucket_counts(
        sp_statuses,
        active_set={"running"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set={"unknown"},
    )

    va_statuses = list(session.scalars(select(m.VideoAnalysis.status)))
    by_category["video_analyses"] = _bucket_counts(
        va_statuses,
        active_set={"running"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set={"unknown"},
    )

    me_statuses = list(session.scalars(select(m.ModelExperiment.status)))
    by_category["model_experiments"] = _bucket_counts(
        me_statuses,
        active_set={"running"},
        queued_set={"queued"},
        paused_set={"paused"},
        exc_set=set(),
    )

    feishu = _feishu_models()
    if "FeishuGenerationBatch" in feishu:
        fb_statuses = list(session.scalars(select(feishu["FeishuGenerationBatch"].status)))
        by_category["feishu_batches"] = _bucket_counts(
            fb_statuses,
            active_set={"running", "downloading"},
            queued_set={"queued", "ready_for_download"},
            paused_set={"paused"},
            exc_set=set(),
        )
    if "FeishuGenerationQueueItem" in feishu:
        fi_statuses = list(session.scalars(select(feishu["FeishuGenerationQueueItem"].status)))
        by_category["feishu_queue_items"] = _bucket_counts(
            fi_statuses,
            active_set={"running", "preparing"},
            queued_set={"queued"},
            paused_set={"paused"},
            exc_set=set(),
        )
    if "FeishuRepairItem" in feishu:
        fr_statuses = list(session.scalars(select(feishu["FeishuRepairItem"].status)))
        by_category["feishu_repair_items"] = _bucket_counts(
            fr_statuses,
            active_set={"running"},
            queued_set={"queued"},
            paused_set={"paused"},
            exc_set=set(),
        )

    totals = {
        "active": sum(c["active"] for c in by_category.values()),
        "queued": sum(c["queued"] for c in by_category.values()),
        "paused": sum(c["paused"] for c in by_category.values()),
        "exceptions": sum(c["exceptions"] for c in by_category.values()),
    }
    totals["total_controllable"] = totals["active"] + totals["queued"] + totals["paused"] + totals["exceptions"]
    totals["by_category"] = by_category
    return totals


def get_global_task_control_status(session: Session, settings) -> dict[str, Any]:
    state = _read_state(settings)
    counts = collect_task_counts(session)
    return {
        "paused": bool(state.get("paused")),
        "paused_at": state.get("paused_at"),
        "resumed_at": state.get("resumed_at"),
        "reason": state.get("reason"),
        "last_action": state.get("last_action"),
        "last_summary": state.get("last_summary") or {},
        "counts": counts,
    }


def _merge_snapshot(snapshot: dict[str, dict[str, Any]], bucket: str, item_id: str, entry: Any) -> None:
    store = snapshot.setdefault(bucket, {})
    if item_id not in store:
        store[item_id] = entry


async def pause_all_tasks(session: Session, settings, *, reason: str | None = None) -> dict[str, Any]:
    """Supreme-authority global pause: locks all workers, interrupts ComfyUI, and suspends all active/queued tasks."""
    now_iso = _utcnow_iso()
    state = _read_state(settings)
    snapshot: dict[str, dict[str, Any]] = copy.deepcopy(state.get("paused_snapshot") or {})

    # 1. Immediately engage master worker gate so no worker dispatches new work while we suspend rows.
    state["paused"] = True
    state["paused_at"] = state.get("paused_at") or now_iso
    state["reason"] = (reason or PAUSE_MARKER_MESSAGE)[:200]
    state["last_action"] = "pause_all"
    _write_state(settings, state)

    # 2. Interrupt & clear ComfyUI GPU queue immediately.
    comfy_result = await _interrupt_and_clear_comfyui(settings)
    comfy_interrupted = bool(comfy_result.get("interrupted") or comfy_result.get("cleared"))

    affected: dict[str, int] = {}

    def _bump(key: str, n: int = 1) -> None:
        if n:
            affected[key] = affected.get(key, 0) + n

    # 3. Suspend every non-terminal task across all tables, preserving exact pre-pause status in snapshot.
    for run in session.scalars(
        select(m.StudioRun).where(m.StudioRun.status.not_in(list(STUDIO_TERMINAL | {"paused"})))
    ):
        _merge_snapshot(snapshot, "studio_runs", run.id, {"prev_status": run.status})
        run.status = "paused"
        for node in (run.nodes_json or []):
            if node.get("kind") == "character" and node.get("child_id"):
                batch = session.get(m.CharacterBatch, node["child_id"])
                if batch and not batch.paused:
                    _merge_snapshot(snapshot, "character_batches", batch.id, {"prev_status": batch.status, "prev_paused": False})
                    batch.paused = True
            if node.get("kind") in {"scene", "keyframe"} and node.get("child_id"):
                vis = session.get(m.ProductionVisual, node["child_id"])
                if vis and vis.status == "queued":
                    _merge_snapshot(snapshot, "production_visuals", vis.id, {"prev_status": vis.status})
                    vis.status = "studio_paused"
        _bump("studio_runs")

    for job in session.scalars(
        select(m.GenerationJob).where(m.GenerationJob.status.in_(["queued", "submitting", "running", "unknown"]))
    ):
        _merge_snapshot(
            snapshot,
            "generation_jobs",
            job.id,
            {
                "prev_status": job.status,
                "provider": job.provider,
                "had_provider_job_id": bool(job.provider_job_id),
                "comfy_interrupted": bool(job.provider == "comfyui_h3" and (comfy_interrupted or job.status in {"running", "submitting"})),
            },
        )
        job.status = "paused"
        if not job.error_message:
            job.error_message = PAUSE_MARKER_MESSAGE
        _bump("generation_jobs")

    simple_tables = [
        ("quality_renders", m.QualityRender, ["queued", "running", "unknown"]),
        ("assembly_renders", m.AssemblyRender, ["queued", "running", "cancelling"]),
        ("final_compositions", m.FinalComposition, ["queued", "running"]),
        ("production_visuals", m.ProductionVisual, ["queued", "running", "submitting"]),
        ("character_generation_jobs", m.CharacterGenerationJob, ["queued", "submitting", "submitted", "running", "cancelling"]),
        ("media_process_tasks", m.MediaProcessTask, ["queued", "running", "unknown"]),
        ("screenplay_generation_jobs", m.ScreenplayGenerationJob, ["queued", "running", "unknown"]),
        ("video_analyses", m.VideoAnalysis, ["queued", "running", "unknown"]),
        ("model_experiments", m.ModelExperiment, ["queued", "running"]),
    ]
    for bucket, model_cls, statuses in simple_tables:
        for row in session.scalars(select(model_cls).where(model_cls.status.in_(statuses))):
            _merge_snapshot(snapshot, bucket, row.id, {"prev_status": row.status})
            row.status = "paused"
            _bump(bucket)

    for pr in session.scalars(
        select(m.ProductionRun).where(m.ProductionRun.status.not_in(list(PRODUCTION_TERMINAL | {"paused"})))
    ):
        _merge_snapshot(snapshot, "production_runs", pr.id, {"prev_status": pr.status})
        pr.status = "paused"
        _bump("production_runs")

    for cb in session.scalars(
        select(m.CharacterBatch).where(m.CharacterBatch.status.not_in(["completed", "failed", "cancelled"]))
    ):
        if not cb.paused or cb.status != "paused":
            _merge_snapshot(snapshot, "character_batches", cb.id, {"prev_status": cb.status, "prev_paused": bool(cb.paused)})
            cb.paused = True
            cb.status = "paused"
            _bump("character_batches")

    feishu = _feishu_models()
    if "FeishuGenerationBatch" in feishu:
        FB = feishu["FeishuGenerationBatch"]
        for row in session.scalars(select(FB).where(FB.status.in_(["queued", "running", "ready_for_download", "downloading"]))):
            _merge_snapshot(snapshot, "feishu_batches", row.id, {"prev_status": row.status})
            row.status = "paused"
            _bump("feishu_batches")
    if "FeishuGenerationQueueItem" in feishu:
        FI = feishu["FeishuGenerationQueueItem"]
        for row in session.scalars(select(FI).where(FI.status.in_(["queued", "preparing", "running"]))):
            _merge_snapshot(snapshot, "feishu_queue_items", row.id, {"prev_status": row.status})
            row.status = "paused"
            _bump("feishu_queue_items")
    if "FeishuRepairItem" in feishu:
        FR = feishu["FeishuRepairItem"]
        for row in session.scalars(select(FR).where(FR.status.in_(["queued", "running"]))):
            _merge_snapshot(snapshot, "feishu_repair_items", row.id, {"prev_status": row.status})
            row.status = "paused"
            _bump("feishu_repair_items")
    # Note: Local Feishu script sync (FeishuSyncJob) runs on the user's PC and does not use cloud GPU,
    # so global pause intentionally leaves FeishuSyncJob unblocked.

    total_affected = sum(affected.values())
    summary = {
        "action": "pause_all",
        "at": now_iso,
        "total_affected": total_affected,
        "affected_counts": affected,
        "comfyui": comfy_result,
    }
    session.add(
        m.AuditEvent(
            object_type="system",
            object_id="global_task_control",
            action="global_pause_all",
            details_json=summary,
        )
    )
    session.commit()

    state["paused_snapshot"] = snapshot
    state["last_summary"] = summary
    _write_state(settings, state)

    result = get_global_task_control_status(session, settings)
    result.update(summary)
    return result


async def resume_all_tasks(
    session: Session,
    settings,
    *,
    include_failed: bool = False,
) -> dict[str, Any]:
    """Supreme-authority global start/resume: restores snapshotted tasks, resumes all paused/exception tasks, and unlocks all workers."""
    now_iso = _utcnow_iso()
    state = _read_state(settings)
    snapshot: dict[str, dict[str, Any]] = copy.deepcopy(state.get("paused_snapshot") or {})

    affected: dict[str, int] = {}

    def _bump(key: str, n: int = 1) -> None:
        if n:
            affected[key] = affected.get(key, 0) + n

    gen_snap = snapshot.get("generation_jobs") or {}
    studio_snap = snapshot.get("studio_runs") or {}
    replaced_gen_job_ids: set[str] = set()
    resumed_studio_run_ids: set[str] = set()

    # 1. Resume StudioRuns (both snapshotted and any individually paused / exception runs).
    studio_target_statuses = {"paused", "exceptions"}
    if include_failed:
        studio_target_statuses |= {"failed", "completed_with_errors"}
    target_studio_ids = set(studio_snap.keys())
    candidate_runs = list(
        session.scalars(
            select(m.StudioRun).where(
                (m.StudioRun.status.in_(list(studio_target_statuses))) | (m.StudioRun.id.in_(list(target_studio_ids)))
            )
        )
    )
    cancelled_feishu_runs = _cancelled_feishu_studio_run_ids(session)
    for run in candidate_runs:
        if run.id in cancelled_feishu_runs and run.id not in target_studio_ids:
            continue
        if run.status in {"completed", "cancelled"}:
            continue
        if run.status in {"failed", "completed_with_errors"} and not include_failed and run.id not in target_studio_ids:
            continue
        snap_info = studio_snap.get(run.id) or {}
        prev_status = str(snap_info.get("prev_status") or "")
        was_exception = run.status in {"exceptions", "failed", "completed_with_errors"} or prev_status in {"exceptions", "completed_with_errors"}
        nodes = copy.deepcopy(run.nodes_json or [])
        nodes_mutated = False

        for node in nodes:
            child_id = node.get("child_id")
            n_status = node.get("status")
            if node.get("kind") == "video" and child_id:
                gjob = session.get(m.GenerationJob, child_id)
                g_info = gen_snap.get(child_id) or {}
                if gjob and gjob.status in {"paused", "failed"} and gjob.provider == "comfyui_h3" and (
                    g_info.get("comfy_interrupted") or n_status in {"running", "dispatching", "retrying"}
                ):
                    gjob.status = "cancelled"
                    gjob.error_message = "最高权限暂停已中断旧推理，恢复时已自动重新派发"
                    replaced_gen_job_ids.add(gjob.id)
                    node.pop("native_dispatch_wait", None)
                    node.pop("retry_after", None)
                    node.update(status="pending", child_id=None, error=None, code=None)
                    nodes_mutated = True
            if was_exception and n_status in {"exception", "failed"}:
                node.pop("native_dispatch_wait", None)
                node.pop("retry_after", None)
                node.update(status="pending", child_id=None, error=None, code=None)
                nodes_mutated = True
            if node.get("kind") == "character" and child_id:
                batch = session.get(m.CharacterBatch, child_id)
                if batch and batch.paused:
                    batch.paused = False
            if node.get("kind") in {"scene", "keyframe"} and child_id:
                vis = session.get(m.ProductionVisual, child_id)
                if vis and vis.status in {"paused", "studio_paused"}:
                    vis.status = "queued"

        if nodes_mutated:
            run.nodes_json = nodes
        if prev_status == "rendering" and (run.result_json or {}).get("render_id"):
            run.status = "rendering"
        else:
            run.status = "queued"
        run.error_message = None
        resumed_studio_run_ids.add(run.id)
        _bump("studio_runs")

    # 2. Resume remaining GenerationJobs not already cleanly re-dispatched via StudioRun.
    for job in session.scalars(select(m.GenerationJob).where(m.GenerationJob.status == "paused")):
        if job.id in replaced_gen_job_ids:
            continue
        info = gen_snap.get(job.id) or {}
        prev = str(info.get("prev_status") or "queued")
        job.status = prev if prev in {"queued", "running"} else "queued"
        if job.error_message == PAUSE_MARKER_MESSAGE:
            job.error_message = None
        _bump("generation_jobs")

    # 3. Resume all paused renders / analyses / screenplay / media / visual / lab tasks.
    simple_resume_tables = [
        ("quality_renders", m.QualityRender, ["paused"], "queued"),
        ("assembly_renders", m.AssemblyRender, ["paused"], "queued"),
        ("final_compositions", m.FinalComposition, ["paused"], "queued"),
        ("production_visuals", m.ProductionVisual, ["paused", "studio_paused"], "queued"),
        ("media_process_tasks", m.MediaProcessTask, ["paused"], "queued"),
        ("screenplay_generation_jobs", m.ScreenplayGenerationJob, ["paused"], "queued"),
        ("video_analyses", m.VideoAnalysis, ["paused"], "queued"),
        ("model_experiments", m.ModelExperiment, ["paused"], "queued"),
    ]
    for bucket, model_cls, paused_statuses, target_status in simple_resume_tables:
        for row in session.scalars(select(model_cls).where(model_cls.status.in_(paused_statuses))):
            row.status = target_status
            _bump(bucket)

    pr_snap = snapshot.get("production_runs") or {}
    for pr in session.scalars(select(m.ProductionRun).where(m.ProductionRun.status == "paused")):
        prev = str((pr_snap.get(pr.id) or {}).get("prev_status") or "queued")
        pr.status = prev if prev not in PRODUCTION_TERMINAL | {"paused"} else "queued"
        _bump("production_runs")

    cb_snap = snapshot.get("character_batches") or {}
    for cb in session.scalars(
        select(m.CharacterBatch).where(m.CharacterBatch.status.not_in(["completed", "failed", "cancelled"]))
    ):
        if cb.paused or cb.status == "paused":
            prev = str((cb_snap.get(cb.id) or {}).get("prev_status") or "queued")
            cb.paused = False
            cb.status = prev if prev not in {"completed", "failed", "cancelled", "paused"} else "queued"
            _bump("character_batches")

    cg_snap = snapshot.get("character_generation_jobs") or {}
    for cg in session.scalars(select(m.CharacterGenerationJob).where(m.CharacterGenerationJob.status == "paused")):
        prev = str((cg_snap.get(cg.id) or {}).get("prev_status") or "queued")
        cg.status = prev if prev in {"queued", "submitted", "running"} else "queued"
        _bump("character_generation_jobs")

    # 4. Resume Feishu batches, queue items, repair items, and sync jobs (video_2).
    feishu = _feishu_models()
    batches_with_running_item: set[str] = set()
    if "FeishuGenerationQueueItem" in feishu:
        FI = feishu["FeishuGenerationQueueItem"]
        fi_snap = snapshot.get("feishu_queue_items") or {}
        for item in session.scalars(select(FI).where(FI.status == "paused")):
            prev = str((fi_snap.get(item.id) or {}).get("prev_status") or "queued")
            has_active_run = bool(item.studio_run_id and (
                item.studio_run_id in resumed_studio_run_ids
                or (session.get(m.StudioRun, item.studio_run_id) and session.get(m.StudioRun, item.studio_run_id).status not in STUDIO_TERMINAL | {"paused"})
            ))
            if prev == "running" and has_active_run:
                item.status = "running"
                batches_with_running_item.add(item.batch_id)
            else:
                item.status = "queued"
            _bump("feishu_queue_items")

    if "FeishuRepairItem" in feishu:
        FR = feishu["FeishuRepairItem"]
        fr_snap = snapshot.get("feishu_repair_items") or {}
        for rep in session.scalars(select(FR).where(FR.status == "paused")):
            prev = str((fr_snap.get(rep.id) or {}).get("prev_status") or "queued")
            has_active_run = bool(rep.studio_run_id and (
                rep.studio_run_id in resumed_studio_run_ids
                or (session.get(m.StudioRun, rep.studio_run_id) and session.get(m.StudioRun, rep.studio_run_id).status not in STUDIO_TERMINAL | {"paused"})
            ))
            rep.status = "running" if (prev == "running" and has_active_run) else "queued"
            _bump("feishu_repair_items")

    if "FeishuGenerationBatch" in feishu:
        FB = feishu["FeishuGenerationBatch"]
        fb_snap = snapshot.get("feishu_batches") or {}
        for batch in session.scalars(select(FB).where(FB.status == "paused")):
            prev = str((fb_snap.get(batch.id) or {}).get("prev_status") or "queued")
            if batch.id in batches_with_running_item or prev == "running":
                batch.status = "running"
            elif prev in {"ready_for_download", "downloading"}:
                batch.status = "ready_for_download"
            else:
                batch.status = "queued"
            _bump("feishu_batches")

    if "FeishuSyncJob" in feishu:
        FS = feishu["FeishuSyncJob"]
        for sj in session.scalars(select(FS).where(FS.status == "paused")):
            sj.status = "queued"
            _bump("feishu_sync_jobs")

    total_affected = sum(affected.values())
    summary = {
        "action": "resume_all",
        "at": now_iso,
        "total_affected": total_affected,
        "affected_counts": affected,
        "include_failed": bool(include_failed),
    }
    session.add(
        m.AuditEvent(
            object_type="system",
            object_id="global_task_control",
            action="global_resume_all",
            details_json=summary,
        )
    )
    session.commit()

    # 5. Release master worker gate AFTER DB restoration is cleanly committed.
    state["paused"] = False
    state["resumed_at"] = now_iso
    state["reason"] = None
    state["last_action"] = "resume_all"
    state["paused_snapshot"] = {}
    state["last_summary"] = summary
    _write_state(settings, state)

    result = get_global_task_control_status(session, settings)
    result.update(summary)
    return result
