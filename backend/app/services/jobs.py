from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.core.config import PROJECT_ROOT, Settings
from app.core.errors import AppError
from app.core.paths import media_relative, safe_media_path
from app.models import AIService, AuditEvent, GenerationJob, QualityCheck, VideoRevision, ManagedFile
from app.services.providers import ComfyUIH3Provider
from app.services.quality import inspect_media
from app.services.composition import process_composition

logger = logging.getLogger(__name__)
_wan_poll_after: dict[str, float] = {}
_COMFY_POLL_FAILURE_LIMIT = 3
_COMFY_POLL_FAILURE_GRACE_SECONDS = 60
_COMFY_OUTPUT_DOWNLOAD_TIMEOUT_SECONDS = 120

def _direct_h3_workflow_receipt(job: GenerationJob, result: dict) -> dict:
    """Persist reproducibility fields exposed by the native ComfyUI provider.

    This is intentionally a compact, provider-neutral receipt.  It does not
    parse provider graph internals or preserve executable compiler artifacts.
    """
    parameters = job.parameters_json if isinstance(job.parameters_json, dict) else {}
    manifest = parameters.get("reference_manifest")
    manifest = manifest if isinstance(manifest, dict) else {}
    receipt = {
        "provider": job.provider,
        "provider_job_id": result.get("provider_job_id"),
        "status": result.get("status"),
        "workflow_version": job.workflow_version,
        "workflow_sha256": parameters.get("actual_workflow_sha256"),
        "reference_manifest_sha256": manifest.get("sha256"),
        "reference_uploads": parameters.get("actual_reference_uploads", []),
        "reference_video_uploads": parameters.get("actual_motion_reference_uploads", []),
    }
    if parameters.get("workflow_template_sha256"):
        receipt["workflow_template_sha256"] = parameters["workflow_template_sha256"]
    return receipt


def video_outputs(history):
    found = []
    for output in history.get("outputs", {}).values():
        for values in output.values():
            if isinstance(values, list):
                found.extend(item for item in values if isinstance(item, dict) and str(item.get("filename", "")).lower().endswith(".mp4") and item.get("type") == "output")
    return found


def _comfy_poll_state_path(job_id):
    safe_job_id = re.sub(r"[^A-Za-z0-9_.-]", "_", job_id)
    return PROJECT_ROOT / "logs/jobs" / safe_job_id / "poll-failures.json"


def clear_comfy_poll_state(job_id, *, include_missing_status=True):
    logdir = _comfy_poll_state_path(job_id).parent
    filenames = ("poll-failures.json", "missing_status.json") if include_missing_status else ("poll-failures.json",)
    for filename in filenames:
        try:
            (logdir / filename).unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Could not clear ComfyUI poll state for %s (%s)", job_id, type(error).__name__)


def _record_comfy_poll_failure(job_id, error):
    now = time.time()
    path = _comfy_poll_state_path(job_id)
    try:
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        first_failure = state.get("first_failure_at", now)
        attempts = int(state.get("attempts", 0)) + 1
        if not isinstance(first_failure, (int, float)) or first_failure > now:
            first_failure = now
        error_code = error.code if isinstance(error, AppError) else type(error).__name__
        next_state = {
            "first_failure_at": first_failure,
            "last_failure_at": now,
            "attempts": attempts,
            "last_error_code": str(error_code)[:80],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(next_state), encoding="utf-8")
        temporary.replace(path)
    except (AttributeError, OSError, TypeError, ValueError):
        return _COMFY_POLL_FAILURE_LIMIT, True
    expired = now - first_failure >= _COMFY_POLL_FAILURE_GRACE_SECONDS
    return attempts, attempts >= _COMFY_POLL_FAILURE_LIMIT or expired


async def _download_comfy_output(base_url, output):
    from app.core.trusted_service_origins import local_service_client

    timeout_seconds = _COMFY_OUTPUT_DOWNLOAD_TIMEOUT_SECONDS
    timeout = httpx.Timeout(timeout_seconds, connect=min(10, timeout_seconds), pool=min(10, timeout_seconds))
    async with local_service_client([base_url], timeout=timeout) as client:
        response = await asyncio.wait_for(
            client.get(f"{base_url}/view", params=output),
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        return response.content


async def poll_job(settings, session_factory, job_id):
    with session_factory() as session:
        job = session.get(GenerationJob, job_id)
        if not job:
            return
        if (job.parameters_json.get('revision_postprocess') or {}).get('raw_video_id'):
            return  # local postprocessing owns this preserved raw; never redownload/reimport it
        provider_id = job.provider_job_id
        if not provider_id:
            return
        snapshot = job.parameters_json.get('service_snapshot')
        direct_h3 = job.provider == 'comfyui_h3'
        from app.services.video_services import existing_provider
        provider = existing_provider(session,settings,snapshot) if snapshot else ComfyUIH3Provider(settings)
    result = await provider.get_job(provider_id)
    logdir = PROJECT_ROOT / "logs/jobs" / job_id
    logdir.mkdir(parents=True, exist_ok=True)
    # Provider output URLs may contain bearer-like signed query parameters.
    # Keep them only in memory for immediate download, never persist in logs.
    safe_result={key:value for key,value in result.items() if key != 'output_url'}
    (logdir / "latest_status.json").write_text(json.dumps(safe_result, ensure_ascii=False, indent=2), encoding="utf-8")
    missing_file=logdir/'missing_status.json'
    if result['status']=='reconciling':
        since=json.loads(missing_file.read_text())['since'] if missing_file.exists() else time.time()
        missing_file.write_text(json.dumps({'since':since,'checked_at':time.time()}))
        if time.time()-since<30:
            return
        missing_file.unlink(missing_ok=True)
        if direct_h3:
            from app.services.resilience import fetch_comfy_boot_token, has_comfy_restarted
            recorded_token = (job.parameters_json or {}).get('comfy_boot_token')
            current_token = await fetch_comfy_boot_token(settings.comfyui_base_url)
            if has_comfy_restarted(recorded_token, current_token):
                result.update(
                    status='failed',
                    error_code='comfyui_restarted_retryable',
                    error='检测到 ComfyUI 已重启且原任务已清空（boot_token 变化），已安全转入自动重试',
                )
            else:
                result.update(status='unknown',error='连续 30 秒未在 ComfyUI 队列或历史中找到任务；原任务 ID 保留，可重新核查或人工确认')
        else:
            result.update(status='unknown',error='连续 30 秒未在 ComfyUI 队列或历史中找到任务；原任务 ID 保留，可重新核查或人工确认')
    elif missing_file.exists():
        missing_file.unlink()
    if direct_h3:
        (logdir / "workflow-result.json").write_text(
            json.dumps(_direct_h3_workflow_receipt(job, result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    data = None
    if result["status"] == "generated":
        if snapshot and snapshot['provider'] == 'video_api':
            data = await provider.download(result.get('output_url'))
        else:
            outputs = video_outputs(result["raw"])
            if len(outputs) != 1:
                raise AppError(502, "comfyui_mp4_missing", "ComfyUI 成功记录没有唯一真实 MP4", {"outputs": outputs})
            base_url=snapshot['base_url'] if snapshot else settings.comfyui_base_url
            data = await _download_comfy_output(base_url, outputs[0])
        if not data or (len(data) < 128 and not (snapshot and snapshot.get('provider')=='video_api')):
            raise AppError(502, "empty_video", "ComfyUI 返回的视频为空或不完整")
    with session_factory() as session:
        job = session.get(GenerationJob, job_id)
        if not job or job.provider_job_id != provider_id or job.status not in {'queued', 'running'}:
            return
        previous = job.status
        job.status = result["status"]
        job.log_path = str(logdir.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if result["status"] in {"queued", "running", "generated", "failed"}:
            job.error_code = None
            job.error_message = None
        if data is not None:
            job.status='running'  # local decode/mixing is still unfinished
            output_dir = safe_media_path(settings.media_root, job.parameters_json["output_relative_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            dest = output_dir / f"{job.id}.mp4"
            raw_data = data
            raw_dest = dest
            audio_events = job.parameters_json.get('screenplay_snapshot',{}).get('resolved_audio_events',[])
            is_cloud_video=bool(snapshot and snapshot.get('provider')=='video_api')
            raw_digest=hashlib.sha256(raw_data).digest()
            if is_cloud_video and audio_events:
                raw_dest = output_dir / f'{job.id}-provider-raw.mp4'
                if raw_dest.exists() and hashlib.sha256(raw_dest.read_bytes()).digest() != raw_digest:
                    raise AppError(409, 'output_already_exists', '已有云端原始文件不同，拒绝覆盖')
            if dest.exists() and hashlib.sha256(dest.read_bytes()).digest() != raw_digest:
                # A previous mixing step may have finished before its DB commit.
                # Only recover if the separately saved original matches the
                # provider download; never treat the existing file as trusted or
                # overwrite it. Rebuild into a fresh, exclusively-created path.
                if raw_dest == dest or not raw_dest.exists():
                    raise AppError(409, 'output_already_exists', '已有文件不同；拒绝覆盖历史视频')
                while True:
                    candidate = output_dir / f'{job.id}-recovered-{uuid.uuid4().hex}.mp4'
                    try:
                        with candidate.open('xb') as output:
                            output.write(raw_data)
                        dest = candidate
                        break
                    except FileExistsError:
                        continue
            elif not dest.exists():
                with dest.open('xb') as output:
                    output.write(raw_data)
            if is_cloud_video and audio_events:
                if not raw_dest.exists():
                    with raw_dest.open('xb') as output:
                        output.write(raw_data)
                raw_relative=media_relative(settings.media_root,raw_dest)
                raw_registry=session.scalar(select(ManagedFile).where(ManagedFile.relative_path==raw_relative))
                if not raw_registry:
                    session.add(ManagedFile(relative_path=raw_relative,state='active',ownership_json=[{'table':'generation_jobs','id':job.id}],metadata_json={'verified_owned':True,'kind':'provider_original','sha256':hashlib.sha256(raw_data).hexdigest()}))
            registry=session.scalar(select(ManagedFile).where(ManagedFile.relative_path==media_relative(settings.media_root,dest)))
            if not registry:
                registry=ManagedFile(relative_path=media_relative(settings.media_root,dest),state='active',ownership_json=[{'table':'generation_jobs','id':job.id}],metadata_json={'verified_owned':True,'kind':'generated_video'})
                session.add(registry);session.commit()
            from app.services.audio_mix import mix_audio_events
            # Decode cloud output before any mixing: invalid paid output must
            # remain visible even if FFmpeg could not process audio events.
            raw_checks=await asyncio.to_thread(inspect_media,raw_dest,settings) if is_cloud_video else None
            raw_decoded=bool(raw_checks and any(c['check_type']=='media_decode' and c['status']=='passed' for c in raw_checks))
            static_lock_receipt=None
            audio_bgm_guard_receipt=None
            if is_cloud_video and not raw_decoded:
                mixing=None;checks=raw_checks
            else:
                mixing=await asyncio.to_thread(mix_audio_events,dest,audio_events,settings)
                if mixing:
                    data=dest.read_bytes()
                    (logdir/'audio_mix.json').write_text(json.dumps(mixing,ensure_ascii=False,indent=2),encoding='utf-8')
                params_j = job.parameters_json or {}
                snap_j = params_j.get('screenplay_snapshot') or {}
                has_motion_ref = bool(
                    params_j.get('motion_references')
                    or params_j.get('reference_videos')
                    or params_j.get('actual_motion_reference_uploads')
                )
                is_static_snap = bool(snap_j.get('static_product_shot'))
                if not is_static_snap and not has_motion_ref and not is_cloud_video and job.provider == 'comfyui_h3':
                    shot_snap = snap_j.get('shot') or {}
                    if snap_j.get('products') and not snap_j.get('participants'):
                        from app.services.product_continuity import is_static_product_shot as _is_static_shot
                        is_static_snap = _is_static_shot(
                            str(shot_snap.get('visual_prompt') or ''),
                            str(shot_snap.get('action') or ''),
                            shot_state=snap_j.get('product_state'),
                        )
                if is_static_snap and not has_motion_ref and not is_cloud_video and job.provider == 'comfyui_h3' and not settings.h3_demo_mode:
                    from app.services.static_shot_lock import lock_static_shot_video
                    shot_snap = snap_j.get('shot') or {}
                    prompt_for_cam = ' '.join(
                        str(x or '')
                        for x in (
                            shot_snap.get('camera_move'),
                            shot_snap.get('visual_prompt'),
                            shot_snap.get('action'),
                        )
                    )
                    static_lock_receipt = await asyncio.to_thread(
                        lock_static_shot_video,
                        dest,
                        prompt_text=prompt_for_cam,
                        ffmpeg_path=settings.ffmpeg_path,
                        ffprobe_path=settings.ffprobe_path,
                        work_dir=logdir,
                    )
                    if static_lock_receipt:
                        data = dest.read_bytes()
                        (logdir / 'static_shot_lock.json').write_text(
                            json.dumps(static_lock_receipt, ensure_ascii=False, indent=2),
                            encoding='utf-8',
                        )
                if not is_cloud_video and job.provider == 'comfyui_h3' and not settings.h3_demo_mode:
                    from app.models import ScriptRevision
                    from app.services.audio_bgm_guard import (
                        replace_with_clean_room_tone,
                        suppress_shot_bgm_keep_foley,
                    )
                    has_shot_dialogue = bool(snap_j.get('dialogues'))
                    has_explicit_music_event = any(
                        isinstance(ev, dict) and ev.get('kind') == 'music' for ev in audio_events
                    )
                    script_rev_id = (snap_j.get('scene') or {}).get('script_revision_id')
                    script_rev = session.get(ScriptRevision, script_rev_id) if script_rev_id else None
                    script_parsed = (script_rev.parsed_json or {}) if script_rev else {}
                    eff_audio_mode = str(script_parsed.get('effective_audio_mode') or '')
                    has_music_directives = bool(script_parsed.get('music_directives'))
                    if (
                        not has_shot_dialogue
                        and not has_explicit_music_event
                        and not has_music_directives
                        and eff_audio_mode not in {'auto', 'mute'}
                    ):
                        if is_static_snap and not has_motion_ref:
                            audio_bgm_guard_receipt = await asyncio.to_thread(
                                replace_with_clean_room_tone,
                                dest,
                                ffmpeg_path=settings.ffmpeg_path,
                                ffprobe_path=settings.ffprobe_path,
                                work_dir=logdir,
                            )
                        else:
                            audio_bgm_guard_receipt = await asyncio.to_thread(
                                suppress_shot_bgm_keep_foley,
                                dest,
                                ffmpeg_path=settings.ffmpeg_path,
                                ffprobe_path=settings.ffprobe_path,
                                work_dir=logdir,
                            )
                        if audio_bgm_guard_receipt:
                            data = dest.read_bytes()
                            (logdir / 'audio_bgm_guard.json').write_text(
                                json.dumps(audio_bgm_guard_receipt, ensure_ascii=False, indent=2),
                                encoding='utf-8',
                            )
                checks = await asyncio.to_thread(inspect_media, dest, settings)
            from app.services.cinematic_quality import inspect_generated
            checks.extend(inspect_generated(job,checks))
            (logdir / "media_validation.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
            if any(x["status"] == "failed" for x in checks) or not any(x["check_type"] == "media_decode" and x["status"] == "passed" for x in checks):
                if not is_cloud_video:
                    raise AppError(502, "output_decode_failed", "真实 MP4 解码验证未通过", {"checks": checks})
                # Preserve the paid provider output as an explicitly unusable
                # revision. It remains inspectable/downloadable, but the normal
                # approval path rejects needs_regeneration before composition.
                revision = (session.scalar(select(func.max(VideoRevision.revision)).where(VideoRevision.shot_id == job.shot_id)) or 0) + 1
                decoded = next((c for c in checks if c['check_type'] == 'media_decode' and c['status'] == 'passed'), None)
                video = VideoRevision(project_id=job.project_id, shot_id=job.shot_id, generation_job_id=job.id,
                    relative_path=media_relative(settings.media_root,raw_dest), revision=revision,
                    instruction=job.parameters_json.get('instruction'), review_status='needs_regeneration',
                    review_reason='云端原始视频已保存；技术检测不合格，不能批准或合成',
                    metadata_json={'provider':job.provider,'mode':'cloud','provider_job_id':provider_id,
                        'service_snapshot':snapshot,'sha256':hashlib.sha256(raw_data).hexdigest(),
                        'file_size':len(raw_data),'playable_video':raw_decoded,'quality_status':'failed'})
                session.add(video);session.flush()
                if raw_dest == dest:
                    registry.ownership_json=[{'table':'video_revisions','id':video.id}]
                    registry.metadata_json={**registry.metadata_json,'sha256':hashlib.sha256(raw_data).hexdigest(),'bytes':len(raw_data),'quality_status':'failed'}
                else:
                    raw_registry=session.scalar(select(ManagedFile).where(ManagedFile.relative_path==media_relative(settings.media_root,raw_dest)))
                    raw_registry.ownership_json=[{'table':'video_revisions','id':video.id}]
                for check in checks:
                    session.add(QualityCheck(video_revision_id=video.id,check_type=check['check_type'],status=check['status'],details_json=check.get('details',{})))
                job.status='failed';job.error_code='output_quality_failed' if decoded else 'output_decode_failed'
                job.error_message='云端原始视频已保存，但技术检测不合格；请查看视频版本和检测详情'
                job.finished_at=datetime.now(timezone.utc)
                session.add(AuditEvent(object_type='generation_job',object_id=job.id,action='quality_failed',details_json={'provider_job_id':provider_id,'video_revision_id':video.id}))
                _wan_poll_after.pop(job.id,None);session.commit();return
            revision = (session.scalar(select(func.max(VideoRevision.revision)).where(VideoRevision.shot_id == job.shot_id)) or 0) + 1
            probe = next(c["details"] for c in checks if c["check_type"] == "media_decode")
            stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
            provenance={'provider_job_id':provider_id}
            if job.provider=='comfyui_h3':provenance['comfyui_prompt_id']=provider_id
            video = VideoRevision(project_id=job.project_id, shot_id=job.shot_id, generation_job_id=job.id, relative_path=media_relative(settings.media_root, dest), metadata_json={**provenance, "sha256": hashlib.sha256(data).hexdigest(), "workflow_version": job.workflow_version, "provider": job.provider, "mode": "cloud" if snapshot and snapshot.get('is_cloud',False) else "local", "character_version_id": job.parameters_json.get("character_version_id"), "duration_seconds": float(probe["format"]["duration"]), "width": stream["width"], "height": stream["height"], "frame_rate": stream.get("avg_frame_rate"), "has_audio": any(s["codec_type"] == "audio" for s in probe["streams"]), "file_size": len(data), "playable_video": True}, revision=revision, instruction=job.parameters_json.get("instruction"), review_status="pending")
            session.add(video)
            warning_checks=[c for c in checks if c['status']=='warning']
            if warning_checks:
                video.review_reason='云端视频尺寸或时长与请求存在轻微偏差；请核对画面、声音和实际规格后人工审核'
                video.metadata_json={**video.metadata_json,'quality_status':'warning','quality_warnings':[c['check_type'] for c in warning_checks]}
            video.metadata_json={**video.metadata_json,'provider':job.provider,'mode':'cloud' if snapshot and snapshot.get('is_cloud',False) else 'local','service_snapshot':snapshot,
                                 'provider_raw_relative_path':media_relative(settings.media_root,raw_dest) if raw_dest != dest else None,
                                 'reference_manifest':job.parameters_json.get('reference_manifest'),
                                 'actual_reference_uploads':job.parameters_json.get('actual_reference_uploads',[]),
                                 'actual_workflow_sha256':job.parameters_json.get('actual_workflow_sha256'),
                                 **({'static_shot_lock': static_lock_receipt} if static_lock_receipt else {}),
                                 **({'audio_bgm_guard': audio_bgm_guard_receipt} if audio_bgm_guard_receipt else {}),
                                 **({'workflow_receipt': _direct_h3_workflow_receipt(job, result)} if job.provider == 'comfyui_h3' else {})}
            if snapshot:
                service=session.get(AIService,snapshot['service_id'])
                if service and service.revision==snapshot['service_revision']:
                    capability='first_frame_to_video' if snapshot.get('settings',{}).get('video_contract')=='wan26-i2v' else 'reference_to_video'
                    service.capabilities_json={**service.capabilities_json,capability:{'state':'verified','source':job.id,'model_id':snapshot['model_id']}}
            session.flush()
            registry.ownership_json=[{'table':'video_revisions','id':video.id}]
            registry.metadata_json={**registry.metadata_json,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'audio_mix':mixing}
            for check in checks:
                session.add(QualityCheck(video_revision_id=video.id, check_type=check["check_type"], status=check["status"], details_json=check.get("details", {})))
            from app.services.revision_postprocess import attach_raw
            if not attach_raw(job, video):
                job.status='generated'
                job.progress = 1.0
                job.finished_at = datetime.now(timezone.utc)
        elif job.status == "failed":
            err_text = result.get("error") or ('ComfyUI 任务失败' if job.provider=='comfyui_h3' else '云端视频任务失败')
            if result.get("error_code") == "comfyui_restarted_retryable":
                job.error_code = "comfyui_restarted_retryable"
            elif job.provider == 'comfyui_h3':
                from app.services.resilience import is_oom_error
                job.error_code = "comfyui_oom_retryable" if is_oom_error(err_text) else "comfyui_execution_failed"
            else:
                job.error_code = 'cloud_video_execution_failed'
            job.error_message = err_text
            job.finished_at = datetime.now(timezone.utc)
        elif job.status == 'unknown':
            job.error_code='provider_status_unknown'
            job.error_message=result.get('error') or '供应商任务状态未知；保留原任务 ID，不自动重复提交'
            job.finished_at=datetime.now(timezone.utc)
        if previous != job.status:
            session.add(AuditEvent(object_type="generation_job", object_id=job.id, action=job.status, details_json={"provider_job_id": provider_id, "source": "ComfyUI queue/history" if job.provider=='comfyui_h3' else 'cloud provider task status'}))
        needs_vram_free = (job.provider == 'comfyui_h3' and job.error_code == 'comfyui_oom_retryable')
        if job.status in {'generated','failed','cancelled','unknown'}:_wan_poll_after.pop(job.id,None)
        session.commit()
    if needs_vram_free:
        from app.services.resilience import free_comfy_vram
        await free_comfy_vram(settings.comfyui_base_url)


def recheck_cloud_duration_warning(session, settings, video):
    """Reinspect one preserved paid original; never submit or alter media.

    Only the small, non-short cloud duration discrepancy can be recovered.
    Historical checks remain immutable and a new audited check is appended.
    """
    from app.models import StoryboardShot
    from app.services.cinematic_quality import frozen_generation_inputs_hash, generation_inputs_hash, inspect_generated
    job=session.get(GenerationJob,video.generation_job_id)
    if (not job or job.project_id!=video.project_id or job.shot_id!=video.shot_id
        or job.status!='failed' or job.error_code!='output_quality_failed'
        or video.review_status!='needs_regeneration' or video.metadata_json.get('quality_status')!='failed'
        or job.parameters_json.get('service_snapshot',{}).get('provider')!='video_api'):
        raise AppError(409,'duration_recheck_unavailable','仅可重新检测原始云端视频规格偏差，未重发任务')
    shot=session.get(StoryboardShot,video.shot_id)
    expected_hash=frozen_generation_inputs_hash(job.parameters_json)
    if not shot or not expected_hash or generation_inputs_hash(session,shot)!=expected_hash:
        raise AppError(409,'video_inputs_stale','镜头、人物或参考素材已变化，不能恢复旧视频')
    audio_events=job.parameters_json.get('screenplay_snapshot',{}).get('resolved_audio_events',[])
    if any(e.get('relative_path') for e in audio_events):
        raise AppError(409,'duration_recheck_audio_unverified','原片有额外音轨需求，不能跳过音频处理恢复')
    path=safe_media_path(settings.media_root,video.relative_path,must_exist=True)
    digest=video.metadata_json.get('sha256')
    if not digest or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise AppError(409,'video_file_changed','原始视频文件哈希不匹配，不能恢复')
    existing=list(session.scalars(select(QualityCheck).where(QualityCheck.video_revision_id==video.id).order_by(QualityCheck.created_at,QualityCheck.id)))
    latest={check.check_type:check for check in existing}
    prior_spec=latest.get('cinematic_output_spec')
    if not prior_spec or prior_spec.status!='failed' or any(c.status=='failed' for k,c in latest.items() if k not in {'file_readable','media_decode','cinematic_output_spec'}):
        raise AppError(409,'duration_recheck_other_failure','存在其他技术失败，不能按规格偏差恢复')
    checks=inspect_media(path,settings)
    decode=next((c for c in checks if c['check_type']=='media_decode'),None)
    if not decode or decode['status']!='passed' or decode.get('details',{}).get('full_decode',{}).get('exit_code')!=0:
        raise AppError(409,'duration_recheck_decode','原片必须完整解码通过，不能恢复')
    checks.extend(inspect_generated(job,checks))
    spec=next((c for c in checks if c['check_type']=='cinematic_output_spec'),None)
    if not spec or spec['status']!='warning' or any(c['status']=='failed' for c in checks):
        raise AppError(409,'duration_recheck_not_eligible','原片不属于可人工复核的轻微规格偏差，不能恢复')
    for c in checks:
        session.add(QualityCheck(video_revision_id=video.id,check_type=c['check_type'],status=c['status'],details_json=c.get('details',{})))
    video.review_status='pending'
    video.review_reason='云端原片保留全部内容；尺寸或时长与请求有轻微偏差，请人工审核画面和声音'
    video.metadata_json={**video.metadata_json,'quality_status':'warning','quality_warnings':['cinematic_output_spec'],
        'playable_video':True,'duration_seconds':spec['details']['actual']['duration'],
        'width':spec['details']['actual']['width'],'height':spec['details']['actual']['height']}
    job.status='generated';job.progress=1.;job.error_code=None;job.error_message=None
    session.add(AuditEvent(object_type='generation_job',object_id=job.id,action='duration_rechecked',details_json={
        'video_revision_id':video.id,'old_quality_check_id':prior_spec.id,'actual':spec['details']['actual'],
        'expected':spec['details']['expected'],'sha256':digest,'provider_resubmitted':False,'human_review_required':True}))
    session.commit()
    return video


async def worker(settings: Settings, session_factory):
    from app.services.composition import recover_interrupted_compositions
    from app.services.global_task_control import is_globally_paused
    compositions_recovered = False
    while True:
        try:
            if is_globally_paused(settings):
                await asyncio.sleep(1.5)
                continue
            if not compositions_recovered:
                recover_interrupted_compositions(session_factory)
                compositions_recovered = True
            await process_video_tick(settings,session_factory)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning('Video queue tick: %s',type(exc).__name__)
        await asyncio.sleep(2)


async def process_video_tick(settings: Settings, session_factory):
    with session_factory() as session:
        records_query = select(GenerationJob.id,GenerationJob.provider).where(
            GenerationJob.provider.in_(["comfyui_h3","cloud_video_jobs_v1","cloud_wan26_i2v","cloud_lk888_h3_v2","cloud_seedance_relay_v1"]),
            GenerationJob.status.in_(["queued", "running"]),
            GenerationJob.provider_job_id.is_not(None),
        )
        records = list(session.execute(records_query.order_by(GenerationJob.created_at)))
    for job_id, provider_name in records:
        if provider_name in {'cloud_wan26_i2v','cloud_lk888_h3_v2','cloud_seedance_relay_v1'}:
            now=time.monotonic()
            if now < _wan_poll_after.get(job_id,0):continue
            _wan_poll_after[job_id]=now+(15 if provider_name=='cloud_wan26_i2v' else 10)
        try:
            await poll_job(settings, session_factory, job_id)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("Job polling failure: %s (%s)", job_id,type(error).__name__)
            with session_factory() as session:
                job = session.get(GenerationJob, job_id)
                if not job or job.status not in {'queued', 'running'}:continue
                if job.provider == 'comfyui_h3' and job.provider_job_id:
                    attempts, expired = _record_comfy_poll_failure(job_id, error)
                    if expired:
                        job.status='failed'
                        job.error_code='comfyui_interrupted_retryable'
                        job.error_message='本地 ComfyUI 重启或连接中断导致原任务丢失，已标记为可自动重试'
                        job.finished_at=datetime.now(timezone.utc)
                        session.add(AuditEvent(object_type='generation_job', object_id=job.id,
                            action='provider_result_unavailable', details_json={
                                'provider_job_id': job.provider_job_id, 'attempts': attempts,
                                'last_error_code': error.code if isinstance(error, AppError) else type(error).__name__,
                                'resubmitted': False,
                            }))
                    else:
                        job.error_code='provider_poll_retrying'
                        job.error_message=f'本地 ComfyUI 状态或结果暂时不可用，正在重试 {attempts}/{_COMFY_POLL_FAILURE_LIMIT}，尚未重复提交生成'
                    session.commit()
                    continue
                # Once a provider ID exists, any status/download/local error is
                # not a provider-declared failure. Retain the ID and block a
                # second billable POST until the original task is reconciled.
                cannot_check = job.provider in {'cloud_video_jobs_v1','cloud_wan26_i2v','cloud_lk888_h3_v2','cloud_seedance_relay_v1'} and bool(job.provider_job_id)
                if cannot_check:
                    job.status='unknown';job.error_code='provider_status_unknown'
                    job.error_message='无法确认或取回已提交的云端任务；请恢复服务配置并核对供应商原任务，未重复提交'
                    job.finished_at=datetime.now(timezone.utc)
                    session.commit()
                else:
                    job.status='unknown';job.error_code='provider_status_unknown'
                    job.error_message='任务轮询遇到未处理错误；原任务 ID 已保留，请重新核查原任务，未自动重复提交'
                    job.finished_at=datetime.now(timezone.utc);session.commit()
        else:
            if provider_name == 'comfyui_h3':
                clear_comfy_poll_state(job_id, include_missing_status=False)
    from app.services.revision_postprocess import process_tick as revision_processing_tick
    await revision_processing_tick(settings, session_factory)
    await process_composition(settings, session_factory)


async def reconcile_comfy_jobs_on_startup(settings: Settings, session_factory) -> int:
    """On startup, safely reconcile local ComfyUI unknown/submitting jobs without double-submitting."""
    from app.services.resilience import fetch_comfy_boot_token, has_comfy_restarted
    current_token = await fetch_comfy_boot_token(settings.comfyui_base_url)
    provider = ComfyUIH3Provider(settings)
    recovered = 0
    with session_factory() as session:
        candidates = list(
            session.scalars(
                select(GenerationJob).where(
                    GenerationJob.provider == "comfyui_h3",
                    GenerationJob.status.in_(["unknown", "submitting"]),
                )
            )
        )
    for job in candidates:
        pid = job.provider_job_id
        recorded_token = (job.parameters_json or {}).get("comfy_boot_token")
        if pid:
            try:
                status_info = await provider.get_job(pid)
                st = status_info.get("status")
            except Exception:
                st = None
            if st in {"queued", "running", "generated"}:
                with session_factory() as session:
                    row = session.get(GenerationJob, job.id)
                    if row and row.status in {"unknown", "submitting"}:
                        row.status = "running"
                        row.error_code = None
                        row.error_message = "启动对账已找回 ComfyUI 原任务，继续接收成果（零重复生成）"
                        session.commit()
                        recovered += 1
                continue
        if has_comfy_restarted(recorded_token, current_token) or (not pid and current_token):
            with session_factory() as session:
                row = session.get(GenerationJob, job.id)
                if row and row.status in {"unknown", "submitting"}:
                    row.status = "failed"
                    row.error_code = "comfyui_restarted_retryable"
                    row.error_message = "启动对账确认 ComfyUI 已重启且原任务丢失，已自动转入安全重试"
                    row.finished_at = datetime.now(timezone.utc)
                    session.commit()
                    recovered += 1
    return recovered
