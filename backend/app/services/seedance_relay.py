"""Seedance / Huoshan multi-model video relay adapter (video_contract='seedance-relay-v1').

Implements the documented relay protocol:
  1. POST /v1/videos/uploads -> presigned COS PUT ticket (cos://uploads/...)
  2. PUT  <upload_url>       -> raw bytes, exact Content-Type, NO Authorization header
  3. POST /v1/videos         -> async job creation (wait=false, @图片1/@视频1/@音频1)
  4. GET  /v1/videos/{id}    -> status polling (queued/processing/completed/failed/cancelled)
  5. Download cos_url (NO Authorization) with fallback to video_url (WITH Authorization)
  6. POST /v1/videos/{id}/cancel -> cancel queued task when can_cancel is true
  7. GET  /v1/usage?days=1   -> auth/connectivity probe + wallet balance (RMB)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from PIL import Image, UnidentifiedImageError

from app.core.errors import AppError
from app.services.ai_services import service_request
from app.services.lk888_h3 import _compact_placeholder_contacts, _compact_repeated_references
from app.services.providers import JobAccepted

# Local COS reference cache: (key_hash, kind, sha256) -> (cos_reference, uploaded_at_monotonic)
# Relay retains COS uploads for 14 days; keep local cache <= 12 days per spec.
_RELAY_UPLOAD_CACHE: dict[tuple[str, str, str], tuple[str, float]] = {}
_CACHE_TTL_SECONDS = 12 * 24 * 3600
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_VIDEO_BYTES = 20 * 1024 * 1024
_SAFE_CLIENT_REQ_ID = re.compile(r'[^A-Za-z0-9._:-]+')
_SAFE_NAME_CHARS = re.compile(r'[^0-9A-Za-z\u4e00-\u9fff _\-·]+')

_SIX_RATIOS = ('21:9', '16:9', '4:3', '1:1', '3:4', '9:16')
_EIGHT_RATIOS = ('21:9', '16:9', '3:2', '4:3', '1:1', '3:4', '2:3', '9:16')

MODEL_SPECS: dict[str, dict[str, Any]] = {
    'pixverse v7': {
        'resolutions': ('480p', '720p', '1080p', '2k'),
        'default_resolution': '720p',
        'min_duration': 4,
        'max_duration': 60,
        'ratios': _EIGHT_RATIOS,
        'max_images': 30,
        'max_videos': 5,
        'min_video_dur': 3.0,
        'max_video_dur': 30.0,
        'max_total_media': 40,
        'min_images': 0,
        'min_media': 1,
        'supports_videos': True,
        'max_prompt': 20000,
    },
    'happywan': {
        'resolutions': ('480p', '720p', '1080p'),
        'default_resolution': '720p',
        'min_duration': 4,
        'max_duration': 45,
        'ratios': _SIX_RATIOS,
        'max_images': 50,
        'max_videos': 10,
        'min_video_dur': 2.0,
        'max_video_dur': 30.0,
        'max_total_media': 70,
        'min_images': 0,
        'min_media': 1,
        'supports_videos': True,
        'max_prompt': 20000,
    },
    'hua 2.5': {
        'resolutions': ('480p', '720p'),
        'default_resolution': '720p',
        'min_duration': 10,
        'max_duration': 30,
        'ratios': ('16:9', '9:16', '21:9'),
        'max_images': 30,
        'max_videos': 3,
        'min_video_dur': 2.0,
        'max_video_dur': 30.0,
        'max_total_media': 43,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': True,
        'max_prompt': 20000,
    },
    'hua2.5flash720p': {
        'resolutions': ('720p',),
        'default_resolution': '720p',
        'min_duration': 4,
        'max_duration': 30,
        'ratios': _SIX_RATIOS,
        'max_images': 10,
        'max_videos': 5,
        'min_video_dur': 2.0,
        'max_video_dur': 30.0,
        'max_total_media': 20,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': True,
        'max_prompt': 20000,
    },
    'hua2.5flash480p': {
        'resolutions': ('480p',),
        'default_resolution': '480p',
        'min_duration': 4,
        'max_duration': 30,
        'ratios': _SIX_RATIOS,
        'max_images': 10,
        'max_videos': 5,
        'min_video_dur': 2.0,
        'max_video_dur': 30.0,
        'max_total_media': 20,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': True,
        'max_prompt': 20000,
    },
    '720fast': {
        'resolutions': ('720p',),
        'default_resolution': '720p',
        'min_duration': 4,
        'max_duration': 15,
        'ratios': _SIX_RATIOS,
        'max_images': 9,
        'max_videos': 0,
        'min_video_dur': 0.0,
        'max_video_dur': 0.0,
        'max_total_media': 12,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': False,
        'max_prompt': 4000,
    },
    '480fast': {
        'resolutions': ('480p',),
        'default_resolution': '480p',
        'min_duration': 4,
        'max_duration': 15,
        'ratios': _SIX_RATIOS,
        'max_images': 9,
        'max_videos': 0,
        'min_video_dur': 0.0,
        'max_video_dur': 0.0,
        'max_total_media': 12,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': False,
        'max_prompt': 4000,
    },
    '2.0-720p': {
        'resolutions': ('720p',),
        'default_resolution': '720p',
        'min_duration': 4,
        'max_duration': 15,
        'ratios': _SIX_RATIOS,
        'max_images': 9,
        'max_videos': 0,
        'min_video_dur': 0.0,
        'max_video_dur': 0.0,
        'max_total_media': 12,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': False,
        'max_prompt': 4000,
    },
    '2.0-480p': {
        'resolutions': ('480p',),
        'default_resolution': '480p',
        'min_duration': 4,
        'max_duration': 15,
        'ratios': _SIX_RATIOS,
        'max_images': 9,
        'max_videos': 0,
        'min_video_dur': 0.0,
        'max_video_dur': 0.0,
        'max_total_media': 12,
        'min_images': 1,
        'min_media': 1,
        'supports_videos': False,
        'max_prompt': 4000,
    },
}

MODEL_ALIASES: dict[str, str] = {
    '2.0 720p': '2.0-720p',
    '2.0_720p': '2.0-720p',
    '2.0 480p': '2.0-480p',
    '2.0_480p': '2.0-480p',
}


def normalize_relay_model(model_id: str | None) -> str:
    raw = str(model_id or '').strip()
    if raw in MODEL_SPECS:
        return raw
    alias = MODEL_ALIASES.get(raw)
    if alias:
        return alias
    raise AppError(
        422,
        'seedance_relay_model_invalid',
        f'中转站不支持模型「{raw or "(空)"}」；请从以下 9 个模型中选择：' + '、'.join(MODEL_SPECS.keys()),
    )


def relay_origin_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    raw = str(snapshot.get('base_url') or '').strip()
    try:
        parsed = urlsplit(raw)
        if (
            parsed.scheme not in ('http', 'https')
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path.rstrip('/') not in ('', '/v1', '/v1/videos')
        ):
            raise ValueError('invalid relay url')
    except (ValueError, TypeError) as exc:
        raise AppError(
            422,
            'seedance_relay_endpoint_invalid',
            'Seedance 视频中转站请填写 http://124.223.49.81（或对应中转站根地址 / /v1）',
        ) from exc
    return {**snapshot, 'base_url': urlunsplit((parsed.scheme, parsed.netloc, '', '', ''))}


def _translate_prompt_tags(text: str) -> str:
    text = re.sub(r'<Picture\s+([1-9][0-9]*)>', r'@图片\1', text)
    text = re.sub(r'<Video\s+([1-9][0-9]*)>', r'@视频\1', text)
    text = re.sub(r'<Audio\s+([1-9][0-9]*)>', r'@音频\1', text)
    return text


def _adapt_relay_prompt(prompt: str, negative: str, max_chars: int) -> tuple[str, dict[str, Any]]:
    original = prompt.strip()
    avoid = (negative or '').strip()
    suffix = f'\n\nAvoid: {avoid}' if avoid else ''
    translated = _translate_prompt_tags(original)
    full = translated + suffix
    adjustment = 'none'
    aliases: dict[str, str] = {}

    if len(full) > max_chars:
        compacted, _ = _compact_placeholder_contacts(original)
        compacted, aliases = _compact_repeated_references(compacted)
        translated = _translate_prompt_tags(compacted)
        full = translated + suffix
        adjustment = 'compacted_references'

    if len(full) > max_chars:
        # Preserve the core screenplay/visual description + reference tags cleanly within limit.
        budget = max(200, max_chars - len(suffix) - 24)
        full = translated[:budget].rstrip() + suffix
        adjustment = 'trimmed_to_model_limit'

    return full, {
        'prompt_adjustment': adjustment,
        'original_prompt_characters': len(original),
        'sent_prompt_characters': len(full),
        'sent_prompt_sha256': hashlib.sha256(full.encode('utf-8')).hexdigest(),
        'sent_prompt': full,
        **({'prompt_identifier_aliases': aliases} if aliases else {}),
    }


def _sanitize_upload_name(raw: str | None) -> str | None:
    if not raw:
        return None
    stem = Path(str(raw)).stem
    cleaned = _SAFE_NAME_CHARS.sub('', stem).strip()
    if not cleaned:
        return None
    return cleaned[:40]


def _pick_resolution(width: int, height: int, spec: dict[str, Any]) -> str:
    allowed = spec['resolutions']
    if len(allowed) == 1:
        return allowed[0]
    short_side = min(width, height)
    if short_side >= 1400 and '2k' in allowed:
        return '2k'
    if short_side >= 1000 and '1080p' in allowed:
        return '1080p'
    if short_side <= 520 and '480p' in allowed:
        return '480p'
    if '720p' in allowed:
        return '720p'
    return spec['default_resolution']


def _evict_key_cache(secret_hash: str) -> None:
    stale = [k for k in _RELAY_UPLOAD_CACHE if k[0] == secret_hash]
    for k in stale:
        _RELAY_UPLOAD_CACHE.pop(k, None)


def _extract_relay_error(response: httpx.Response) -> tuple[str | None, str]:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get('error')
            if isinstance(err, dict):
                return str(err.get('type') or ''), str(err.get('message') or '').strip()
            if isinstance(err, str):
                return None, err.strip()
            if isinstance(payload.get('message'), str):
                return None, payload['message'].strip()
    except (ValueError, TypeError):
        pass
    return None, (response.text or '').strip()[:300]


class SeedanceRelayVideo:
    """Async video adapter for the Seedance/Huoshan multi-model relay."""

    name = 'cloud_seedance_relay_v1'

    def __init__(self, settings, snapshot, secret):
        self.settings = settings
        self.snapshot = snapshot
        self.secret = secret
        self._secret_hash = hashlib.sha256((secret or '').encode('utf-8')).hexdigest()[:16]

    def _origin_snapshot(self) -> dict[str, Any]:
        return relay_origin_snapshot(self.snapshot)

    @staticmethod
    def _prepare_reference_image(ref: dict[str, Any]) -> tuple[str, bytes, str | None]:
        try:
            path = Path(ref['absolute_path'])
            data = path.read_bytes()
        except (KeyError, TypeError, OSError) as exc:
            raise AppError(409, 'reference_unreadable', '已锁定参考图无法读取，请检查素材') from exc
        if ref.get('sha256') and hashlib.sha256(data).hexdigest() != ref['sha256']:
            raise AppError(409, 'reference_hash_changed', '已锁定参考图哈希已变化')
        try:
            with Image.open(BytesIO(data)) as img:
                fmt = img.format
                width, height = img.size
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise AppError(422, 'seedance_reference_invalid', '参考图无法完整解码') from exc

        ratio = width / float(height or 1)
        if not 0.39 <= ratio <= 2.50:
            raise AppError(422, 'seedance_reference_aspect_invalid', f'参考图宽高比 {ratio:.2f} 超出中转站 0.39–2.50 限制')

        mime = {'JPEG': 'image/jpeg', 'PNG': 'image/png'}.get(fmt or '')

        # Keep studio white-background small product cutouts from ballooning in video models.
        if ref.get('role') == 'product':
            try:
                from app.services.product_continuity import inspect_product_image_visual_traits
                tr = inspect_product_image_visual_traits(path)
                if (
                    tr.get('is_clean_studio')
                    and float(tr.get('white_border_ratio') or 0.0) >= 0.70
                    and float(tr.get('skin_ratio') or 0.0) < 0.05
                    and not tr.get('has_outer_box_or_annotations')
                ):
                    import numpy as np
                    with Image.open(BytesIO(data)) as src:
                        rgb = src.convert('RGB')
                        arr = np.asarray(rgb, dtype=np.uint8)
                        non_white = (arr[:, :, 0] < 238) | (arr[:, :, 1] < 238) | (arr[:, :, 2] < 238)
                        xs = np.where(non_white.any(axis=0))[0]
                        ys = np.where(non_white.any(axis=1))[0]
                        if len(xs) >= 10 and len(ys) >= 10:
                            fg_w = int(xs[-1] - xs[0] + 1)
                            fg_h = int(ys[-1] - ys[0] + 1)
                            if fg_w / float(rgb.width) > 0.60 or fg_h / float(rgb.height) > 0.60:
                                side = max(rgb.width, rgb.height, 800)
                                target_fg = int(side * 0.36)
                                scale_f = min(target_fg / float(max(fg_w, fg_h)), 1.0)
                                crop = rgb.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
                                new_w = max(64, int(round(crop.width * scale_f)))
                                new_h = max(64, int(round(crop.height * scale_f)))
                                resized = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
                                canvas = Image.new('RGB', (side, side), (255, 255, 255))
                                canvas.paste(resized, ((side - new_w) // 2, (side - new_h) // 2))
                                out_buf = BytesIO()
                                canvas.save(out_buf, format='JPEG', quality=92)
                                mime = 'image/jpeg'
                                data = out_buf.getvalue()
            except Exception:
                pass

        # Relay only accepts jpeg / png and <= 10MB.
        if not mime or len(data) > _MAX_IMAGE_BYTES:
            with Image.open(BytesIO(data)) as src:
                rgb = src.convert('RGB')
                for q in (92, 85, 76):
                    buf = BytesIO()
                    rgb.save(buf, format='JPEG', quality=q, optimize=True)
                    candidate = buf.getvalue()
                    if len(candidate) <= _MAX_IMAGE_BYTES:
                        mime = 'image/jpeg'
                        data = candidate
                        break
                else:
                    raise AppError(422, 'seedance_reference_too_large', '参考图压缩后仍超过中转站 10 MB 上限')

        name = _sanitize_upload_name(ref.get('label') or ref.get('name') or path.name)
        return mime, data, name

    def _prepare_reference_video(self, ref: dict[str, Any], spec: dict[str, Any]) -> tuple[bytes, float]:
        try:
            src_path = Path(ref['absolute_path'])
            if not src_path.is_file():
                raise FileNotFoundError(str(src_path))
        except (KeyError, TypeError, OSError) as exc:
            raise AppError(409, 'reference_video_unreadable', '参考视频无法读取，请检查素材') from exc

        start = max(0.0, float(ref.get('trim_start_seconds') or 0.0))
        src_dur = float(ref.get('source_duration_seconds') or 0.0)
        end_raw = ref.get('trim_end_seconds')
        end = float(end_raw) if end_raw is not None else src_dur
        if end <= start:
            end = src_dur if src_dur > start else start + 5.0
        min_v = float(spec.get('min_video_dur') or 2.0)
        max_v = float(spec.get('max_video_dur') or 30.0)
        dur = max(min_v, min(max_v, end - start))

        ffmpeg = getattr(self.settings, 'ffmpeg_path', None) or 'ffmpeg'
        with tempfile.TemporaryDirectory(prefix='seedance_refvid_') as td:
            out_mp4 = Path(td) / 'ref_clip.mp4'
            cmd = [
                str(ffmpeg), '-y',
                '-ss', f'{start:.3f}',
                '-i', str(src_path),
                '-t', f'{dur:.3f}',
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '24',
                '-pix_fmt', 'yuv420p',
                '-an',  # Strip reference video audio so competitor BGM never leaks in
                '-movflags', '+faststart',
                str(out_mp4),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0 or not out_mp4.is_file():
                err_tail = (proc.stderr or '')[-300:]
                raise AppError(422, 'seedance_ref_video_trim_failed', f'参考视频裁剪转码失败：{err_tail}')
            data = out_mp4.read_bytes()
        if len(data) > _MAX_VIDEO_BYTES:
            raise AppError(422, 'seedance_ref_video_too_large', '参考视频超过中转站 20 MB 上传上限')
        return data, dur

    async def _upload_asset(
        self,
        snapshot: dict[str, Any],
        kind: str,
        content_type: str,
        data: bytes,
        name: str | None = None,
    ) -> str:
        digest = hashlib.sha256(data).hexdigest()
        cache_key = (self._secret_hash, kind, digest)
        cached = _RELAY_UPLOAD_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[1]) < _CACHE_TTL_SECONDS:
            return cached[0]

        ticket_body: dict[str, Any] = {'kind': kind, 'content_type': content_type}
        if kind == 'image' and name:
            ticket_body['name'] = name

        try:
            ticket_resp = await service_request(
                self.settings,
                snapshot,
                'POST',
                '/v1/videos/uploads',
                self.secret,
                json=ticket_body,
                client_timeout=30.0,
            )
        except httpx.TransportError as exc:
            raise AppError(502, 'seedance_upload_ticket_failed', f'申请中转站素材上传地址网络异常：{exc}') from exc

        if ticket_resp.status_code >= 400:
            _, detail = _extract_relay_error(ticket_resp)
            raise AppError(
                502,
                'seedance_upload_ticket_failed',
                f'申请中转站素材上传地址失败（HTTP {ticket_resp.status_code}）：{detail}',
            )

        try:
            ticket = ticket_resp.json()
            upload_url = str(ticket.get('upload_url') or '').strip()
            reference = str(ticket.get('reference') or '').strip()
            put_headers = dict(ticket.get('headers') or {})
            if not upload_url or not reference:
                raise ValueError('missing upload_url or reference')
        except (ValueError, TypeError) as exc:
            raise AppError(502, 'seedance_upload_ticket_invalid', f'中转站上传票据格式无效：{exc}') from exc

        if 'Content-Type' not in put_headers and 'content-type' not in {k.lower() for k in put_headers}:
            put_headers['Content-Type'] = content_type
        # Never send relay Authorization to COS presigned URL
        put_headers = {k: str(v) for k, v in put_headers.items() if k.lower() != 'authorization'}

        last_err: str = ''
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0), trust_env=False, follow_redirects=False) as client:
            for attempt in range(3):
                try:
                    put_resp = await client.put(upload_url, headers=put_headers, content=data)
                    if 200 <= put_resp.status_code < 300:
                        _RELAY_UPLOAD_CACHE[cache_key] = (reference, time.monotonic())
                        return reference
                    last_err = f'HTTP {put_resp.status_code}: {(put_resp.text or "")[:200]}'
                    if 400 <= put_resp.status_code < 500:
                        break
                except httpx.TransportError as exc:
                    last_err = str(exc)
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))

        raise AppError(502, 'seedance_cos_upload_failed', f'上传素材到对象存储失败：{last_err}')

    async def submit(self, request) -> JobAccepted:
        snapshot = self._origin_snapshot()
        model = normalize_relay_model(self.snapshot.get('model_id'))
        spec = MODEL_SPECS[model]

        motion_refs = list(getattr(request, 'motion_references', []) or [])
        if motion_refs and not spec['supports_videos']:
            raise AppError(
                422,
                'seedance_motion_unsupported',
                f'模型 {model} 不支持参考视频输入；请改用 hua2.5flash720p / hua 2.5 / happywan / pixverse v7，或移除参考视频',
            )
        if len(request.reference_assets) > spec['max_images']:
            raise AppError(422, 'seedance_reference_count', f'模型 {model} 最多支持 {spec["max_images"]} 张参考图')
        if len(motion_refs) > spec['max_videos']:
            raise AppError(422, 'seedance_motion_count', f'模型 {model} 最多支持 {spec["max_videos"]} 段参考视频')
        if len(request.reference_assets) < spec['min_images']:
            raise AppError(422, 'seedance_reference_required', f'模型 {model} 至少需要 {spec["min_images"]} 张参考图')
        if len(request.reference_assets) + len(motion_refs) < spec['min_media']:
            raise AppError(422, 'seedance_media_required', f'模型 {model} 至少需要 1 个参考图或参考视频')
        if len(request.reference_assets) + len(motion_refs) > spec['max_total_media']:
            raise AppError(422, 'seedance_media_limit', f'模型 {model} 参考素材总数不能超过 {spec["max_total_media"]} 个')

        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise AppError(422, 'seedance_prompt_invalid', '视频生成提示词不能为空')
        negative = request.negative_prompt or ''
        if not isinstance(negative, str):
            raise AppError(422, 'seedance_prompt_invalid', '负面提示词格式无效')

        # Enforce zero-BGM permanent guardrail when audio is enabled
        if request.parameters.get('generate_audio') is not False and request.parameters.get('assembly_audio_policy') != 'mute':
            no_bgm_neg = 'background music, BGM, soundtrack, piano, strings, guitar, drums, melody, singing, musical instruments'
            if 'background music' not in negative.lower():
                negative = (negative.rstrip(',; ') + ', ' + no_bgm_neg).lstrip(', ')

        prompt, prompt_receipt = _adapt_relay_prompt(request.prompt, negative, int(spec['max_prompt']))

        raw_duration = request.duration_seconds
        if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)) or raw_duration <= 0:
            raise AppError(422, 'seedance_duration_invalid', '视频时长须为正数')
        duration = max(int(spec['min_duration']), min(int(spec['max_duration']), int(round(float(raw_duration)))))

        ratio = str(request.aspect_ratio or '16:9').strip()
        if ratio not in spec['ratios']:
            # Fallback gracefully to closest orientation ratio supported by model
            if ratio in ('9:16', '3:4', '2:3') and '9:16' in spec['ratios']:
                ratio = '9:16'
            elif '16:9' in spec['ratios']:
                ratio = '16:9'
            else:
                raise AppError(422, 'seedance_ratio_invalid', f'模型 {model} 不支持画幅 {ratio}')

        try:
            width = int(request.parameters.get('width') or 1280)
            height = int(request.parameters.get('height') or 720)
            if width <= 0 or height <= 0:
                raise ValueError('invalid dimensions')
        except (TypeError, ValueError, OverflowError) as exc:
            raise AppError(422, 'seedance_dimensions_invalid', '视频宽高参数无效') from exc
        resolution = _pick_resolution(width, height, spec)

        # Upload reference images
        ref_image_refs: list[str] = []
        manifest: list[dict[str, Any]] = []
        for idx, ref in enumerate(request.reference_assets, 1):
            mime, img_bytes, clean_name = self._prepare_reference_image(ref)
            cos_ref = await self._upload_asset(snapshot, 'image', mime, img_bytes, name=clean_name)
            ref_image_refs.append(cos_ref)
            manifest.append({
                'picture_index': idx,
                'asset_id': ref.get('asset_id'),
                'sha256': ref.get('sha256'),
                'character_id': ref.get('character_id'),
                'character_version_id': ref.get('character_version_id'),
                'role': ref.get('role'),
                'cos_reference': cos_ref,
            })

        # Upload reference videos (only for models that accept reference_videos)
        ref_video_refs: list[str] = []
        motion_manifest: list[dict[str, Any]] = []
        if spec['supports_videos'] and motion_refs:
            for v_idx, mref in enumerate(motion_refs, 1):
                clip_bytes, clip_dur = self._prepare_reference_video(mref, spec)
                cos_ref = await self._upload_asset(snapshot, 'video', 'video/mp4', clip_bytes)
                ref_video_refs.append(cos_ref)
                motion_manifest.append({
                    'video_index': v_idx,
                    'video_id': mref.get('video_id'),
                    'trim_start_seconds': mref.get('trim_start_seconds'),
                    'trim_end_seconds': mref.get('trim_end_seconds'),
                    'duration_seconds': clip_dur,
                    'cos_reference': cos_ref,
                    'bytes': len(clip_bytes),
                })

        client_req_id = _SAFE_CLIENT_REQ_ID.sub('-', str(request.job_id or '').strip()).strip('-')[:128] or f'job-{int(time.time())}'
        body: dict[str, Any] = {
            'model': model,
            'prompt': prompt,
            'name': client_req_id[:40],
            'reference_images': ref_image_refs,
            'plugin_params': {
                'resolution': resolution,
                'duration': duration,
                'ratio': ratio,
            },
            'client_request_id': client_req_id,
            'wait': False,
        }
        if spec['supports_videos'] and ref_video_refs:
            body['reference_videos'] = ref_video_refs

        try:
            response = await service_request(
                self.settings,
                snapshot,
                'POST',
                '/v1/videos',
                self.secret,
                json=body,
                client_timeout=120.0,
            )
        except httpx.TransportError as exc:
            raise AppError(
                502,
                'cloud_submission_unknown',
                f'中转站提交结果未知（client_request_id={client_req_id}），请先按单号查询确认，未自动重复提交',
            ) from exc

        if response.status_code == 408 or response.status_code >= 500 or 300 <= response.status_code < 400:
            raise AppError(
                502,
                'cloud_submission_unknown',
                f'中转站返回 HTTP {response.status_code}，受理结果未知（client_request_id={client_req_id}）；未自动重提',
            )
        if response.status_code >= 400:
            err_type, err_msg = _extract_relay_error(response)
            if response.status_code == 403 or err_type == 'INSUFFICIENT_BALANCE':
                raise AppError(402, 'seedance_insufficient_balance', f'中转站余额不足：{err_msg or "请充值后重试"}')
            if response.status_code == 401:
                raise AppError(401, 'seedance_auth_failed', f'中转站 API Key 无效：{err_msg}')
            raise AppError(
                422 if response.status_code == 400 else 502,
                'cloud_video_submit_failed',
                f'中转站拒绝请求（HTTP {response.status_code}）：{err_msg or "请检查模型参数或素材"}',
            )

        try:
            payload = response.json()
            identifier = str(payload.get('id') or '').strip() if isinstance(payload, dict) else ''
            if not identifier:
                raise ValueError('missing id')
        except (ValueError, TypeError) as exc:
            raise AppError(502, 'cloud_submission_unknown', '中转站已响应但无法读取任务 ID；未自动重提') from exc

        return JobAccepted(
            identifier,
            'queued',
            metadata={
                'workflow': 'seedance-relay-v1-multimodal' if motion_manifest else 'seedance-relay-v1-reference-image',
                'provider': self.name,
                'mode': 'cloud',
                'request_model': model,
                'configured_model': self.snapshot.get('model_id'),
                'client_request_id': client_req_id,
                'seed_applied': False,
                'negative_prompt_applied': bool(negative.strip()),
                'negative_prompt_method': 'included in prompt as natural-language avoidance instruction',
                'request_resolution': resolution,
                'requested_duration': duration,
                'requested_ratio': ratio,
                'requested_width': width,
                'requested_height': height,
                'actual_dimensions_unverified': True,
                'reference_uploads': manifest,
                'motion_reference_uploads': motion_manifest,
                **prompt_receipt,
            },
        )

    async def get_job(self, identifier: str) -> dict[str, Any]:
        snapshot = self._origin_snapshot()
        if not isinstance(identifier, str) or not identifier.strip() or '/' in identifier:
            raise AppError(422, 'seedance_task_id_invalid', '中转站任务 ID 格式无效')

        last_exc: Exception | None = None
        response: httpx.Response | None = None
        for attempt, delay in enumerate((0.0, 1.0, 2.0, 4.0)):
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                response = await service_request(
                    self.settings,
                    snapshot,
                    'GET',
                    '/v1/videos/' + quote(identifier, safe=''),
                    self.secret,
                    client_timeout=30.0,
                )
                if 200 <= response.status_code < 300:
                    break
                if response.status_code < 500:
                    break
            except httpx.TransportError as exc:
                last_exc = exc
                response = None

        if response is None:
            raise AppError(502, 'cloud_video_status_unavailable', f'中转站查询网络异常，保留原任务 ID：{last_exc}')
        if response.status_code < 200 or response.status_code >= 300:
            _, detail = _extract_relay_error(response)
            raise AppError(
                502,
                'cloud_video_status_unavailable',
                f'中转站任务查询 HTTP {response.status_code}（{detail}）；保留原任务 ID',
            )

        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError('not a json object')
            state = str(payload.get('status') or '').strip().lower()
        except (ValueError, TypeError) as exc:
            raise AppError(502, 'cloud_video_status_unavailable', '中转站任务状态无法解析，保留原任务 ID') from exc

        states = {
            'queued': 'queued',
            'pending': 'queued',
            'processing': 'running',
            'running': 'running',
            'completed': 'generated',
            'succeeded': 'generated',
            'failed': 'failed',
            'cancelled': 'cancelled',
            'canceled': 'cancelled',
        }
        if state not in states:
            raise AppError(502, 'cloud_video_status_unavailable', f'中转站返回未知状态 {state!r}，保留原任务 ID')

        output_url: str | None = None
        if states[state] == 'generated':
            cos_url = str(payload.get('cos_url') or '').strip()
            video_url = str(payload.get('video_url') or '').strip()
            if cos_url:
                output_url = cos_url
            elif video_url:
                if video_url.startswith('/'):
                    output_url = snapshot['base_url'].rstrip('/') + video_url
                else:
                    output_url = video_url
            if not output_url:
                raise AppError(502, 'cloud_video_status_unavailable', '中转站任务已完成但缺少 cos_url / video_url')

        err_msg: str | None = None
        if states[state] == 'failed':
            err_obj = payload.get('error')
            if isinstance(err_obj, dict):
                err_msg = str(err_obj.get('message') or '').strip()
            elif isinstance(err_obj, str):
                err_msg = err_obj.strip()
            if not err_msg:
                err_msg = f'中转站任务失败（id={identifier}，预扣将自动退回）'
            if 'uploaded file was not found' in err_msg.lower() or '需要重新上传' in err_msg:
                _evict_key_cache(self._secret_hash)

        return {
            'provider_job_id': identifier,
            'status': states[state],
            'output_url': output_url,
            'raw': {
                'id': identifier,
                'status': state,
                'queue_status': payload.get('queue_status'),
                'progress': payload.get('progress'),
                'billing': payload.get('billing'),
                'seconds': payload.get('seconds'),
                'can_cancel': payload.get('can_cancel'),
            },
            'error': err_msg,
        }

    async def download(self, url: str) -> bytearray:
        """Download completed video: cos_url WITHOUT Authorization, relay video_url WITH Authorization."""
        if not isinstance(url, str) or not url.strip():
            raise AppError(422, 'unsafe_video_url', '缺少成片下载地址')
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise AppError(422, 'unsafe_video_url', '成片下载地址格式无效')

        relay_parsed = urlsplit(self._origin_snapshot()['base_url'])
        is_relay_origin = (
            parsed.scheme == relay_parsed.scheme
            and parsed.hostname == relay_parsed.hostname
            and parsed.port == relay_parsed.port
        )
        headers: dict[str, str] = {'Accept-Encoding': 'identity'}
        if is_relay_origin and self.secret:
            headers['Authorization'] = f'Bearer {self.secret}'

        max_bytes = 500 * 1024 * 1024
        last_err: Exception | None = None
        for attempt in range(3):
            content = bytearray()
            try:
                async with asyncio.timeout(300):
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(60.0, connect=20.0),
                        trust_env=False,
                        follow_redirects=True,
                    ) as client:
                        async with client.stream('GET', url, headers=headers) as response:
                            if response.status_code >= 500:
                                raise httpx.HTTPStatusError(
                                    f'HTTP {response.status_code}',
                                    request=response.request,
                                    response=response,
                                )
                            response.raise_for_status()
                            async for chunk in response.aiter_raw(chunk_size=64 * 1024):
                                if len(content) + len(chunk) > max_bytes:
                                    raise AppError(422, 'video_too_large', '云端视频超过 500 MiB 本地导入上限')
                                content.extend(chunk)
                if not content:
                    raise AppError(502, 'video_download_incomplete', '下载到的视频文件为空')
                return content
            except AppError:
                raise
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(2.0)

        raise AppError(502, 'video_download_failed', f'下载中转站成片失败：{last_err}')

    async def cancel(self, identifier: str) -> dict[str, Any]:
        snapshot = self._origin_snapshot()
        response = await service_request(
            self.settings,
            snapshot,
            'POST',
            '/v1/videos/' + quote(identifier, safe='') + '/cancel',
            self.secret,
            client_timeout=30.0,
        )
        if response.status_code >= 400:
            _, detail = _extract_relay_error(response)
            raise AppError(409, 'seedance_cancel_failed', f'中转站取消失败（HTTP {response.status_code}）：{detail}')
        try:
            return response.json()
        except (ValueError, TypeError):
            return {'id': identifier, 'status': 'cancelled'}
