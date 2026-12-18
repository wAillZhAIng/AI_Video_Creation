from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import ssl
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from sqlalchemy import select

from app.core.config import PROJECT_ROOT
from app.core.errors import AppError
from app.core.secrets import redact, reveal, storage_label
from app.models import AIService, ProjectServiceBinding
from app.models.entities import utcnow
from app.services.imports import pin_public_url
from app.core.trusted_service_origins import (confirmed_local_origin, is_trusted_local_service,
    is_local_provider, is_loopback_service, pin_local_service_url, service_origin)

MODULES = {'character_generation': {'comfyui','openai_compatible','cloud_draft'},
    'video_generation': {'comfyui','video_api','cloud_draft'}, 'final_assembly': {'ffmpeg'},
    'language_processing':{'openai_compatible','local_llm','cloud_draft'},
    'speech_recognition': {'local_asr'}, 'background_music': {'comfyui'},
    'dialogue_generation':{'local_runtime','openai_tts','cloud_draft'},
    'lip_sync':{'local_runtime','cloud_draft'},'video_upscale':{'comfyui','local_runtime','cloud_draft'},
    'quality_check':{'ffmpeg','openai_compatible','cloud_draft'}}

BUILTIN_VIDEO_WORKFLOWS = (
    {'id': 'native_h3_ref2va', 'label': 'MiniMax H3 原生 Ref2VA：Fast 4 / 标准 20 / 高质量 30'},
)
NATIVE_H3_FAST_WORKFLOW = PROJECT_ROOT / 'workflows/h3_ref2va_native_fast4_v2.json'


def normalize_service_settings(module, provider, base_url, options):
    options = dict(options)
    confirmed = confirmed_local_origin(base_url, options)
    if confirmed:
        options['local_service_origin'] = confirmed
    if module == 'video_generation' and provider == 'comfyui':
        options['workflow_profile'] = 'native_h3_ref2va'
        options['workflow_path'] = str(NATIVE_H3_FAST_WORKFLOW)
    return options


def validate_configuration(module, provider, base_url, options):
    if provider not in MODULES.get(module, set()):
        raise AppError(422, 'adapter_not_supported', '此业务模块尚未实现该服务适配器')
    if any(key.lower() in {'api_key', 'token', 'authorization', 'secret', 'password', 'headers'} for key in options):
        raise AppError(422, 'secret_in_settings', '密钥只能通过专用密码字段保存')
    allowed = {'timeout', 'concurrency', 'width', 'height', 'duration', 'candidate_model', 'text_encoder', 'vae', 'workflow_path', 'workflow_profile', 'local_service_origin', 'ffmpeg_path', 'ffprobe_path', 'fps', 'codec', 'audio_policy', 'image_api_format', 'video_contract','max_tokens','runtime_family','voice','response_format','max_prompt_characters'}
    if module == 'background_music':
        from app.services.background_music import GAIN_DB, validate_endpoint
        validate_endpoint(base_url)
        allowed = {'timeout', 'concurrency', 'music_gain_db'}
        gain = options.get('music_gain_db', GAIN_DB)
        if type(gain) not in (int, float) or not math.isfinite(gain) or not -42 <= gain <= -3:
            raise AppError(422, 'music_invalid_gain', '背景音乐混音音量须在 −42 至 −3 dB 之间')
    if set(options) - allowed or any(isinstance(value, (dict, list)) for value in options.values()):
        raise AppError(422, 'invalid_service_settings', '仅接受当前适配器定义的简单参数，禁止在普通配置中保存认证信息')
    if options.get('local_service_origin'):
        if provider not in {'comfyui', 'local_llm'}:
            raise AppError(422, 'local_confirmation_not_supported', '仅本地 ComfyUI 和本地语言服务可确认本地地址')
        confirmed_local_origin(base_url, options)
    if options.get('workflow_profile'):
        if provider != 'comfyui' or module != 'video_generation':
            raise AppError(422, 'workflow_profile_not_supported', '内置视频工作流仅用于 ComfyUI 视频服务')
        if options.get('workflow_profile') not in ('native_h3_ref2va',):
            raise AppError(422, 'workflow_profile_invalid', '视频生成仅支持原生 MiniMax H3 Ref2VA 直连工作流')
    if provider == 'video_api' and options.get('video_contract') not in (None, '', 'video-jobs-v1', 'wan26-i2v', 'lk888-h3-v2', 'seedance-relay-v1'):
        raise AppError(422, 'video_contract_invalid', '请选择已实现的视频接口契约')
    prompt_limit = options.get('max_prompt_characters')
    if prompt_limit is not None:
        if provider != 'video_api' or options.get('video_contract') != 'video-jobs-v1':
            raise AppError(422, 'prompt_limit_not_configurable', '仅自定义云端视频契约可填写字数上限；专用适配器按接口限制，本地视频不设应用层字数上限')
        if type(prompt_limit) is not int or prompt_limit < 1:
            raise AppError(422, 'invalid_prompt_limit', '云端提示词字数上限必须为正整数或留空')
    if provider == 'video_api' and options.get('video_contract') == 'lk888-h3-v2':
        target = urlsplit(base_url)
        if target.scheme != 'https' or target.hostname not in ('api.lk888.ai', 'api.vectron.meta-stone.com') or target.port not in (None, 443) or target.path.rstrip('/') not in ('', '/v1', '/v2', '/v2/video_generation'):
            raise AppError(422, 'lk888_endpoint_invalid', 'MiniMax H3 V2 请选择 https://api.lk888.ai/v1 或 https://api.vectron.meta-stone.com/v2')
    if provider == 'video_api' and options.get('video_contract') == 'seedance-relay-v1':
        from app.services.seedance_relay import relay_origin_snapshot
        relay_origin_snapshot({'base_url': base_url})
    if provider == 'video_api' and options.get('video_contract') == 'wan26-i2v' and urlsplit(base_url).path.rstrip('/') != '/api/v1':
        raise AppError(422, 'wan_endpoint_invalid', '万相 2.6 请使用供应商原生 /api/v1 地址，不要填写聊天接口 /compatible-mode/v1')
    if provider == 'local_asr':
        try:
            url = urlsplit(base_url)
            valid = (url.scheme in {'http','https'} and is_loopback_service(base_url) and url.port
                     and url.path in {'','/'} and url.username is None and url.password is None
                     and not (url.query or url.fragment))
        except ValueError:
            valid = False
        if not valid or set(options) - {'timeout','concurrency'}:
            raise AppError(422, 'speech_recognition_local_only', '语音识别请填写带端口的本机服务地址，音轨仅在本机处理')
    elif provider=='local_runtime':
        if base_url or set(options)-{'timeout','concurrency','runtime_family'}:raise AppError(422,'runtime_fixed_configuration','本地运行时只接受已登记family，不接受路径、命令或URL')
        if options.get('runtime_family') not in {'cosyvoice3','indextts25','latentsync15'}:raise AppError(422,'runtime_adapter_missing','此family没有固定CLI适配器')
        if options.get('runtime_family')=='indextts25' and module!='dialogue_generation':raise AppError(422,'runtime_module_mismatch','IndexTTS 2.5 仅用于角色配音模块')
    elif provider=='cloud_draft' and not base_url:
        pass  # An explicitly unavailable draft need not invent a live endpoint.
    elif provider != 'ffmpeg':
        url = urlsplit(base_url)
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise AppError(422, 'invalid_service_url', '服务地址必须是 HTTP(S)，禁止嵌入凭据、查询参数或片段')
        allow_http_cloud = (provider == 'video_api' and options.get('video_contract') == 'seedance-relay-v1')
        if provider not in ('comfyui','local_llm') and url.scheme != 'https' and not allow_http_cloud:
            raise AppError(422, 'cloud_https_required', '云端兼容服务必须使用 HTTPS')
        trusted_local = is_trusted_local_service(base_url, options) if provider in {'comfyui', 'local_llm'} else False
        if provider == 'comfyui' and url.scheme == 'http' and url.hostname not in ('127.0.0.1', 'localhost', '::1') and not trusted_local:
            raise AppError(422, 'local_comfy_only', '请在服务设置中确认此宿主机或局域网本地地址，再保存 ComfyUI 配置')
        if provider=='local_llm' and url.hostname not in ('127.0.0.1','localhost','::1') and not trusted_local:raise AppError(422,'local_llm_loopback','请确认此本地语言服务地址；只允许环回或明确确认的宿主网关、私网及本机服务名称')
        if provider=='openai_tts' and (url.hostname!='api.openai.com' or url.path.rstrip('/')!='/v1'):raise AppError(422,'official_tts_endpoint','OpenAI语音适配器只使用官方https://api.openai.com/v1')
    elif base_url:
        raise AppError(422, 'ffmpeg_has_no_url', '本地 FFmpeg 不使用 base_url 或模型列表')
    try:
        raw_timeout = options.get('timeout', None)
        timeout = None if raw_timeout is None else int(raw_timeout)
        concurrency=int(options.get('concurrency',1))
        dimensions={field:int(options[field]) for field in ('width','height') if field in options}
    except (TypeError,ValueError,OverflowError) as exc:
        raise AppError(422,'invalid_numeric_settings','超时、并发和分辨率必须是有效数字') from exc
    if timeout is not None and timeout < 3:
        raise AppError(422, 'invalid_timeout', '请求超时留空表示无上限；设置数值时须至少为 3 秒')
    if not 1 <= concurrency <= (1 if provider in ('comfyui','ffmpeg','local_runtime','local_llm','local_asr') else 4):
        raise AppError(422, 'invalid_concurrency', '本地 GPU/渲染默认串行；云端并发上限为 4')
    # Unknown options are never passed directly into shell commands or headers.
    for field in ('width', 'height'):
        if field in dimensions and (not 128 <= dimensions[field] <= 3840 or dimensions[field] % 8):
            raise AppError(422, 'invalid_dimensions', '宽高必须为 128–3840 的 8 倍数')


def public_service(service):
    return {'id': service.id, 'module': service.module, 'name': service.name, 'provider': service.provider,
            'base_url': service.base_url, 'enabled': service.enabled, 'is_default': service.is_default,
            'default_model': service.default_model, 'models': service.models_json, 'settings': service.settings_json,
            'capabilities': service.capabilities_json, 'last_test': service.last_test_json,
            'last_success_at': service.last_success_at.isoformat() if service.last_success_at else None,
            'has_api_key': bool(service.encrypted_secret), 'api_key_mask': '***' if service.encrypted_secret else '',
            'key_storage': storage_label(service.encrypted_secret),
            'trusted_local_endpoint': service.provider in {'comfyui', 'local_llm', 'local_asr'} and is_local_provider(service.provider, service.base_url, service.settings_json),
            'revision': service.revision, 'created_at': service.created_at.isoformat()}


def service_snapshot(service, model_id=None):
    return {'service_id': service.id, 'service_revision': service.revision, 'provider': service.provider,
            'name': service.name, 'module': service.module, 'base_url': service.base_url,
            'model_id': model_id or service.default_model, 'settings': dict(service.settings_json),
            'is_cloud': not is_local_provider(service.provider, service.base_url, service.settings_json),
            'captured_at': utcnow().isoformat()}


def resolve_service(session, module, service_id=None, project_id=None, model_id=None):
    if not service_id and project_id:
        binding = session.scalar(select(ProjectServiceBinding).where(ProjectServiceBinding.project_id == project_id, ProjectServiceBinding.module == module))
        if binding:
            service_id, model_id = binding.service_id, model_id or binding.model_id
    service = session.get(AIService, service_id) if service_id else session.scalar(select(AIService).where(AIService.module == module, AIService.is_default.is_(True)))
    if not service or not service.enabled or service.module != module:
        raise AppError(409, 'service_not_configured', '请为当前业务选择并启用一个有效服务配置')
    return service, service_snapshot(service, model_id)


def seed_local_services(session, settings):
    from app.models import DeletionTask
    deleted_modules = {r['values'].get('module') for task in session.scalars(select(DeletionTask)) if task.status not in ('planned','database_failed','restored') for r in task.plan_json.get('records',[]) if r['table']=='ai_services'}
    for module, name, provider, model, options in [
        ('character_generation', '本机人物素材 · ComfyUI', 'comfyui', 'flux-2-klein-4b-fp8.safetensors', {'timeout': None, 'concurrency': 1, 'width': 832, 'height': 1024, 'candidate_model': 'flux-2-klein-4b-fp8.safetensors', 'text_encoder': 'qwen_3_4b.safetensors', 'vae': 'flux2-vae.safetensors'}),
        ('video_generation', '本机 MiniMax H3 Ref2VA', 'comfyui', 'minimax_h3_ref2va_pruned_w6a8.safetensors', {'timeout': None, 'concurrency': 1, 'width': 640, 'height': 384, 'duration': 5, 'workflow_profile': 'native_h3_ref2va', 'workflow_path': str(NATIVE_H3_FAST_WORKFLOW)}),
        ('final_assembly', '本机 FFmpeg', 'ffmpeg', '', {'timeout': None, 'concurrency': 1, 'ffmpeg_path': settings.ffmpeg_path, 'ffprobe_path': settings.ffprobe_path, 'width': 640, 'height': 384, 'fps': 24, 'codec': 'libx264', 'audio_policy': 'preserve'})]:
        if provider == 'comfyui' and not settings.seed_local_model_services:
            continue
        services = list(session.scalars(select(AIService).where(AIService.module == module)))
        if module not in deleted_modules and not services:
            session.add(AIService(module=module, name=name, provider=provider, base_url='' if provider == 'ffmpeg' else settings.comfyui_base_url, is_default=True, default_model=model, settings_json=options))
            continue
        if module != 'video_generation':
            continue
    session.commit()


async def service_request(settings, snapshot, method, endpoint, secret='', *, client_timeout=None, extra_headers=None, **kwargs):
    base = snapshot['base_url'].rstrip('/')
    url = base + endpoint
    parsed = urlsplit(url)
    headers = {'Authorization': 'Bearer ' + secret} if secret else {}
    # Only the official asynchronous video-task switch is supported. Never
    # allow caller-controlled authorization, host, or other arbitrary headers.
    if extra_headers is not None:
        if extra_headers != {'X-DashScope-Async': 'enable'}:
            raise AppError(422, 'unsupported_service_headers', '不支持此服务请求头')
        headers.update(extra_headers)
    extensions = {}
    provider = snapshot.get('provider')
    if provider == 'local_asr' and not is_loopback_service(base):
        raise AppError(422, 'speech_recognition_local_only', '语音识别请求只能发给本机服务')
    trusted_local = provider in {'comfyui', 'local_llm', 'local_asr'} and is_local_provider(provider, base, snapshot.get('settings'))
    if trusted_local:
        if service_origin(url) != service_origin(base):
            raise AppError(422, 'service_origin_changed', '本地服务请求不能跳转到其他地址')
        url, sni, host = await asyncio.to_thread(pin_local_service_url, url)
        headers['Host'] = host
        extensions['sni_hostname'] = sni
    else:
        restricted = replace(settings, allow_external_doc_import=True, doc_import_allowed_hosts=(parsed.hostname,))
        target, sni, host = await asyncio.to_thread(pin_public_url, url, restricted)
        headers['Host'] = host
        extensions['sni_hostname'] = sni
        url = target
    configured_timeout = snapshot.get('settings', {}).get('timeout')
    timeout = None if configured_timeout is None else float(configured_timeout)
    if client_timeout is not None:
        timeout = client_timeout
    async with httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False) as client:
        response = await client.request(method, url, headers=headers, extensions=extensions, **kwargs)
        if 300 <= getattr(response, 'status_code', 200) < 400:
            raise AppError(422, 'service_redirect_refused', '模型服务返回了重定向；请直接配置最终服务地址，系统不会转发密钥到其他地址')
        return response


async def download_public_video(settings, url, *, max_bytes=500*1024*1024):
    """Stream a signed public HTTPS video; never forward provider credentials."""
    try:
        parsed = urlsplit(url) if isinstance(url, str) else None
        if (not parsed or parsed.scheme != 'https' or not parsed.hostname or
                parsed.username is not None or parsed.password is not None or parsed.fragment or '#' in url):
            raise ValueError('invalid video URL')
        _ = parsed.port
    except (ValueError, TypeError) as error:
        raise AppError(422, 'unsafe_video_url', '云端输出必须是可公开访问的 HTTPS 视频地址') from error
    if not isinstance(max_bytes,int) or max_bytes <= 0:
        raise ValueError('max_bytes must be a positive integer')
    restricted = replace(settings, allow_external_doc_import=True, doc_import_allowed_hosts=(parsed.hostname,))
    target, sni, host = await asyncio.to_thread(pin_public_url, url, restricted)
    content=bytearray()
    try:
        async with asyncio.timeout(300):
            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0), trust_env=False, follow_redirects=False) as client:
                async with client.stream('GET', target, headers={'Host':host,'Accept-Encoding':'identity'},
                                         extensions={'sni_hostname':sni}) as response:
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise AppError(502, 'video_download_incomplete', '云端视频下载响应不是完整文件')
                    encoding=response.headers.get('content-encoding','').strip().lower()
                    if encoding not in ('','identity'):
                        raise AppError(422, 'video_download_encoding', '云端视频使用不支持的压缩传输编码')
                    length=response.headers.get('content-length')
                    if length:
                        try:
                            declared=int(length)
                        except ValueError as error:
                            raise AppError(502,'video_download_invalid_length','云端视频长度响应无效') from error
                        if declared<0:raise AppError(502,'video_download_invalid_length','云端视频长度响应无效')
                        if declared>max_bytes:raise AppError(422,'video_too_large','云端视频超过 500 MiB 本地导入上限')
                    async for chunk in response.aiter_raw(chunk_size=64*1024):
                        if len(content)+len(chunk)>max_bytes:
                            raise AppError(422,'video_too_large','云端视频超过 500 MiB 本地导入上限')
                        content.extend(chunk)
    except TimeoutError as error:
        raise AppError(504,'video_download_timeout','云端视频下载超过总时限；可保留任务 ID 并稍后核对') from error
    return content


def ffmpeg_probe(options):
    executable = str(options.get('ffmpeg_path', ''))
    if Path(executable).name.lower() not in ('ffmpeg', 'ffmpeg.exe'):
        raise AppError(422, 'invalid_ffmpeg', '请选择 FFmpeg 可执行文件')
    result = {}
    for name, args in [('version', ['-version']), ('encoders', ['-hide_banner', '-encoders']), ('transitions', ['-hide_banner', '-h', 'filter=xfade'])]:
        output = subprocess.run([executable, *args], capture_output=True, encoding='utf-8', errors='replace', timeout=15, shell=False)
        if output.returncode:
            raise AppError(422, 'ffmpeg_probe_failed', 'FFmpeg 检测失败')
        result[name] = output.stdout
    return result


def _exception_contains(error, kind):
    """Inspect the exception chain without exposing URLs, headers or secrets."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, kind):
            return True
        pending.extend(value for value in (current.__cause__, current.__context__) if value is not None)
        pending.extend(value for value in current.args if isinstance(value, BaseException))
    return False


def _probe_failure(error):
    """Give actionable, deliberately bounded diagnostics; never return provider bodies."""
    if isinstance(error, AppError):
        return error.code, error.message
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status == 401:
            return 'authentication_failed', '服务返回 HTTP 401：认证未通过，请检查 API Key 和服务地址；未执行生成。'
        if status == 403:
            return 'permission_denied', '服务返回 HTTP 403：账号、密钥权限或服务地区可能受限，请核对供应商权限；未执行生成。'
        if status == 429:
            return 'rate_limited', '服务返回 HTTP 429：请求频率或额度受限，请检查供应商配额后重试；未执行生成。'
        if status >= 500:
            return 'provider_error', f'服务返回 HTTP {status}：供应商暂时出错，请稍后重试；未执行生成。'
        if 300 <= status < 400:
            return 'redirect_not_followed', f'服务返回 HTTP {status} 重定向；请填写供应商实际 API 地址，连接测试不会自动转发密钥。'
        return 'http_error', f'服务返回 HTTP {status}：请核对 API 地址和接口要求；未执行生成。'
    if isinstance(error, (httpx.TimeoutException, subprocess.TimeoutExpired)):
        return 'timeout', '连接测试超时，请检查服务地址、网络和服务状态；未执行生成。'
    if _exception_contains(error, ssl.SSLError):
        return 'tls_error', 'TLS 安全连接失败，请检查证书、系统时间和服务地址；未执行生成。'
    if isinstance(error, httpx.ConnectError):
        return 'connection_failed', '无法连接服务，请检查地址、网络及服务是否可访问；未执行生成。'
    if isinstance(error, httpx.HTTPError):
        return 'network_error', '网络请求失败，请检查连接和服务状态；未执行生成。'
    if isinstance(error, ValueError):
        return 'invalid_response', '服务返回了无法识别的数据格式；请检查该地址是否为兼容的 API 入口。'
    return 'probe_error', '连接检查未完成，请检查服务配置及运行环境；未执行生成。'


async def probe_service(service, settings):
    from app.services import super_resolution

    started = time.perf_counter()
    snapshot = service_snapshot(service)
    secret = reveal(service.encrypted_secret)
    result = {'status': 'failed', 'http_status': None, 'capabilities': {}, 'models': [], 'checked_at': utcnow().isoformat()}
    try:
        if service.provider=='cloud_draft':
            result.update(status='unsupported',error='此云端档案没有执行适配器；未发请求，不能选择为已验证服务')
        elif service.module == 'background_music':
            from app.services.background_music import probe_model
            capability = await probe_model(settings, snapshot)
            result.update(status='connected', http_status=200,
                          models=[{'id': snapshot['model_id'], 'source': '已安装的本机 ACE-Step 权重'}],
                          notice='模型已就绪。含配乐指令的剧本会在合成时使用此服务。',
                          capabilities={'background_music': capability})
        elif service.provider == 'local_asr':
            from app.services.speech_recognition import service_health
            health = await service_health(settings, snapshot)
            result.update(status='connected', http_status=200, model_sha256=health['model_sha256'],
                          models=[{'id':health['model_id'], 'source':'本机 Whisper 已加载'}],
                          notice='本地识别模型已就绪。设为默认后，视频生剧本会自动识别音轨语言。',
                          capabilities={'speech_recognition': {'state':'detected', 'model_id':health['model_id'],
                                                              'source':'离线模型的实际健康回执'}})
        elif service.module == 'video_upscale' and super_resolution.matches_service(service.provider, service.default_model, service.base_url):
            runtime = await asyncio.to_thread(super_resolution.status, settings, service.default_model)
            result.update(status='connected' if runtime['state'] == 'verified' else 'unavailable',
                capabilities={'video_upscale': {'state': runtime['state'], 'model_id': runtime['model'],
                    'source': 'Verified local Real-ESRGAN render',
                    'verified_resolutions': runtime['verified_resolutions'], 'verified_aspect_ratios': runtime['verified_aspect_ratios']}})
        elif service.provider=='local_runtime':
            from app.services.runtime_registry import manifest_status
            runtime=await asyncio.to_thread(manifest_status, service.settings_json.get('runtime_family', ''), settings)
            result.update(status='connected' if runtime['state']=='verified' else 'unavailable',runtime=runtime,
                capabilities={slot:{'state':runtime['state'],'model_id':runtime.get('manifest',{}).get('model_id'),'source':'fixed deployment manifest and actual decoded smoke output'} for slot in runtime.get('manifest',{}).get('task_capabilities',[])})
        elif service.provider == 'ffmpeg':
            details = await asyncio.to_thread(ffmpeg_probe, service.settings_json)
            result.update(status='connected', version=details['version'].splitlines()[0], source='actual local ffmpeg -version/-encoders/filter=xfade', capabilities={name: {'state': 'detected', 'source': 'FFmpeg output'} for name, exists in [('h264', 'libx264' in details['encoders']), ('aac', ' AAC ' in details['encoders'] or 'aac ' in details['encoders']), ('transitions', 'slideleft' in details['transitions'])] if exists})
        elif service.provider == 'comfyui':
            response = await service_request(settings, snapshot, 'GET', '/object_info', secret, client_timeout=10.0)
            result['http_status'] = response.status_code
            response.raise_for_status()
            nodes = response.json()
            if not isinstance(nodes, dict):
                raise ValueError('ComfyUI object_info must be an object')
            result.update(status='reachable', reachable=True)
            def choices(node, field):
                value = nodes.get(node, {}).get('input', {}).get('required', {}).get(field, [[]])[0]
                return value if isinstance(value, list) else []
            checkpoint = choices('CheckpointLoaderSimple', 'ckpt_name')
            diffusion = choices('UNETLoader', 'unet_name')
            models = checkpoint + diffusion if service.module == 'character_generation' else diffusion
            capabilities = {}
            required_edit = ('ReferenceLatent', 'Flux2Scheduler', 'VAELoader', 'CLIPLoader', 'UNETLoader', 'LoadImage')
            if service.module == 'character_generation':
                candidate=service.settings_json.get('candidate_model') or service.default_model
                klein_nodes=('UNETLoader','CLIPLoader','VAELoader','CLIPTextEncode','ConditioningZeroOut','CFGGuider','KSamplerSelect','RandomNoise','EmptyFlux2LatentImage','Flux2Scheduler','SamplerCustomAdvanced','VAEDecode','SaveImage')
                if candidate=='flux-2-klein-4b-fp8.safetensors' and candidate in diffusion and all(name in nodes for name in klein_nodes) and service.settings_json.get('text_encoder') in choices('CLIPLoader','clip_name') and service.settings_json.get('vae') in choices('VAELoader','vae_name'):
                    capabilities['text_to_image']={'state':'detected','source':'native Klein text-to-image nodes + installed selected models','model_id':candidate}
                elif candidate in checkpoint and 'KSampler' in nodes:
                    capabilities['text_to_image'] = {'state': 'detected', 'source': 'object_info SDXL loader/sampler'}
                if all(name in nodes for name in required_edit) and service.default_model in diffusion and service.settings_json.get('text_encoder') in choices('CLIPLoader', 'clip_name') and service.settings_json.get('vae') in choices('VAELoader', 'vae_name'):
                    capabilities['reference_image'] = {'state': 'detected', 'source': 'native ReferenceLatent + installed selected models'}
            elif service.module == 'video_generation':
                try:
                    from app.services.providers import native_ref2va_workflow_path

                    invalid_tiers = []
                    for steps in (4, 20, 30):
                        graph = json.loads(native_ref2va_workflow_path({'steps': steps}).read_text(encoding='utf-8'))
                        prompt, mapping = graph['prompt'], graph['_video_factory']
                        valid = (mapping.get('mode') == 'reference_to_video'
                                 and bool(mapping.get('reference_paths'))
                                 and any(node['class_type'] == 'MiniMaxH3ReferenceToVideo' for node in prompt.values()))
                        selected_models = []
                        for node in prompt.values():
                            valid = valid and node['class_type'] in nodes
                            for key in ('unet_name', 'clip_name', 'vae_name'):
                                if key in node['inputs']:
                                    valid = valid and node['inputs'][key] in choices(node['class_type'], key)
                                    if key == 'unet_name':
                                        selected_models.append(node['inputs'][key])
                        if not valid or service.default_model not in selected_models:
                            invalid_tiers.append(steps)
                    if not invalid_tiers:
                        capabilities['reference_to_video'] = {'state':'detected','source':'configured native H3 graph; all nodes and exact loader models detected'}
                        capabilities['revision'] = {'state':'detected','source':'same-reference regeneration; no pixel-local editing'}
                    else:
                        tiers = ' / '.join(str(steps) for steps in invalid_tiers)
                        result['workflow_error'] = f'选定模型与 {tiers} Step R2V 工作流节点/权重未全部匹配，能力保持未验证'
                except (OSError,ValueError,KeyError,TypeError):
                    result['workflow_error'] = '无法验证 Fast 4、标准 20 或高质量 30 Step R2V 工作流文件'
            result.update(status='connected', models=[{'id': model, 'source': 'ComfyUI object_info loader choices'} for model in dict.fromkeys(models)], capabilities=capabilities, source='GET /object_info; node/file detection is distinct from actual inference')
            result['reachable'] = True
            if result.get('workflow_error'):
                result.update(status='reachable', error=result['workflow_error'] + '；请核对所选内置工作流、安装对应节点与权重后重试', diagnostic_code='comfy_workflow_not_ready', generation_ready=False)
            elif service.module == 'character_generation' and not capabilities:
                result.update(status='reachable', error='ComfyUI 可以连接，但所选图像模型、编码器、VAE或必要节点不齐；请按已安装权重填写模型后重试', diagnostic_code='comfy_image_not_ready', generation_ready=False)
        else:
            probe_snapshot = snapshot
            probe_path = '/models'
            is_vectron_h3 = (
                service.provider == 'video_api'
                and 'api.vectron.meta-stone.com' in str(snapshot.get('base_url') or '')
            )
            is_seedance_relay = (
                service.provider == 'video_api'
                and service.settings_json.get('video_contract') == 'seedance-relay-v1'
            )
            if is_vectron_h3:
                from urllib.parse import urlunsplit
                p_url = urlsplit(str(snapshot.get('base_url') or ''))
                probe_snapshot = {**snapshot, 'base_url': urlunsplit((p_url.scheme, p_url.netloc, '', '', ''))}
                probe_path = '/v2/query/video_generation'
            elif is_seedance_relay:
                from app.services.seedance_relay import relay_origin_snapshot
                probe_snapshot = relay_origin_snapshot(snapshot)
                probe_path = '/v1/usage?days=1'
            elif service.provider == 'video_api' and service.settings_json.get('video_contract') == 'wan26-i2v':
                base = snapshot['base_url'].rstrip('/')
                if not base.endswith('/api/v1'):
                    raise AppError(422, 'wan_endpoint_invalid', '万相 2.6 请使用供应商原生 /api/v1 地址')
                probe_snapshot = {**snapshot, 'base_url': base[:-len('/api/v1')] + '/compatible-mode/v1'}
                result['model_list_source'] = 'same provider origin, OpenAI-compatible /models; not a video task test'
            response = await service_request(settings, probe_snapshot, 'GET', probe_path, secret, client_timeout=10.0)
            result['http_status'] = response.status_code
            if service.provider == 'video_api':
                contract = service.settings_json.get('video_contract', '')
                verified_contract = (is_vectron_h3 or is_seedance_relay) and response.status_code == 200
                result['video_contract'] = {'configured': contract or None, 'state': 'verified' if verified_contract else 'unverified',
                    'source': ('GET /v1/usage 认证与余额已验证' if is_seedance_relay else ('GET /v2/query/video_generation 认证与端点连通性已验证' if is_vectron_h3 else '模型列表检查不验证 /video/jobs 协议或视频生成能力'))}
            if is_vectron_h3 and response.status_code == 200:
                result.update(
                    status='connected',
                    models=[{'id': 'MiniMax/MiniMax-H3', 'source': 'Meta-Stone Vectron H3 v2'}],
                    capabilities={'reference_to_video': {'state': 'detected', 'source': 'Meta-Stone Vectron /v2/query/video_generation auth verified'}},
                    notice='Meta-Stone Vectron API Key 认证通过，已就绪（模型：MiniMax/MiniMax-H3，支持 480P / 768P）。',
                )
            elif is_seedance_relay and response.status_code == 200:
                from app.services.seedance_relay import MODEL_SPECS
                usage_payload = response.json() if response.content else {}
                bal = usage_payload.get('balance') if isinstance(usage_payload, dict) else None
                if bal is None and isinstance(usage_payload, dict):
                    bal = usage_payload.get('remaining')
                bal_str = f'，当前钱包余额：{bal} 元' if bal is not None else ''
                result.update(
                    status='connected',
                    models=[{'id': mid, 'source': 'Seedance Relay v1 documented catalog'} for mid in MODEL_SPECS.keys()],
                    capabilities={'reference_to_video': {'state': 'detected', 'source': 'Seedance Relay GET /v1/usage auth verified'}},
                    notice=f'Seedance 视频中转站 API Key 认证通过，已就绪{bal_str}（支持 hua 2.5 / hua2.5flash720p / happywan / pixverse v7 等 9 个模型）。',
                )
            elif response.status_code in (404, 405):
                result.update(status='reachable', error='服务器有响应，但此地址未提供 /models；请核对 API 地址并手动填写模型 ID。认证和生成能力均未验证。', model_list='not_available', diagnostic_code='model_list_unavailable')
            else:
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
                    raise ValueError('model-list response format is not supported')
                result.update(status='connected', models=[{'id': str(row['id']), 'source': 'provider GET /models'} for row in payload.get('data', []) if isinstance(row, dict) and 'id' in row], capabilities={key: {'state': 'unverified', 'source': 'listing models does not prove generation support'} for key in ('text_to_image', 'reference_image') if service.module == 'character_generation'})
                result['notice'] = ('模型列表请求成功；该检查不证明视频任务协议或视频生成可用。' if service.provider == 'video_api'
                                    else '模型列表请求成功；该检查不证明具体生成能力可用。')
                if service.provider == 'video_api' and service.settings_json.get('video_contract') == 'wan26-i2v':
                    if service.default_model and service.default_model not in {entry['id'] for entry in result['models']}:
                        result['notice'] = '认证和模型列表请求成功，但列表未列出所选万相模型；请在供应商控制台确认模型权限，生成能力仍未验证。'
    except (httpx.HTTPError, ValueError, OSError, subprocess.TimeoutExpired, AppError) as exc:
        result['diagnostic_code'], result['error'] = _probe_failure(exc)
        if service.provider == 'comfyui' and isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 403:
            result.update(diagnostic_code='local_client_rejected',
                          error='本地节点拒绝了当前客户端（HTTP 403）。请在原生节点日志核对来源 IP，配置 allowed_clients 和防火墙；不要填写云端 API 密钥。')
    result['elapsed_ms'] = round((time.perf_counter() - started) * 1000, 1)
    return redact(result, secret)
