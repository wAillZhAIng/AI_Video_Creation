"""Tests for hybrid Atomic Segment ID script normalizer, cache persistence, circuit breaker, and preflight guard."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.db import Base
from app.models.script_cache import ScriptParseCache  # noqa: F401
from app.services.resilience import CircuitBreaker
from app.services.script_normalizer import (
    LLMNormalizerClient,
    ScriptParseGuardError,
    apply_effective_render_rules,
    compute_parse_cache_key,
    inspect_script_preview,
    resolve_script_parse,
    segment_script_atoms,
    upsert_cached_parse,
    validate_and_reconstruct_from_plan,
)


def _memory_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)()


def test_deterministic_fast_path_skips_llm() -> None:
    raw = """脚本一：圣诞解压测试
物理与硬性规范
产品必须保留三颗实体纽扣。
严禁出现任何水印。
【00:00-00:03】 – 摄影与构图: 俯拍特写。 – 视觉与动作: 双手按压姜饼人。 – 照明与氛围: 暖光。 – 音频与文字: 清脆咔嚓声。
【00:03-00:06】 – 摄影与构图: 中近景。 – 视觉与动作: 展示红色礼盒。 – 照明与氛围: 自然光。 – 音频与文字: 轻敲纸盒声。
"""

    class _BoomClient(LLMNormalizerClient):
        def classify_segments(self, segments):
            raise AssertionError("Deterministic fast-path must never call LLM")

    session = _memory_session()
    parsed = resolve_script_parse(
        session,
        raw,
        allow_llm_fallback=True,
        llm_client=_BoomClient(api_url="http://x", api_key="k", model_id="m"),
    )
    assert parsed["parse_mode"] == "deterministic"
    assert len(parsed["shots"]) == 2
    assert [s["duration_seconds"] for s in parsed["shots"]] == [3.0, 3.0]


def test_atomic_segment_id_reconstruction_multi_role_and_negative_safeguard() -> None:
    raw = (
        "Promo Concept: Winter Desk Stress Relief\n"
        "Global Rules\n"
        "产品必须保留三颗实体纽扣，人物右手佩戴银色机械腕表。\n"
        "Shot 1 (0:00 - 0:04)\n"
        "特写双手挤压圣诞树捏捏乐，保留真实脆裂音效，禁止背景音乐。\n"
        "Shot 2 (0:04 - 0:08)\n"
        "镜头缓慢推进展示礼盒全貌，全程无水印。"
    )
    segments = segment_script_atoms(raw)
    assert len(segments) == 7
    # Python computes exact char offsets matching raw slices
    norm_raw = raw.replace("\r\n", "\n").strip()
    for seg in segments:
        assert norm_raw[seg.start_char : seg.end_char] == seg.text

    # Simulate LLM intentionally forgetting to tag S5's negative clause ("禁止背景音乐")
    plan = {
        "title_segments": [1],
        "ignored_header_segments": [2],
        "global_context_segments": [3],
        "global_negative_segments": [],
        "aspect_ratio": "9:16",
        "shots": [
            {
                "order": 1,
                "start_seconds": 0.0,
                "end_seconds": 4.0,
                "duration_seconds": 4.0,
                "scene_title": "Shot 1",
                "header_segments": [4],
                "visual_segments": [5],
                "audio_segments": [5],  # multi-role segment allowed
            },
            {
                "order": 2,
                "start_seconds": 4.0,
                "end_seconds": 8.0,
                "duration_seconds": 4.0,
                "scene_title": "Shot 2",
                "header_segments": [6],
                "visual_segments": [7],
            },
        ],
    }
    res = validate_and_reconstruct_from_plan(raw, segments, plan, model_id="qwen-plus")
    assert res["parse_mode"] == "llm_atomic"
    assert res["trace"]["coverage_ratio"] == 1.0
    assert len(res["shots"]) == 2
    assert "三颗实体纽扣" in res["shots"][0]["visual_prompt"]
    assert "双手挤压圣诞树捏捏乐" in res["shots"][0]["visual_prompt"]
    # Secondary deterministic safeguard MUST recover both negative clauses even though LLM left negative_segments empty
    assert "禁止背景音乐" in res["shots"][0]["negative_prompt"]
    assert "无水印" in res["shots"][1]["negative_prompt"]

    # Layer 3 (Effective Render Prompt) decoupled from normalized cache
    eff_ambient, audit_a = apply_effective_render_rules(res, audio_mode="ambient_only")
    eff_mute, audit_m = apply_effective_render_rules(res, audio_mode="mute")
    assert "禁止背景音乐" not in eff_ambient["shots"][0]["audio_direction"]
    assert eff_mute["shots"][0]["audio_direction"] == ""
    assert len(audit_a) >= 1 and len(audit_m) >= 1
    # Original normalized dict must remain untouched
    assert "禁止背景音乐" in res["shots"][0]["audio_direction"]


def test_atomic_validator_rejects_incomplete_or_illegal_plans() -> None:
    raw = "Shot 1 (0-3s)\n人物拿起杯子展示。\nShot 2 (3-6s)\n镜头拉远。"
    segments = segment_script_atoms(raw)

    # 1. Missing segment S4 -> rejected
    with pytest.raises(ScriptParseGuardError) as exc1:
        validate_and_reconstruct_from_plan(
            raw,
            segments,
            {
                "shots": [
                    {"order": 1, "start_seconds": 0, "end_seconds": 3, "header_segments": [1], "visual_segments": [2]},
                    {"order": 2, "start_seconds": 3, "end_seconds": 6, "header_segments": [3], "visual_segments": []},
                ]
            },
        )
    assert exc1.value.code == "llm_plan_incomplete_coverage"

    # 2. Unknown segment ID 99 -> rejected
    with pytest.raises(ScriptParseGuardError) as exc2:
        validate_and_reconstruct_from_plan(
            raw,
            segments,
            {"shots": [{"order": 1, "header_segments": [1], "visual_segments": [2, 3, 4, 99]}]},
        )
    assert exc2.value.code == "llm_plan_unknown_id"

    # 3. Non-monotonic timeline -> rejected
    with pytest.raises(ScriptParseGuardError) as exc3:
        validate_and_reconstruct_from_plan(
            raw,
            segments,
            {
                "shots": [
                    {"order": 1, "start_seconds": 5, "end_seconds": 8, "header_segments": [1], "visual_segments": [2]},
                    {"order": 2, "start_seconds": 2, "end_seconds": 4, "header_segments": [3], "visual_segments": [4]},
                ]
            },
        )
    assert exc3.value.code == "llm_plan_non_monotonic"


def test_cache_key_completeness_and_offline_cache_hit() -> None:
    raw = "Shot 1 (0:00-0:04)\n手部特写按压产品。\nShot 2 (0:04-0:08)\n桌面平拍展示礼盒。"
    k1 = compute_parse_cache_key(raw, model_id="qwen-plus")
    k2 = compute_parse_cache_key(raw, model_id="qwen-max")
    k3 = compute_parse_cache_key(raw, model_id="qwen-plus", schema_version="norm-schema-v2")
    assert k1 != k2
    assert k1 != k3

    session = _memory_session()
    # Before cache exists: strict_multishot_guard blocks ambiguous unknown multi-shot script (single-item isolation)
    with pytest.raises(ScriptParseGuardError) as exc:
        resolve_script_parse(session, raw, allow_llm_fallback=False, strict_multishot_guard=True)
    assert exc.value.code == "feishu_script_parse_ambiguous"
    assert inspect_script_preview(session, raw)["parse_status"] == "needs_normalization"

    # Persist verified normalized result into ScriptParseCache (simulating Windows sync-time upload)
    segs = segment_script_atoms(raw)
    plan = {
        "shots": [
            {"order": 1, "start_seconds": 0, "end_seconds": 4, "header_segments": [1], "visual_segments": [2]},
            {"order": 2, "start_seconds": 4, "end_seconds": 8, "header_segments": [3], "visual_segments": [4]},
        ]
    }
    norm = validate_and_reconstruct_from_plan(raw, segs, plan, model_id="qwen-plus")
    upsert_cached_parse(session, raw_text=raw, normalized_parsed=norm, model_id="qwen-plus", parse_mode="llm_atomic")
    session.commit()

    # Now offline GPU render resolves 100% from persisted cache with zero external API call
    hit = resolve_script_parse(session, raw, allow_llm_fallback=False, strict_multishot_guard=True)
    assert hit["cache_hit"] is True
    assert hit["parse_mode"] == "llm_atomic"
    assert len(hit["shots"]) == 2
    prev = inspect_script_preview(session, raw)
    assert prev["parse_status"] == "ready"
    assert prev["parsed_shot_count"] == 2
    assert prev["parsed_total_duration_seconds"] == 8.0


def test_single_shot_continuous_script_is_not_falsely_blocked() -> None:
    raw = (
        "一镜到底实拍：桌面上摆放一只浅薄荷绿色圣诞树脆皮捏捏乐，阳光透过百叶窗洒在木质桌面，"
        "一只手缓缓伸入画面轻轻按压玩具顶部，外壳发出清脆裂纹声并缓慢回弹，画面全程自然稳定无水印。"
    )
    session = _memory_session()
    parsed = resolve_script_parse(session, raw, allow_llm_fallback=False, strict_multishot_guard=True)
    assert len(parsed["shots"]) == 1
    assert parsed["parse_mode"] == "deterministic_fallback"


def test_circuit_breaker_opens_after_3_failures_without_affecting_deterministic_scripts() -> None:
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)
    client = LLMNormalizerClient(
        api_url="http://127.0.0.1:1/unreachable",
        api_key="test-key",
        model_id="qwen-plus",
        connect_timeout=0.05,
        read_timeout=0.05,
        max_attempts=1,
        circuit_breaker=breaker,
    )
    segs = segment_script_atoms("Shot 1 (0-3s)\n测试画面\nShot 2 (3-6s)\n测试画面2")
    for _ in range(3):
        with pytest.raises(ScriptParseGuardError) as exc:
            client.classify_segments(segs)
        assert exc.value.code == "llm_request_failed"

    # 4th call MUST immediately short-circuit with llm_circuit_open
    with pytest.raises(ScriptParseGuardError) as exc_open:
        client.classify_segments(segs)
    assert exc_open.value.code == "llm_circuit_open"

    # Meanwhile deterministic scripts STILL work unaffected
    det = resolve_script_parse(None, "镜头1（0-3秒）：桌面产品特写。\n镜头2（3-6秒）：手部挤压展示。")
    assert det["parse_mode"] == "deterministic"
    assert len(det["shots"]) == 2
