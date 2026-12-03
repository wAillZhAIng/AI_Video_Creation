"""Tests for >15s anti-distortion invariants, crash self-healing, OOM downgrade, WRR+Aging, and sync recovery."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.services import parser as script_parser
from app.services import reference_video_slicer as slicer
from app.services import resilience as res


def test_slicer_never_collides_adjacent_shots_and_caps_duration(monkeypatch):
    """Reproduces the real jjb2 19.5s 6-shot video where ffmpeg only found 3 cuts."""
    monkeypatch.setattr(
        slicer,
        "detect_video_shots",
        lambda *args, **kwargs: [(0.0, 5.367), (5.367, 16.267), (16.267, 19.503)],
    )
    durs = [5.0, 2.0, 3.0, 2.0, 4.0, 3.0]
    slices = []
    for idx, dur in enumerate(durs):
        s, e, meta = slicer.auto_slice_range_for_shot(
            ffmpeg_path="ffmpeg",
            source_path=Path("jjb2.mp4"),
            source_duration=19.503,
            sha256="1" * 64,
            trim_start=0.0,
            trim_end=19.503,
            shot_index=idx,
            shot_duration=dur,
            all_shot_durations=durs,
        )
        assert (e - s) <= slicer.MAX_SLICE_SECONDS + 1e-6
        assert meta.get("strip_reference") is not True
        slices.append((s, e))

    # Shot 5 & Shot 6 MUST NOT receive identical ranges
    assert slices[4] != slices[5]
    # Shot 1 & Shot 2 MUST NOT overlap significantly and must be strictly monotonic
    for i in range(len(slices) - 1):
        assert slices[i][0] < slices[i + 1][0]
        assert slices[i][1] <= slices[i + 1][0] + 0.2


def test_slicer_explicit_timecodes_snap_to_cuts_and_cap_duration(monkeypatch):
    monkeypatch.setattr(
        slicer,
        "detect_video_shots",
        lambda *args, **kwargs: [(0.0, 5.1), (5.1, 7.2), (7.2, 19.5)],
    )
    explicit = [(0.0, 5.0), (5.0, 7.0), (7.0, 18.0)]
    s2, e2, meta2 = slicer.auto_slice_range_for_shot(
        ffmpeg_path="ffmpeg",
        source_path=Path("jjb2.mp4"),
        source_duration=19.5,
        sha256="2" * 64,
        trim_start=0.0,
        trim_end=19.5,
        shot_index=2,
        shot_duration=11.0,
        all_shot_durations=[5.0, 2.0, 11.0],
        explicit_ranges=explicit,
    )
    assert meta2["strategy"] == "explicit_timecode_aligned"
    assert (e2 - s2) <= slicer.MAX_SLICE_SECONDS + 1e-6


def test_slicer_corrupt_source_flags_strip_reference_instead_of_bad_fallback():
    s, e, meta = slicer.auto_slice_range_for_shot(
        ffmpeg_path="ffmpeg",
        source_path=Path("corrupt.mp4"),
        source_duration=0.0,
        sha256="3" * 64,
        trim_start=0.0,
        trim_end=20.0,
        shot_index=0,
        shot_duration=4.0,
        all_shot_durations=[4.0, 4.0],
    )
    assert (s, e) == (0.0, 0.0)
    assert meta.get("strip_reference") is True


def test_parser_enforces_max_shot_duration_and_strips_global_schedule_noise():
    raw = """全局设定：
镜头总数量：6个镜头
镜头切换时间点：00:00-00:05 / 00:05-00:07 / 00:07-00:19
02 替换层
风格：加州上午自然光写实商业质感

镜头1（0-18秒）：男主手握玻璃杯吸饮冰美式
画面：近景展示透明玻璃杯与咖啡液柱流动
镜头2（18-22秒）：桌面产品定格展示
画面：特写玻璃杯静态摆放
"""
    parsed = script_parser.DeterministicScriptParser().parse(raw, max_shot_seconds=8.0, target_subshot_seconds=5.0)
    assert all(s["duration_seconds"] <= 8.0 for s in parsed["shots"])
    assert len(parsed["shots"]) >= 4  # 18s split into 4 sub-shots + 4s shot 2
    for s in parsed["shots"]:
        assert "镜头切换时间点" not in s["visual_prompt"]
        assert "02 替换层" not in s["visual_prompt"]
    assert parsed["shot_time_ranges"][-1] == [18.0, 22.0]


def test_oom_downgrade_ladder_steps_down_cleanly():
    stage1 = res.next_oom_downgrade_params(
        {"oom_downgrade_stage": 0, "width": 768, "height": 1344, "steps": 20, "ref_image_size": "max"}
    )
    assert stage1 is not None and stage1["oom_downgrade_stage"] == 1
    assert stage1["width"] == 576 and stage1["height"] == 1024 and stage1["ref_image_size"] == "match"

    stage2 = res.next_oom_downgrade_params(stage1)
    assert stage2 is not None and stage2["oom_downgrade_stage"] == 2
    assert stage2["steps"] == 4 and stage2["max_ref_slice_seconds"] == 5.0

    stage3 = res.next_oom_downgrade_params({**stage2, "has_motion_references": True})
    assert stage3 is not None and stage3["oom_downgrade_stage"] == 3
    assert stage3["strip_motion_references"] is True

    assert res.next_oom_downgrade_params({**stage3, "has_motion_references": True}) is None


def test_comfy_boot_token_detects_restart_conservatively():
    assert res.has_comfy_restarted("pid:100:start:1234", "pid:205:start:9999") is True
    assert res.has_comfy_restarted("pid:100:start:1234", "pid:100:start:1234") is False
    assert res.has_comfy_restarted(None, "pid:205:start:9999") is False
    assert res.has_comfy_restarted("pid:100:start:1234", None) is False


def test_phase_watchdog_allows_cold_start_and_catches_progress_stall():
    wd = res.PhaseWatchdog(queue_entry_timeout_seconds=20.0, load_grace_seconds=180.0, progress_stall_seconds=45.0, started_at=0.0)
    assert wd.check_timeout(now=15.0) == (False, None)
    wd.mark_queued(now=10.0)
    # Cold start loading for 90s must NOT be falsely killed
    assert wd.check_timeout(now=100.0) == (False, None)
    # Once execution starts, steady step progress keeps watchdog happy
    wd.mark_progress(signature=("step", 1), now=110.0)
    wd.mark_progress(signature=("step", 2), now=140.0)
    assert wd.check_timeout(now=170.0) == (False, None)
    # Stalled for >= 45s with no step change -> timeout
    assert wd.check_timeout(now=186.0) == (True, "execution_progress_stall_timeout")


def test_circuit_breaker_opens_after_threshold_and_recovers_after_cooldown():
    cb = res.CircuitBreaker(failure_threshold=2, cooldown_seconds=600.0)
    assert cb.allow(now=0.0) is True
    assert cb.record_failure(now=10.0) is False
    assert cb.allow(now=15.0) is True
    assert cb.record_failure(now=20.0) is True
    assert cb.allow(now=100.0) is False
    assert cb.allow(now=625.0) is True


def test_weighted_repair_scheduler_wrr_4_to_1_and_aging_promotion():
    now = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    normals = ["n1", "n2"]
    fresh_repair = [{"id": "r1", "created_at": now - timedelta(minutes=5)}]

    # Streak < 4 -> normal runs
    lane, item, streak = res.pick_next_weighted_slot(
        normal_items=normals, repair_items=fresh_repair, normal_streak=3, now=now
    )
    assert (lane, item, streak) == ("normal", "n1", 4)

    # Streak == 4 -> WRR guarantees repair gets a slot
    lane, item, streak = res.pick_next_weighted_slot(
        normal_items=normals, repair_items=fresh_repair, normal_streak=4, now=now
    )
    assert lane == "repair" and item["id"] == "r1" and streak == 0

    # Aging promotion: repair waiting >= 60m jumps ahead even at streak=0
    aged_repair = [{"id": "r_old", "created_at": now - timedelta(minutes=65)}]
    lane, item, streak = res.pick_next_weighted_slot(
        normal_items=normals, repair_items=aged_repair, normal_streak=0, now=now
    )
    assert lane == "repair" and item["id"] == "r_old" and streak == 0


def test_high_risk_shot_classifier():
    hi = res.classify_shot_risk(visual_prompt="近景特写，右手稳握透明高硼硅玻璃杯，咖啡液柱涌满空心把手", has_product=True)
    assert hi["tier"] == "high"
    assert hi["recommended_steps"] == 20
    assert hi["recommended_ref_image_size"] == "match"
    assert (hi["recommended_width"], hi["recommended_height"]) == (576, 1024)

    std = res.classify_shot_risk(visual_prompt="加州上午户外住宅庭院远景空镜，阳光柔和", has_product=True)
    assert std["tier"] == "standard"
    assert std["recommended_steps"] == 4
    assert std["recommended_ref_image_size"] == "match"


def test_classify_shot_risk_ignores_global_spec_and_never_uses_max():
    wide = res.classify_shot_risk(
        visual_prompt="美国市中心斑马线十字路口，中景跟拍骑行者夜骑左转\n全局一致设定：安装测试者手握遥控器与透明灯罩",
        has_product=True,
    )
    assert wide["tier"] == "standard"
    assert wide["recommended_steps"] == 4
    assert wide["recommended_ref_image_size"] == "match"


def test_filter_global_context_for_shot_stops_cross_shot_box_and_character_leak():
    global_ctx = """人物身份：纯正欧美白人
痛点骑行者（镜头1）：22岁欧美女性，穿美式燕麦色宽松连帽卫衣
安装测试者（镜头2-4）：27岁欧美男性，穿美式深海军蓝骑行服
产品外观：严格按照参考图3——磨砂黑多边形斜角ABS机身；配套参考图3盾形三键无线遥控器
包装及辅助道具（美标化）：黑盒内嵌黑EVA海绵槽（仅印纯英文“TURN SIGNAL”）；天青绿美式公路自行车"""

    shot7 = res.filter_global_context_for_shot(
        global_ctx,
        shot_order=7,
        shot_text="波特兰市中心斑马线十字路口，25岁欧美女性深梅紫骑行服左转，尾灯投射橙色箭头",
    )
    assert "痛点骑行者" not in shot7
    assert "安装测试者" not in shot7
    assert "黑盒" not in shot7 and "EVA" not in shot7
    assert "遥控器" not in shot7
    assert "参考图3" not in shot7
    assert "天青绿美式公路自行车" in shot7
    assert "磨砂黑多边形斜角ABS机身" in shot7

    shot2 = res.filter_global_context_for_shot(
        global_ctx,
        shot_order=2,
        shot_text="双手打开黑色翻盖盒，取出尾灯与无线遥控器",
    )
    assert "安装测试者" in shot2
    assert "痛点骑行者" not in shot2
    assert "黑盒" in shot2
    assert "遥控器" in shot2


def test_aivc_defaults_enable_pre_gen_guardrails_without_auto_vlm_qa():
    from app.schemas_studio import PipelineStart
    cfg = PipelineStart()
    assert cfg.auto_tier_routing is True


def test_blackout_or_no_product_shot_strips_global_character_and_product_context():
    assert res.is_no_product_or_blackout_shot("场景：极简纯黑收尾空间。产品状态：无产品出镜，纯黑收束节奏。") is True
    assert res.is_no_product_or_blackout_shot("近景特写，男性单手举杯吸饮冰咖啡") is False
    global_ctx = "人物身份：36岁欧美男性\n产品外观：透明直筒玻璃杯\n场景地点：奥斯汀公寓阳台"
    out = res.filter_global_context_for_shot(
        global_ctx,
        shot_order=6,
        shot_text="场景：极简纯黑收尾空间。画面内容：保持纯黑静止收尾。产品状态：无产品出镜。",
    )
    assert out == ""
