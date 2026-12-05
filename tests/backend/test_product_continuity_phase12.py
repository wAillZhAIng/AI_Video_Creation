from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from app.services.native_reference_video import reference_prompt_constraints
from app.services.parser import DeterministicScriptParser
from app.services.product_continuity import (
    build_product_definition_line,
    infer_sequence_product_states,
    infer_shot_product_state,
    select_product_images_for_shot,
    should_decouple_product_shape,
)
from app.services.providers import inject_carryover_frame_guide, validate_sampling_contract
from app.services.reference_video_slicer import plan_monotonic_shot_slices


def test_state_inference_distinguishes_irreversible_deformation_and_elastic_rebound():
    squeeze = infer_shot_product_state(
        "双手掌心用力按压圣诞树软泥玩具，绿色表皮出现细密网状裂纹但仍紧贴软泥，整体逐渐捏扁\n全局一致设定：配有透明礼盒与完整产品外观",
        action="双手持续捏扁玩具",
    )
    assert squeeze["state_before"] == "intact"
    assert squeeze["state_after"] == "deforming"
    assert squeeze["shape_restoration_allowed"] is False
    # Global block mentioning 礼盒 must NOT misclassify a bare squeeze shot as packaging
    assert squeeze["packaging_stage"] == "bare"
    assert should_decouple_product_shape(squeeze) is True

    rebound = infer_shot_product_state(
        "松开手掌后，慢回弹海绵玩具从压扁状态缓慢自然回弹复原为饱满原形",
        action="松手展示慢回弹复原",
    )
    assert rebound["state_after"] == "restoring"
    assert rebound["shape_restoration_allowed"] is True
    assert should_decouple_product_shape(rebound) is False


def test_parser_and_sequence_continuity_grouping_and_independent_isolation():
    script = """【全局设定】
风格：9:16写实竖屏带货视频，产品配有透明礼盒。

镜头1（0-2秒）
画面主体：双手在木桌上打开绿色节日礼盒盖，展示盒内完好圣诞树玩具。
产品状态：开盒

镜头2（2-4秒）
画面主体：单手特写托举完好圣诞树捏捏乐本体，360度展示表面纹理。
产品状态：完好

镜头3（4-7秒）
画面主体：双手拇指与食指开始用力捏压圣诞树，绿色薄脆表皮产生细密网状裂纹但紧贴软泥。
产品状态：完好 -> 形变中
连续组：squeeze_main

镜头4（7-10秒）
画面主体：双手继续揉捏并将已开裂的圣诞树彻底捏扁成扁平软泥团，无碎片脱落。
产品状态：形变中 -> 已形变
连续组：squeeze_main

镜头5（10-12秒）
画面主体：硬切展示桌上全新未拆封的完整圣诞树礼盒套装定格。
产品状态：盒装
"""
    parsed = DeterministicScriptParser().parse(script)
    assert len(parsed["shots"]) == 5
    cont = parsed["shot_continuity"]
    assert len(cont) == 5

    # Explicit metadata must NOT clutter visual_prompt
    assert "连续组：" not in parsed["shots"][2]["visual_prompt"]
    assert "产品状态：" not in parsed["shots"][2]["visual_prompt"]

    # Independent shots have no continuity group
    assert cont[0]["continuity_group"] is None
    assert cont[0]["packaging_stage"] == "unboxing"
    assert cont[1]["continuity_group"] is None
    assert cont[1]["shape_restoration_allowed"] is True
    assert cont[4]["continuity_group"] is None
    assert cont[4]["packaging_stage"] == "sealed"

    # Shots 3 & 4 share squeeze_main and decouple intact factory shape
    assert cont[2]["continuity_group"] == "squeeze_main"
    assert cont[3]["continuity_group"] == "squeeze_main"
    assert should_decouple_product_shape(cont[2]) is True
    assert should_decouple_product_shape(cont[3]) is True
    assert cont[3]["state_before"] == "deforming"
    assert cont[3]["state_after"] == "deformed"


def test_auto_sequence_continuity_links_adjacent_deforming_shots_without_explicit_tags():
    shots = [
        {"scene_title": "开盒", "visual_prompt": "双手打开外包装礼盒", "action": "开盒"},
        {"scene_title": "开始捏压", "visual_prompt": "双手用力捏压圣诞树软泥玩具，表皮出现细密裂纹", "action": "捏压"},
        {"scene_title": "继续捏扁", "visual_prompt": "双手继续揉捏，将玩具彻底捏扁成软泥团", "action": "继续捏扁"},
        {"scene_title": "结尾定格", "visual_prompt": "全新未拆封礼盒静态展示", "action": "静态展示"},
    ]
    states = infer_sequence_product_states(shots, time_ranges=[(0.0, 2.0), (2.0, 5.0), (5.0, 8.0), (8.0, 10.0)])
    assert states[0]["continuity_group"] is None
    assert states[1]["continuity_group"] is not None
    assert states[1]["continuity_group"] == states[2]["continuity_group"]
    assert states[2]["state_before"] == "deforming"
    assert states[3]["continuity_group"] is None


def test_per_shot_product_image_routing_filters_and_caps_deformed_shots():
    images = [
        {"id": "img_box", "purpose": "packaging", "notes": "外盒包装图", "order": 0},
        {"id": "img_set", "purpose": "other", "notes": "三件套装全家福", "order": 1},
        {"id": "img_front", "purpose": "front", "notes": "单品正面特写", "order": 2},
        {"id": "img_detail", "purpose": "detail", "notes": "表面材质细节", "order": 3},
    ]

    unbox_ids = select_product_images_for_shot(
        images,
        shot_state={"state_before": "packaging", "state_after": "intact", "shape_restoration_allowed": True, "packaging_stage": "unboxing"},
    )
    assert unbox_ids[0] == "img_box"
    assert len(unbox_ids) == 4

    deforming_ids = select_product_images_for_shot(
        images,
        shot_state={"state_before": "intact", "state_after": "deforming", "shape_restoration_allowed": False, "packaging_stage": "bare"},
    )
    assert "img_box" not in deforming_ids
    assert len(deforming_ids) == 2
    assert deforming_ids == ["img_front", "img_detail"]

    continuing_deformed_ids = select_product_images_for_shot(
        images,
        shot_state={"state_before": "deforming", "state_after": "deformed", "shape_restoration_allowed": False, "packaging_stage": "bare"},
    )
    assert continuing_deformed_ids == ["img_front"]


def test_identity_vs_state_definition_and_native_constraints():
    source = {"product_id": "prd_1", "product_name": "圣诞树捏捏乐", "purpose": "front", "visible_state": {}}

    intact_line = build_product_definition_line(
        1,
        source,
        shot_state={"state_before": "intact", "state_after": "intact", "shape_restoration_allowed": True},
    )
    assert "Preserve its evidenced shape, proportions" in intact_line

    deformed_line = build_product_definition_line(
        1,
        source,
        shot_state={"state_before": "deforming", "state_after": "deformed", "shape_restoration_allowed": False},
        has_frame0_anchor=True,
    )
    assert "DO NOT restore its intact, upright, or factory-new shape" in deformed_line
    assert "anchored frame-0 guide" in deformed_line

    constraints = reference_prompt_constraints(
        [{"video_id": "rv_1", "reference_role": "combined"}],
        picture_count=1,
        deformed_state=True,
        has_frame0_anchor=True,
    )
    assert "Do not restore its intact factory shape" in constraints
    assert "Frame 0 is directly anchored" in constraints


def test_slicer_removes_interior_gap_within_continuity_group_only():
    plan = plan_monotonic_shot_slices(
        in_range=[(0.0, 2.0), (2.0, 5.5), (5.5, 12.1), (12.1, 14.0)],
        trim_start=0.0,
        trim_end=14.0,
        source_duration=14.0,
        all_shot_durations=[2.0, 3.5, 3.3, 3.3, 1.9],
        explicit_ranges=[(0.0, 2.0), (2.0, 5.5), (5.5, 8.8), (8.8, 12.1), (12.1, 14.0)],
        continuity_groups=[None, None, "squeeze_1", "squeeze_1", None],
    )
    # Shot 3 (idx=2) and Shot 4 (idx=3) share squeeze_1 -> zero gap at 8.8s!
    s3_start, s3_end, _ = plan[2]
    s4_start, s4_end, _ = plan[3]
    assert s3_start == 5.65  # exterior start keeps 0.15s guard margin
    assert s3_end == 8.8     # interior shared end has ZERO guard chop
    assert s4_start == 8.8   # interior shared start has ZERO guard chop
    assert s4_end == 11.95   # exterior end keeps 0.15s guard margin

    # Independent Shot 2 (idx=1) keeps both exterior guards
    s2_start, s2_end, _ = plan[1]
    assert s2_start == 2.15
    assert s2_end == 5.35


def test_inject_carryover_frame_guide_wires_minimax_h3_add_guide_and_passes_sampling_contract():
    wf_path = Path(__file__).resolve().parents[2] / "workflows" / "h3_ref2va_native_quality20_v2.json"
    doc = json.loads(wf_path.read_text(encoding="utf-8"))
    prompt = copy.deepcopy(doc["prompt"])
    metadata = copy.deepcopy(doc["_video_factory"])

    receipt = inject_carryover_frame_guide(
        prompt,
        metadata,
        "video_factory/carryover_deadbeef.png",
        frame_idx=0,
        sha256="deadbeef" * 8,
    )
    assert receipt is not None
    assert receipt["frame_idx"] == 0
    assert receipt["rewired_guiders"] == ["126"]
    assert prompt["factory_carryover_load_0"] == {
        "class_type": "LoadImage",
        "inputs": {"image": "video_factory/carryover_deadbeef.png"},
    }
    assert prompt["factory_carryover_guide_0"] == {
        "class_type": "MiniMaxH3AddGuide",
        "inputs": {
            "positive": ["136", 0],
            "vae": ["119", 0],
            "latent": ["136", 1],
            "image": ["factory_carryover_load_0", 0],
            "frame_idx": 0,
        },
    }
    assert prompt["126"]["inputs"]["conditioning"] == ["factory_carryover_guide_0", 0]
    # Must remain 100% compliant with sampling_contract v1!
    assert validate_sampling_contract(prompt, metadata) == 20


def test_dual_timeline_parser_separates_source_and_output_ranges():
    script = """项目标题：圣诞树捏捏乐2
镜头1（0-2秒）
对应原片参考：原片镜头1（00:00.0-00:00.8）
画面主体：双手合握完整圣诞树。

镜头2（2-4秒）
对应原片参考：原片镜头2（00:00.8-00:01.4）
画面主体：红色合盖礼盒滑入桌面。

镜头3（14-17秒）
对应原片参考：原片镜头8前半段（00:05.5-00:08.8）
画面主体：双手用力挤压圣诞树软泥使其变形。

镜头4（17-20秒）
对应原片参考：原片镜头8后半段（00:08.8-00:12.1）
画面主体：双手继续揉捏将已变形的圣诞树彻底捏扁。
"""
    parsed = DeterministicScriptParser().parse(script)
    assert parsed["output_time_ranges"] == [[0.0, 2.0], [2.0, 4.0], [14.0, 17.0], [17.0, 20.0]]
    assert parsed["source_time_ranges"] == [[0.0, 0.8], [0.8, 1.4], [5.5, 8.8], [8.8, 12.1]]
    assert parsed["shot_time_ranges"] == [[0.0, 0.8], [0.8, 1.4], [5.5, 8.8], [8.8, 12.1]]
    assert parsed["shot_time_range_sources"] == ["explicit_source"] * 4
    # Raw `对应原片参考` must not pollute visual_prompt prose
    assert "对应原片参考" not in parsed["shots"][2]["visual_prompt"]


def test_slicer_strict_bounds_rejects_out_of_bounds_without_clamping_to_tail_and_preserves_short_explicit_clips():
    # 1. Explicit source ranges: 0.6s clips get 0.08s 2-frame anti-bleed inset (preventing 0.80s<0.833s leak!)
    #    while continuity-group interior edges (8.8s) remain exact zero-gap.
    plan_ok = plan_monotonic_shot_slices(
        in_range=[(0.0, 0.8), (0.8, 1.4), (1.4, 2.3), (2.3, 2.9), (5.5, 12.1), (13.0, 15.9)],
        trim_start=0.0,
        trim_end=15.906,
        source_duration=15.906,
        all_shot_durations=[2.0, 2.0, 3.0, 3.0],
        explicit_ranges=[(0.8, 1.4), (2.3, 2.9), (5.5, 8.8), (8.8, 12.1)],
        explicit_source_flags=[True, True, True, True],
        continuity_groups=[None, None, "auto_cont_1", "auto_cont_1"],
    )
    assert (plan_ok[0][0], plan_ok[0][1]) == (0.88, 1.32)
    assert (plan_ok[1][0], plan_ok[1][1]) == (2.38, 2.82)
    assert (plan_ok[2][0], plan_ok[2][1]) == (5.65, 8.8)
    assert (plan_ok[3][0], plan_ok[3][1]) == (8.8, 11.95)

    # 2. Output header timeline (25s) > source_duration (15.91s) WITHOUT explicit source mapping -> INVALID, never clamp to last 0.5s!
    plan_bad = plan_monotonic_shot_slices(
        in_range=[(0.0, 5.5), (5.5, 12.1), (12.1, 15.9)],
        trim_start=0.0,
        trim_end=15.906,
        source_duration=15.906,
        all_shot_durations=[2.0, 3.0, 3.0],
        explicit_ranges=[(2.0, 4.0), (14.0, 17.0), (17.0, 20.0)],
        explicit_source_flags=[False, False, False],
    )
    for start_s, end_s, meta in plan_bad:
        assert meta.get("reference_mapping_invalid") is True
        assert meta.get("strip_reference") is True
        assert (start_s, end_s) == (0.0, 0.0)


def test_poisoned_carryover_blocked_when_predecessor_mapping_invalid():
    from app.services.studio_pipeline import _resolve_carryover_source_video_id

    run = SimpleNamespace(
        snapshot_json={"shot_ids": ["s1", "s2"]},
        nodes_json=[
            {"id": "video:s1", "kind": "video", "target_id": "s1", "status": "succeeded", "video_id": "vid_bad", "reference_mapping_invalid": True},
            {"id": "video:s2", "kind": "video", "target_id": "s2", "status": "pending", "carryover_from_shot_id": "s1"},
        ],
    )
    shot2 = SimpleNamespace(id="s2")
    entry2 = run.nodes_json[1]

    class _DummySession:
        def get(self, *_args, **_kwargs):
            return None

    assert _resolve_carryover_source_video_id(_DummySession(), run, shot2, entry=entry2) is None

