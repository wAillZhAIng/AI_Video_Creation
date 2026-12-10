from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.parser import DeterministicScriptParser
from app.services.product_continuity import (
    build_product_definition_line,
    infer_sequence_product_states,
    is_intact_non_deforming_shot,
    is_static_product_shot,
    normalize_continuity_group,
    sanitize_context_for_rigid_shot,
    sanitize_non_deforming_shot_text,
    sanitize_product_name_for_rigid_shot,
)
from app.services.static_shot_lock import (
    infer_static_camera_motion,
    inspect_intact_shot_physics,
    lock_static_shot_video,
)
from app.services.studio_pipeline import _resolve_carryover_source_shot_id


def test_continuity_group_placeholder_wu_never_chains_carryover():
    for placeholder in ("", " ", "无", "无连续组", "独立", "独立镜头", "none", "None", "NULL", "N/A", "-", "—"):
        assert normalize_continuity_group(placeholder) is None
    assert normalize_continuity_group("squeeze_main") == "squeeze_main"
    assert normalize_continuity_group("  group_a  ") == "group_a"

    # Real dino22-style script where every independent shot writes `连续组：无`
    script = """【全局设定】
风格：9:16写实竖屏带货视频。

镜头1（0-3秒）
画面主体：手掌悬停在恐龙蛋上方，未施加挤压力，蛋体自然静立无形变。
产品状态：完好
连续组：无

镜头2（3-6秒）
画面主体：硬切展示单手托起完好恐龙蛋展示晶莹外壳，无挤压无形变。
产品状态：完好
连续组：无

镜头3（6-9秒）
画面主体：无手部入画，三枚恐龙蛋安静竖立在厨房石英石岛台上，镜头平稳微后拉定格。
产品状态：完好
连续组：无
"""
    parsed = DeterministicScriptParser().parse(script)
    assert len(parsed["shot_continuity"]) == 3
    for st in parsed["shot_continuity"]:
        assert st["continuity_group"] is None

    # Pre-existing DB metadata that already stored `"continuity_group": "无"` is also sanitized
    seq = infer_sequence_product_states(
        [
            {"scene_title": "S1", "visual_prompt": "手掌轻放", "action": ""},
            {"scene_title": "S2", "visual_prompt": "硬切展示", "action": ""},
        ],
        explicit_metas=[
            {"state_before": "intact", "state_after": "intact", "continuity_group": "无", "shape_restoration_allowed": True},
            {"state_before": "intact", "state_after": "intact", "continuity_group": "无", "shape_restoration_allowed": True},
        ],
    )
    assert seq[0]["continuity_group"] is None
    assert seq[1]["continuity_group"] is None

    # Even if an old in-flight StudioRun node already had `continuity_group: "无"` + `carryover_from_shot_id`,
    # `_resolve_carryover_source_shot_id` refuses to chain it.
    class _DummySession:
        def get(self, *_a, **_kw):
            return None

    run = SimpleNamespace(snapshot_json={"shot_ids": ["s1", "s2"]}, nodes_json=[])
    shot2 = SimpleNamespace(id="s2", visual_prompt="手掌托举恐龙蛋", action="展示")
    old_poisoned_entry = {"continuity_group": "无", "carryover_from_shot_id": "s1"}
    assert _resolve_carryover_source_shot_id(_DummySession(), run, shot2, entry=old_poisoned_entry) is None

    # Hands-off static closing shot NEVER receives carryover even if an explicit entry tried to pass it
    static_shot = SimpleNamespace(
        id="s3",
        visual_prompt="无手部入画，恐龙蛋安静竖立在桌面上，镜头平稳微后拉定格。",
        action="静态展示",
    )
    assert _resolve_carryover_source_shot_id(
        _DummySession(),
        run,
        static_shot,
        entry={"continuity_group": "valid_grp", "carryover_from_shot_id": "s2"},
    ) is None


def test_positive_prompt_detox_removes_squishy_and_pink_elephant_tokens():
    assert sanitize_product_name_for_rigid_shot("恐龙蛋捏捏22") == "恐龙蛋22"
    assert sanitize_product_name_for_rigid_shot("圣诞树捏捏乐") == "圣诞树"
    assert "捏捏" not in sanitize_product_name_for_rigid_shot("捏捏3")
    assert sanitize_product_name_for_rigid_shot("玫瑰花透明长条2") == "玫瑰花透明长条2"

    # Intact handling shot with negated pressure phrasing is classified as intact_non_deforming
    hover_vp = "手掌缓慢靠近恐龙蛋捏捏22上方微悬停，未施加挤压力，蛋体自然静立无形变。"
    assert is_static_product_shot(hover_vp, hover_vp, shot_state={"state_before": "intact", "state_after": "intact"}) is False
    assert is_intact_non_deforming_shot(hover_vp, hover_vp, shot_state={"state_before": "intact", "state_after": "intact"}) is True

    # Active squeeze shot is NOT intact_non_deforming
    squeeze_vp = "双手拇指与食指用力按压恐龙蛋捏捏，蛋体明显凹陷形变后缓慢回弹。"
    assert is_intact_non_deforming_shot(squeeze_vp, squeeze_vp, shot_state={"state_before": "intact", "state_after": "deforming"}) is False
    assert is_intact_non_deforming_shot(squeeze_vp, squeeze_vp, shot_state={"state_before": "intact", "state_after": "intact"}) is False

    # Sanitized shot text removes trigger labels, negative clauses, and `捏捏`
    cleaned = sanitize_non_deforming_shot_text(
        "动作轨迹：手掌靠近恐龙蛋捏捏22上方悬停，未施加挤压力。接触与形变：蛋体保持完好无形变，光泽通透。"
    )
    for forbidden in ("动作轨迹", "接触与形变", "未施加挤压力", "无形变", "捏捏"):
        assert forbidden not in cleaned
    assert "光泽通透" in cleaned

    # Project context sanitization removes `捏捏` and global soft/bend/deform cues from title/style
    ctx = sanitize_context_for_rigid_shot({
        "title": "恐龙蛋捏捏22",
        "style": "高清晰度微距软胶质感，写实物理形变，材质柔软高弹可大幅弯折并自动回弹",
        "notes": ["慢回弹解压玩具"],
    })
    assert "捏捏" not in ctx["title"]
    assert "解压" not in ctx["notes"][0]
    for bad in ("软胶", "物理形变", "柔软", "弯折", "回弹"):
        assert bad not in ctx["style"]

    # Product definition line on both static and intact-handling shots is 100% positive & detoxed
    src = {"product_id": "prd_22", "product_name": "恐龙蛋捏捏22", "purpose": "front", "visible_state": {}}
    for kwargs in ({"static_shot": True}, {"intact_non_deforming": True}):
        line = build_product_definition_line(
            1,
            src,
            shot_state={"state_before": "intact", "state_after": "intact"},
            **kwargs,
        )
        assert "恐龙蛋22" in line
        assert "Preserve its evidenced shape, proportions" in line
        for forbidden in ("捏捏", "squish", "sagging", "wobbling", "deformation", "soft", "elastic"):
            assert forbidden not in line.lower()


def _make_synthetic_egg_video(
    out_mp4: Path,
    ref_png: Path,
    *,
    mode: str,
    width: int = 288,
    height: int = 512,
    fps: int = 24,
    seconds: float = 3.0,
    with_audio: bool = True,
) -> None:
    """Create a real H.264 MP4 with a cyan egg on light background for deterministic physics tests."""
    import cv2
    import numpy as np

    # Write reference product photo (cyan egg in center)
    ref = np.full((256, 256, 3), (235, 235, 235), dtype=np.uint8)
    cv2.ellipse(ref, (128, 128), (52, 68), 0, 0, 360, (215, 200, 40), -1)  # BGR cyan
    cv2.imwrite(str(ref_png), ref)

    raw_avi = out_mp4.with_suffix(".avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_avi), fourcc, float(fps), (width, height))
    n_frames = int(round(fps * seconds))
    for i in range(n_frames):
        t = i / float(max(1, n_frames - 1))
        frame = np.full((height, width, 3), (232, 234, 236), dtype=np.uint8)
        cx, cy = width // 2, height // 2 + 20
        rx, ry = 54, 70  # nominal h/w = 1.296
        if mode == "rigid_pan":
            cx = int(width // 2 + (t - 0.5) * 24)
        elif mode == "static_sag":
            # Monotonic sagging from 1.296 down to ~1.02 (-21%)
            ry = int(round(70 - 11 * t))
            rx = int(round(54 + 6 * t))
        elif mode == "mid_squash_bounce":
            # Spontaneous squash spike at t in [0.38, 0.62] then rebounds
            if 0.35 <= t <= 0.65:
                depth = 1.0 - abs(t - 0.50) / 0.15
                ry = int(round(70 - 11 * depth))
                rx = int(round(54 + 7 * depth))
        cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, (215, 200, 40), -1)
        writer.write(frame)
    writer.release()

    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_avi)]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={seconds:.2f}", "-map", "0:v:0", "-map", "1:a:0"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-t", f"{seconds:.2f}"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(out_mp4))
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    raw_avi.unlink(missing_ok=True)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_layer1_static_shot_lock_eliminates_sagging_and_preserves_audio(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    assert cv2 is not None
    assert infer_static_camera_motion("镜头平稳微后拉定格") == "zoom_out"
    assert infer_static_camera_motion("镜头缓慢前推") == "zoom_in"
    assert infer_static_camera_motion("镜头向右平移") == "pan_right"
    assert infer_static_camera_motion("镜头向左平移") == "pan_left"

    mp4 = tmp_path / "static_sagging.mp4"
    ref_png = tmp_path / "ref_cyan_egg.png"
    _make_synthetic_egg_video(mp4, ref_png, mode="static_sag", with_audio=True)

    # Before Layer 1 lock: physics check detects sagging
    before = inspect_intact_shot_physics(mp4, [ref_png], is_static=True)
    assert before["checked"] is True
    assert before["passed"] is False
    assert before["violation"] == "static_shot_sagging_or_deformation"

    # Apply Layer 1 lock
    receipt = lock_static_shot_video(
        mp4,
        prompt_text="镜头平稳微后拉定格，无手部入画",
        work_dir=tmp_path / "work",
    )
    assert receipt is not None
    assert receipt["locked"] is True
    assert receipt["camera_motion"] == "zoom_out"
    assert 2.8 <= receipt["duration_seconds"] <= 3.2

    # Verify locked clip still has valid video + audio streams
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(mp4)],
        capture_output=True, text=True, check=True,
    )
    stream_types = {line.strip() for line in probe.stdout.splitlines() if line.strip()}
    assert {"video", "audio"}.issubset(stream_types)

    # After Layer 1 lock: 0% contour deformation
    after = inspect_intact_shot_physics(mp4, [ref_png], is_static=True)
    assert after["checked"] is True
    assert after["passed"] is True
    assert after["max_rel_deviation"] < 0.04


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_layer4_opencv_physics_gate_catches_mid_shot_squash_and_passes_rigid_handling(tmp_path: Path):
    pytest.importorskip("cv2")
    ref_png = tmp_path / "ref_cyan_egg.png"

    rigid_mp4 = tmp_path / "rigid_handling.mp4"
    _make_synthetic_egg_video(rigid_mp4, ref_png, mode="rigid_pan", with_audio=False)
    res_ok = inspect_intact_shot_physics(rigid_mp4, [ref_png], is_static=False)
    assert res_ok["checked"] is True
    assert res_ok["passed"] is True

    bad_mp4 = tmp_path / "spontaneous_squash.mp4"
    _make_synthetic_egg_video(bad_mp4, ref_png, mode="mid_squash_bounce", with_audio=False)
    res_bad = inspect_intact_shot_physics(bad_mp4, [ref_png], is_static=False)
    assert res_bad["checked"] is True
    assert res_bad["passed"] is False
    assert res_bad["violation"] == "spontaneous_intact_deformation"


def test_visual_product_image_filter_drops_hand_screenshots_and_deprioritizes_annotated_box_on_bare_shots(tmp_path: Path):
    import numpy as np
    from PIL import Image, ImageDraw
    from app.services.product_continuity import (
        inspect_product_image_visual_traits,
        select_product_images_for_shot,
    )

    # 1. Studio white-bg box graphic with outer dark dimension lines ("7cm x 10cm")
    box_im = Image.new("RGB", (320, 320), (255, 255, 255))
    d1 = ImageDraw.Draw(box_im)
    d1.rectangle((80, 90, 240, 230), fill=(245, 190, 210))
    d1.line((28, 85, 28, 235), fill=(15, 15, 15), width=4)
    d1.line((75, 278, 245, 278), fill=(15, 15, 15), width=4)
    d1.rectangle((18, 150, 44, 174), fill=(20, 20, 20))
    box_path = tmp_path / "img1_box_annotated.png"
    box_im.save(box_path)

    # 2. Clean unannotated studio white-bg bare capsule photo
    bare_im = Image.new("RGB", (320, 320), (255, 255, 255))
    d2 = ImageDraw.Draw(bare_im)
    d2.ellipse((100, 70, 220, 250), fill=(250, 175, 205))
    bare_path = tmp_path / "img2_bare_clean.png"
    bare_im.save(bare_path)

    # 3. 9:16 cluttered plastic-bag video screenshot with warm skin-tone hands
    shot_arr = np.full((480, 270, 3), (125, 118, 102), dtype=np.uint8)
    shot_arr[110:420, 30:180] = (208, 148, 122)  # RGB warm skin tone
    shot_path = tmp_path / "img3_video_screenshot.png"
    Image.fromarray(shot_arr, mode="RGB").save(shot_path)

    t_box = inspect_product_image_visual_traits(box_path)
    t_bare = inspect_product_image_visual_traits(bare_path)
    t_shot = inspect_product_image_visual_traits(shot_path)
    assert t_box["is_clean_studio"] is True and t_box["has_outer_box_or_annotations"] is True
    assert t_bare["is_clean_studio"] is True and t_bare["has_outer_box_or_annotations"] is False
    assert t_shot["is_hand_or_video_screenshot"] is True

    # Simulate Feishu generic labels (`front` + `detail` + `detail`) without explicit `"packaging"` tag
    pool = [
        {"id": "img_box", "purpose": "front", "notes": "飞书参考图 #1", "order": 1, "absolute_path": str(box_path)},
        {"id": "img_bare", "purpose": "detail", "notes": "飞书参考图 #2", "order": 2, "absolute_path": str(bare_path)},
        {"id": "img_shot", "purpose": "detail", "notes": "飞书参考图 #3", "order": 3, "absolute_path": str(shot_path)},
    ]

    # Unboxing/sealed shot: drops the hand-squeezed video screenshot so unopened boxes don't render pre-cracked!
    unbox_chosen = select_product_images_for_shot(
        pool,
        shot_state={"state_before": "unboxing", "state_after": "unboxing", "shape_restoration_allowed": True, "packaging_stage": "unboxing"},
    )
    assert "img_shot" not in unbox_chosen
    assert set(unbox_chosen) == {"img_box", "img_bare"}

    # Bare continuing-deformed shot (cap=1): picks clean bare product photo (`img_bare`) over annotated box (`img_box`)!
    deformed_chosen = select_product_images_for_shot(
        pool,
        shot_state={"state_before": "deformed", "state_after": "deformed", "shape_restoration_allowed": False, "packaging_stage": "bare"},
    )
    assert deformed_chosen == ["img_bare"]


def test_action_only_video_isolation_constraints_and_no_dangling_video1_tag():
    from app.services.native_reference_video import reference_prompt_constraints

    action_constraints = reference_prompt_constraints(
        [{"video_id": "rv_1", "reference_role": "action"}],
        picture_count=2,
        deformed_state=True,
    )
    assert "STRICT SCENE & OBJECT ISOLATION" in action_constraints
    assert "NEVER copy <Video 1>'s background" in action_constraints
    assert "<Picture 1>, <Picture 2>" in action_constraints

    # Deformed shot WITHOUT any bound `<Video 1>` must NOT emit a dangling `<Video 1>` reference
    src = {"product_id": "prd_33", "product_name": "棉花糖脆皮捏捏33", "purpose": "detail", "visible_state": {}}
    no_vid_line = build_product_definition_line(
        1,
        src,
        shot_state={"state_before": "deformed", "state_after": "deformed", "shape_restoration_allowed": False},
        has_video_reference=False,
    )
    assert "<Video 1>" not in no_vid_line
    assert "follow the written shot action" in no_vid_line

    # Deformed shot WITH action-only `<Video 1>` explicitly isolates motion from background/object colors
    action_vid_line = build_product_definition_line(
        1,
        src,
        shot_state={"state_before": "intact", "state_after": "deformed", "shape_restoration_allowed": False},
        has_video_reference=True,
        action_only_video=True,
    )
    assert "never copy <Video 1>'s background" in action_vid_line


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_select_best_single_action_window_skips_intro_jump_cuts_and_picks_unbroken_body_take(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    from app.services.reference_video_slicer import select_best_single_action_window

    # Short <= 8.0s single-action clip passes through directly
    assert select_best_single_action_window(None, 5.2) == (0.0, 5.2)

    # Multi-shot 14.0s video:
    # 0.0-1.5s: flash red intro
    # 1.5-3.4s: static blue box
    # 3.4-5.0s: static green hold
    # 5.0-12.4s: unbroken 7.4s continuous active motion segment (target!)
    # 12.4-14.0s: dark end card
    fps = 20
    w, h = 160, 284
    raw_avi = tmp_path / "multishot.avi"
    mp4 = tmp_path / "multishot.mp4"
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    for i in range(14 * fps):
        t = i / float(fps)
        if t < 1.5:
            fr = np.full((h, w, 3), (30, 30, 220), dtype=np.uint8)
        elif t < 3.4:
            fr = np.full((h, w, 3), (210, 80, 30), dtype=np.uint8)
        elif t < 5.0:
            fr = np.full((h, w, 3), (40, 190, 50), dtype=np.uint8)
        elif t < 12.4:
            fr = np.full((h, w, 3), (225, 225, 225), dtype=np.uint8)
            shift = int(25 * np.sin((t - 5.0) * 4.0))
            cv2.circle(fr, (w // 2 + shift, h // 2), 42, (200, 120, 40), -1)
        else:
            fr = np.full((h, w, 3), (25, 25, 25), dtype=np.uint8)
        writer.write(fr)
    writer.release()
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_avi), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
        check=True, capture_output=True, timeout=30,
    )
    raw_avi.unlink(missing_ok=True)

    trim_s, trim_e = select_best_single_action_window(mp4, 14.0, sha256="test_multishot_sha", max_clip_seconds=5.5)
    assert 5.05 <= trim_s <= 5.5
    assert 10.0 <= trim_e <= 12.3
    assert 4.5 <= (trim_e - trim_s) <= 5.55


def test_non_deforming_shot_strips_global_cracking_and_inner_core_spoilers_while_preserving_transparent_embeds():
    # 1. Exact marsh33 Script 1 Shot 2 (unboxing) with conditional cracking + inner core spoiler in 全局一致设定
    marsh33_s1_unbox = (
        "画面内容：双手平稳拨开透明盒顶部卡扣并将翻盖掀开，露出盒内4枚并排竖立的粉黄蓝斜纹胶囊。\n"
        "全局一致设定：产品外观锚点：透明圆角矩形塑料翻盖卡扣盒（10×7×3.5cm），下方印有彩色英文“CRACKLE FLUFF”；"
        "盒内竖直并排装有4枚圆头圆柱胶囊状捏捏（单枚6.5×2.5×2.5cm），表面呈磨砂半透明质感，"
        "透出粉红、浅黄、天蓝三色斜向螺旋渐变条纹；挤压时外层半透明乳白色薄脆壳会裂开成片状，露出内部柔软粉黄蓝三色内芯"
    )
    assert is_intact_non_deforming_shot(
        marsh33_s1_unbox,
        "掀开翻盖展示盒内产品",
        shot_state={"state_before": "unboxing", "state_after": "unboxing"},
    ) is True
    c1 = sanitize_non_deforming_shot_text(marsh33_s1_unbox)
    for forbidden in ("挤压时", "薄脆", "裂开", "片状", "露出内部", "内芯", "捏捏", "柔软"):
        assert forbidden not in c1, f"forbidden token {forbidden!r} leaked into {c1!r}"
    assert "CRACKLE FLUFF" in c1
    assert "粉红、浅黄、天蓝三色斜向螺旋渐变条纹" in c1
    assert not c1.endswith(("；", ";", "，", ","))

    # 2. Marsh33 Script 2 & Marsh22 unconditional brittle-shell + soft-core spoilers in 全局一致设定
    marsh33_s2_global = (
        "内含4枚粉红、浅黄、天蓝斜向螺旋条纹胶囊捏捏（单枚6.5×2.5×2.5cm），"
        "外层为半透明乳白色磨砂薄脆壳，内部为柔软可塑的粉黄蓝三色软芯。"
    )
    c2 = sanitize_non_deforming_shot_text(marsh33_s2_global)
    for forbidden in ("薄脆", "软芯", "可塑", "柔软", "捏捏"):
        assert forbidden not in c2, f"forbidden token {forbidden!r} leaked into {c2!r}"
    assert "半透明乳白色磨砂外壳" in c2

    marsh22_s2_global = "盒内并列4支粉红、鹅黄、天蓝斜纹胶囊捏捏，哑光薄脆外壳内包黄、粉、蓝三色蓬松绵密内芯。"
    c3 = sanitize_non_deforming_shot_text(marsh22_s2_global)
    for forbidden in ("薄脆", "内包", "内芯", "捏捏"):
        assert forbidden not in c3
    assert "哑光外壳" in c3

    # 3. Transparent resin embeds (rose bar bubbles + flowers) MUST be preserved while elastic deform clause is stripped
    rose_bar_global = (
        "约14×3×3厘米长方体晶莹透明高弹软胶长条（内部可见少量细小自然气泡，纵向密封嵌入3朵浅紫色立体仿真玫瑰花与翠绿色叶片）；"
        "材质如水晶冰块般透亮柔韧、捏压可大幅凹陷弯曲并自然回弹复原，无任何外包装盒或袋。"
    )
    c4 = sanitize_non_deforming_shot_text(rose_bar_global)
    assert "内部可见少量细小自然气泡" in c4
    assert "3朵浅紫色立体仿真玫瑰花与翠绿色叶片" in c4
    assert "无任何外包装盒或袋" in c4
    for forbidden in ("高弹", "软胶", "捏压", "凹陷", "弯曲", "回弹"):
        assert forbidden not in c4, f"forbidden token {forbidden!r} leaked into {c4!r}"


