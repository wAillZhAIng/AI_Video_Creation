from __future__ import annotations

import socket
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import AppError
from app.services.imports import parse_uploaded_document, validate_url_target
from app.services.parser import DeterministicScriptParser
from app.services.word_screenplay import read_blocks


ROOT = Path(__file__).resolve().parents[2]


def test_demo_script_parses_three_structured_shots() -> None:
    raw = (ROOT / "fixtures" / "demo_script.md").read_text(encoding="utf-8")
    result = DeterministicScriptParser().parse(raw)

    assert result["title"] == "雨夜归还：人物一致性验证"
    assert [shot["order"] for shot in result["shots"]] == [1, 2, 3]
    assert result["shots"][0]["duration_seconds"] == 5
    assert result["shots"][0]["camera_move"] == "缓慢推进"
    assert "深蓝色笔记本" in result["shots"][1]["visual_prompt"]
    assert "左眼下方小痣" in result["shots"][2]["visual_prompt"]


def test_parser_falls_back_to_paragraphs_and_preserves_content() -> None:
    raw = "第一段没有分镜标签。\n\n第二段仍应保留。"
    result = DeterministicScriptParser().parse(raw)
    assert len(result["shots"]) == 2
    assert "第一段" in result["shots"][0]["narration"]
    assert result["warnings"]


def test_text_and_docx_importers_extract_visible_content() -> None:
    md_data = (ROOT / "fixtures" / "demo_script.md").read_bytes()
    md_text, md_mime = parse_uploaded_document("demo_script.md", md_data, 2_000_000)
    assert md_mime == "text/markdown"
    assert "分镜 3" in md_text

    docx_data = (ROOT / "fixtures" / "demo_script.docx").read_bytes()
    docx_text, docx_mime = parse_uploaded_document("demo_script.docx", docx_data, 2_000_000)
    assert docx_mime.endswith("wordprocessingml.document")
    assert "雨夜街口" in docx_text
    assert "咖啡店窗边" in docx_text


@pytest.mark.parametrize("extension", [".docx", ".docm", ".dotx", ".dotm"])
def test_word_processes_content_controls_textboxes_and_tracked_insertions(extension):
    xml=b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                        xmlns:v="urn:schemas-microsoft-com:vml">
       <w:body><w:sdt><w:sdtContent><w:p><w:r><w:t>Controlled text</w:t></w:r></w:p></w:sdtContent></w:sdt>
       <w:p><w:r><w:t>Before</w:t><w:br/><w:t>after</w:t></w:r>
         <w:ins><w:r><w:t> inserted</w:t></w:r></w:ins><w:del><w:r><w:delText> removed</w:delText></w:r></w:del>
       </w:p><w:p><w:r><w:pict><v:shape><v:textbox><w:txbxContent>
       <w:p><w:r><w:t>Inside the box</w:t></w:r></w:p>
       </w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p></w:body></w:document>'''
    raw=BytesIO()
    with zipfile.ZipFile(raw,"w") as archive:
        archive.writestr("word/document.xml",xml)
    blocks=read_blocks(raw.getvalue(),2_000_000,"layout"+extension)
    assert [row["text"] for row in blocks]==["Controlled text","Before\nafter inserted","Inside the box"]
    flat,mime=parse_uploaded_document("layout"+extension,raw.getvalue(),2_000_000)
    assert flat=="Controlled text\nBefore\nafter inserted\nInside the box"
    assert mime.startswith("application/")


@pytest.mark.parametrize(
    ("filename", "data", "expected_code"),
    [
        ("empty.md", b"", "empty_document"),
        ("fake.docx", b"not-a-zip", "invalid_docx"),
        ("binary.txt", b"hello\x00world", "invalid_text_document"),
        ("script.exe", b"MZ", "unsupported_document_type"),
    ],
)
def test_importer_rejects_invalid_files(filename: str, data: bytes, expected_code: str) -> None:
    with pytest.raises(AppError) as raised:
        parse_uploaded_document(filename, data, 2_000_000)
    assert raised.value.code == expected_code


def test_url_import_is_disabled_by_default() -> None:
    with pytest.raises(AppError) as raised:
        validate_url_target("https://example.com/doc", Settings(allow_external_doc_import=False))
    assert raised.value.code == "url_import_disabled"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/doc",
        "http://localhost/doc",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
        "http://10.0.0.2/doc",
    ],
)
def test_url_validator_blocks_ssrf_targets(url: str) -> None:
    settings = Settings(allow_external_doc_import=True)
    with pytest.raises(AppError) as raised:
        validate_url_target(url, settings)
    assert raised.value.code in {"unsafe_url", "invalid_url"}


def test_url_validator_enforces_allowlist_and_dns_rebinding_check() -> None:
    settings = Settings(
        allow_external_doc_import=True,
        doc_import_allowed_hosts=("docs.example.test",),
    )

    def public_resolver(*_args, **_kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    assert validate_url_target("https://docs.example.test/page", settings, public_resolver) == "docs.example.test"

    with pytest.raises(AppError) as not_allowed:
        validate_url_target("https://example.test/page", settings, public_resolver)
    assert not_allowed.value.code == "host_not_allowed"

    def private_resolver(*_args, **_kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.2", 443))]

    with pytest.raises(AppError) as rebound:
        validate_url_target("https://docs.example.test/page", settings, private_resolver)
    assert rebound.value.code == "unsafe_url"


def test_parser_handles_feishu_time_ranges_and_global_setting() -> None:
    raw = """【全局设定】
总时长：17秒｜画幅：9:16竖屏｜风格：写实自然光影电影感
人物锚点：28岁东亚青年男性，戴哑光黑城市骑行头盔。
产品锁死锚点：黑色磨砂翼型转向尾灯。
禁止项：禁止出现字幕花字、水印、人物变脸。

镜头1（0-4秒）
景别与机位：中近景，后方追随跟拍。
画面主体：青年男子骑行向前。
动作轨迹：男子急停靠边回头。
运镜：手持稳定器前推跟拍。
光线与产品细节：阴天冷白自然光。
音效：刹车摩擦声。

镜头2（4-6秒）
画面主体：双手打开产品包装盒。
动作轨迹：右手取出转向尾灯展示。
音效：纸盒翻盖声。

镜头3（6-9.5秒）
- 画面主体与动作轨迹：将尾灯扣紧在座管上并点亮。
- 运镜与光线：固定特写，黄昏蓝调冷光。
- 音效：咔哒声。
"""
    result = DeterministicScriptParser().parse(raw)
    assert result["warnings"] == []
    assert len(result["shots"]) == 3
    assert [s["order"] for s in result["shots"]] == [1, 2, 3]
    assert [s["duration_seconds"] for s in result["shots"]] == [4.0, 2.0, 3.5]
    assert "全局设定" in result["metadata"]
    assert "总时长" not in result["metadata"]["全局设定"]
    assert "青年男子骑行向前" in result["shots"][0]["visual_prompt"]
    assert "黑色磨砂翼型转向尾灯" in result["shots"][0]["visual_prompt"]
    assert "禁止出现字幕花字" in result["shots"][0]["negative_prompt"]
    assert "刹车摩擦声" in result["shots"][0]["audio_direction"]
    assert "扣紧在座管上" in result["shots"][2]["visual_prompt"]


def test_parser_handles_compact_inline_shots_without_blank_lines() -> None:
    raw = """【全局设定】
画幅与画质：9:16竖屏，4K写实实拍质感，严禁出现字幕花字、水印。
产品锚点：浅鸭蛋青色哑光鸭蛋捏捏。

【分镜脚本（总时长3.2秒，共3镜）】
镜头1（0-2.0秒）：45°高俯拍POV近景固定机位。双手捧住鸭蛋捏捏捏裂脆壳。
镜头2（2.0-2.7秒）：硬跳切，俯拍近景。右手拇指按入亮橘红软芯。
镜头3（2.7-3.2秒）：硬跳切收尾，掌心托举回弹定格。
"""
    result = DeterministicScriptParser().parse(raw)
    assert result["warnings"] == []
    assert len(result["shots"]) == 3
    assert [s["duration_seconds"] for s in result["shots"]] == [2.0, 0.7, 0.5]
    assert "双手捧住鸭蛋捏捏" in result["shots"][0]["visual_prompt"]
    assert "浅鸭蛋青色哑光鸭蛋捏捏" in result["shots"][1]["visual_prompt"]
    assert "严禁出现字幕花字" in result["shots"][0]["negative_prompt"]


def test_parser_isolates_sync_sfx_and_postamble_constraints_without_leaking_music():
    from app.services.parser import strip_music_from_audio_direction

    raw = """==================================================
01 整体设定（原视频复刻规则）
==================================================
1. 原视频基础参数
- 视频总时长：17.0s
- 镜头总数量：2个镜头
- 视频画幅及分辨率：9:16 竖屏，1080x1920
- 原视频整体节奏：货车盲区痛点引入—夜路实测（随123 BPM欧美流行女声节拍切镜）
==================================================
02 替换层（允许修改的内容）
==================================================
- 产品名称：TURNSIGNAL Bike Turn Signal Light。
==================================================
03 逐镜头提示词（执行层）
==================================================
镜头1（0.0-4.0秒）：
- 场景：波士顿近郊微湿沥青社区街道。
- 画面内容：男孩骑童车急刹停稳。
- 同步音效：123 BPM欧美流行女声配乐起奏，同步货车沉重柴油机轰鸣、气刹排气声及童车急刹摩擦声。
镜头2（4.0-6.3秒）：
- 场景：波士顿夜间十字路口。
- 画面内容：尾灯地面投射橙色双箭头。
- 同步音效：123 BPM流行女声配乐于5.0s自然提前收尾，留出1秒真实夜路微风与童车胎噪。
==================================================
04 全片约束（最终质量控制）
==================================================
1. 参数约束：严格锁定总时长17.0s。
5. 音频约束：保留123 BPM F大调欧美流行女声配乐，刹车音效同步。
6. 禁止事项：严禁生成文字贴片与汉字乱码。
"""
    result = DeterministicScriptParser().parse(raw)
    assert len(result["shots"]) == 2
    s1, s2 = result["shots"]
    assert "123 BPM" not in s1["visual_prompt"]
    assert "同步音效" not in s1["visual_prompt"]
    assert "123 BPM" not in s2["visual_prompt"]
    assert "音频约束" not in s2["visual_prompt"]
    assert "严禁生成文字贴片与汉字乱码" in s1["negative_prompt"]
    assert "严禁生成文字贴片与汉字乱码" in s2["negative_prompt"]
    assert strip_music_from_audio_direction(s1["audio_direction"]) == "货车沉重柴油机轰鸣、气刹排气声及童车急刹摩擦声"
    assert strip_music_from_audio_direction(s2["audio_direction"]) == "真实夜路微风与童车胎噪"
    assert strip_music_from_audio_direction("纯粹无配乐的清脆咔嚓裂壳声，无BGM") == "清脆咔嚓裂壳声"


def test_music_cues_ignores_negated_bgm_phrases():
    from types import SimpleNamespace
    from app.services.music_cues import _inferred_audio_music

    shots = [
        SimpleNamespace(id="s1", audio_direction="00:00-00:03轻柔美式英语ASMR耳语，同步清脆裂壳声，无BGM"),
        SimpleNamespace(id="s2", audio_direction="纯粹无配乐的清脆咔嚓裂壳声与泡沫挤压声"),
    ]
    assert _inferred_audio_music(shots) == []


def test_strip_music_eliminates_electronic_chorus_and_beat_cues():
    from app.services.parser import strip_music_from_audio_direction

    cases = [
        ("律动感十足的流行电音副歌推进，路面轮胎滚动沙沙声与夜街车流声", "路面轮胎滚动沙沙声与夜街车流声"),
        ("音乐高潮踩点收尾，配合清晰转向提示“嘀嘀”声与夜风呼啸声干净收束", "清晰转向提示“嘀嘀”声与夜风呼啸声干净收束"),
        ("音乐节奏推进，盒盖掀起声与塑料机身拿取轻响", "盒盖掀起声与塑料机身拿取轻响"),
        ("音乐副歌节奏高昂，轮胎摩擦柏油路声与周边车辆呼啸声", "轮胎摩擦柏油路声与周边车辆呼啸声"),
        ("音乐踩点收束，搭配清脆转向电子提示音及夜间风声干净结束", "清脆转向电子提示音及夜间风声干净结束"),
    ]
    for raw, expected in cases:
        out = strip_music_from_audio_direction(raw)
        assert out == expected, f"got {out!r} for {raw!r}"
def test_parse_bracketed_mmss_inline_and_multiline_subfields() -> None:
    raw = """脚本一：纽约曼哈顿精英投行分析师的深夜高强度解压实录
物理与硬性规范
产品本体必须严格还原参考图中的圣诞主题脆皮捏捏乐三件套规格。
严禁出现任何可食用吞咽动作或暗示。
场景设定 纽约曼哈顿中城办公室桌面，深夜11点45分。
人物设定
28岁美国白人男性（Marcus），身穿深海军蓝西装。
技术参数与禁止项
拍摄参数：iPhone 16 Pro 竖屏（9:16）手持拍摄。
禁止项：严禁水印、穿模及任何人工背景音乐。
【00:00-00:03】 – 摄影与构图: 第一人称俯拍极近景特写镜头。 – 视觉与动作: 双手托住姜饼人脆皮捏捏乐并按压裂开。 – 照明与氛围: 冷白台灯主光。 – 音频与文字: 清脆的“咔嚓-噼啪”碎裂声。
【00:03-00:06】 – 摄影与构图: 俯拍中近景镜头。 – 视觉与动作: 手指轻敲红色展示礼盒。 – 照明与氛围: 自然室内光。 – 音频与文字: 清脆纸盒敲击声。
【00:06-00:10】
– 摄影与构图: 微距特写镜头。
– 视觉与动作: 双手拇指按压雪花脆皮外壳。
– 照明与氛围: 柔和侧光。
– 音频与文字: 密集高频脆壳碎裂声。
[00:10-00:13] - 摄影与构图: 掌心特写。 - 视觉与动作: 单手握拳碾碎残余脆壳。 - 照明与氛围: 暖光轮廓。 - 音频与文字: 厚实揉泥声。
(00:13-00:15) 结尾展示
– 视觉与动作: 镜头横移扫过桌面展示盒。
"""
    parsed = DeterministicScriptParser().parse(raw, max_shot_seconds=8.0, target_subshot_seconds=5.0)
    assert parsed["warnings"] == []
    assert parsed["title"] == "纽约曼哈顿精英投行分析师的深夜高强度解压实录"
    assert len(parsed["shots"]) == 5
    assert [s["duration_seconds"] for s in parsed["shots"]] == [3.0, 3.0, 4.0, 3.0, 2.0]
    assert parsed["shot_time_ranges"] == [
        [0.0, 3.0],
        [3.0, 6.0],
        [6.0, 10.0],
        [10.0, 13.0],
        [13.0, 15.0],
    ]
    shot1 = parsed["shots"][0]
    assert shot1["aspect_ratio"] == "9:16"
    assert "第一人称俯拍极近景特写镜头" in shot1["camera_move"]
    assert "冷白台灯主光" in shot1["lighting"]
    assert "咔嚓-噼啪" in shot1["audio_direction"]
    assert "咔嚓-噼啪" not in shot1["visual_prompt"]
    assert "全局一致设定：" in shot1["visual_prompt"]
    assert "纽约曼哈顿中城办公室桌面" in shot1["visual_prompt"]
    assert "Marcus" in shot1["visual_prompt"]
    assert "可食用吞咽" in shot1["negative_prompt"]
    assert "水印" in shot1["negative_prompt"]
    shot3 = parsed["shots"][2]
    assert "微距特写镜头" in shot3["camera_move"]
    assert "密集高频脆壳碎裂声" in shot3["audio_direction"]
    assert parsed["shots"][4]["scene_title"] == "结尾展示"
def test_aspect_ratio_ignores_lighting_ratio_and_reproduction_ratios() -> None:
    raw = """脚本一：画幅防误判测试
拍摄参数：4K 竖屏（9:16）手持拍摄。
- 色温与明暗关系：5200K中性自然日光，高调明亮，光比约1.1:1
- 产品规范：严格1:1还原参考图外观细节
【00:00-00:03】 – 视觉与动作: 展示产品外观。
【00:03-00:06】 – 视觉与动作: 手部按压产品。
"""
    parsed = DeterministicScriptParser().parse(raw, max_shot_seconds=8.0, target_subshot_seconds=5.0)
    assert len(parsed["shots"]) == 2
    assert [s["aspect_ratio"] for s in parsed["shots"]] == ["9:16", "9:16"]
