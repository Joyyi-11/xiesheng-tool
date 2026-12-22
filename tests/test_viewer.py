"""LongCut 风格本地同屏阅读器：时间轴对齐、Range 206 与 API 单测（纯内存，不依赖端口绑定）。"""

import io
import json

from src.models.schemas import EpisodeInfo
from src.viewer.server import _make_handler, list_episodes, parse_markdown_sections
from src.viewer.timeline import (
    align_markdown_to_timeline,
    build_initial_timeline,
    detect_media_and_embed,
    ensure_timeline_for_md,
)


def _call_handler(handler_cls, path: str, headers: dict | None = None):
    """直接驱动 BaseHTTPRequestHandler 处理一次 GET 请求，零 TCP 依赖。"""
    raw_req = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
    for k, v in (headers or {}).items():
        raw_req += f"{k}: {v}\r\n"
    raw_req += "\r\n"
    buf_out = io.BytesIO()

    class _FakeSock:
        def makefile(self, mode, *a, **kw):
            if "r" in mode:
                return io.BytesIO(raw_req.encode("utf-8"))
            return buf_out

        def sendall(self, data):
            buf_out.write(data)

    handler_cls(_FakeSock(), ("127.0.0.1", 12345), None)
    raw_resp = buf_out.getvalue()
    head, _, body = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    resp_headers = {}
    for ln in lines[1:]:
        if ":" in ln:
            hk, hv = ln.split(":", 1)
            resp_headers[hk.strip().lower()] = hv.strip()
    return status, resp_headers, body


def test_detect_media_and_embed_across_four_sources(tmp_path):
    yt_embed, _ = detect_media_and_embed("youtube", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path, "ep")
    assert yt_embed == {"type": "youtube", "video_id": "dQw4w9WgXcQ"}

    bili_url = "https://www.bilibili.com/video/BV159Tq67EFT?p=2"
    bili_embed, _ = detect_media_and_embed("bilibili", bili_url, tmp_path, "ep")
    assert bili_embed == {"type": "bilibili", "bvid": "BV159Tq67EFT", "page": 2}

    (tmp_path / "xep.mp4").write_bytes(b"mp4bytes")
    x_embed, x_media = detect_media_and_embed("x", "https://x.com/u/status/123", tmp_path, "xep")
    assert x_embed == {"type": "video"} and x_media.endswith("xep.mp4")

    (tmp_path / "xyz.m4a").write_bytes(b"m4abytes")
    xyz_url = "https://www.xiaoyuzhoufm.com/episode/abc"
    xyz_embed, xyz_media = detect_media_and_embed("xiaoyuzhou", xyz_url, tmp_path, "xyz")
    assert xyz_embed == {"type": "audio"} and xyz_media.endswith("xyz.m4a")


def test_align_markdown_and_ensure_timeline(tmp_path):
    md = (
        "# 测试标题\n\n"
        "> 来源：测试播客 | 测试标题 | 2026-12-22\n\n"
        "## 摘要\n\n这是一段摘要。\n\n"
        "## 核心观点\n\n"
        "- **第一条观点。**展开说明。「工具的价值是放大判断力。」\n\n"
        "## 原文转录\n\n"
        "【主播】大家好，欢迎收听本期节目。今天我们聊工具设计。\n\n"
        "【嘉宾】我觉得工具的价值是放大判断力。不是替代人的思考。\n"
    )
    segs = [
        {"start_time": 0.0, "end_time": 4.0, "text": "大家好欢迎收听本期节目"},
        {"start_time": 4.0, "end_time": 8.0, "text": "今天我们聊工具设计"},
        {"start_time": 8.5, "end_time": 13.0, "text": "我觉得工具的价值是放大判断力"},
        {"start_time": 13.0, "end_time": 17.0, "text": "不是替代人的思考"},
    ]
    sents, anchors = align_markdown_to_timeline(md, segs)
    assert len(sents) >= 4
    assert sents[0]["start"] == 0.0
    assert sents[2]["start"] >= 8.0
    assert len(anchors) == 1
    assert "放大判断力" in anchors[0]["text"]
    assert anchors[0]["start"] >= 8.0

    md_path = tmp_path / "demo.md"
    md_path.write_text(md, encoding="utf-8")
    (tmp_path / "demo_segments.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
    tl = ensure_timeline_for_md(md_path)
    assert (tmp_path / "demo_timeline.json").is_file()
    assert len(tl["sentences"]) == len(sents)


def test_viewer_http_endpoints_and_range_206(tmp_path):
    media = tmp_path / "demo.mp4"
    media.write_bytes(b"0123456789ABCDEF" * 200)
    md_path = tmp_path / "demo.md"
    md_path.write_text(
        "# Demo\n\n> 来源：Local | Demo | 2026-12-22\n\n## 摘要\n\n摘要内容。\n\n## 原文转录\n\n【主播】你好世界。\n",
        encoding="utf-8",
    )
    ep = EpisodeInfo(
        url="file:///demo.mp4",
        title="Demo",
        podcast_name="Local",
        pub_date="2026-12-22",
        show_notes="",
        audio_url=str(media),
        source="local",
        metadata={"local_media_path": str(media)},
    )
    build_initial_timeline(
        ep,
        [{"start_time": 0.0, "end_time": 2.0, "text": "你好世界。", "speaker": "主播"}],
        output_dir=tmp_path,
        safe_name="demo",
        duration_sec=2.0,
    )
    assert len(list_episodes(tmp_path)) == 1
    assert parse_markdown_sections(md_path.read_text(encoding="utf-8"))["summary"] == "摘要内容。"

    handler_cls = _make_handler(tmp_path, default_id="demo")

    st, _, body = _call_handler(handler_cls, "/")
    assert st == 200 and "撷声" in body.decode("utf-8")

    st, _, body = _call_handler(handler_cls, "/api/episodes")
    assert st == 200 and json.loads(body.decode("utf-8"))["default_id"] == "demo"

    st, _, body = _call_handler(handler_cls, "/api/episode?id=demo")
    ep_data = json.loads(body.decode("utf-8"))
    assert st == 200
    assert ep_data["timeline"]["has_local_media"] is True
    assert "media_path" not in ep_data["timeline"]

    st, hdrs, body = _call_handler(handler_cls, "/api/media?id=demo", {"Range": "bytes=0-15"})
    assert st == 206
    assert hdrs.get("accept-ranges") == "bytes"
    assert hdrs.get("content-range") == "bytes 0-15/3200"
    assert body == b"0123456789ABCDEF"
