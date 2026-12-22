"""LongCut 风格本地免费同屏阅读 HTTP 服务（纯标准库，支持 HTTP Range 206）。"""

from __future__ import annotations

import json
import mimetypes
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from src.viewer.timeline import ensure_timeline_for_md

DEFAULT_VIEW_HOST = "127.0.0.1"
DEFAULT_VIEW_PORT = 8766
_TEMPLATE_PATH = Path(__file__).with_name("template.html")
_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

_MIME_OVERRIDES = {
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".opus": "audio/ogg",
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".m4s": "audio/mp4",
}


def parse_markdown_sections(md_text: str) -> dict[str, Any]:
    """把撷声结构化 ``.md`` 拆成前端渲染所需的章节字典（不改动原文件）。"""
    title_match = re.match(r"^#\s+(.+)$", md_text, re.M)
    source_match = re.search(r"^>\s*来源[：:]\s*(.+)$", md_text, re.M)
    title = title_match.group(1).strip() if title_match else ""
    source_line = source_match.group(1).strip() if source_match else ""

    matches = list(_SECTION_RE.finditer(md_text))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        name = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
        body = md_text[start:end].strip()
        if name in ("原文转录", "全文转录"):
            body = re.split(r"\n-{3,}\s*\n", body, maxsplit=1)[0].strip()
        sections[name] = body

    return {
        "title": title,
        "source_line": source_line,
        "show_notes": sections.get("Show Notes", ""),
        "summary": sections.get("摘要", ""),
        "key_points_md": sections.get("核心观点", ""),
        "glossary_md": sections.get("术语表", ""),
        "questions_md": sections.get("问题与思考", ""),
        "speaker_intro_md": sections.get("人物简介", ""),
    }


def list_episodes(output_dir: Path) -> list[dict[str, Any]]:
    """扫描 ``output/*.md``，返回按修改时间倒序排列的单集列表。"""
    if not output_dir.is_dir():
        return []
    mds = sorted(
        (p for p in output_dir.glob("*.md") if p.is_file() and not p.name.startswith("_")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    for p in mds:
        stem = p.stem
        has_timeline = (output_dir / f"{stem}_timeline.json").is_file()
        has_segments = (output_dir / f"{stem}_segments.json").is_file()
        items.append(
            {
                "id": stem,
                "title": stem,
                "filename": p.name,
                "has_timeline": has_timeline,
                "has_segments": has_segments,
                "degraded": stem.endswith(".degraded"),
            }
        )
    return items


def _resolve_md_by_id(output_dir: Path, ep_id: str) -> Path | None:
    if not ep_id or "/" in ep_id or "\\" in ep_id or ".." in ep_id:
        return None
    exact = output_dir / f"{ep_id}.md"
    if exact.is_file() and exact.resolve().parent == output_dir.resolve():
        return exact
    return None


def _resolve_target_stem(output_dir: Path, target: str | None) -> str | None:
    if not target:
        return None
    tp = Path(target)
    if tp.is_file() and tp.suffix.lower() == ".md":
        return tp.stem
    for ep in list_episodes(output_dir):
        if ep["id"] == target or target in ep["id"]:
            return ep["id"]
    return None


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def _make_handler(output_dir: Path, default_id: str | None = None):
    out_resolved = output_dir.resolve()

    class ViewerHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if not _TEMPLATE_PATH.is_file():
                    self._send_json(500, {"error": "template.html missing"})
                    return
                data = _TEMPLATE_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/episodes":
                eps = list_episodes(out_resolved)
                self._send_json(200, {"episodes": eps, "default_id": default_id or (eps[0]["id"] if eps else None)})
                return

            if path == "/api/episode":
                ep_id = (qs.get("id") or [default_id or ""])[0]
                md_path = _resolve_md_by_id(out_resolved, ep_id)
                if md_path is None:
                    self._send_json(404, {"error": f"episode not found: {ep_id}"})
                    return
                md_text = md_path.read_text(encoding="utf-8", errors="replace")
                sections = parse_markdown_sections(md_text)
                timeline = ensure_timeline_for_md(md_path)
                has_media = bool(timeline.get("media_path") and Path(timeline["media_path"]).is_file())
                # 不向浏览器暴露完整绝对路径
                safe_tl = {k: v for k, v in timeline.items() if k != "media_path"}
                safe_tl["has_local_media"] = has_media
                safe_tl["media_url"] = f"/api/media?id={ep_id}" if has_media else None
                video_exts = (".mp4", ".mkv", ".mov", ".webm", ".flv")
                safe_tl["media_kind"] = (
                    "video"
                    if has_media and Path(timeline["media_path"]).suffix.lower() in video_exts
                    else ("audio" if has_media else None)
                )
                self._send_json(
                    200,
                    {
                        "id": ep_id,
                        "sections": sections,
                        "timeline": safe_tl,
                    },
                )
                return

            if path == "/api/media":
                ep_id = (qs.get("id") or [""])[0]
                md_path = _resolve_md_by_id(out_resolved, ep_id)
                if md_path is None:
                    self._send_json(404, {"error": "episode not found"})
                    return
                timeline = ensure_timeline_for_md(md_path)
                media_str = timeline.get("media_path")
                if not media_str:
                    self._send_json(404, {"error": "no local media for episode"})
                    return
                media_path = Path(media_str).resolve()
                if not media_path.is_file():
                    self._send_json(404, {"error": "media file missing"})
                    return
                self._serve_media_range(media_path)
                return

            self._send_json(404, {"error": "not found"})

        def _serve_media_range(self, media_path: Path) -> None:
            size = media_path.stat().st_size
            mime = _guess_mime(media_path)
            range_hdr = (self.headers.get("Range") or "").strip()

            start = 0
            end = size - 1
            status = 200
            if range_hdr:
                m = _RANGE_RE.match(range_hdr)
                if not m:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                rs, re_s = m.group(1), m.group(2)
                if rs == "" and re_s == "":
                    status = 200
                elif rs == "":
                    length = int(re_s)
                    start = max(0, size - length)
                    end = size - 1
                    status = 206
                else:
                    start = int(rs)
                    end = int(re_s) if re_s else size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    status = 206

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()

            remaining = length
            chunk_size = 64 * 1024
            try:
                with open(media_path, "rb") as f:
                    f.seek(start)
                    while remaining > 0:
                        data = f.read(min(chunk_size, remaining))
                        if not data:
                            break
                        self.wfile.write(data)
                        remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # noqa: A003
            return

    return ViewerHandler


def start_viewer(
    output_dir: Path,
    *,
    target: str | None = None,
    host: str = DEFAULT_VIEW_HOST,
    port: int = DEFAULT_VIEW_PORT,
    open_browser: bool = True,
) -> None:
    """启动 LongCut 风格本地同屏阅读服务（阻塞运行，Ctrl+C 停止）。"""
    out_dir = Path(output_dir)
    if target and Path(target).is_file():
        out_dir = Path(target).resolve().parent
    default_id = _resolve_target_stem(out_dir, target)
    handler = _make_handler(out_dir, default_id=default_id)
    srv = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    if default_id:
        url += f"?id={default_id}"
    print(f"\n撷声同屏阅读器已启动: {url}")
    print(f"  文稿目录: {out_dir.resolve()}")
    print("  快捷键: Space 播放/暂停 | ← / → 快退/快进 5 秒 | Ctrl+C 停止\n", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
