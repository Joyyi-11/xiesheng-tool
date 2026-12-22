"""句级时间轴对齐索引（``_timeline.json``）构建与重建。

不污染 ``.md`` 排版：所有句级时间戳与金句跳播锚点均独立存放在
``output/<safe_name>_timeline.json``（已被 ``.gitignore`` 忽略）。
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.scraper.bilibili import _find_bvid, parse_part_number
from src.scraper.x import is_x_url
from src.scraper.youtube import is_youtube_url, parse_video_id
from src.utils import SPEAKER_BLOCK_RE, TRANSCRIPT_HEADING_RE

_VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".flv")
_AUDIO_EXTS = (".m4a", ".mp3", ".opus", ".aac", ".flac", ".ogg", ".wav", ".m4s")
_ALL_MEDIA_EXTS = _VIDEO_EXTS + _AUDIO_EXTS
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")
_CLEAN_RE = re.compile(r"[\s，。！？、；：,.!?;:「」『』“”\"'（）()【】\[\]—\-·《》*`]+")
_QUOTE_RE = re.compile(r"「([^「」]{6,120})」")


def _norm_for_match(text: str) -> str:
    return _CLEAN_RE.sub("", (text or "").lower())


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _pair_score(needle: str, hay: str) -> float:
    if not needle or not hay:
        return 0.0
    if needle in hay:
        return 1.0
    bn = _bigrams(needle)
    bh = _bigrams(hay)
    inter = len(bn & bh)
    if inter == 0:
        return 0.0
    jaccard = inter / len(bn)
    if jaccard >= 0.45:
        return jaccard
    return max(jaccard, SequenceMatcher(None, needle, hay).ratio() * 0.85)


def _find_local_media(output_dir: Path, safe_name: str, prefer_video: bool = True) -> Path | None:
    order = _VIDEO_EXTS + _AUDIO_EXTS if prefer_video else _AUDIO_EXTS + _VIDEO_EXTS
    for ext in order:
        p = output_dir / f"{safe_name}{ext}"
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def detect_media_and_embed(
    source: str,
    source_url: str,
    output_dir: Path,
    safe_name: str,
    *,
    explicit_media: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    """探测最佳播放器类型与本地媒体文件路径。"""
    src = (source or "").lower()
    url = (source_url or "").strip()

    local_path: Path | None = None
    if explicit_media:
        ep = Path(explicit_media)
        if ep.is_file():
            local_path = ep.resolve()

    if src == "youtube" or (not src and is_youtube_url(url)):
        vid = parse_video_id(url)
        if local_path is None:
            local_path = _find_local_media(output_dir, safe_name, prefer_video=False)
        embed: dict[str, Any] = {"type": "youtube", "video_id": vid or ""}
        return embed, str(local_path) if local_path else None

    if src == "bilibili" or (not src and "bilibili.com" in url.lower()):
        bvid = _find_bvid(url) or ""
        page = parse_part_number(url) or 1
        if local_path is None:
            local_path = _find_local_media(output_dir, safe_name, prefer_video=True)
        embed = {"type": "bilibili", "bvid": bvid, "page": page}
        return embed, str(local_path) if local_path else None

    if src == "x" or (not src and is_x_url(url)):
        if local_path is None:
            local_path = _find_local_media(output_dir, safe_name, prefer_video=True)
        kind = "video" if (local_path and local_path.suffix.lower() in _VIDEO_EXTS) else "audio"
        return {"type": kind}, str(local_path) if local_path else None

    # 小宇宙 / 本地文件 / 未知来源
    if local_path is None:
        local_path = _find_local_media(output_dir, safe_name, prefer_video=(src == "local"))
    kind = "video" if (local_path and local_path.suffix.lower() in _VIDEO_EXTS) else "audio"
    return {"type": kind}, str(local_path) if local_path else None


def build_initial_timeline(
    episode,
    segments: list[dict],
    *,
    output_dir: Path,
    safe_name: str,
    duration_sec: float = 0.0,
) -> dict[str, Any]:
    """Phase A 结束时落盘初始句级时间轴 ``output/<safe_name>_timeline.json``。"""
    meta = getattr(episode, "metadata", None) or {}
    embed, media_path = detect_media_and_embed(
        getattr(episode, "source", ""),
        getattr(episode, "url", ""),
        output_dir,
        safe_name,
        explicit_media=meta.get("local_media_path"),
    )
    items: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        st = float(seg.get("start_time", seg.get("start", 0.0)))
        ed = float(seg.get("end_time", seg.get("end", st)))
        items.append(
            {
                "id": f"s{idx:04d}",
                "turn": idx,
                "speaker": seg.get("speaker") or "SPEAKER_00",
                "text": txt,
                "start": round(st, 3),
                "end": round(max(ed, st), 3),
            }
        )
    dur = float(duration_sec or (items[-1]["end"] if items else 0.0))
    payload: dict[str, Any] = {
        "version": 1,
        "title": getattr(episode, "title", safe_name),
        "podcast_name": getattr(episode, "podcast_name", ""),
        "source": getattr(episode, "source", ""),
        "source_url": getattr(episode, "url", ""),
        "duration_sec": round(dur, 3),
        "embed": embed,
        "media_path": media_path,
        "sentences": items,
        "anchors": [],
    }
    out_path = output_dir / f"{safe_name}_timeline.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _extract_transcript_turns(md_text: str) -> list[tuple[str, str]]:
    """提取 ``## 原文转录`` 中的 ``[(speaker, text), ...]`` 话轮。"""
    m = TRANSCRIPT_HEADING_RE.search(md_text)
    if not m:
        return []
    body = md_text[m.end() :]
    # 剔除文末页脚分隔线及统计行
    body = re.split(r"\n-{3,}\s*\n", body, maxsplit=1)[0]
    turns: list[tuple[str, str]] = []
    for block in re.split(r"\n\s*\n", body):
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            mb = SPEAKER_BLOCK_RE.match(line)
            if mb:
                turns.append((mb.group(1).strip(), mb.group(2).strip()))
            elif line.startswith("[SPEAKER_"):
                ms = re.match(r"^\[(SPEAKER_\d+)\]\s*(.*)$", line)
                if ms:
                    turns.append((ms.group(1), ms.group(2).strip()))
            elif turns:
                prev_spk, prev_txt = turns[-1]
                turns[-1] = (prev_spk, (prev_txt + " " + line).strip())
            else:
                turns.append(("", line))
    return turns


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", text or "").strip()
    if not clean:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(clean) if p.strip()]
    # 过短残片并入上一句，保持可读和点击舒适度
    out: list[str] = []
    for p in parts:
        if out and len(p) <= 3 and len(out[-1]) < 120:
            out[-1] += p
        else:
            out.append(p)
    return out


def _extract_anchor_candidates(md_text: str, handoff: dict | None = None) -> list[str]:
    """从 handoff 或成稿核心观点中抽取需要跳播的锚点文本。"""
    cands: list[str] = []
    if handoff:
        for kp in handoff.get("key_points") or []:
            if isinstance(kp, dict):
                for field in ("quote", "anchor"):
                    val = (kp.get(field) or "").strip()
                    if len(val) >= 4:
                        cands.append(val)
        for q in handoff.get("questions") or []:
            if isinstance(q, dict):
                val = (q.get("anchor") or "").strip()
                if len(val) >= 4:
                    cands.append(val)
    # 补充解析 Markdown 中核心观点的「...」金句
    mk = re.search(r"^##\s*核心观点\s*$(.*?)(?=^##\s|\Z)", md_text, re.M | re.S)
    if mk:
        for qm in _QUOTE_RE.finditer(mk.group(1)):
            cands.append(qm.group(1).strip())
    # 去重保序
    seen: set[str] = set()
    uniq: list[str] = []
    for c in cands:
        key = _norm_for_match(c)
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def align_markdown_to_timeline(
    md_text: str,
    segments: list[dict],
    *,
    handoff: dict | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """将精校后 ``.md`` 的每一句对齐到原始 ``segments`` 时间轴，并生成金句跳播锚点。"""
    turns = _extract_transcript_turns(md_text)
    if not turns:
        return [], []

    seg_list = [
        {
            "start": float(s.get("start_time", s.get("start", 0.0))),
            "end": float(s.get("end_time", s.get("end", 0.0))),
            "norm": _norm_for_match(s.get("text", "")),
        }
        for s in segments
        if (s.get("text") or "").strip()
    ]
    total_segs = len(seg_list)
    total_dur = seg_list[-1]["end"] if seg_list else 0.0

    # 先展平所有句子并按字符位置做单调窗口匹配
    flat_sents: list[dict[str, Any]] = []
    for t_idx, (spk, txt) in enumerate(turns):
        for s_text in _split_sentences(txt):
            flat_sents.append(
                {
                    "id": f"s{len(flat_sents):04d}",
                    "turn": t_idx,
                    "speaker": spk,
                    "text": s_text,
                    "norm": _norm_for_match(s_text),
                    "start": 0.0,
                    "end": 0.0,
                }
            )

    if total_segs > 0 and flat_sents:
        # 构建归一化拼接全文及每个 segment 对应的字符区间，用于精确插值
        cum_starts: list[int] = []
        cursor_ch = 0
        for sg in seg_list:
            cum_starts.append(cursor_ch)
            cursor_ch += len(sg["norm"])

        seg_cursor = 0
        last_time = 0.0
        for item in flat_sents:
            needle = item["norm"]
            if not needle:
                item["start"] = round(last_time, 3)
                item["end"] = round(last_time, 3)
                continue

            win_lo = max(0, seg_cursor - 2)
            win_hi = min(total_segs, seg_cursor + 24)
            best_score = 0.0
            best_idx = seg_cursor
            for k in range(win_lo, win_hi):
                hay = seg_list[k]["norm"]
                if not hay:
                    continue
                sc = _pair_score(needle, hay)
                if sc < 0.7 and len(hay) < len(needle) and k + 1 < total_segs:
                    # 仅当单段确实装不下整句且起始落在当前段时才尝试跨段拼接
                    if needle[: min(4, len(needle))] in hay:
                        combo = hay + seg_list[k + 1]["norm"]
                        sc = max(sc, _pair_score(needle, combo) * 0.95)
                if sc > best_score:
                    best_score = sc
                    best_idx = k
                    if sc >= 0.99:
                        break

            if best_score < 0.25 and total_segs > 24:
                # 小范围未命中时向前多探一段
                far_hi = min(total_segs, seg_cursor + 80)
                for k in range(win_hi, far_hi):
                    sc = _pair_score(needle, seg_list[k]["norm"])
                    if sc > best_score:
                        best_score = sc
                        best_idx = k
                        if sc >= 0.85:
                            break

            if best_score >= 0.25 and best_idx < total_segs:
                sg = seg_list[best_idx]
                st, ed = sg["start"], max(sg["end"], sg["start"])
                pos = sg["norm"].find(needle[: min(6, len(needle))])
                if pos > 0 and len(sg["norm"]) > 0:
                    frac = pos / len(sg["norm"])
                    st = sg["start"] + (ed - sg["start"]) * frac
                if st < last_time - 3.0:
                    st = last_time
                item["start"] = round(st, 3)
                item["end"] = round(max(ed, st), 3)
                last_time = st
                seg_cursor = best_idx
            else:
                # 兜底按进度比例估算
                est = total_dur * (int(item["id"][1:]) / max(len(flat_sents), 1))
                st = max(last_time, est)
                item["start"] = round(st, 3)
                item["end"] = round(st, 3)
                last_time = st

        # 顺手把每句的 end 收紧到下一句 start（若同话轮且递增）
        for i in range(len(flat_sents) - 1):
            nxt_st = flat_sents[i + 1]["start"]
            if nxt_st > flat_sents[i]["start"]:
                flat_sents[i]["end"] = round(nxt_st, 3)

    sentences_out = [
        {
            "id": x["id"],
            "turn": x["turn"],
            "speaker": x["speaker"],
            "text": x["text"],
            "start": x["start"],
            "end": x["end"],
        }
        for x in flat_sents
    ]

    # 生成金句/核心观点跳播锚点
    anchors: list[dict[str, Any]] = []
    for cand in _extract_anchor_candidates(md_text, handoff=handoff):
        cn = _norm_for_match(cand)
        if not cn:
            continue
        best_sc = 0.0
        best_sent = None
        for item in flat_sents:
            sc = _pair_score(cn, item["norm"])
            if sc > best_sc:
                best_sc = sc
                best_sent = item
                if sc >= 0.99:
                    break
        if best_sent is not None and best_sc >= 0.45:
            anchors.append(
                {
                    "text": cand,
                    "start": best_sent["start"],
                    "sentence_id": best_sent["id"],
                }
            )
    return sentences_out, anchors


def _infer_source_from_url(url: str) -> str:
    if is_youtube_url(url):
        return "youtube"
    if "bilibili.com" in (url or "").lower() or "b23.tv" in (url or "").lower():
        return "bilibili"
    if is_x_url(url):
        return "x"
    if (url or "").startswith("file://"):
        return "local"
    return "xiaoyuzhou"


def ensure_timeline_for_md(md_path: Path, *, force: bool = False) -> dict[str, Any]:
    """确保 ``<stem>_timeline.json`` 存在且不旧于 ``.md``；缺失或过期时自动重建。"""
    md_path = Path(md_path)
    output_dir = md_path.parent
    stem = md_path.stem
    tl_path = output_dir / f"{stem}_timeline.json"
    handoff_path = output_dir / f"{stem}_handoff.json"
    seg_path = output_dir / f"{stem}_segments.json"

    if (
        not force
        and tl_path.is_file()
        and tl_path.stat().st_mtime >= md_path.stat().st_mtime
    ):
        try:
            existing = json.loads(tl_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("sentences"):
                # 仅在媒体路径被移走时刷新
                if not existing.get("media_path") or Path(existing["media_path"]).is_file():
                    return existing
        except (OSError, json.JSONDecodeError):
            pass

    md_text = md_path.read_text(encoding="utf-8", errors="replace")
    handoff: dict[str, Any] = {}
    if handoff_path.is_file():
        try:
            handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            handoff = {}

    segments: list[dict] = []
    if seg_path.is_file():
        try:
            raw_segs = json.loads(seg_path.read_text(encoding="utf-8"))
            if isinstance(raw_segs, list):
                segments = raw_segs
        except (OSError, json.JSONDecodeError):
            segments = []

    prev_tl: dict[str, Any] = {}
    if tl_path.is_file():
        try:
            prev_tl = json.loads(tl_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_tl = {}

    # 尽力从 prev_tl / handoff / result_cache 还原 source_url
    source_url = prev_tl.get("source_url") or handoff.get("url") or ""
    if not source_url:
        cache_path = output_dir / ".work" / "result_cache.json"
        if cache_path.is_file():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                for rec in (cache.get("results") or cache).values() if isinstance(cache, dict) else []:
                    if isinstance(rec, dict) and Path(rec.get("md_path", "")).stem == stem:
                        source_url = rec.get("url", "")
                        break
            except (OSError, json.JSONDecodeError):
                pass

    source = prev_tl.get("source") or _infer_source_from_url(source_url)
    explicit_media = prev_tl.get("media_path")
    embed, media_path = detect_media_and_embed(
        source, source_url, output_dir, stem, explicit_media=explicit_media
    )

    sentences, anchors = align_markdown_to_timeline(md_text, segments, handoff=handoff)
    title = handoff.get("title") or prev_tl.get("title") or stem
    if title == stem:
        mt = re.match(r"^#\s+(.+)$", md_text, re.M)
        if mt:
            title = mt.group(1).strip()

    duration_sec = float(
        prev_tl.get("duration_sec")
        or (segments[-1].get("end_time", segments[-1].get("end", 0.0)) if segments else 0.0)
        or (sentences[-1]["end"] if sentences else 0.0)
    )

    payload: dict[str, Any] = {
        "version": 1,
        "title": title,
        "podcast_name": handoff.get("podcast_name") or prev_tl.get("podcast_name") or "",
        "source": source,
        "source_url": source_url,
        "duration_sec": round(duration_sec, 3),
        "embed": embed,
        "media_path": media_path,
        "sentences": sentences,
        "anchors": anchors,
    }
    if segments or sentences:
        tl_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
