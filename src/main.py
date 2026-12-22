"""撷声 CLI（纯 ONNX 统一底座：说话人分离 + Qwen3-ASR 0.6B INT8）。

Usage:
    xiesheng https://www.xiaoyuzhoufm.com/episode/xxx
    xiesheng --file /path/to/recording.mp3 --title "我的录音"
    xiesheng --view [prefix_or_md]
"""

import argparse
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path

# Windows terminal encoding fix
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.audio import convert_to_wav, download_audio, get_duration_seconds
from src.config import DEFAULT_LLM_PROVIDER, LLM_MODELS, get_llm_config, llm_configured
from src.diarization.speaker_resolver import parse_stated_speaker_count
from src.models.schemas import EpisodeInfo, TranscriptResult
from src.processor import llm_processor
from src.processor.normalize import normalize_markdown, normalize_quotes
from src.processor.output_quality import assert_valid_output_doc
from src.renderer.markdown import build_output_markdown
from src.result_cache import find_cached_handoff, find_cached_markdown, record_handoff, record_result
from src.scraper import scrape_episode
from src.scraper.local_file import build_local_episode, prepare_local_wav
from src.transcriber.qwen3_transcriber import Qwen3ASRTranscriber, extract_hotwords_from_show_notes
from src.utils import CostTracker, Timer, episode_stem, fmt_time
from src.viewer.timeline import build_initial_timeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("xiesheng")


def build_session_doc(episode: EpisodeInfo, transcript_text: str) -> str:
    """Build a self-contained, speaker-labeled transcript for in-session post-processing."""
    lines = [
        f"# {episode.title}",
        "",
        f"> 来源：{episode.podcast_name}  |  {episode.pub_date}",
        "",
        "# Show Notes",
        "",
        episode.show_notes or "（无）",
        "",
        "# 转录全文（带说话人标签）",
        "",
        transcript_text,
    ]
    return "\n".join(lines)


def emit_session_handoff(
    output_dir,
    url,
    episode,
    raw_path,
    labeled_path,
    safe_name,
    spk_to_label=None,
    transcript_text="",
) -> None:
    """会话内校对链路交付：产出 OutputDoc JSON 骨架，交会话内 agent 填内容后跑渲染 CLI。"""
    print(f"\n原始转录已保存到: {raw_path}")
    if labeled_path is None:
        print("（未做说话人分离；如需说话人标签，请去掉 --no-diarization 后重跑）")
        record_handoff(output_dir, url, episode.pub_date, raw_path)
        return
    print(f"会话输入包（含 Show Notes 与说话人标签）已保存到: {labeled_path}")
    from src.processor.session_edit import SESSION_SPEC_VERSION

    skeleton = {
        "title": episode.title,
        "podcast_name": episode.podcast_name,
        "pub_date": episode.pub_date,
        "show_notes": episode.show_notes,
        "full_text": normalize_quotes(transcript_text),
        "speaker_mapping": dict(spk_to_label or {}),
        "speaker_intro": "",
        "summary": "",
        "key_points": [],
        "questions": [],
        "keywords": [],
    }
    json_path = output_dir / f"{safe_name}_handoff.json"
    json_path.write_text(
        json.dumps(skeleton, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"会话校订骨架（OutputDoc JSON，v{SESSION_SPEC_VERSION}）已保存到: {json_path}")
    print(
        "→ 在会话内补全 summary / 核心观点 / 问题与思考 / 术语表 / 人物简介"
        "（可修正 speaker_mapping），并按 SOP 重建与重渲染："
    )
    print(
        f'    python -m src.processor.rebuild_transcript "{safe_name}_diarized.txt"'
        f' --speaker-map "..." -o "{safe_name}.md" --replace-transcript'
    )
    print(f'    python scripts/oneoff/render_upper_from_handoff.py "{safe_name}" --apply')
    print("  渲染脚本按 to_display_label 统一输出【短名】标签，与 API 链路等价。")
    record_handoff(output_dir, url, episode.pub_date, json_path)


def _backup_diarized(path: Path) -> None:
    """覆盖 _diarized.txt 前备份首次原稿（供诊断与回溯）。"""
    if not path.exists():
        return
    bak = path.with_name(path.name + ".bak")
    if bak.exists():
        return
    try:
        shutil.copy(path, bak)
        logger.info("已备份原稿到 %s", bak)
    except OSError as e:
        logger.warning("原稿备份失败（不影响主流程）：%s", e)


def _finalize_labeling(labeled_segments, episode, output_dir, safe_name):
    """确定性身份核验 + 写 _diarized.txt。返回 (transcript_text, spk_to_label, issues, labeled_path)。"""
    from src.diarization.speaker_diarization import format_labeled_segments
    from src.diarization.speaker_resolver import resolve_and_label

    transcript_text = format_labeled_segments(labeled_segments)
    labeled_segments, spk_to_label, resolve_issues = resolve_and_label(labeled_segments, episode.show_notes)
    labeled_path = output_dir / f"{safe_name}_diarized.txt"
    _backup_diarized(labeled_path)
    labeled_path.write_text(
        build_session_doc(episode, normalize_quotes(transcript_text)),
        encoding="utf-8",
    )
    logger.info("带说话人标签的转录已保存到 %s", labeled_path)
    if resolve_issues:
        logger.warning("说话人命名告警：%s", "；".join(resolve_issues))
    return transcript_text, spk_to_label, resolve_issues, labeled_path


def _find_existing_wav(output_dir: Path, safe_name: str) -> Path | None:
    """--refresh-diarization 时复用已有 WAV，跳过下载与转换。"""
    p = output_dir / f"{safe_name}.wav"
    return p if p.exists() else None


def _fetch_audio(episode: EpisodeInfo, output_dir: Path, safe_name: str) -> Path:
    """按音源获取音频并转成 16k mono WAV。"""
    source = getattr(episode, "source", "xiaoyuzhou")
    if source == "local":
        return prepare_local_wav(episode.audio_url, output_dir, stem=safe_name)
    if source == "bilibili":
        from src.scraper.bilibili import download_audio as bilibili_download_audio

        audio_file = bilibili_download_audio(episode.url, output_dir, stem=safe_name)
    elif source == "x":
        from src.scraper.x import download_audio as x_download_audio

        audio_file = x_download_audio(episode.url, output_dir, stem=safe_name)
    elif source == "youtube":
        from src.scraper.youtube import download_audio as youtube_download_audio

        audio_file = youtube_download_audio(episode.url, output_dir, stem=safe_name)
    else:
        audio_file = download_audio(episode.audio_url, output_dir, stem=safe_name)
    return convert_to_wav(audio_file, output_dir, stem=safe_name)


def _load_segments_json(output_dir: Path, safe_name: str) -> list[dict] | None:
    """--refresh-diarization 时复用首次转录持久化的原始 segments。"""
    p = output_dir / f"{safe_name}_segments.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("读取 %s 失败：%s", p, e)
        return None


def _persist_timeline_safe(episode: EpisodeInfo, segments: list[dict], output_dir: Path, safe_name: str, dur: float):
    try:
        build_initial_timeline(
            episode,
            segments,
            output_dir=output_dir,
            safe_name=safe_name,
            duration_sec=dur,
        )
    except Exception as exc:
        logger.warning("生成 _timeline.json 失败（不影响主流程）：%s", exc)


def _run_onnx_diarize_stage(
    wav_file: Path,
    *,
    diarization_mode: str,
    no_probe: bool,
    probe_sample_ratio: float,
    explicit_speakers: int | None,
    base_k: int | None,
    work_dir: Path,
) -> tuple[list[dict] | None, str]:
    """Step 3（先分离）：跑纯 ONNX 预检与声纹聚类，返回 ``(speaker_segments, mode_tag)``。

    - 预检判定单人（``backend="solo"`` 且未显式 ``--speakers``）时返回 ``(None, "solo")``，
      省掉全量分离时间；
    - 多人时直接复用 ``probe`` 缓存特征完成全量聚类，返回带精确边界的说话人时间轴。
    """
    from src.diarization.probe import probe_diarization, suggest
    from src.diarization.speaker_diarization import run_diarization

    probe_cache: dict | None = None
    probed_speakers: int | None = None

    if diarization_mode == "auto" and not no_probe and not explicit_speakers:
        try:
            logger.info("Step 3 前置：纯 ONNX 声学人数预检（probe，抽样 %s）...", probe_sample_ratio)
            probe_result = probe_diarization(
                wav_file, sample_ratio=probe_sample_ratio, return_cache=True
            )
            sug = suggest(probe_result)
            logger.info("预检结果：%s", sug["reason"])
            print(
                f"  人数预检 → {sug['backend']}"
                + (f"，K={sug['num_speakers']}" if sug["num_speakers"] else "")
                + f"（耗时 {probe_result['elapsed_total_s']}s）",
                file=sys.stderr,
            )
            if sug["backend"] == "solo":
                return None, "solo"
            probed_speakers = sug["num_speakers"]
            probe_cache = probe_result.get("_cache")
        except Exception as exc:
            logger.warning("声学预检失败，回退全量 ONNX 分离：%s", exc)

    effective_speakers = explicit_speakers or probed_speakers
    if effective_speakers is None:
        effective_speakers = max(2, base_k or 2)
        logger.warning(
            "未拿到可信说话人数，兜底 K=%d（如需更精确请用 --speakers 显式指定）",
            effective_speakers,
        )

    diar_segs = run_diarization(
        wav_file, num_speakers=effective_speakers, precomputed=probe_cache
    )
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "diarization.json").write_text(
            json.dumps(diar_segs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        logger.debug("保存 diarization.json 失败：%s", exc)
    return diar_segs, f"onnx(K={effective_speakers})"


def _normalize_labeled_segments(raw_segments: list[dict], *, default_speaker: str = "SPEAKER_00") -> list[dict]:
    """统一转换为 ``_finalize_labeling`` 所需的 ``{speaker, text, start, end}`` 结构。"""
    out: list[dict] = []
    for seg in raw_segments:
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        out.append(
            {
                "speaker": seg.get("speaker") or default_speaker,
                "text": txt,
                "start": float(seg.get("start_time", seg.get("start", 0.0))),
                "end": float(seg.get("end_time", seg.get("end", 0.0))),
            }
        )
    return out


def process_episode(
    url,
    args,
    output_dir,
    tracker,
    transcriber,
    audio_override,
    llm_config,
    *,
    episode_override: EpisodeInfo | None = None,
) -> bool:
    """处理单个单集：抓取/本地文件 → 字幕快车道或(先分离→再 Qwen3 按边界解码) → 校订交付。"""
    timers: dict[str, float] = {}
    if not hasattr(args, "refresh_diarization"):
        args.refresh_diarization = False
    if not hasattr(args, "force_asr"):
        args.force_asr = False
    if not hasattr(args, "diarization"):
        args.diarization = "auto"
    if not hasattr(args, "no_probe"):
        args.no_probe = False
    if not hasattr(args, "probe_sample_ratio"):
        args.probe_sample_ratio = 0.25

    try:
        # --- Step 1: Scrape / Local metadata ---
        with Timer() as t:
            logger.info("Step 1/6: 获取节目信息...")
            episode = episode_override if episode_override is not None else scrape_episode(url)
            print(f"  → {episode.title}")
            source_label = {
                "bilibili": "UP 主",
                "x": "X 作者",
                "youtube": "YouTube 频道",
                "local": "本地来源",
            }.get(getattr(episode, "source", ""), "播客")
            print(f"  {source_label}: {episode.podcast_name}")
        timers["scrape"] = t.elapsed

        # --- Cache short-circuit ---
        if not (args.refresh or args.refresh_diarization):
            cached_md = find_cached_markdown(output_dir, episode.url, episode.pub_date)
            if cached_md is not None:
                print(f"\n[缓存命中] 该单集已处理过，直接返回既有结果: {cached_md}")
                print("如需重新转录/整理，请加 --refresh")
                return True
            if args.llm_mode == "session":
                cached_handoff = find_cached_handoff(output_dir, episode.url, episode.pub_date)
                if cached_handoff is not None:
                    print(f"\n[会话包缓存命中] 会话包已生成，等待人工校订: {cached_handoff}")
                    print("完成后请直接校订该输入包；如需重新转录，请加 --refresh")
                    return True

        safe_name = episode_stem(episode.podcast_name, episode.title)
        work_dir = output_dir / ".work" / safe_name

        # --- Roster & expected speakers ---
        from src.diarization.speaker_resolver import infer_base_k, parse_roster_with_roles

        roster = parse_roster_with_roles(episode.show_notes)
        roster_names = [name for _, name in roster]
        stated_count = parse_stated_speaker_count(episode.show_notes)
        if args.speakers:
            base_k = args.speakers
        else:
            base_k = infer_base_k(
                roster,
                stated_count,
                source=getattr(episode, "source", "xiaoyuzhou"),
            )
        if roster:
            logger.info(
                "识别到 %d 位说话人（%s），预期 K 锚点=%s",
                len(roster), "、".join(roster_names), base_k,
            )

        # --- Step 2a: YouTube 严格分级「字幕优先」快车道 ---
        subtitle_transcript: TranscriptResult | None = None
        subtitle_label = ""
        if (
            getattr(episode, "source", "") == "youtube"
            and not args.refresh_diarization
            and not args.force_asr
            and audio_override is None
        ):
            from src.scraper.youtube import fetch_youtube_subtitles

            expected_for_sub = args.speakers or (base_k if base_k and base_k >= 2 else None)
            subtitle_transcript, subtitle_label = fetch_youtube_subtitles(
                episode,
                output_dir,
                safe_name,
                force_asr=args.force_asr,
                expected_speakers=expected_for_sub,
            )
            if subtitle_transcript is not None:
                print(f"  → [字幕快车道命中] {subtitle_label}（跳过音频下载与本地 ASR）")
                logger.info("YouTube 字幕快车道命中：%s（%d 段）", subtitle_label, len(subtitle_transcript.segments))
            else:
                logger.info("YouTube 未走字幕快车道：%s", subtitle_label)

        wav_file: Path | None = None
        duration_sec = 0.0
        transcript: TranscriptResult | None = None
        labeled_segments: list[dict] | None = None
        labeled_path: Path | None = None
        spk_to_label: dict[str, str] = {}
        transcript_text = ""

        if subtitle_transcript is not None:
            transcript = subtitle_transcript
            duration_sec = transcript.duration_sec
            timers["download"] = 0.0
            timers["diarization"] = 0.0
            timers["transcribe"] = 0.0
        else:
            # --- Step 2b: Download / prepare WAV ---
            with Timer() as t:
                if audio_override is not None:
                    if not audio_override.exists():
                        raise FileNotFoundError(f"找不到音频文件: {audio_override}")
                    logger.info("Step 2/6: 复用已有音频 %s", audio_override)
                    wav_file = audio_override
                elif args.refresh_diarization:
                    reused = _find_existing_wav(output_dir, safe_name)
                    if reused is None:
                        logger.warning("未找到已有 WAV（%s.wav），回退到重新下载", safe_name)
                        wav_file = _fetch_audio(episode, output_dir, safe_name)
                    else:
                        logger.info("Step 2/6: --refresh-diarization 复用已有 WAV %s", reused)
                        wav_file = reused
                else:
                    logger.info("Step 2/6: 获取并转换音频为 16k mono WAV...")
                    wav_file = _fetch_audio(episode, output_dir, safe_name)
                duration_sec = get_duration_seconds(wav_file)
                print(f"  → 音频时长: {fmt_time(duration_sec)}")
            timers["download"] = t.elapsed

            # --- 廉价重分离路径：复用已有 _segments.json ---
            if args.refresh_diarization and not args.no_diarization:
                existing_segs = _load_segments_json(output_dir, safe_name)
                if existing_segs is not None:
                    raw_text = "\n".join(s.get("text", "") for s in existing_segs if s.get("text"))
                    transcript = TranscriptResult(
                        raw_text=raw_text,
                        segments=existing_segs,
                        duration_sec=duration_sec or 0.0,
                        cost_yuan=0.0,
                    )
                    logger.info("复用已有转录（%d 段，跳过 ASR），仅重跑纯 ONNX 说话人分离", len(existing_segs))
                    with Timer() as td:
                        from src.diarization.speaker_diarization import assign_speakers, run_diarization

                        eff_k = args.speakers or max(2, base_k or 2)
                        diar_segs = run_diarization(wav_file, num_speakers=eff_k)
                        labeled_segments = assign_speakers(existing_segs, diar_segs)
                    timers["diarization"] = td.elapsed
                    timers["transcribe"] = 0.0
                else:
                    logger.warning("未找到 %s_segments.json，回退到重新转录", safe_name)

            # --- 主路：Step 3 先纯 ONNX 分离 → Step 4 再 Qwen3 按边界切段解码 ---
            if transcript is None:
                speaker_segments: list[dict] | None = None
                diar_tag = "none"
                if not args.no_diarization:
                    with Timer() as td:
                        logger.info("Step 3/6: 先执行纯 ONNX 说话人分离...")
                        speaker_segments, diar_tag = _run_onnx_diarize_stage(
                            wav_file,
                            diarization_mode=args.diarization,
                            no_probe=args.no_probe,
                            probe_sample_ratio=args.probe_sample_ratio,
                            explicit_speakers=args.speakers,
                            base_k=base_k,
                            work_dir=work_dir,
                        )
                    timers["diarization"] = td.elapsed
                    print(f"  → 说话人分离完成（{diar_tag}，耗时 {fmt_time(td.elapsed)}）")
                else:
                    logger.info("已跳过说话人分离（--no-diarization）")
                    timers["diarization"] = 0.0

                hotwords = extract_hotwords_from_show_notes(
                    episode.show_notes,
                    title=episode.title,
                    podcast_name=episode.podcast_name,
                )
                if hotwords:
                    logger.info("自动提取 Show Notes 热词：%s", hotwords)

                with Timer() as ta:
                    logger.info(
                        "Step 4/6: Qwen3-ASR 0.6B INT8 解码中（%s）...",
                        "按说话人边界切段" if speaker_segments else "整片 Silero VAD",
                    )
                    transcript = transcriber.transcribe(
                        wav_file,
                        duration_sec,
                        work_dir=work_dir,
                        jobs=args.jobs,
                        speaker_segments=speaker_segments,
                        hotwords=hotwords,
                        no_diarization=args.no_diarization,
                    )
                timers["transcribe"] = ta.elapsed
                tracker.add_transcription(transcript.cost_yuan)
                rtf = ta.elapsed / duration_sec if duration_sec else 0.0
                print(
                    f"  → 转录完成：{len(transcript.raw_text)} 字，"
                    f"{fmt_time(ta.elapsed)}，RTF={rtf:.2f}（模型: {args.model}）"
                )

        # --- 落盘原始转录、原始 segments 与初始 _timeline.json ---
        raw_path = output_dir / f"{safe_name}_raw.txt"
        raw_path.write_text(transcript.raw_text, encoding="utf-8")
        logger.info("原始转录已保存到 %s", raw_path)

        if not args.refresh_diarization:
            seg_path = output_dir / f"{safe_name}_segments.json"
            try:
                seg_path.write_text(
                    json.dumps(transcript.segments, ensure_ascii=False), encoding="utf-8"
                )
            except (OSError, TypeError) as e:
                logger.warning("原始 segments 持久化失败（不影响主流程）：%s", e)

        _persist_timeline_safe(episode, transcript.segments, output_dir, safe_name, duration_sec)

        # --- 整理说话人标签与会话包 ---
        transcript_text = transcript.raw_text
        if not args.no_diarization:
            if labeled_segments is None:
                labeled_segments = _normalize_labeled_segments(transcript.segments)
            try:
                transcript_text, spk_to_label, _issues, labeled_path = _finalize_labeling(
                    labeled_segments, episode, output_dir, safe_name
                )
            except Exception as e:
                logger.warning("说话人标签处理失败，跳过: %s", e)
                transcript_text = transcript.raw_text
                labeled_segments = None
                spk_to_label = {}

        if args.llm_mode == "session":
            emit_session_handoff(
                output_dir,
                episode.url,
                episode,
                raw_path,
                labeled_path,
                safe_name,
                spk_to_label=spk_to_label,
                transcript_text=transcript_text,
            )
            return True

        # --- Step 5: LLM Process (api 模式) ---
        with Timer() as t:
            logger.info("Step 5/6: %s/%s 分块校订与整理中...", llm_config.provider, llm_config.model)
            try:
                doc, inp_tok, out_tok = llm_processor.process(
                    episode.title,
                    episode.podcast_name,
                    episode.pub_date,
                    episode.show_notes,
                    transcript_text,
                    llm_config=llm_config,
                    work_dir=work_dir,
                    segments=labeled_segments,
                )
            except Exception as exc:
                logger.warning("LLM 后处理失败，降级为会话内链路: %s", exc)
                print(f"\n[降级] LLM 后处理失败（{exc}），本次改走会话内处理链路。", file=sys.stderr)
                emit_session_handoff(
                    output_dir,
                    episode.url,
                    episode,
                    raw_path,
                    labeled_path,
                    safe_name,
                    spk_to_label=spk_to_label,
                    transcript_text=transcript_text,
                )
                return True
            tracker.add_llm_usage(inp_tok, out_tok)
            try:
                assert_valid_output_doc(doc)
            except ValueError as exc:
                logger.warning("LLM 成品校验失败，降级为会话内链路: %s", exc)
                print(f"\n[降级] {exc}，本次改走会话内处理链路。", file=sys.stderr)
                emit_session_handoff(
                    output_dir,
                    episode.url,
                    episode,
                    raw_path,
                    labeled_path,
                    safe_name,
                    spk_to_label=spk_to_label,
                    transcript_text=transcript_text,
                )
                return True
        timers["process"] = t.elapsed

        # --- Step 6: Write Markdown ---
        with Timer() as t:
            logger.info("Step 6/6: 写入 Markdown...")
            doc.costs = {
                "transcription": tracker.transcription_yuan,
                "llm": tracker.llm_cost_yuan if tracker.llm_cost_known else None,
            }
            doc.timings = timers
            md_content = build_output_markdown(doc)
            if not getattr(args, "no_normalize", False):
                md_content = normalize_markdown(md_content)
            degraded = bool(doc.warnings)
            output_path = output_dir / f"{safe_name}{'.degraded' if degraded else ''}.md"
            output_path.write_text(md_content, encoding="utf-8")
            if not degraded:
                record_result(
                    output_dir,
                    episode.url,
                    episode.pub_date,
                    output_path,
                    provider=llm_config.provider,
                    model=llm_config.model,
                )
        timers["write"] = t.elapsed

        total_time = sum(timers.values())
        print(f"\n{'='*50}")
        if degraded:
            print("[WARN] 已产出降级文稿，未写入最终结果缓存！")
            for warning in doc.warnings:
                print(f"  - {warning}")
        else:
            print("[OK] 完成！")
        print(f"  输出文件: {output_path}")
        print(f"  总耗时: {fmt_time(total_time)}")
        print(f"  费用: {tracker.summary()}")
        print(f"  要点数: {len(doc.key_points)}")
        print(f"  核心观点（含原话）: {len([kp for kp in doc.key_points if kp.quote])}")
        print(f"{'='*50}")
        return True

    except Exception as e:
        logger.exception("单集处理失败: %s", url)
        print(f"\n错误（跳过该单集）: {e}", file=sys.stderr)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="撷声 - 小宇宙 / B 站 / X / YouTube / 本地音视频 → 结构化 Markdown（纯 ONNX + Qwen3-ASR 0.6B）"
    )
    parser.add_argument(
        "urls", nargs="*",
        help="小宇宙 / B 站 / X / YouTube 视频链接（--file 或 --view 模式可省略）",
    )
    parser.add_argument(
        "--file", dest="files", action="append", type=Path, default=[],
        help="本地音视频文件路径（可重复指定，如 --file a.mp3 --file b.mp4）",
    )
    parser.add_argument("--title", default=None, help="覆盖本地文件的标题（仅单 --file 时有效）")
    parser.add_argument("--source-name", default=None, help="覆盖本地文件的来源名（默认: 本地文件）")
    parser.add_argument("-o", "--output", default="output", help="输出目录 (默认: output/)")
    parser.add_argument(
        "--model", default="qwen3-asr", choices=["qwen3-asr"],
        help="本地 ASR 模型（唯一现役引擎：qwen3-asr 0.6B INT8 via sherpa-onnx）",
    )
    parser.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER, choices=sorted(LLM_MODELS),
                        help="LLM 后处理提供方 (默认: qwen)")
    parser.add_argument("--llm-model",
                        help="覆盖提供方的默认模型；可用逗号分隔指定多个候选，按顺序回退")
    parser.add_argument("--llm-mode", choices=["api", "session"], default=None,
                        help="LLM 校对方式：api=调用 LLM API；session=会话内校对（默认自动检测）")
    parser.add_argument("--no-llm", action="store_true",
                        help="[弃用] 等价于 --llm-mode session，后续版本移除")
    parser.add_argument("--no-diarization", action="store_true", help="跳过说话人分离，不区分说话人")
    parser.add_argument(
        "--diarization", choices=["auto", "onnx"], default="auto",
        help="说话人分离模式（纯 ONNX）：auto=先跑声学预检（单人直通，多人复用特征）；onnx=跳过预检直接分离",
    )
    parser.add_argument("--no-probe", action="store_true", help="跳过前置声学人数预检")
    parser.add_argument("--probe-sample-ratio", type=float, default=0.25,
                        help="预检时的 VAD 段抽样比例（默认 0.25）")
    parser.add_argument(
        "--refresh-diarization", action="store_true",
        help="仅重跑纯 ONNX 说话人分离，复用已有转录与 WAV（跳过 ASR）",
    )
    parser.add_argument("--speakers", type=int, help="显式指定说话人数；默认自动预检")
    parser.add_argument("--audio", type=Path, help="复用已存在的 16k mono WAV（仅单链接时有效）")
    parser.add_argument("--force-asr", action="store_true",
                        help="YouTube 强制跳过字幕快车道，直接走本地 Qwen3-ASR")
    parser.add_argument("--jobs", type=int, default=1, help="兼容保留参数（Qwen3-ASR 内部固定 4 线程 CPU 解码）")
    parser.add_argument("--refresh", action="store_true", help="忽略结果缓存，强制重新转录与整理")
    parser.add_argument("--no-normalize", action="store_true", help="跳过成稿写盘前的确定性规范化")
    # LongCut 风格本地同屏阅读播放器
    parser.add_argument(
        "--view", nargs="?", const="", default=None, metavar="TARGET",
        help="启动 LongCut 风格本地免费同屏点句阅读器（可选传入前缀或 .md 路径）",
    )
    parser.add_argument("--view-port", type=int, default=8766, help="同屏阅读器端口（默认 8766）")
    parser.add_argument("--no-browser", action="store_true", help="启动 --view 时不自动打开浏览器")
    args = parser.parse_args()

    output_dir = Path(args.output)

    if args.view is not None:
        from src.viewer.server import start_viewer

        target = args.view.strip() or (args.urls[0] if args.urls else None)
        start_viewer(
            output_dir,
            target=target,
            port=args.view_port,
            open_browser=not args.no_browser,
        )
        return

    if not args.urls and not args.files:
        parser.error(
            "缺少输入源：请提供小宇宙 / B 站 / X / YouTube 链接，或使用 --file 指定本地音视频（浏览请用 --view）"
        )

    llm_config = get_llm_config(args.llm_provider, args.llm_model)
    if args.no_llm:
        print("警告：--no-llm 已弃用，等价于 --llm-mode session，后续版本移除。", file=sys.stderr)
        args.llm_mode = "session"
    if args.llm_mode is None:
        args.llm_mode = "api" if llm_configured() else "session"
        if args.llm_mode == "session":
            print("未完整检测到 LLM_API_KEY 与 LLM_BASE_URL，自动进入会话内校对链路（session）。", file=sys.stderr)
    elif args.llm_mode == "api" and not llm_configured():
        print(
            "警告：已指定 --llm-mode api 但未同时检测到 LLM_API_KEY 与 LLM_BASE_URL，降级为会话内链路（session）。",
            file=sys.stderr,
        )
        args.llm_mode = "session"

    output_dir.mkdir(parents=True, exist_ok=True)

    # 运行日志留痕
    first_key = args.urls[0] if args.urls else str(args.files[0])
    log_hash = hashlib.sha1(first_key.encode("utf-8")).hexdigest()[:8]
    run_log = output_dir / f"_run_ep_{log_hash}.log"
    _fh = logging.FileHandler(run_log, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
    logging.getLogger().addHandler(_fh)

    tracker = CostTracker()
    transcriber = Qwen3ASRTranscriber()

    # 组装待处理任务列表：(label_url, episode_override)
    tasks: list[tuple[str, EpisodeInfo | None]] = [(u, None) for u in args.urls]
    single_file = len(args.files) == 1 and not args.urls
    for fp in args.files:
        ep = build_local_episode(
            fp,
            title=args.title if single_file else None,
            source_name=args.source_name,
        )
        tasks.append((ep.url, ep))

    n = len(tasks)
    single = n == 1
    audio_override = args.audio if single else None
    if args.audio is not None and not single:
        print("提示：--audio 仅对单输入有效，批量时忽略。", file=sys.stderr)

    ok_count = 0
    for i, (item_url, ep_override) in enumerate(tasks, 1):
        print(f"\n{'='*60}")
        print(f"# 第 {i}/{n} 期: {item_url}")
        print(f"{'='*60}")
        if process_episode(
            item_url,
            args,
            output_dir,
            tracker,
            transcriber,
            audio_override,
            llm_config,
            episode_override=ep_override,
        ):
            ok_count += 1

    transcriber.shutdown()

    print(f"\n{'='*60}")
    print(f"[完成] 共 {n} 期，成功 {ok_count} 期，失败 {n - ok_count} 期。")
    print(f"  总费用: {tracker.summary()}")
    print(f"{'='*60}")
    if ok_count < n:
        sys.exit(1)


if __name__ == "__main__":
    main()
