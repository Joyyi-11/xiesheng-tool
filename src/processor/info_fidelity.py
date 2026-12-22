"""信息点守恒校验：语义重组是否丢了东西。

为什么需要（连漪 2026-10-26 定）：转录稿的判据从「保留原文形式」改成「保留信息量」——
嘉宾说话本来就有自我打断、同义复述、结构断裂，「我觉得反而不是，就是但是我反而是
觉得就是所有做这个的」这种句子按语义应该重组成「我反而觉得所有做这个的」。
但一旦允许重组，2026 年那次「压成概要、信息丢失」的老坑就会回来。

**所以判据必须从「字数守恒」换成「信息点守恒」**：

* 不可动——数字、专名（人名/机构/产品）、否定、情态与程度、具体事例里的名词实体；
* 可动——句式、语序、重复、插入语、连接词堆叠、自我打断；
* 判据是「重组后能不能回答原文的每一个信息点」，不是「保留了多少比例的字」。

本模块只做**提名**，不判分：把「原文有、重组后没有」和「重组后多出来」的锚点列成
清单给人看。同义替换（报销→报账）会出现在 lost 里，属正常误报，一眼即可排除；
真正的丢信息（三个数字只说了一个、否定被吃掉）也同样是列出来就能看见。

用法::

    python -m src.processor.info_fidelity <原始转录> <重组稿>
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---- 锚点词表 ----

# 否定：少一个就可能把意思说反，是最高危的丢失。
_NEGATIONS = ("不", "没", "别", "无法", "并非", "未", "莫", "勿", "非")

# 情态与程度：换了就是改了嘉宾的判断强度。
_MODALS = (
    "必须", "一定", "肯定", "绝对", "可能", "也许", "大概", "或许",
    "应该", "需要", "最好", "千万", "很难", "非常", "特别", "极其",
    "大部分", "大多数", "少数", "全部", "都", "只", "仅",
)

# 数字：阿拉伯与中文读数都要抓（「三家」「二十亿」「两百万」「200 美金」）。
# 两个分支：① 读数 + 量词；② 读数 + 万/亿（「两百万」后面常直接断句，没有量词）。
_AR_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_CN_NUM_RE = re.compile(
    r"[零一二三四五六七八九十两]{1,3}[百千][万亿]"      # 两百万、三千万
    r"|[零一二三四五六七八九十两]{1,3}[万亿]"            # 二十亿、两万
    r"|[零一二三四五六七八九十百千万亿两几数半]{1,6}(?=[个家位年月日块美亿元人条件次倍台天])"
)

_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9.+'\-]{2,}")

# 说话人簇名不是专名：原文是 [SPEAKER_00]，wespeaker 还会产出 UNKNOWN 簇。
_CLUSTER_NAME = re.compile(r"^(?:SPEAKER_\d+|UNKNOWN|[A-Z]{2,}_\d+)$", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,8}")

# 实体抽取时排除的高频虚词与泛化名词（它们在任何段落里都有，比了没意义）
_STOP = set(
    "这个 那个 什么 怎么 这样 那样 我们 你们 他们 自己 现在 时候 问题 东西 "
    "事情 情况 地方 方式 感觉 意思 一句话 一方面 另一方面 其实 然后 因为 所以 "
    "但是 而且 就是 可以 应该 需要 觉得 认为 知道 看到 用来 的话 一个 一些".split()
)

# 中文读数 → 数值，用于「三家」与「3 家」互相归一
_CN_DIGIT = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "百": 100,
    "千": 1000, "万": 10000, "亿": 100000000, "几": -1, "数": -1, "半": -1,
}


@dataclass
class FidelityReport:
    """一处「原文 vs 重组稿」的信息点差异。"""

    lost_numbers: list[str] = field(default_factory=list)
    lost_latin: list[str] = field(default_factory=list)
    lost_entities: list[str] = field(default_factory=list)
    added_entities: list[str] = field(default_factory=list)
    negation_delta: int = 0          # <0 表示重组后否定词变少（危险）
    lost_modals: list[str] = field(default_factory=list)

    def is_clean(self) -> bool:
        return not (
            self.lost_numbers or self.lost_latin or self.lost_entities
            or self.added_entities or self.negation_delta < 0 or self.lost_modals
        )

    def summary(self) -> str:
        parts = []
        if self.lost_numbers:
            parts.append(f"丢失数字 {len(self.lost_numbers)}")
        if self.lost_latin:
            parts.append(f"丢失专名 {len(self.lost_latin)}")
        if self.lost_entities:
            parts.append(f"丢失实体 {len(self.lost_entities)}")
        if self.added_entities:
            parts.append(f"新增实体 {len(self.added_entities)}")
        if self.negation_delta < 0:
            parts.append(f"否定词少 {abs(self.negation_delta)} 处")
        if self.lost_modals:
            parts.append(f"丢失情态 {len(self.lost_modals)}")
        return "、".join(parts) if parts else "无差异"


def _cn_to_int(s: str) -> int | None:
    """把「三」「二十」「三百」这类读数折成整数；「几」「数」「半」等约数返回 None。"""
    if not s:
        return None
    total = 0
    section = 0
    num = 0
    for ch in s:
        v = _CN_DIGIT.get(ch)
        if v is None:
            return None
        if v < 0:
            return None
        if v >= 10000:
            # 「两百万」＝ 200×10000：先把已算出的 section 带上，别把「两百」当 1
            section += num
            total += (section if section else 1) * v
            section = 0
            num = 0
        elif v >= 10:
            section += max(num, 1) * v
            num = 0
        else:
            num = num * 10 + v if num and num < 10 and v < 10 else v
    return total + section + num


def extract_numbers(text: str) -> set[str]:
    """抽数字并统一归一成 ``#N``。

    中文读数与阿拉伯数字必须落到同一形态——归一化会把「两百」转成「200」，
    若一边记 ``#200``、一边记 ``200``，每处都会误报丢失。
    """
    out: set[str] = set()
    for m in _AR_NUM_RE.finditer(text):
        raw = m.group(0)
        try:
            val = float(raw)
        except ValueError:
            continue
        out.add(f"#{int(val)}" if val.is_integer() else f"#{val}")
    for m in _CN_NUM_RE.finditer(text):
        val = _cn_to_int(m.group(0))
        if val is not None:
            out.add(f"#{val}")
    return out


def _entities(text: str) -> set[str]:
    """用 jieba 抽名词性实体，过滤高频泛化词与单个虚字。"""
    import jieba.posseg as pseg

    out: set[str] = set()
    for word, flag in pseg.cut(text):
        w = word.strip()
        if len(w) < 2 or w in _STOP:
            continue
        if not flag.startswith(("n", "v", "a")):
            continue
        if flag in ("nr", "nrt", "nt", "nz", "ns"):
            out.add(w)
            continue
        # 普通名词/动词/形容词只在够长时计入，避免「这个」「做」这类噪音
        if len(w) >= 3 or flag == "n":
            out.add(w)
    return out


def compare(source: str, rewritten: str) -> FidelityReport:
    """比较原文与重组稿的信息点差异。"""
    rep = FidelityReport()

    src_nums, dst_nums = extract_numbers(source), extract_numbers(rewritten)
    rep.lost_numbers = sorted(src_nums - dst_nums)

    src_latin = {
        m.group(0) for m in _LATIN_RE.finditer(source)
        if not _CLUSTER_NAME.match(m.group(0))
    }
    dst_latin = {m.group(0).lower() for m in _LATIN_RE.finditer(rewritten)}
    rep.lost_latin = sorted(w for w in src_latin if w.lower() not in dst_latin)

    src_ent, dst_ent = _entities(source), _entities(rewritten)
    rep.lost_entities = sorted(src_ent - dst_ent)
    rep.added_entities = sorted(dst_ent - src_ent)

    src_neg = sum(source.count(n) for n in _NEGATIONS)
    dst_neg = sum(rewritten.count(n) for n in _NEGATIONS)
    rep.negation_delta = dst_neg - src_neg

    src_mod = {m for m in _MODALS if m in source}
    dst_mod = {m for m in _MODALS if m in rewritten}
    rep.lost_modals = sorted(src_mod - dst_mod)

    return rep


_TURN_BRACKET_RE = re.compile(r"^[ \t]*【([^】]+)】\s?(.*)$")
_TURN_SPEAKER_RE = re.compile(r"^[ \t]*\[SPEAKER_(\w+)\]\s?(.*)$")


def transcript_turns(md_or_text: str, merge_consecutive: bool = True) -> list[tuple[str, str]]:
    """按说话人标签切出 ``[(说话人, 正文), ...]``；无标签时整段作为一轮。

    同时认成稿的 ``【姓名】`` 与原始包的 ``[SPEAKER_00]``——对比时两边的标签未必
    同名（原文是簇号、重组稿是姓名），所以调用方只按**顺序**对齐。

    ``merge_consecutive=True``（默认）把连续同一标签的句子并成一轮：原始
    ``_diarized.txt`` 是**逐句**打标签（一句一个 ``[SPEAKER_00]``），成稿已按说话
    人合段——不合并就会 1073 段对 165 段，逐轮比对全错位。

    标签之前的正文（``_diarized.txt`` 开头的标题与 Show Notes）一律丢弃——那是
    元信息不是转录，留在里面会让逐轮对齐整体错一格。同理，文本里只要有
    ``[SPEAKER_XX]``，就**只认它**：``_diarized.txt`` 的 Show Notes 段用
    ``【本期嘉宾】【时间轴】`` 这类方括号小节标题，按 ``【】`` 解析会被当成说话人。
    """
    lines = md_or_text.splitlines()
    use_speaker = any(_TURN_SPEAKER_RE.match(ln) for ln in lines)
    turn_re = _TURN_SPEAKER_RE if use_speaker else _TURN_BRACKET_RE
    has_label = any(turn_re.match(ln) for ln in lines)

    turns: list[tuple[str, str]] = []
    cur_label = ""
    cur: list[str] = []
    for line in lines:
        m = turn_re.match(line)
        if not m:
            if has_label and not cur_label:
                continue  # 标签前的元信息
            cur.append(line)
            continue
        label = m.group(1) or ""
        if merge_consecutive and label == cur_label and cur:
            cur.append(m.group(2))
            continue
        if cur_label or cur:
            turns.append((cur_label, "".join(cur).strip()))
        cur_label = label
        cur = [m.group(2)]
    if cur_label or cur:
        turns.append((cur_label, "".join(cur).strip()))
    return [(lb, tx) for lb, tx in turns if tx]


_TRANSCRIPT_HEAD_RE = re.compile(r"^##\s+(?:原文转录|全文转录)\s*$", re.MULTILINE)


def transcript_region(text: str) -> str:
    """取 ``## 原文转录`` 之后的正文；没有这一节时原样返回。

    成稿前半部分（Show Notes/摘要/核心观点/人物简介）里的 ``【本期嘉宾】`` 这类
    方括号小节标题会被误当成说话人标签，不截出去就整体错位。
    """
    m = _TRANSCRIPT_HEAD_RE.search(text)
    if not m:
        return text
    nxt = re.compile(r"^##\s+", re.MULTILINE).search(text, m.end())
    return text[m.end(): nxt.start() if nxt else len(text)]


def compare_turns(source_md: str, rewritten_md: str) -> list[tuple[int, str, FidelityReport]]:
    """按话轮逐轮比对（说话人顺序须一致，重组不得跨话轮）。"""
    src = transcript_turns(transcript_region(source_md))
    dst = transcript_turns(transcript_region(rewritten_md))
    out: list[tuple[int, str, FidelityReport]] = []
    for i in range(min(len(src), len(dst))):
        label = src[i][0] or dst[i][0]
        rep = compare(src[i][1], dst[i][1])
        if not rep.is_clean():
            out.append((i + 1, label, rep))
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    from pathlib import Path

    ap = argparse.ArgumentParser(
        description="信息点守恒校验：按话轮比对原文与（重组后的）成稿，列出丢失/新增的数字、专名、实体、否定与情态"
    )
    ap.add_argument("source", type=Path, help="原始转录（_diarized.txt 或 _raw.txt）")
    ap.add_argument("rewritten", type=Path, help="重组后的成稿 .md")
    ap.add_argument("--max-show", type=int, default=12, help="每个话轮最多列几项（默认 12）")
    args = ap.parse_args(argv)

    for p in (args.source, args.rewritten):
        if not p.exists():
            print(f"错误：找不到文件 {p}", file=sys.stderr)
            return 1

    src_turns = transcript_turns(transcript_region(args.source.read_text(encoding="utf-8")))
    dst_turns = transcript_turns(transcript_region(args.rewritten.read_text(encoding="utf-8")))
    print(f"话轮数：原文 {len(src_turns)} / 重组稿 {len(dst_turns)}")
    if len(src_turns) != len(dst_turns):
        print("⚠ 话轮数不一致：重组不得跨话轮合并，请先确认没落段", file=sys.stderr)

    diffs = compare_turns(
        args.source.read_text(encoding="utf-8"),
        args.rewritten.read_text(encoding="utf-8"),
    )
    if not diffs:
        print("信息点无差异。")
        return 0

    print(f"有差异的话轮：{len(diffs)}")
    for idx, label, rep in diffs:
        print(f"\n[第 {idx} 轮] {label}  —— {rep.summary()}")
        if rep.lost_numbers:
            print(f"  丢失数字: {'、'.join(rep.lost_numbers[:args.max_show])}")
        if rep.lost_latin:
            print(f"  丢失专名: {'、'.join(rep.lost_latin[:args.max_show])}")
        if rep.lost_entities:
            print(f"  丢失实体: {'、'.join(rep.lost_entities[:args.max_show])}")
        if rep.added_entities:
            print(f"  新增实体: {'、'.join(rep.added_entities[:args.max_show])}")
        if rep.negation_delta < 0:
            print(f"  否定词少 {abs(rep.negation_delta)} 处（最危险的一类，可能把意思说反）")
        if rep.lost_modals:
            print(f"  丢失情态: {'、'.join(rep.lost_modals[:args.max_show])}")
    print("\n提示：同义替换（报销→报账）会出现在「丢失实体」里，属正常误报，扫一眼即可排除。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
