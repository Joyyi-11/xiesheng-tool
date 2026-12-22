"""中文同音近形候选提名（pypinyin + jieba）。

为什么需要：审计器原先只核对拉丁专名（大小写、拼写近似），中文专名的错写完全没覆盖。
播客里最容易错的就是人名与机构名——ASR 按音写，字幕员按字读，「王小登→王晓邓」
这类错写不影响可读性、却会让读者搜不到人。

做法：**以 Show Notes 为读音准绳**。Show Notes 登记的人名/机构名/术语是节目方给的
正确写法，把它们转成不带声调的拼音，再在原文转录区滑窗找「拼音完全相同、字不同」
的等长片段——拼音相同就是同音，字不同就是可疑错写。这样零噪音、不需词典，
抓到的一定是「读音对得上但写错」的那一类。

不依赖 Show Notes 的中文错字（如「老邓→老登」这类网络用语误写）抓不到——那要求
知道正确写法，只能靠逐期错字表 + 检索（SKILL.md 第 3b 步）。

用法::

    from src.processor.chinese_homophone import homophone_findings
    findings = homophone_findings(notes_text, transcript_text)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# jieba 词性里值得当读音准绳的：nr 人名、nrt 音译人名、nt 机构团体、nz 其他专名。
# nz 噪音偏大（「卡片」「段子」「聊天」都会被标成 nz），只在词频极低时才收。
_PROPER_POS = {"nr", "nrt", "nt", "nz"}

# 候选片段的常用度阈值：jieba 词典里词频高于此值就是普通词，不是错写的专名。
# 实测「人心」（任鑫的同音词）词频远高于门槛，而错写的人名多在词典外或词频极低。
_COMMON_WORD_FREQ = 50

# 音译人名/机构名里常见但不构成专名的字，用于降噪
_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,6}")

# Show Notes 里「姓名：」这类显式登记
_NAME_LINE_RE = re.compile(r"^\s*([\u4e00-\u9fff]{2,4})\s*[：:]\s*\S", re.MULTILINE)


@dataclass
class HomophoneHit:
    """一处同音近形候选。"""

    notes_form: str      # Show Notes 里的正确写法
    transcript_form: str  # 转录区里的写法
    count: int           # 在转录区出现的次数
    context: str


def _pinyin(s: str) -> tuple[str, ...]:
    """不带声调、不做多音字选择的拼音序列。"""
    from pypinyin import Style, lazy_pinyin

    return tuple(lazy_pinyin(s, style=Style.NORMAL, errors="default"))


def notes_proper_terms(notes_text: str) -> set[str]:
    """从 Show Notes 抽中文专名：显式登记的「姓名：」+ jieba 标为人名/机构的词。

    ``nz`` 只在词频极低时收——它在 Show Notes 里常把普通名词（卡片、段子、聊天）
    也标成专名，收进来会把读音准绳污染掉。
    """
    import jieba
    import jieba.posseg as pseg

    terms: set[str] = {m.group(1) for m in _NAME_LINE_RE.finditer(notes_text)}
    for word, flag in pseg.cut(notes_text):
        w = word.strip()
        if flag not in _PROPER_POS or not (2 <= len(w) <= 6) or not _CJK_RE.fullmatch(w):
            continue
        # 词频过滤：Show Notes 里高频词多是普通名词或极常见品牌（段子、太贵、淘宝），
        # 它们不会被听错；留下低频的才是有错写风险的人名与生僻机构名。
        if jieba.dt.FREQ.get(w, 0) > _COMMON_WORD_FREQ:
            continue
        terms.add(w)
    return terms


def homophone_findings(
    notes_text: str,
    transcript_text: str,
    max_hits: int = 40,
) -> list[HomophoneHit]:
    """提名「与 Show Notes 专名读音相同、写法不同」的转录片段。

    只比对**等长**片段，且拼音序列完全一致——差一个声母就可能是正常词，不报。
    候选片段若本身是常用词（jieba 词频高于 ``_COMMON_WORD_FREQ``）一律跳过：
    「任鑫」与「人心」同音，但「人心」是普通词，不该当成人名错写。
    """
    import jieba

    if not notes_text or not transcript_text:
        return []

    terms = notes_proper_terms(notes_text)
    if not terms:
        return []

    # 按长度分组，只对相同长度的专名滑窗
    by_len: dict[int, list[tuple[str, tuple[str, ...]]]] = {}
    for t in terms:
        if len(t) < 2:
            continue
        by_len.setdefault(len(t), []).append((t, _pinyin(t)))

    hits: dict[str, HomophoneHit] = {}
    for length, items in by_len.items():
        for i in range(len(transcript_text) - length + 1):
            window = transcript_text[i: i + length]
            if not _CJK_RE.fullmatch(window):
                continue
            if any(window == t for t, _p in items):
                continue  # 写法一致，没有问题
            if jieba.dt.FREQ.get(window, 0) > _COMMON_WORD_FREQ:
                continue  # 本身是常用词，不是错写的专名
            py = _pinyin(window)
            for term, term_py in items:
                if py != term_py:
                    continue
                key = f"{term}>{window}"
                if key in hits:
                    hits[key].count += 1
                    break
                left = max(0, i - 20)
                right = min(len(transcript_text), i + length + 20)
                hits[key] = HomophoneHit(
                    notes_form=term,
                    transcript_form=window,
                    count=1,
                    context=transcript_text[left:right].replace("\n", " ").strip(),
                )
                break
            if len(hits) >= max_hits:
                return list(hits.values())
    return list(hits.values())
