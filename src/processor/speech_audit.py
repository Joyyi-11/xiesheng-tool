"""成稿口语噪音 / 复读 / 专名一致性的全量审计（**不设阈值**）。

为什么不用阈值（连漪 2026-10-26 拍板）：播客时长从半小时到四小时不等，转录字数
差好几倍，拿「每千字多少处」当验收线会把未超线的残留全部默认放过；而且访谈、
单人讲述、圆桌的口语密度天然不同，同一个阈值必然既漏又误。所以本模块**全量提名
每一处**，一处不落，处置单位是「片段」而不是「整体指标」。

**两层分工**（与 ``speech_noise`` 配合）：

* ``auto`` —— 已被 ``speech_noise`` 的确定性规则覆盖，跑过 ``normalize --apply``
  就该归零。它还留在这里，是为了让审计报告能证明「该清的清了」，并给闸门一个
  可复核的残留数。
* ``manual`` —— 机械判不定、必须看语义的：语气词是否承载实义、整句是否复读、
  专名是否与 Show Notes 一致、用词是否合惯用法。逐处列出，等裁决。

裁决结果记在 ``output/.work/<prefix>_audit.json`` 的 ``decisions`` 里，**按片段
批量记**（``{"对吧": "delete", "啊": "keep"}``）——几百条逐条点不现实，而同一
片段在整篇里的处置通常一致；确有例外时用 ``overrides`` 按 finding id 单点覆盖。

用法::

    python scripts/oneoff/scan_speech_audit.py "<prefix>"              # 出报告
    python scripts/oneoff/scan_speech_audit.py "<prefix>" --json       # 同时落 JSON
    python scripts/oneoff/scan_speech_audit.py "<prefix>" --apply-decisions  # 执行裁决

闸门（``validate_session_output`` / ``audit_status``）判的是「是否还有未裁决项」，
不是「密度有没有超线」。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# ============================================================
# 一、词表
# ============================================================

# 句末语气词与口头禅：确定性层不动的部分，逐处提名交裁决。
SENTENCE_FINAL_FILLERS = "啊呀哇哈嘛呢吧呐咯呗啦"

# 口头禅短语（比单字更明确是填充，但也可能是真提问）
VERBAL_TICS = (
    "对吧", "是吧", "对不对", "好不好", "行不行", "是不是",
    "就是说", "那个啥", "你知道吧", "怎么说呢", "怎么讲呢",
    "我觉得", "我认为", "我觉着",
)

# 口头串联词：不是错，但串联时是噪音。审计只提名、给上下文，不预设结论。
CONNECTIVE_WORDS = ("就是", "这个", "那个", "然后", "其实", "所以", "但是")

# 通用同音/形近错字（跨期成立的高频误写；期次专名的错字靠错字表，不在此列）
HOMOPHONE_TABLE = {
    "做为": "作为",
    "按排": "安排",
    "即然": "既然",
    "既使": "即使",
    "须要": "需要",
    "必需": "必须",
    "布署": "部署",
    "松驰": "松弛",
    "陷井": "陷阱",
    "帐号": "账号",
    "帐户": "账户",
    "粘帖": "粘贴",
    "渲泄": "宣泄",
    "精萃": "精粹",
    "一如继往": "一如既往",
    "迫不急待": "迫不及待",
    "再接再励": "再接再厉",
    "不加思索": "不假思索",
    "一股作气": "一鼓作气",
    "默守成规": "墨守成规",
    "谈笑风声": "谈笑风生",
    "走头无路": "走投无路",
    "世外桃园": "世外桃源",
    "金榜提名": "金榜题名",
    "置若惘闻": "置若罔闻",
    "惩前毙后": "惩前毖后",
    "如愿已偿": "如愿以偿",
}

# 赘余表达（书面化时可删，但不算错）
PLEONASM = (
    "进行了一个", "做了一个", "进行一些", "某种程度上的",
    "我个人认为", "我自己个人", "基本上算是", "大概可能是",
)

# 已知正常叠词：n-gram 复读检测要放过它们
_OK_REDUP = {
    "谢谢", "看看", "说说", "想想", "听听", "讲讲", "试试", "谈谈", "问问",
    "慢慢", "常常", "刚刚", "偏偏", "恰恰", "稍稍", "微微", "白白", "渐渐",
    "悄悄", "偷偷", "明明", "统统", "通通", "天天", "年年", "处处", "人人",
    "好好", "多多", "往往", "仅仅", "狠狠", "紧紧", "轻轻", "深深",
    "真真", "足足", "整整", "久久", "远远", "高高", "大大", "小小", "细细",
    "爸爸", "妈妈", "哥哥", "姐姐", "弟弟", "妹妹", "宝宝", "星星",
}

# 拉丁专名核对：小于这个编辑距离才算「疑似拼错」
_PROPER_NOUN_MIN_LEN = 4

# 常见英文小词：转录里大量自然出现，与专名做模糊比对会淹没真阳性（实测
# 「Uber≈use」「make≈Muse」「next≈Get」全是误报）。命中即跳过模糊比对。
# 只用于**模糊比对**；大小写核对不受影响。
_EN_STOPWORDS = {
    "use", "used", "uses", "using", "make", "makes", "made", "sure", "get",
    "got", "gets", "code", "codes", "app", "apps", "model", "models",
    "table", "star", "stars", "rate", "rates", "take", "takes", "next",
    "down", "copy", "miss", "beat", "hunt", "count", "plus", "five", "four",
    "three", "two", "one", "body", "sota", "boat", "sense", "day", "days",
    "work", "works", "team", "user", "users", "data", "case", "test", "text",
    "idea", "open", "line", "page", "site", "post", "call", "kind", "type",
    "part", "play", "list", "name", "time", "year", "week", "month", "cost",
    "price", "value", "point", "level", "stage", "field", "world", "life",
    "good", "great", "best", "more", "less", "much", "many", "very", "real",
    "true", "false", "same", "other", "new", "old", "big", "small", "long",
    "high", "low", "fast", "slow", "easy", "hard", "free", "paid", "full",
}


# ============================================================
# 二、数据结构
# ============================================================

@dataclass
class Finding:
    """一条审计发现。

    ``kind`` 决定处置方式：``auto`` 可被确定性清洗消掉，``manual`` 必须裁决。
    """

    id: str
    category: str          # filler / verbal_tic / connective / redup / proper_noun / homophone / pleonasm
    kind: str              # auto | manual
    line_no: int
    span: str
    context: str
    suggestion: str
    resolution: str = ""   # 空＝未裁决

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AuditResult:
    findings: list[Finding] = field(default_factory=list)
    decisions: dict[str, str] = field(default_factory=dict)
    overrides: dict[str, str] = field(default_factory=dict)

    def by_category(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.findings:
            out[f.category] = out.get(f.category, 0) + 1
        return out

    def pending(self) -> list[Finding]:
        """未裁决的 manual 项（auto 项由 normalize 归零，不参与裁决）。"""
        return [f for f in self.findings if f.kind == "manual" and not f.resolution]

    def auto_remaining(self) -> list[Finding]:
        return [f for f in self.findings if f.kind == "auto"]


# ============================================================
# 三、工具
# ============================================================

_SECTION_RE = re.compile(r"^(##\s+.+?)\s*$", re.MULTILINE)
_LABEL_RE = re.compile(r"^[ \t]*【[^】]+】")


def split_sections(md: str) -> list[tuple[str, str]]:
    """按 ``## 标题`` 切块，返回 ``[(标题, 正文), ...]``；前言标题为 ``""``。"""
    marks = list(_SECTION_RE.finditer(md))
    if not marks:
        return [("", md)]
    blocks = [("", md[: marks[0].start()])]
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(md)
        blocks.append((m.group(1), md[m.end(): end]))
    return blocks


def _transcript_body(md: str) -> str:
    for head, body in split_sections(md):
        if head in ("## 原文转录", "## 全文转录"):
            return body
    return ""


def _notes_body(md: str) -> str:
    for head, body in split_sections(md):
        if head == "## Show Notes":
            return body
    return ""


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _ctx(text: str, start: int, end: int, pad: int = 24) -> str:
    left = max(0, start - pad)
    right = min(len(text), end + pad)
    frag = text[left:right].replace("\n", " ").strip()
    return ("…" if left else "") + frag + ("…" if right < len(text) else "")


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 99
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (a[i - 1] != b[j - 1]),
            )
        prev = cur
    return prev[lb]


# ============================================================
# 四、各类扫描
# ============================================================

def _scan_sentence_final(tr: str) -> list[Finding]:
    """句末/句中语气词逐处提名（确定性层不动的那些）。"""
    out: list[Finding] = []
    pat = re.compile(rf"[{SENTENCE_FINAL_FILLERS}]")
    for m in pat.finditer(tr):
        ch = m.group(0)
        out.append(Finding(
            id="", category="filler", kind="manual",
            line_no=_line_of(tr, m.start()), span=ch,
            context=_ctx(tr, m.start(), m.end()),
            suggestion="纯语气则删；承载疑问/祈使/委婉语气（怎么办呢、走吧）则留",
        ))
    return out


def _scan_verbal_tics(tr: str) -> list[Finding]:
    """口头禅短语逐处提名。"""
    out: list[Finding] = []
    for tic in VERBAL_TICS:
        for m in re.finditer(re.escape(tic), tr):
            out.append(Finding(
                id="", category="verbal_tic", kind="manual",
                line_no=_line_of(tr, m.start()), span=tic,
                context=_ctx(tr, m.start(), m.end()),
                suggestion="口头确认/插入语，删去后句意不变就删；真在向对方求证则留",
            ))
    return out


def _scan_connectives(tr: str) -> list[Finding]:
    """口头串联词提名。只报「同段内多次串联」，不逐字报——否则每段都是几十条。"""
    out: list[Finding] = []
    for line_no, line in enumerate(tr.split("\n"), start=1):
        body = _LABEL_RE.sub("", line)
        if len(body) < 40:
            continue
        hits = [w for w in CONNECTIVE_WORDS if body.count(w) >= 3]
        if not hits:
            continue
        detail = "、".join(f"{w}×{body.count(w)}" for w in hits)
        out.append(Finding(
            id="", category="connective", kind="manual",
            line_no=line_no, span=detail,
            context=body[:80] + ("…" if len(body) > 80 else ""),
            suggestion="同一话轮内串联三个以上＝明显填充，删到只留表转折/因果的那一个",
        ))
    return out


# 自我打断的典型标记：说了一半改口，是「需要按语义重组」的直接证据。
_SELF_INTERRUPT = ("我意思是", "我是说", "或者说", "不对，", "不是，", "就是说")

# 需要重组的话轮判据（确定性可算，不猜语义）。
_REORG_TIC_TOTAL = 6      # 话轮内串联词合计出现次数
_REORG_REPEAT_MIN = 2     # 话轮内 n-gram 复读处数
_REORG_SHORT_SENT = 10    # 平均句长短于此值（碎句拼接）
_REORG_MIN_LEN = 80       # 话轮太短不判


def _scan_need_reorganize(tr: str) -> list[Finding]:
    """标出「读不成句、需要按语义重组」的话轮。

    只删语气词治不了这类段落——嘉宾说一句、打断自己、重说一遍、再补一句，
    结构已经断了。判据全是确定性可算的：串联词总量、复读处数、平均句长、
    自我打断标记。**标出来交模型/人重组，不自动改写**。
    """
    out: list[Finding] = []
    for line_no, line in enumerate(tr.split("\n"), start=1):
        body = _LABEL_RE.sub("", line).strip()
        if len(body) < _REORG_MIN_LEN:
            continue
        reasons: list[str] = []

        tic_total = sum(body.count(w) for w in CONNECTIVE_WORDS)
        if tic_total >= _REORG_TIC_TOTAL:
            reasons.append(f"串联词 {tic_total} 次")

        repeats = 0
        for chunk in re.finditer(r"[^\s，。！？；：、（）「」]+", body):
            seg = chunk.group(0)
            for i in range(len(seg) - 3):
                if seg[i: i + 2] == seg[i + 2: i + 4]:
                    repeats += 1
                    break
        if repeats >= _REORG_REPEAT_MIN:
            reasons.append(f"复读 {repeats} 处")

        sents = [s for s in re.split(r"[。！？]", body) if s.strip()]
        if sents:
            avg = sum(len(s) for s in sents) / len(sents)
            if avg < _REORG_SHORT_SENT and len(sents) >= 5:
                reasons.append(f"平均句长 {avg:.0f} 字")

        if sum(body.count(m) for m in _SELF_INTERRUPT) >= 2:
            reasons.append("多次自我打断")

        if len(reasons) < 2:
            continue
        out.append(Finding(
            id="", category="reorganize", kind="manual",
            line_no=line_no, span="、".join(reasons),
            context=body[:90] + ("…" if len(body) > 90 else ""),
            suggestion=(
                "这一轮读不成句：按语义重组成完整句子（合并同义复述、删自我打断、"
                "补断裂的主谓），重组后必须保留全部数字/专名/否定/事例——"
                "用 `python -m src.processor.info_fidelity` 核对信息点"
            ),
        ))
    return out


def _scan_redup(tr: str) -> list[Finding]:
    """相邻重复片段（n-gram 复读），如「小小红书」「这个词这个词」。

    已被 ``speech_noise`` 确定性覆盖的（词级复读表、单字卡顿闭集）不再提名——
    否则同一处会出现「auto 组待清」和「manual 待裁决」两条，重复两遍。
    """
    from src.processor.speech_noise import _REDUP_WORDS, _STUTTER_CHARS

    out: list[Finding] = []
    for line_no, line in enumerate(tr.split("\n"), start=1):
        body = _LABEL_RE.sub("", line)
        if not body:
            continue
        # 按标点切块，只在块内找相邻重复
        for chunk in re.finditer(r"[^\s，。！？；：、（）「」]+", body):
            seg, base = chunk.group(0), chunk.start()
            seen: set[int] = set()
            for length in range(8, 1, -1):          # 长片段优先，避免重复报
                if length >= len(seg):
                    continue
                for i in range(len(seg) - 2 * length + 1):
                    if i in seen:
                        continue
                    a, b = seg[i: i + length], seg[i + length: i + 2 * length]
                    if a != b or len(set(a)) == 1:
                        continue
                    if a in _OK_REDUP:
                        continue
                    if a in _REDUP_WORDS:            # auto 层已覆盖
                        continue
                    if len(a) == 2 and a[0] == a[1] and a[0] in _STUTTER_CHARS:
                        continue                     # auto 层已覆盖
                    seen.add(i)
                    out.append(Finding(
                        id="", category="redup", kind="manual",
                        line_no=line_no, span=a + b,
                        context=_ctx(body, base + i, base + i + 2 * length),
                        suggestion="相邻重复片段，多半是口吃或 ASR 复读；确认后只留一处",
                    ))
    return out


def _scan_homophone(tr: str) -> list[Finding]:
    out: list[Finding] = []
    for wrong, right in HOMOPHONE_TABLE.items():
        for m in re.finditer(re.escape(wrong), tr):
            out.append(Finding(
                id="", category="homophone", kind="manual",
                line_no=_line_of(tr, m.start()), span=f"{wrong}→{right}",
                context=_ctx(tr, m.start(), m.end()),
                suggestion=f"惯用写法为「{right}」",
            ))
    return out


def _scan_pleonasm(tr: str) -> list[Finding]:
    out: list[Finding] = []
    for w in PLEONASM:
        for m in re.finditer(re.escape(w), tr):
            out.append(Finding(
                id="", category="pleonasm", kind="manual",
                line_no=_line_of(tr, m.start()), span=w,
                context=_ctx(tr, m.start(), m.end()),
                suggestion="赘余表达，可直接删去或收成一个动词",
            ))
    return out


def _scan_cjk_homophone(md: str) -> list[Finding]:
    """中文专名同音近形：以 Show Notes 的写法为读音准绳（见 chinese_homophone）。"""
    from src.processor.chinese_homophone import homophone_findings

    notes = _notes_body(md)
    tr = _transcript_body(md)
    if not notes or not tr:
        return []
    out: list[Finding] = []
    for hit in homophone_findings(notes, tr):
        out.append(Finding(
            id="", category="homophone", kind="manual",
            line_no=0, span=f"{hit.notes_form}→{hit.transcript_form}",
            context=hit.context,
            suggestion=f"与 Show Notes 登记的「{hit.notes_form}」同音不同字，"
                       "按 Show Notes 的写法订正（人名/机构名错字读者搜不到）",
        ))
    return out


_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9.+'\-]*")
_CJK_NAME_RE = re.compile(r"^\s*([\u4e00-\u9fff]{2,4})\s*[：:]", re.MULTILINE)


def _notes_proper_nouns(md: str) -> tuple[set[str], set[str]]:
    """从 Show Notes 与头部抽专名：返回 ``(拉丁词集合, 中文人名集合)``。

    **只收首字母大写或全大写的拉丁词**。Show Notes 里同时有小写普通词（use、
    taste、bias、app），收进来会让模糊比对全是误报——专名的形态特征就是大写。
    """
    notes = _notes_body(md) or md.split("## ", 1)[0]
    latin: set[str] = set()
    for m in _LATIN_RE.finditer(notes):
        w = m.group(0).rstrip(".")
        if len(w) >= 2 and (w[0].isupper() or w.isupper()):
            latin.add(w)
    cjk = {m.group(1) for m in _CJK_NAME_RE.finditer(notes)}
    return latin, cjk


def _scan_proper_nouns(md: str) -> list[Finding]:
    """专名核对：拉丁词大小写不一致 / 拼写近似但不同；中文人名与 Show Notes 不符。

    模糊比对刻意收紧到「长度 ≥4 + 首字母一致 + 编辑距离 ≤2 + 不是常见英文小词」，
    宁可漏掉几个，也不让误报把真阳性淹掉——这份清单是要逐条看的。
    """
    tr = _transcript_body(md)
    if not tr:
        return []
    latin_notes, cjk_notes = _notes_proper_nouns(md)
    latin_lower = {w.lower(): w for w in latin_notes}
    out: list[Finding] = []
    seen: set[str] = set()

    for m in _LATIN_RE.finditer(tr):
        w = m.group(0).rstrip(".")
        if len(w) < _PROPER_NOUN_MIN_LEN or w in seen:
            continue
        canonical = latin_lower.get(w.lower())
        if canonical is not None:
            # 只在「表里的写法更规范」时提示：表里首字母大写、正文里小写。
            # 反向（正文 Agent、表里 agent）是正文更规范，不该报。
            if canonical != w and canonical[0].isupper() and w[0].islower():
                seen.add(w)
                out.append(Finding(
                    id="", category="proper_noun", kind="manual",
                    line_no=_line_of(tr, m.start()), span=f"{w}→{canonical}",
                    context=_ctx(tr, m.start(), m.end()),
                    suggestion="Show Notes 里的写法是这个专名的准绳，大小写照它统一",
                ))
            continue
        # 近似但不在册：疑似拼错
        if w.lower() in _EN_STOPWORDS:
            continue
        for known in latin_notes:
            if abs(len(known) - len(w)) > 2:
                continue
            if known[0].lower() != w[0].lower():
                continue
            if _edit_distance(w.lower(), known.lower()) <= 2:
                seen.add(w)
                out.append(Finding(
                    id="", category="proper_noun", kind="manual",
                    line_no=_line_of(tr, m.start()), span=f"{w}≈{known}",
                    context=_ctx(tr, m.start(), m.end()),
                    suggestion=f"疑似把「{known}」听写成了「{w}」，须检索确认后订正",
                ))
                break

    # 中文人名：转录区标签 vs Show Notes 登记的名字
    if cjk_notes:
        for m in re.finditer(r"^[ \t]*【([^】]+)】", tr, re.MULTILINE):
            label = m.group(1)
            core = re.sub(r"^(主播|嘉宾|主持人|老师|同学|教授|博士|先生|女士)", "", label).strip()
            if not core or len(core) < 2:
                continue
            if core in cjk_notes:
                continue
            near = [n for n in cjk_notes if _edit_distance(core, n) <= 1]
            if near:
                out.append(Finding(
                    id="", category="proper_noun", kind="manual",
                    line_no=_line_of(tr, m.start()), span=f"{core}≈{near[0]}",
                    context=label,
                    suggestion=f"说话人标签与 Show Notes 登记的「{near[0]}」不一致，须核对",
                ))
    return out


# ============================================================
# 五、汇总
# ============================================================

def audit_markdown(
    md: str,
    decisions: dict[str, str] | None = None,
    overrides: dict[str, str] | None = None,
) -> AuditResult:
    """对整篇成稿做全量审计。只扫原文转录区——口语噪音的战场在那里。"""
    tr = _transcript_body(md)
    result = AuditResult(
        decisions=dict(decisions or {}),
        overrides=dict(overrides or {}),
    )
    if not tr:
        return result

    from src.processor.speech_noise import count_speech_noise

    findings: list[Finding] = []
    # auto 类：确定性层本该清掉的残留
    noise = count_speech_noise(tr)
    for key, n in noise.items():
        if not n:
            continue
        label = {
            "pure_noise": "纯填充字（呃/嗯/哦…）",
            "positional": "孤立语气字（啊/呀…）",
            "answer_redundant": "应答叠用（对对对…）",
            "stutter": "单字卡顿（我我/就就…）",
            "word_redup": "词级复读（因为因为…）",
        }[key]
        findings.append(Finding(
            id="", category="auto", kind="auto", line_no=0,
            span=f"{label} {n} 处", context="",
            suggestion="跑 `python -m src.processor.normalize <md> --apply` 即清",
        ))

    findings += _scan_sentence_final(tr)
    findings += _scan_verbal_tics(tr)
    findings += _scan_connectives(tr)
    findings += _scan_need_reorganize(tr)
    findings += _scan_redup(tr)
    findings += _scan_homophone(tr)
    findings += _scan_cjk_homophone(md)
    findings += _scan_pleonasm(tr)
    findings += _scan_proper_nouns(md)

    # 编号 + 套用片段级裁决（overrides 优先）
    for i, f in enumerate(findings, start=1):
        f.id = f"F{i:04d}"
        if f.id in result.overrides:
            f.resolution = result.overrides[f.id]
        elif f.span in result.decisions:
            f.resolution = result.decisions[f.span]
        elif f.category in result.decisions:
            f.resolution = result.decisions[f.category]
    result.findings = findings
    return result


def render_report(result: AuditResult, title: str = "") -> str:
    """人类可读报告：先聚合，再逐处。"""
    lines: list[str] = []
    if title:
        lines.append(f"文件: {title}")
    total = len(result.findings)
    lines.append(f"发现项: {total}（auto {len(result.auto_remaining())} 组 / "
                 f"manual {sum(1 for f in result.findings if f.kind == 'manual')} 条）")

    cats = result.by_category()
    if cats:
        lines.append("分类：" + "、".join(f"{k} {v}" for k, v in cats.items()))

    # 片段聚合：便于按片段批量裁决
    manual = [f for f in result.findings if f.kind == "manual"]
    if manual:
        agg: dict[str, int] = {}
        for f in manual:
            agg[f.span] = agg.get(f.span, 0) + 1
        top = sorted(agg.items(), key=lambda kv: -kv[1])[:15]
        lines.append("")
        lines.append("按片段聚合（裁决单位，--keep / --delete 用这些键）：")
        for span, n in top:
            lines.append(f"  {n:>4}  {span}")

    pending = result.pending()
    lines.append("")
    if not pending:
        lines.append("未裁决项: 0 —— 可以交付。")
    else:
        lines.append(f"未裁决项: {len(pending)}（逐处列前 40 条）")
        for f in pending[:40]:
            lines.append(f"  L{f.line_no:<5} [{f.category}] {f.span}   {f.context}")
        if len(pending) > 40:
            lines.append(f"  … 其余 {len(pending) - 40} 条见 JSON")
    return "\n".join(lines)


def audit_status(md: str, decisions: dict[str, str] | None = None) -> list[str]:
    """闸门用：返回阻塞问题列表（空 = 通过）。

    判据只有一条：**auto 类残留必须为 0，manual 类必须全部有裁决记录**。
    不看密度、不看字数——与节目时长无关。
    """
    result = audit_markdown(md, decisions=decisions)
    problems: list[str] = []
    auto = result.auto_remaining()
    if auto:
        detail = "；".join(f.span for f in auto)
        problems.append(
            f"原文转录区仍有确定性可清的口语噪音未清（{detail}）："
            "跑 `python -m src.processor.normalize <md> --apply`"
        )
    pending = result.pending()
    if pending:
        cats = sorted({f.category for f in pending})
        problems.append(
            f"原文转录区有 {len(pending)} 条口语/专名候选未裁决（类别：{'、'.join(cats)}）："
            "逐处看语义后按片段记裁决（`scan_speech_audit.py <prefix> --keep 片段` / "
            "`--delete 片段`），判据是删掉是否影响原意"
        )
    return problems
