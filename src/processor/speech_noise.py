"""转录区口语噪音的确定性清洗（单一权威实现）。

为什么单独成模块：``normalize.py`` 已承载「标点 / 数字 / ≥3 连重复字」几类机械
规范，但它们**都不动语气词**——实测一集 31 处/千字的转录稿跑完 normalize 后
语气词一处未少，因为规则里根本没有这一类。此前唯一做对过这件事的实现是
``scripts/oneoff/proofread_118.py`` 里那几行（``FILLER_ONLY`` 整句丢弃、
「呃/嗯恒为填充」、句读位「啊」删除），但它只活在那个一次性脚本里，没跑过的
新批次就退回原样——与 2026-09-15 标点规则漂移是同一个病。本模块把这类规则上收
到 ``src/processor``，只实现一次。

**判定边界（连漪 2026-10-26 定）**：删掉不影响句子表达与理解的填充助词一律删；
承载实义或语气的留。据此把语气字分三档，只有前两档进确定性层：

1. ``PURE_NOISE``（呃 嗯 哦 噢 喔 哟 诶 欸 唉 哎）——在播客口语里几乎恒为填充，
   转录成书面稿后不承载信息，无条件删除；
2. ``POSITIONAL``（啊 呀 哇 哈 呐 咯 呗 啦）——位置敏感：夹在标点之间或紧跟
   行首、且其后紧跟标点时是纯语气（删）；句末承接语气时不删，交审计层判断；
3. ``SENTENCE_FINAL``（嘛 呢 吧）——多数承载疑问/祈使/委婉语气，确定性层不动，
   交审计层逐处判断。

**卡顿重复**采用闭集而非白名单：只合并**已知不能叠用的字**的 2 连（我我、就就、
是是……）。白名单制会漏（漏掉的照样是噪音），闭集制不会误伤「刚刚」「看看」
「慢慢」——它们根本不在闭集里。应答叠用取 ≥3 连收敛为一个（对对对→对），保留
语义强度、去掉叠用噪音；2 连不动，因为「好好」是正常叠词。

所有函数只处理**纯文本**，不认 Markdown 结构；作用域由调用方限定在原文转录区。
"""

from __future__ import annotations

import re

# ============================================================
# 一、语气字分档
# ============================================================

# 无条件删除：这几字在中文口语里几乎只作填充，删掉不改句意。
PURE_NOISE = "呃嗯哦噢喔哟诶欸唉哎"

# 位置敏感：紧跟标点或行尾时视为填充（删）。「哇」「哈」不在此列——它们大量
# 用于拟声（哇哇哭、哈哈哈），放进来自动删会毁掉笑声，交审计层判断。
POSITIONAL = "啊呀呐咯呗啦"

# 句末语气词：确定性层不动（「怎么办呢」删掉「呢」会伤语气）。
SENTENCE_FINAL = "嘛呢吧"

# 构词语素守卫：这些组合里语气字是实词的一部分，不能删（整词先保护再还原）。
_NOISE_GUARD = (
    "呃逆",                                     # 打嗝，医学词
    "哦豁",                                     # 方言感叹
    "唉声",                                     # 唉声叹气
    "哎哟", "哎呦",                             # 感叹词，删了只剩残缺
    "哈欠", "哈喇", "哈达", "哈雷", "哈佛", "哈勃",  # 音译词里的「哈」
    "咿呀", "呀呀",
    "天啊", "妈呀", "我的天", "老天", "娘啊",     # 感叹，删掉语气字就不成词
    "哗啦", "呼啦", "啪啦", "噼啪", "哩啦",       # 拟声
)

# 应答叠用（同一字 ≥3 连收敛为一个）：保留「对对」的认同义，去掉叠用噪音。
# 必须是同一字连用，不能用字符类——`[对是好行中]{3,}` 会把「是对对」这类
# 相邻不同字也匹成一段，把正常应答吞掉。
_ANSWER_CHARS = "对是好行中"

# 单字 2 连＝口吃（闭集）。刻意不含「好刚看慢常多真偏明统通悄偷整足深远高大小
# 轻细紧死活人天年处家事点些」——这些字有正常叠词（好好、刚刚、看看、慢慢）。
_STUTTER_CHARS = "我你他她它咱就的是了在也都不要把跟这那又还才再更没从向给被让与为以于由到"

# 词级复读：整词连说两遍（「因为因为」），合并为一。
_REDUP_WORDS = (
    "因为", "所以", "但是", "然后", "就是", "如果", "我们", "你们", "他们",
    "这个", "那个", "其实", "觉得", "知道", "可以", "应该", "问题是",
    "比如说", "所以说", "为什么", "什么时候", "自己", "什么", "现在",
)

# ============================================================
# 二、正则
# ============================================================

# 位置敏感字判「随手一带的语气」：紧跟标点或行尾即视为填充（删）。不要求前导
# 是标点——「那个时候啊，」的「啊」同样只是口尾，删了才成书面句。
_re_positional_run = re.compile(
    rf"[{POSITIONAL}]+(?=[，。！？；、：\s]|$)"
)

_re_noise_run = re.compile(rf"[{PURE_NOISE}]{{1,}}")
_re_answer_run = re.compile(rf"([{_ANSWER_CHARS}])\1{{2,}}")
# `\1+` 而非 `\1`：三连「你你你」要一次吃干净，否则第一次只并成「你你」、
# 第二次才成「你」，normalize 就不幂等了。
_re_stutter = re.compile(rf"([{_STUTTER_CHARS}])\1+")
_re_word_redup = re.compile(rf"({'|'.join(_REDUP_WORDS)})(?:\1)+")

# 删除后留下的脏标点（顺序敏感：先把「，。」收成「。」，再收堆叠逗号）
_re_dirty_punct = (
    (re.compile(r"[，、]{2,}"), "，"),
    (re.compile(r"。{2,}"), "。"),
    (re.compile(r"[，、]。"), "。"),
    (re.compile(r"。，"), "。"),
    (re.compile(r"[，、]\s*$"), "。"),
    # 只清行首残留标点，不吃换行/空白
    (re.compile(r"^[ \t]*[，、。；：？！]+[ \t]*", re.MULTILINE), ""),
)


def _protect(text: str) -> tuple[str, list[str]]:
    """把守卫词换成占位符，清洗完再还原，避免「哦豁」被拆成「豁」。"""
    saved: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"

    return re.sub("|".join(map(re.escape, _NOISE_GUARD)), _sub, text), saved


def _unprotect(text: str, saved: list[str]) -> str:
    def _sub(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return saved[idx] if 0 <= idx < len(saved) else m.group(0)

    return re.sub(r"\x00(\d+)\x00", _sub, text)


def clean_speech_noise(text: str) -> tuple[str, dict[str, int]]:
    """清洗一段转录正文里的口语噪音，返回 ``(新文本, 各类改动计数)``。

    只做确定性可判定的部分——某处语气词是否承载实义、整句是否复读，这类语义判断
    不在本函数范围，由 ``speech_audit`` 提名交人裁决。幂等：对已清洗文本再跑一次，
    计数全为 0、文本不变。
    """
    if not text:
        return text, {}

    stats: dict[str, int] = {}
    work, saved = _protect(text)

    # 1) 纯填充字无条件删
    work, n = _re_noise_run.subn("", work)
    if n:
        stats["pure_noise"] = n

    # 2) 位置敏感字：紧跟标点/行尾即删
    work, n = _re_positional_run.subn("", work)
    if n:
        stats["positional"] = n

    # 3) 应答叠用 ≥3 连收敛为一个
    work, n = _re_answer_run.subn(lambda m: m.group(0)[0], work)
    if n:
        stats["answer_redundant"] = n

    # 4) 单字 2 连卡顿
    work, n = _re_stutter.subn(lambda m: m.group(1), work)
    if n:
        stats["stutter"] = n

    # 5) 词级复读
    work, n = _re_word_redup.subn(lambda m: m.group(1), work)
    if n:
        stats["word_redup"] = n

    work = _unprotect(work, saved)

    # 6) 清理删除动作留下的脏标点
    for pat, repl in _re_dirty_punct:
        work = pat.sub(repl, work)

    # 7) 整段只剩标点/空白 → 视为整句纯填充
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", work):
        if work.strip():
            stats["filler_only"] = 1
        return "", stats

    return work, stats


# ============================================================
# 三、残留计数（供 CLI 报数、闸门复核）
# ============================================================

def count_speech_noise(text: str) -> dict[str, int]:
    """统计文本里**仍可被确定性清洗**的残留项数，全部为 0 才说明这层已跑干净。"""
    if not text:
        return {
            "pure_noise": 0, "positional": 0, "answer_redundant": 0,
            "stutter": 0, "word_redup": 0,
        }
    work, _saved = _protect(text)
    return {
        "pure_noise": len(_re_noise_run.findall(work)),
        "positional": len(_re_positional_run.findall(work)),
        "answer_redundant": len(_re_answer_run.findall(work)),
        "stutter": len(_re_stutter.findall(work)),
        "word_redup": len(_re_word_redup.findall(work)),
    }


# ============================================================
# 四、转录区按话轮清洗
# ============================================================

_TURN_RE = re.compile(r"^([ \t]*【[^】]+】)(.*)$")


def clean_transcript_block(block: str) -> tuple[str, dict[str, int]]:
    """对 ``## 原文转录`` 整块按话轮清洗。

    话轮正文被清空时整行删除（只留一个空的【说话人】标签没有意义）；连续空行收敛
    为一个，避免删行后留下大段空白。
    """
    if not block:
        return block, {}

    total: dict[str, int] = {}
    out_lines: list[str] = []

    for line in block.split("\n"):
        m = _TURN_RE.match(line)
        if not m:
            out_lines.append(line)
            continue
        label, body = m.group(1), m.group(2)
        new_body, stats = clean_speech_noise(body)
        for k, v in stats.items():
            total[k] = total.get(k, 0) + v
        if not new_body.strip():
            total["dropped_turn"] = total.get("dropped_turn", 0) + 1
            continue
        out_lines.append(label + new_body)

    text = "\n".join(out_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, total
