"""Deterministic in-session transcript editing (the session-link path).

The session-link (``--llm-mode session``) hands the user a self-contained session package
(``<episode>_diarized.txt``) and asks an AI chat session to do the cleaning and
structuring. Without a fixed spec that work has been ad-hoc: quality varies run
to run and there is no way to check the result.

This module pins the in-session procedure down:

* ``build_session_prompt`` — a versioned, fixed prompt template that wraps the
  session package. Bump ``SESSION_SPEC_VERSION`` whenever the rules change so
  old outputs can be told apart.
* ``validate_session_output`` — structural checks a finished .md must pass
  (headings present, speaker labels resolved, sections non-empty, quote format).
* ``main`` — CLI: from a session package, either emit the prompt for manual
  pasting into a chat, or (when an LLM API is configured) run it end-to-end and
  validate the result before writing the .md.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

from src.config import DEFAULT_LLM_PROVIDER, LLM_MODELS, get_llm_config, llm_configured
from src.diarization.speaker_resolver import COMMON_ALIASES
from src.utils import (
    LEGACY_TRANSCRIPT_HEADING,
    SPEAKER_LABEL_RE,
    TRANSCRIPT_HEADING,
    TRANSCRIPT_HEADING_RE,
    get_transcript_body,
    transcript_retention,
)

logger = logging.getLogger(__name__)

# ============================================================
# 编辑口径单一权威源：session 与 api 两链路的校订/结构化条款
# 全部来自 src.processor.rules（含版本号），本模块不再自维护规则文字。
# 会话链路特有的排版骨架（Markdown 小节/示例行）保留在本模块。
# ============================================================

from src.processor.rules import (  # noqa: E402
    EDIT_RULES,
    RULES_SPEC_VERSION,
    STRUCT_ANCHORS,
    STRUCT_GLOSSARY,
    STRUCT_INTRO,
    STRUCT_KEY_POINT,
    STRUCT_QUESTIONS,
    STRUCT_SUMMARY,
)

# 版本 = rules.RULES_SPEC_VERSION（单一权威源）：改编辑口径只需改 src/processor/rules.py，
# 三处版本随之同步、旧缓存自动作废。禁止在本模块另写一份口径文本。
# 转录小节标题一律引用 src.utils.TRANSCRIPT_HEADING，禁止字面量硬编码。
SESSION_SPEC_VERSION = RULES_SPEC_VERSION

# 术语表为可选小节（v23）：不在必备清单内——无符合标准的残留硬术语时整节不输出。
REQUIRED_HEADINGS = (
    "## Show Notes",
    "## 摘要",
    "## 核心观点",
    "## 问题与思考",
    "## 人物简介",
    TRANSCRIPT_HEADING,
)

# 小节别名：更名后旧稿仍可被校验，不因标题改名被判「缺少必需小节」。
_HEADING_ALIASES: dict[str, tuple[str, ...]] = {
    TRANSCRIPT_HEADING: (LEGACY_TRANSCRIPT_HEADING,),
}

# 会话内校订的固定规则：内容口径全部来自 src.processor.rules（与 api 链路同一权威源），
# 本模块只负责「会话特有的排版骨架」（Markdown 小节/示例行）与流程层说明。
def _build_session_rules() -> str:
    edits = "\n".join(f"{i}. {t}" for i, t in enumerate(EDIT_RULES, 1))
    # 会话链路特有条款：api 链路把这些职责交给渲染器/护栏，session 需 LLM 自守。
    session_only = (
        "## 会话链路补充（仅本链路需自守，api 链路由代码护栏等价保证）\n\n"
        f"{len(EDIT_RULES) + 1}. 说话人映射：根据 Show Notes 与对话内容把 [SPEAKER_XX] 替换为【身份+姓名】"
        "（如【主播XX】【嘉宾XX】）。**注意：说话人标签按时间段聚类，一段内可能混入多位说话人"
        "（快速问答、无缝接话时尤甚）**：若一段内出现两个不同人物的人称自述（如「我是A」与「我叫B」"
        "同时出现）或明显的问答交替、接话，判定为**多人混段**，必须**按语义拆分为独立段落**并分别标注"
        "真实说话人；语义无法可靠拆分时，保留 [SPEAKER_XX] 不猜测。\n"
        f"{len(EDIT_RULES) + 2}. **校订完成后回查自称一致性**：每段【X】内的第一人称自称"
        "（「我是Y」「我叫Y」等）必须与标签 X 一致；若出现指向他人 Y 的自称（如标签【主播湫湫】"
        "却写「我是 ACE」），说明该段说话人判错，须按真实自称重标。**话轮边界特别警惕**：一段的"
        "结尾句若明显开启下一个话题、且下一段以「这个/那/其实/对」等接话词延续同一思路，边界可能"
        "被放错——确认尾句归属后再定标签。\n"
        f"{len(EDIT_RULES) + 3}. 摘要、核心观点、问题与思考、术语表、人物简介都只基于会话包内容生成，"
        "不编造原文没有的信息；只校订，不创作：不扩写观点、不补充背景、不总结替代原文。\n"
        f"{len(EDIT_RULES) + 4}. **原文转录的信息点硬线**（v30 改口径）：保留原文全部事例、数字、专名、"
        "否定与判断强度——**但不必保留它的形式**。嘉宾说话有自我打断、同义复述、结构断裂，按语义重组成"
        "通顺的书面句是本职，不是越界（「我觉得反而不是，就是但是我反而是觉得就是所有做这个的」→"
        "「我反而觉得所有做这个的」）。**边界**：重组只能在同一话轮内进行、不得跨说话人；不得把多个"
        "事例合并成一个、不得把具体数字换成「很多」、不得删掉否定、不得改变判断强度、不得补原文没有的"
        "因果。校验器仍以「原文转录 ≥ 原始转录 50%」为防概要化的下限，但**判据从字数改为信息点**："
        "重组完跑 `python -m src.processor.info_fidelity <_diarized.txt> <成稿.md>`，"
        "逐轮核对丢失的数字/专名/实体/否定，有丢失就补回来。\n"
        f"{len(EDIT_RULES) + 5}. 禁止额外板块：不得生成「大纲」小节，也不得用 mermaid 画思维导图。"
        "输出结构严格以上方「输出结构」所列小节为准，不得增删小节。"
    )
    return f"""你是一名专业的中文播客文稿编辑。下面是一份自包含的会话输入包：节目标题、来源、Show Notes 与带 [SPEAKER_XX] 说话人标签的原文转录。请把全文校订并结构化为最终 Markdown 文稿。

## 输出结构（必须严格包含以下小节，顺序一致）

# 节目标题

> 来源：播客名称 | 节目标题 | 播出日期
（三要素用 | 分隔：播客名、本期节目标题、节目播出日期——日期来自输入包元信息，不是处理时间）

## Show Notes

（完整保留输入包中的 Show Notes 原文，不增删不改写）

## 摘要

（{STRUCT_SUMMARY}）

## 核心观点

- **观点句。**展开论述句（1-2 句）「值得单独收录的原话」
  - **观点内特有术语**，1-2 句就近解释。
（{STRUCT_KEY_POINT}）

## 术语表

- **残留术语**：1-2 句解释。
（{STRUCT_GLOSSARY}——**本节可选**：无符合标准的残留硬术语时整节不输出、不要留空标题）

## 问题与思考

1. **核心问题（整理式，非原文照抄）？**

   对应的思考或回答（直接解答该问题，1-3 句，引用人物须点明身份，不与原句逐字重复）

（用 1. 2. 3. 编号，**序号写在加粗外、问题整句加粗**（`1. **问题？**`），问题单独占一行、以问号结尾，换行后另起一行写答案且答案不加粗。{STRUCT_QUESTIONS}）

## 人物简介

**姓名**：简介
（{STRUCT_INTRO}）

{TRANSCRIPT_HEADING}

【身份姓名】说话内容
（说话人标签已替换为真实身份+姓名，用中文方括号【】标注，如【主播湫湫】；按话题分段，段落间空一行；同一说话人的相邻段落必须合并为一段——源转录按语音停顿切碎，同一人常被切成连续多段，只在该说话人发言开头贴一次标签，只有说话人真正切换时才另起一段。说话人标签本身不得加粗。{STRUCT_ANCHORS}）

## 校订规则

{edits}

{session_only}"""


SESSION_RULES = _build_session_rules()


def build_session_prompt(package_text: str) -> str:
    """Wrap a session package into the fixed, versioned editing prompt.

    ``package_text`` is the whole ``<episode>_diarized.txt`` content (title,
    source, Show Notes, labeled transcript). The returned string is meant to be
    pasted verbatim into an AI chat session.
    """
    return (
        f"[会话内校订规范 v{SESSION_SPEC_VERSION}]\n\n"
        + SESSION_RULES
        + "\n"
        + "---\n\n"
        "以下是待处理的内容。\n\n"
        + package_text
        + "\n"
        + "---\n\n"
        "请直接输出校订后的最终 Markdown 文稿，不要输出其他解释。"
    )


def _split_sections(md_text: str) -> dict[str, str]:
    """Split markdown into {heading: body} by '## ' level headings."""
    sections: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in md_text.splitlines():
        m = re.match(r"^(##\s+.+)$", line)
        if m:
            if current is not None:
                sections[current] = "\n".join(buf)
            current = m.group(1).strip()
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf)
    return sections


# 自称校验去噪：这些语素出现在「我是 Y」之后时，Y 多为自述性描述而非他人姓名。
_NON_NAME_MORPH = set(
    "人生产友者的是个一这那做在就否很太不啊呢吧吗嘛跟和与会与告诉"
    "你们他们她们我们之乎也者给被把让叫为及或都更最觉想说看听批拌紧绷"
    # 动词/助词类语素：中文人名几乎不用，出现即说明 Y 是动作陈述而非姓名。
    # 实测误报来源（黄金时代集）：「我是通过了 N1 那个考试」「我就是要先发」
    # 被当成自称他人姓名，人工复核确认是本人口语自述。
    "了过着要还又没挺别"
)

# 职业/头衔词：出现在「我是 Y」里时，Y 是身份/职业自述而非他人姓名。
# 例：Lenny 说「我是设计师」——他本就是主持人，讲职业背景，非串标（连漪确认 OK）。
_PROFESSION_WORDS = {
    "设计师", "工程师", "程序员", "架构师", "产品经理", "项目经理", "研究员",
    "科学家", "教授", "博士", "导师", "老师", "学生", "医生", "护士", "律师",
    "法官", "记者", "编辑", "作者", "作家", "诗人", "艺术家", "画家", "音乐家",
    "歌手", "演员", "导演", "主持人", "主播", "投资人", "创始人", "联创",
    "合伙人", "老板", "经理", "总裁", "总监", "行长", "局长", "校长", "院长",
    "公务员", "军人", "警察", "消防员", "厨师", "司机", "工人", "农民", "商人",
    "企业家", "分析师", "顾问", "教练", "裁判", "运动员", "模特", "网红", "博主",
    "运营", "销售", "会计", "翻译", "码农", "白领",
}

# MBTI 十六型：「我是 INFP」是性格自述，不是姓名（实测误报：AI越厉害集【废废】段）。
_MBTI_TYPES = {
    "intj", "intp", "entj", "entp", "infj", "infp", "enfj", "enfp",
    "istj", "isfj", "estj", "esfj", "istp", "isfp", "estp", "esfp",
}


def _is_plausible_self_name(y: str) -> bool:
    """判断「我是 Y」里的 Y 是否像一个人名（值得作为说话人错位信号）。

    仅 2-3 字纯中文（且不含非姓名语素）或 2-4 字母的拉丁名才算；
    「我是拌面 / 我是真人 / 我是本科学历 / 我是设计师」等自述性短语返回 False，
    避免把本人真实自述或职业背景误判为说话人错位。
    """
    if not y:
        return False
    if y in _PROFESSION_WORDS:
        return False
    if re.fullmatch(r"[一-龥]{2,3}", y):
        return not any(ch in _NON_NAME_MORPH for ch in y)
    if re.fullmatch(r"[A-Za-z]{2,4}", y):
        return y.lower() not in _MBTI_TYPES
    return False


def validate_session_output(
    md_text: str,
    source_text: str = "",
    *,
    audit_decisions: dict[str, str] | None = None,
) -> list[str]:
    """Return a list of problems with ``md_text`` (empty list means OK).

    Structural checks only — content fidelity is up to the editor. ``source_text``
    is the labeled transcript for a light length sanity check.

    ``audit_decisions``：传入即追加**口语噪音闸门**——转录区里确定性可清的残留
    必须为 0，需语义判断的候选必须逐类留下裁决记录。判据不是密度阈值（播客时长
    差几十倍，阈值必然既漏又误），而是「有没有未处置项」，见
    ``src.processor.speech_audit.audit_status``。默认 ``None`` 只做结构校验，
    以兼容存量稿；新集交付前应传入 ``.work/<prefix>_audit.json`` 的 decisions。
    """
    problems: list[str] = []
    sections = _split_sections(md_text)

    for heading in REQUIRED_HEADINGS:
        actual = heading
        if heading not in sections:
            # 兼容历史别名（如旧稿的「## 全文转录」）：命中别名即视为该小节存在
            alias = next((h for h in _HEADING_ALIASES.get(heading, ()) if h in sections), None)
            if alias is None:
                problems.append(f"缺少必需小节：{heading}")
                continue
            actual = alias
        body = sections[actual].strip()
        if not body:
            problems.append(f"小节为空：{heading}")

    # 来源行：须含播客名 | 节目标题 | 日期 三要素（在标题后、首个 ## 前）
    head_part = md_text.split("## ", 1)[0] if "## " in md_text else md_text
    if "> 来源：" in head_part:
        src_line = next(
            (line for line in head_part.splitlines() if line.strip().startswith("> 来源：")), ""
        )
        if src_line.count("|") < 2:
            problems.append("来源行应含三要素（播客名 | 节目标题 | 播出日期），当前仅 " + src_line.strip())
    else:
        problems.append("缺少来源行（> 来源：播客名 | 节目标题 | 播出日期）")

    # Show Notes：须保留原文小节
    if "## Show Notes" not in md_text:
        problems.append("缺少 Show Notes 小节（应完整保留输入包中的 Show Notes）")

    # 核心观点：条数不限，但每项须以加粗主题句开头
    kp = sections.get("## 核心观点", "")
    kp_lines = kp.splitlines()
    kp_items = [line for line in kp_lines if line.strip().startswith("- ")]
    if kp_items and not all(re.search(r"\*\*.+\*\*", item) for item in kp_items):
        problems.append("核心观点中存在未加粗的条目（每条要点须以 **加粗主题句** 开头）")

    # 核心观点：禁止「**观点句**：展开」的框架式冒号（v17）——本节是「观点句、
    # 展开论述句、引用句」三段顺次相接，主题句以句号收尾后直接接展开句、不留空格。
    # 缩进的术语子条目（  - **术语**：解释）是定义式标签，不受本条限制。
    for _kp_line in kp_lines:
        if re.match(r"^-\s+\*\*.+?\*\*\s*[:：]", _kp_line):
            problems.append(
                "核心观点主题句后不应使用冒号引出展开（如「**观点句**：展开」），"
                "应改为「**观点句。**展开论述句「引用句」」三段顺次相接、不留空格"
                "（主题句内部必要冒号可保留，但整句须以句号收尾）"
            )
            break

    # 核心观点：引用原话必须内联在条目末尾（v23）——不得单独成行或用 > 引用块。
    # 单独拆出会让读者重看一遍，且常与观点句/展开句重复，故一律要求合并进条目。
    for _kp_line in kp_lines:
        if re.match(r"^\s*>\s*\S", _kp_line):
            problems.append(
                "核心观点的引用原话应内联在观点条目末尾（紧接展开句、用直角引号「」包裹、"
                "不留空格），不得单独成行或使用 > 引用块"
            )
            break
    if any(re.match(r"^\s*[「『].*[」』]\s*$", _ln) for _ln in kp_lines):
        problems.append(
            "核心观点中出现整行仅为引号句的行：应把原话内联到所属观点条目末尾，不单独成行"
        )

    # 问题与思考：1. 2. 编号、问答分行，禁用带圈数字 ①②③ 与同行「**问题？** 答案」
    qt_body = sections.get("## 问题与思考", "")
    if qt_body.strip():
        if re.search(r"[①②③④⑤⑥⑦⑧⑨⑩]", qt_body):
            problems.append("问题与思考不应使用带圈数字 ①②③，改用 1. 2. 编号")
        if not re.search(r"^\s*\d+\.", qt_body, re.MULTILINE):
            problems.append("问题与思考应使用 1. 2. 编号（问题单独一行，答案换行另写）")
        if re.search(r"^\s*-\s+\*\*.+?\?\*\*\s+\S", qt_body, re.MULTILINE):
            problems.append("问题与思考不应把问题与答案写在同行（旧格式 **问题？** 答案），应 1. 编号、问题单独一行、答案换行另写")
        # v18：问题须整句加粗、序号留在加粗外——问题比答案更该先跳出来
        if re.search(r"^\s*\d+\.\s+(?!\*\*)", qt_body, re.MULTILINE):
            problems.append("问题与思考的问题须整句加粗、序号留在加粗外（写成 1. **问题？**），答案不加粗")
        # 答案不得结尾反抛新问号：直接解答，而非把问题丢回读者
        for _blk in re.split(r"(?m)^\s*\d+\.", qt_body):
            _lines = [ln.rstrip() for ln in _blk.splitlines() if ln.strip()]
            if not _lines:
                continue
            _ans = _lines
            for _i, _ln in enumerate(_lines):
                if _ln.endswith("？") or _ln.endswith("?"):
                    _ans = _lines[_i + 1:]
                    break
            if _ans and (_ans[-1].endswith("？") or _ans[-1].endswith("?")):
                problems.append("问题与思考的答案不应以新问号结尾（须直接解答该问题，勿把问题抛回读者）")
                break

    # 术语表为可选小节（v23）：若出现，位置须在核心观点之后、问题与思考之前；
    # 无符合标准的残留硬术语时整节不输出（不在必备清单内，缺省不算错）。
    if "## 术语表" in sections:
        _sec_order = [h for h in sections if h in ("## 核心观点", "## 术语表", "## 问题与思考")]
        if _sec_order != ["## 核心观点", "## 术语表", "## 问题与思考"]:
            problems.append("术语表位置错误：应紧跟在核心观点之后、问题与思考之前")

    # 术语表：有条目时每项为 **术语**：解释，且解释以句号结尾
    terms = [line for line in sections.get("## 术语表", "").splitlines() if line.strip().startswith("- ")]
    if terms:
        if not all(re.search(r"\*\*.+?\*\*[:：]", item) for item in terms):
            problems.append("术语表中存在格式不符的条目（每条须为 **术语**：解释）")
        if not all(item.rstrip().endswith(("。", ".")) for item in terms):
            problems.append("术语表每条解释须以句号结尾")
        # 三态校验（v28）：同一术语只能落一处，判据与确定性修复共用
        # src.processor.glossary_inline，避免两边口径漂移。
        from src.processor.glossary_inline import classify_terms, describe_target

        for item, kind, tgt in classify_terms(md_text):
            _m = re.search(r"\*\*(.+?)\*\*[:：]", item)
            _term = _m.group(1).strip() if _m else item.strip("- ")[:12]
            if kind == "dup":
                problems.append(
                    f"术语表条目「{_term}」已在核心观点下内联过，术语表又列了一遍（重复），"
                    f"应删除该条"
                )
            elif kind == "inline":
                where = describe_target(md_text, tgt) if tgt is not None else "对应条目"
                problems.append(
                    f"术语表条目「{_term}」出现在{where}的正文中，"
                    f"应就近内联到该条下（缩进子条目），不要再单列术语表"
                )

    # 人物简介：每人一行正文（**身份**：简介），不用引用
    intro = sections.get("## 人物简介", "")
    intro_lines = [line for line in intro.splitlines() if line.strip()]
    if intro:
        if intro.strip() == "（无）":
            pass
        elif not intro_lines:
            problems.append("人物简介为空；无法确认任何人物信息时应输出「（无）」")
        elif any(line.strip().startswith(">") for line in intro_lines):
            problems.append("人物简介不应使用引用格式（> 开头），请用正文格式 **身份**：简介")
        elif not all(re.match(r"^\*\*.+?\*\*[:：]", line.strip()) for line in intro_lines):
            problems.append("人物简介条目应为 **身份姓名**：简介 格式")

    # 原文转录：说话人须用中文方括号【身份姓名】，不得用 **加粗**：样式
    transcript = get_transcript_body(sections)
    if re.search(r"^\s*\*\*.+?\*\*[:：]", transcript, re.MULTILINE):
        problems.append("原文转录说话人应使用中文方括号【身份姓名】，不要用 **加粗**：样式")
    # 原文转录：回标加粗（v23 硬要求）——转录区至少有一处加粗回标，便于定位关键内容
    if transcript and "**" not in transcript:
        problems.append(
            "原文转录区没有任何加粗回标：须把核心观点的引用原话与术语在转录区首次出现处加粗"
            "（会话链路可用 `python -m src.processor.bold_anchors <md> --apply` 确定性回标）"
        )
    # 原文转录：不得残留未映射的 SPEAKER 标签（混段无法可靠拆分时可保留，但需人工复核）
    leftover = SPEAKER_LABEL_RE.findall(transcript)
    if leftover:
        problems.append(
            f"原文转录残留未映射的说话人标签（混段无法可靠拆分时可保留，但需复核）：{sorted(set(leftover))}"
        )

    # 原文转录：说话人标签与自称一致性（启发式标红疑似错位，不自动改）
    # 去噪：①谐音别名（小猪→小朱、秋秋→湫湫）按 COMMON_ALIASES 归一后再比对；
    #       ②只在 Y 像「人名」时才判错位——自述性短语（我是拌面/我是真人/我是本科学历）
    #         含人/生/友/者/的/做/在…语素，或非 2-3 字中文、非 2-4 字母，一律视为本人真实
    #         自述，跳过，避免把口语自述误判为说话人错位。
    for m in re.finditer(r"^【([^】]+)】", transcript, re.MULTILINE):
        label = m.group(1)
        label_core = re.sub(r"^(主播|嘉宾|主持人|老师|同学|教授|博士|先生|女士)", "", label).strip()
        start = m.end()
        nxt = re.search(r"\n【[^】]+】", transcript[start:])
        seg = transcript[start: start + (nxt.start() if nxt else len(transcript) - start)]
        for sm in re.finditer(
            r"我(?:是|叫|们是|就是)\s*([\u4e00-\u9fa5A-Za-z]{1,8})(?=[，。！？；、\s])", seg
        ):
            y = sm.group(1).strip()
            if not y:
                continue
            # ① 谐音别名归一：归一后即等于本段标签，属正确自述，跳过。
            #    标签可能带未收录的身份前缀（如【课代表立正】自称「我是立正」），
            #    故用「一方包含另一方」判定一致，不要求严格相等。
            y_norm = COMMON_ALIASES.get(y, y)
            #    注意 label_core 可能为空（标签只有身份词如【主播】），此时不做包含判定，
            #    否则空串恒被包含、所有错位都被跳过。
            if y_norm == label_core or y_norm in label or (label_core and label_core in y_norm):
                continue
            # ② 仅当 Y 像人名才判错位；自述性短语（属性/描述）跳过去噪
            if not _is_plausible_self_name(y):
                continue
            if y != label_core:
                problems.append(
                    f"原文转录中【{label}】段落出现自称「我是{y}」等指向他人「{y}」的表述，"
                    f"疑似说话人标签错位，请人工复核该段归属"
                )
                break

    # 原文转录：说话人占比失衡（启发式，仅标红不自动改）
    # 两人对话里某人独占绝大多数段落，通常是 diarization 过度切分或标签归并错误
    # （如 vol.231：14 个伪说话人被错归并，嘉宾占满全文）。
    spk_openings = re.findall(r"^\s*【([^】]+)】", transcript, re.MULTILINE)
    if len(spk_openings) >= 4:
        from collections import Counter

        _cnt = Counter(spk_openings)
        _top, _top_n = _cnt.most_common(1)[0]
        _total = sum(_cnt.values())
        if _top_n / _total > 0.85:
            problems.append(
                f"说话人占比失衡：原文转录中【{_top}】独占 {_top_n}/{_total} 段"
                f"（{_top_n / _total:.0%}），疑似 diarization 失败或说话人标签归并错误，请人工复核"
            )

    # 原文转录：同一说话人相邻多段未合并（v16）
    # 源转录按语音停顿切碎、同一人还常被判成多个簇，校订后若仍连续多段同标签，
    # 观感极碎且违反校订规则第 5 条。此处只标红提醒，不自动改（避免误并真实轮次）；
    # 确定性合并用 src.utils.merge_same_speaker_blocks。
    _spk_seq = [m.group(1) for m in re.finditer(r"^【([^】]+)】", transcript, re.MULTILINE)]
    if _spk_seq:
        _cur_label, _cur_len = _spk_seq[0], 1
        _max_label, _max_len = _spk_seq[0], 1
        for _prev, _cur in zip(_spk_seq, _spk_seq[1:]):
            if _cur == _prev:
                _cur_len += 1
                if _cur_len > _max_len:
                    _max_label, _max_len = _prev, _cur_len
            else:
                _cur_label, _cur_len = _cur, 1
        if _max_len >= 3:
            problems.append(
                f"原文转录中【{_max_label}】连续 {_max_len} 段未合并：同一说话人的相邻段落必须合并为一段"
                "（源转录按语音停顿切碎，同一人还常被 diarization 判成多个簇），"
                "只有说话人真正切换时才另起一段（见校订规则第 5 条）；"
                "可用 src.utils.merge_same_speaker_blocks 确定性合并"
            )

    # 原文转录：半角标点与 ≥3 连重复字必须为 0（v24，确定性规则硬闸门）
    # 背景（2026-09-15 公开仓 issue #1 / #2）：这两条规则此前只活在提示词层、或散落在
    # 每集复制的 oneoff 脚本里，实测随脚本复制而漂移——带 en_punct 的集残留 0 处，
    # 未带的 Vol.1 残留 91 处、#651 残留 74 处。现由确定性脚本兜底
    # （src.processor.normalize），校验器在此复核，防止「LLM 长文漏执行」与
    # 「脚本漂移」两类复发。先剥掉 ** 再扫，避免已回标加粗的稿子被 ** 隔断而漏检。
    if transcript:
        from src.processor.normalize import count_text

        _n_en, _n_rp = count_text(transcript.replace("**", ""))
        if _n_en:
            problems.append(
                f"原文转录区残留 {_n_en} 处外文词后的半角标点（应转中文全角）。"
                "确定性修复：`python -m src.processor.normalize <md> --apply`"
            )
        if _n_rp:
            problems.append(
                f"原文转录区残留 {_n_rp} 处 ≥3 连重复字（应合并为一个；2 连与拟声、应答叠用保留）。"
                "确定性修复：`python -m src.processor.normalize <md> --apply`"
            )

    # 原文转录：话轮末逗号须转句号（2026-10-11 连漪拍板，确定性规则硬闸门）
    # 成因：ASR 在话轮边界把一句话切开，导致「一个人讲完却用逗号收尾」；话轮边界
    # 即句末，逗号收尾应转句号（下一行本就是另一位说话人，无真正的跨话轮续句）。
    # 确定性修复在 src.processor.normalize（normalize_turn_terminal），同走
    # `python -m src.processor.normalize <md> --apply`。
    if transcript:
        _n_turn_comma = sum(
            1 for _ln in transcript.split("\n")
            if re.match(r"^【[^】]*】", _ln.strip()) and _ln.strip().endswith(("，", ","))
        )
        if _n_turn_comma:
            problems.append(
                f"原文转录区有 {_n_turn_comma} 个【说话人】话轮以逗号收尾（应转句号）。"
                "确定性修复：`python -m src.processor.normalize <md> --apply`"
            )

    # 原文转录：标点缺陷须为 0（2026-10-11 连漪问「标点问题能不能也交给脚本」后补的硬闸门）
    # 成因四类，全是 ASR 标点/换行的机械后果，此前只能逐集手改：
    #   ① 停顿空格（`要约件， 他由此`）② 堆叠冗余标点（`协作中、，然后`、`所述完毕，。另外`）
    #   ③ 汉字后紧跟半角标点（`编码，并且运行`）④ 换行把标点甩到行首（`\n\n，包括其实线下`）。
    # 确定性修复在 src.processor.normalize（normalize_punct），同走 `--apply`。
    # **刻意不像半角/重复字闸门那样先剥 ``**``**：本规则的 pattern 不认星号，剥掉
    # 反而会把 `**主持人Nina：** 嗨` 当成「冒号后多余空格」（实测两集 85 / 109 处假阳性），
    # 宁可漏检 `**加粗** 。` 这种边角，也不能让干净稿交付被拦。
    if transcript:
        from src.processor.normalize import count_punct

        _n_punct = count_punct(transcript)
        if _n_punct:
            problems.append(
                f"原文转录区残留 {_n_punct} 处标点缺陷（全角标点两侧多余空格、"
                "堆叠/冗余标点、汉字后的半角标点、标点被换行甩到行首）。"
                "确定性修复：`python -m src.processor.normalize <md> --apply`"
            )

    # 核心观点：位于句末的引用原话必须自带句末标点（句号在引号内）
    # 背景（2026-10-10）：既有条款只规定「观点句以句号收尾」，没管引用原话本身，
    # 于是每份稿都以「……主要干活的一些工作。」这类光秃秃的引语收尾，读到那里会断住。
    # 确定性修复在 src/processor/normalize.py（normalize_quote_period），
    # 与另外三条规范同走 `python -m src.processor.normalize <md> --apply`。
    # 判据刻意窄——只看「句末」（引号后即换行/条目结束）：
    # 嵌入自己句子里的短语引述（从「职位」变为「任务」）本就不该带句号，不能误报。
    # 以「而/但/却」等承接连词开头的引语是残句，脚本也不改（补句号仍不是完整句），
    # 这里照样报警——那类要回原文把整句话补出来。
    _kp = sections.get("## 核心观点", "")
    if _kp:
        _bad_quotes: list[str] = []
        for _m in re.finditer(r"「([^」]*)」", _kp):
            _q = _m.group(1)
            if _q and _q[-1] in "。？！.?!":
                continue
            # 注意：不能用 `(. )` 去接尾部字符——`.` 不匹配换行，会把句末那处整个漏掉
            _after = _kp[_m.end():_m.end() + 1]
            if _after in ("", "\r", "\n", "。", "？", "！"):
                _bad_quotes.append(_q)
        if _bad_quotes:
            _sample = "；".join(f"「{q}」" for q in _bad_quotes[:3])
            problems.append(
                f"核心观点有 {len(_bad_quotes)} 处位于句末的引用原话缺少句末标点（例：{_sample}）。"
                "收尾的引用是完整句子，句号须写在引号之内（「……。」，疑问句用「……？」）；"
                "完整句可确定性修复：`python -m src.processor.normalize <md> --apply`"
                "（会同步 _handoff.json 的 quote）；承接连词开头的残句需回原文补全整句。"
            )

    if source_text and transcript:
        # 保留率口径统一在 src.utils.transcript_retention：分母只算会话包的语音正文
        # （首个 [SPEAKER_XX] 起），并两侧剥掉说话人标签与空白。此前分母含 Show Notes
        # 头部、且不剥标签，会把保留率算成 30%（真实 103%）。
        ratio = transcript_retention(transcript, source_text)
        if ratio < 0.5:
            problems.append(
                f"原文转录长度仅为原始转录的 {ratio:.0%}（疑似过度删减）。"
                "校订须保留原文全部信息（事例、数字、对话），只做填充词删除/错字修正/分段，"
                "不得把口语叙述压缩成概要；若已过度压缩，可用 "
            "`python -m src.processor.rebuild_transcript <包> -o <md>` 从会话包保真重建原文转录。"
        )

    # 禁止额外小节（大纲）与 mermaid 思维导图
    if re.search(r"^##\s+大纲", md_text, re.MULTILINE):
        problems.append("不得生成「大纲」板块（之前约定已删除），请移除该小节")
    if "```mermaid" in md_text or re.search(r"^\s*mindmap\s*$", md_text, re.MULTILINE):
        problems.append("不得生成 mermaid 思维导图，请移除相关代码块")

    # 代码块围栏完整性：v12 七段结构（Show Notes/摘要/核心观点/问题与思考/
    # 术语表/人物简介/原文转录）均为标题+列表+段落，无代码块需求；
    # 任何 ``` 围栏（含未闭合）都属异常，需移除（引用原文用「」或缩进，勿用 ```）。
    # 这是「内容被整段塞进未闭合代码块」类问题的机器可验硬约束（api 链路由
    # build_output_markdown 纯函数保证无围栏，此规则主要兜 session 链路/手动稿）。
    fence_count = md_text.count("```")
    if fence_count:
        if fence_count % 2 != 0:
            problems.append(
                f"检测到 {fence_count} 个代码块围栏（奇数，未闭合）：v12 结构不应含代码块，"
                "请移除多余围栏（引用原文用「」或缩进，勿用 ```）"
            )
        else:
            problems.append(
                f"检测到 {fence_count} 个代码块围栏：v12 结构不应含代码块，请移除"
                "（引用原文用「」或缩进，勿用 ```）"
            )

    # 标点：标有引号或书名号的并列成分之间不用顿号（GB/T 15834-2011）。
    # 只查「校订者撰写的章节」（摘要→人物简介：即 ## 摘要 与原文转录之间）。
    # Show Notes 是节目源简介透传（可能为长文，含源文案引号+顿号，如「"人工智能+哲学"、
    # "计算社会科学"」）、原文转录是源语音，均不归校订管，排除在检查范围外。
    _editorial = md_text
    _ab = re.search(r"^##\s*摘要\s*$", md_text, re.MULTILINE)
    _tr_m = TRANSCRIPT_HEADING_RE.search(md_text)
    if _ab and _tr_m:
        _editorial = md_text[_ab.end() : _tr_m.start()]
    elif _ab and not _tr_m:
        _editorial = md_text[_ab.end() :]
    elif _tr_m and not _ab:
        _editorial = md_text[:_tr_m.start()]
    if re.search(r'([”」』》"])、([「『《“"])', _editorial):
        problems.append(
            "标有引号或书名号的并列成分之间不应使用顿号（GB/T 15834-2011），"
            "如「甲」「乙」或《甲》《乙》直接并列即可，顿号多余"
        )

    # 原文转录标点过度切分检测（2026-09-08 连漪拍板调整判据）：
    # 旧判据「单话轮内短句总数 ≥5」会把正常的疑问短句（如「为什么会这样呢？」）误判为切分错误。
    # 真正的过度切分特征是 ASR 按自然停顿逐句补句号、出现「连续多个以句号收尾的极短句」
    # （如「好。」「对。」「是的。」），故改为「连续 ≥3 个以句号收尾的短句（≤12 字）」才报，
    # 既兜住真过度切分，又放过正常的疑问/感叹短句。后续校订中持续观察阈值是否合适。
    _trans_m = TRANSCRIPT_HEADING_RE.search(md_text)
    if _trans_m:
        for _tline in md_text[_trans_m.end() :].splitlines():
            _lm = re.match(r"^【[^】]*】\s*(.*)$", _tline)
            if not _lm:
                continue
            _tbody = _lm.group(1).strip()
            if not _tbody:
                continue
            # 切出「句子 + 句末标点」成对序列，逐对扫描连续以句号收尾的短句
            _pairs = re.findall(r"([^。？！]*)([。？！])", _tbody)
            _run = 0
            _first = None
            for _s, _mk in _pairs:
                _clean = re.sub(r"\s", "", _s)
                if 0 < len(_clean) <= 12 and _mk == "。":
                    _run += 1
                    if _first is None:
                        _first = _s[:12]
                    if _run >= 3:
                        problems.append(
                            "原文转录疑似标点过度切分：同一话轮内出现连续多个以句号收尾的极短句"
                            f"（如「{_first}。」），应按语义连读为逗号连接的长句"
                            "（见校订规则第 1 条 (b)）"
                        )
                        break
                else:
                    _run = 0
                    _first = None

    # 口语噪音闸门（2026-10-26 新增）：只在显式传入裁决表时启用，避免存量稿
    # 批量校验时一片红。判据是「有无未处置项」，不是密度阈值。
    if audit_decisions is not None:
        from src.processor.speech_audit import audit_status

        problems.extend(audit_status(md_text, decisions=audit_decisions))

    return problems


def _strip_unwanted_sections(md_text: str) -> str:
    """剥离规范禁止的板块（如「大纲」）与 mermaid 思维导图。

    作为安全网：即使 LLM 仍产出这些多余内容，写盘前也会被移除，
    不让它们进入最终 .md。第 10 条校订规则已从提示词层面禁止，此处兜底。
    """
    lines = md_text.splitlines()
    out: list[str] = []
    in_block: str | None = None  # None / "heading"（大纲）/ "mermaid"
    for line in lines:
        if in_block == "heading":
            # 处于「大纲」板块内：跳过所有行，直到遇到下一个二级标题才结束
            if re.match(r"^##\s+\S", line):
                in_block = None
                out.append(line)
            continue
        if in_block == "mermaid":
            if line.strip() == "```":
                in_block = None
            continue
        if line.strip().startswith("```mermaid"):
            in_block = "mermaid"
            continue
        if re.match(r"^##\s+大纲", line):
            in_block = "heading"
            continue
        out.append(line)
    return "\n".join(out)


def _run_with_llm(package_text: str, llm_config) -> str:
    """Run the fixed session prompt through the LLM and validate completion."""
    from src.processor.llm_processor import _request_text, resolve_llm_config

    config = resolve_llm_config(llm_config)
    from openai import OpenAI

    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    content, _, _ = _request_text(
        client,
        config.model,
        SESSION_RULES,
        package_text,
        max_tokens=32_000,
    )
    return content.strip()


def _extract_source(line: str) -> str:
    """Parse '> 来源：播客  |  日期' into '播客 | 日期'."""
    m = re.match(r">\s*来源[:：]\s*(.+)$", line.strip())
    return m.group(1).strip() if m else ""


def _run_check(md_path: Path, audit: bool = False) -> None:
    """校验已有 .md（运行 validate_session_output），打印问题后退出。

    供会话链路交付前自检：任何 .md 落盘后跑一遍，0 问题才交付，
    避免代码块未闭合等结构问题被遗漏（api 链路由 build_output_markdown
    纯函数保证无围栏，此检查主要兜 session 链路/手动稿）。

    ``audit=True``：额外跑口语噪音闸门。裁决表取同名 ``.work/<prefix>_audit.json``
    的 ``decisions``；文件不存在则视为「全部未裁决」，即新集必须先裁决才能过。
    """
    if not md_path.exists():
        print(f"错误：找不到文件 {md_path}", file=sys.stderr)
        sys.exit(1)
    md = md_path.read_text(encoding="utf-8")
    decisions: dict[str, str] | None = None
    if audit:
        decisions = _load_audit_decisions(md_path)
    problems = validate_session_output(md, audit_decisions=decisions)
    if problems:
        print(f"校验未通过（{len(problems)} 项）：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        sys.exit(2)
    print("校验通过。")


def _load_audit_decisions(md_path: Path) -> dict[str, str]:
    """读 ``output/.work/<prefix>_audit.json`` 的 decisions；缺失时返回空表。"""
    import json

    audit_path = md_path.parent / ".work" / f"{md_path.stem}_audit.json"
    if not audit_path.exists():
        return {}
    try:
        doc = json.loads(audit_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return dict(doc.get("decisions") or {})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="撷声会话内校订：生成固定校订提示词，或用 LLM 自动完成并校验"
    )
    parser.add_argument("package", type=Path, nargs="?",
                        help="会话输入包（<节目名>_diarized.txt）；与 --check 互斥")
    parser.add_argument("--check", type=Path,
                        help="校验已有 .md 文件（运行 validate_session_output 并打印问题），不调用 LLM")
    parser.add_argument("--audit", action="store_true",
                        help="与 --check 同用：额外跑口语噪音闸门（读 .work/<prefix>_audit.json 的裁决表）")
    parser.add_argument("-o", "--output", type=Path, help="输出 .md 路径（默认与包同名）")
    parser.add_argument("--prompt-only", action="store_true",
                        help="只生成可粘贴的会话提示词，不调用 LLM")
    parser.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER, choices=sorted(LLM_MODELS),
                        help="LLM 提供方（默认: qwen）")
    parser.add_argument("--llm-model",
                        help="覆盖提供方默认模型；可用逗号分隔指定多个候选（如 qwen3.7-plus,gpt-5.2）")
    args = parser.parse_args()

    if args.check is not None:
        _run_check(args.check, audit=args.audit)
        return
    if args.package is None:
        parser.error("必须提供 package（会话输入包）或 --check（校验已有 .md）")

    if not args.package.exists():
        print(f"错误：找不到会话输入包 {args.package}", file=sys.stderr)
        sys.exit(1)
    package_text = args.package.read_text(encoding="utf-8")

    if args.prompt_only:
        print(build_session_prompt(package_text))
        return

    llm_config = get_llm_config(args.llm_provider, args.llm_model)
    if not llm_configured():
        print(
            "未同时检测到 LLM_API_KEY 与 LLM_BASE_URL。\n"
            "可用 --prompt-only 生成固定提示词，粘贴到任一 AI 会话完成校订。",
            file=sys.stderr,
        )
        sys.exit(1)

    logger.info("Running session edit with %s/%s ...", llm_config.provider, llm_config.model)
    try:
        md = _run_with_llm(package_text, llm_config)
    except Exception as exc:
        logger.exception("LLM 校订失败")
        print(f"\n错误: {exc}", file=sys.stderr)
        sys.exit(1)

    # 写盘前先剥离规范禁止的板块（大纲 / mermaid），作为安全网
    md = _strip_unwanted_sections(md)
    source_text = package_text
    problems = validate_session_output(md, source_text=source_text)
    if problems:
        print("校验未通过：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        # 仍写盘，但提示用户复核
        print("\n（已输出，请按上述问题复核后使用）")

    out = args.output or args.package.with_name(args.package.stem.replace("_diarized", "") + ".md")
    out.write_text(md, encoding="utf-8")
    print(f"\n[OK] 校订文稿已保存: {out}")
    if not problems:
        print("校验通过。")
    else:
        print(f"校验未通过（{len(problems)} 项问题），见上方提示。")
        sys.exit(2)


if __name__ == "__main__":
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
