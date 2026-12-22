"""口语审计（``src.processor.speech_audit``）的用例。

锁定的核心判据（连漪 2026-10-26）：**不用密度阈值验收**——播客时长差几倍，阈值必然
既漏又误。闸门只看「有没有未处置项」：确定性该清的必须清零，需语义判断的必须每条
有裁决记录。
"""

from src.processor.speech_audit import (
    audit_markdown,
    audit_status,
    render_report,
)

MD = """# 标题

> 来源：某播客 | 某期标题 | 2026-10-01

## Show Notes

嘉宾是徐文浩，聊了 Codex 和 Claude。

## 原文转录

【徐文浩】哦哦哦我我觉得这个问题啊，对吧，其实很简单。

【任鑫】这个这个产品对吧。我用 cloud 试过，没问题。
"""


def _findings(result, category):
    return [f for f in result.findings if f.category == category]


class TestAuditStructure:
    def test_auto_group_reported_when_dirty(self):
        result = audit_markdown(MD)
        # 未清洗 → auto 组应报出确定性可清项
        assert result.auto_remaining()
        assert any("纯填充" in f.span for f in result.auto_remaining())

    def test_auto_zero_after_normalize(self):
        from src.processor.normalize import normalize_markdown

        clean = normalize_markdown(MD)
        result = audit_markdown(clean)
        assert result.auto_remaining() == []

    def test_manual_items_listed_individually(self):
        result = audit_markdown(MD)
        # 「啊」「对吧」「其实」逐处提名，不合并成一条
        assert len(_findings(result, "filler")) >= 1
        assert len(_findings(result, "verbal_tic")) >= 1

    def test_reduplication_detected(self):
        # 不在词级复读表里的复读（「这个这个」在表里，属 auto 层，不重报）
        md = MD.replace("我用 cloud 试过", "微信微信做这个太顺了")
        result = audit_markdown(md)
        spans = [f.span for f in _findings(result, "redup")]
        assert any("微信微信" in s for s in spans)

    def test_wordlevel_redup_not_double_reported(self):
        # 「这个这个」由确定性层合并，不能再以 manual 重复提名
        result = audit_markdown(MD)
        spans = [f.span for f in _findings(result, "redup")]
        assert not any("这个这个" in s for s in spans)


class TestProperNouns:
    def test_case_mismatch_reported(self):
        result = audit_markdown(MD)
        spans = [f.span for f in _findings(result, "proper_noun")]
        # Show Notes 写 Claude，正文写 cloud → 模糊匹配应提名
        assert any("Claude" in s for s in spans)

    def test_common_word_not_reported(self):
        md = MD.replace("我用 cloud 试过", "我用 make 试过")
        result = audit_markdown(md)
        spans = [f.span for f in _findings(result, "proper_noun")]
        assert not any("make" in s for s in spans)


class TestStatusGate:
    def test_blocks_when_unresolved(self):
        problems = audit_status(MD)
        assert problems
        joined = " ".join(problems)
        assert "未裁决" in joined or "未清" in joined

    def test_blocks_on_auto_remaining(self):
        from src.processor.normalize import normalize_markdown

        clean = normalize_markdown(MD)
        result = audit_markdown(clean)
        spans = {f.span for f in result.pending()}
        decisions = {s: "keep: 测试" for s in spans}
        assert audit_status(clean, decisions=decisions) == []

    def test_passes_when_all_decided(self):
        from src.processor.normalize import normalize_markdown

        clean = normalize_markdown(MD)
        result = audit_markdown(clean)
        decisions = {f.span: "delete" for f in result.pending()}
        assert audit_status(clean, decisions=decisions) == []

    def test_category_level_decision_covers_all(self):
        from src.processor.normalize import normalize_markdown

        clean = normalize_markdown(MD)
        result = audit_markdown(clean)
        cats = {f.category for f in result.pending()}
        decisions = {c: "keep: 整类保留" for c in cats}
        assert audit_status(clean, decisions=decisions) == []

    def test_decision_does_not_depend_on_length(self):
        """同样的密度，长短稿判据一致——闸门不看阈值，只看未处置项。"""
        from src.processor.normalize import normalize_markdown

        long_md = MD.replace("【任鑫】", "【任鑫】" + "正常内容。" * 300)
        a = audit_markdown(normalize_markdown(MD))
        b = audit_markdown(normalize_markdown(long_md))
        pa = {f.span for f in a.pending()}
        pb = {f.span for f in b.pending()}
        assert pa == pb


class TestReport:
    def test_report_shows_aggregation(self):
        text = render_report(audit_markdown(MD), title="x.md")
        assert "发现项" in text
        assert "按片段聚合" in text

    def test_empty_transcript_is_safe(self):
        result = audit_markdown("# 标题\n\n没有转录区\n")
        assert result.findings == []
