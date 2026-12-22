"""中文专名同音近形候选的用例（``src.processor.chinese_homophone``）。

判据：以 Show Notes 的写法为读音准绳，拼音相同、字不同即提名。常用词一律放过——
「任鑫」与「人心」同音，但「人心」是普通词，不该报成人名错写。
"""

from src.processor.chinese_homophone import homophone_findings, notes_proper_terms

NOTES = "本期嘉宾\n王小登：某 AI 公司创始人\n机构：启明学堂"
TR = "【甲】今天请到王小登老师。\n【乙】对，王晓邓老师做过很多事。"


class TestNotesTerms:
    def test_explicit_name_line_captured(self):
        terms = notes_proper_terms(NOTES)
        assert "王小登" in terms

    def test_common_nouns_not_captured(self):
        # 「卡片」「段子」「聊天」会被 jieba 标成 nz，但词频高，不该进读音准绳
        terms = notes_proper_terms("他讲了个段子，卡片上写着聊天记录")
        assert "段子" not in terms
        assert "卡片" not in terms


class TestHomophone:
    def test_name_misspelling_detected(self):
        hits = homophone_findings(NOTES, TR)
        pairs = {(h.notes_form, h.transcript_form) for h in hits}
        assert ("王小登", "王晓邓") in pairs

    def test_correct_spelling_not_reported(self):
        hits = homophone_findings(NOTES, "【甲】今天请到王小登老师。")
        assert [(h.notes_form, h.transcript_form) for h in hits] == []

    def test_common_word_not_reported(self):
        # 「人心」是常用词，即便与「任鑫」同音也不能报
        notes = "任鑫：美元基金合伙人"
        tr = "【甲】说明对方那个人心动了"
        assert homophone_findings(notes, tr) == []

    def test_empty_inputs_safe(self):
        assert homophone_findings("", TR) == []
        assert homophone_findings(NOTES, "") == []
