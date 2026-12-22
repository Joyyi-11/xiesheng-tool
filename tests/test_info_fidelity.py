"""信息点守恒校验的用例（``src.processor.info_fidelity``）。

口径来源（连漪 2026-10-26）：转录稿保留的是**信息量**，不是原文形式——嘉宾自我打断、
同义复述、结构断裂的句子允许按语义重组。但守恒对象从「字数」换成「信息点」，
否则会掉回 2026 年「压成概要、信息丢失」的坑。
"""

from src.processor.info_fidelity import (
    compare,
    extract_numbers,
    transcript_region,
    transcript_turns,
)

SRC = (
    "我觉得反而不是，就是但是我反而是觉得就是所有做这个的，就是当然这个也是我从左"
    "另外朋友就是你得想好退出通道好吧，也许很多人做完了，就后我做到应体量卖掉，"
    "卖掉就结束了嘛"
)
GOOD = (
    "我反而觉得所有做这个的人都得先想好退出通道。这个我也是从另一个朋友那儿听来的。"
    "也许很多人做完，做到一定体量卖掉就结束了。"
)


class TestNumbers:
    def test_cn_and_arabic_unify(self):
        # 「两百」会被归一化转成「200」，两边必须落到同一形态，否则每处都误报
        assert extract_numbers("两百美金") == {"#200"}
        assert extract_numbers("200 美金") == {"#200"}

    def test_wan_yi_scales(self):
        assert extract_numbers("两百万用户") == {"#2000000"}
        assert extract_numbers("估值二十亿") == {"#2000000000"}
        assert extract_numbers("三千万") == {"#30000000"}

    def test_lost_number_reported(self):
        rep = compare("我们卖了三家公司", "我们把公司卖了")
        assert "#3" in rep.lost_numbers

    def test_kept_number_not_reported(self):
        rep = compare("我们卖了三家公司", "三家公司都卖了")
        assert rep.lost_numbers == []


class TestNegation:
    def test_flipped_sentence_reported(self):
        # 最高危的一类：否定被吃掉，意思说反
        rep = compare("我不认为应该回避", "我认为应该回避")
        assert rep.negation_delta < 0
        assert not rep.is_clean()

    def test_kept_negation_clean(self):
        rep = compare("我不认为应该回避", "我不觉得该回避")
        assert rep.negation_delta >= -1  # 「不」保留


class TestReorganize:
    def test_legit_rewrite_reports_only_minor(self):
        """正当重组：结构全改，但信息点保住 → 不该报数字/专名丢失。"""
        rep = compare(SRC, GOOD)
        assert rep.lost_numbers == []
        assert rep.lost_latin == []

    def test_swallowing_details_reported(self):
        """压成概要：数字和实体都消失 → 必须报。"""
        rep = compare("我们卖了三家公司，估值二十亿，用户两百万", "我们把公司卖了，估值很高")
        assert len(rep.lost_numbers) >= 2

    def test_modality_loss_reported(self):
        rep = compare("这个必须做", "这个可以做")
        assert "必须" in rep.lost_modals


class TestTurns:
    def test_speaker_tags_merged(self):
        text = "[SPEAKER_00] 第一句\n[SPEAKER_00] 第二句\n[SPEAKER_01] 换人\n"
        turns = transcript_turns(text)
        assert len(turns) == 2
        assert turns[0][1] == "第一句第二句"

    def test_bracket_tags(self):
        text = "【甲】一\n【乙】二\n"
        assert [t[0] for t in transcript_turns(text)] == ["甲", "乙"]

    def test_meta_before_first_tag_dropped(self):
        # _diarized.txt 开头的标题与 Show Notes 不是转录，不能占一轮
        text = "# 标题\n\nShow Notes 正文\n\n[SPEAKER_00] 真正的第一句\n"
        turns = transcript_turns(text)
        assert len(turns) == 1
        assert turns[0][1] == "真正的第一句"

    def test_speaker_tags_win_over_brackets(self):
        """有 [SPEAKER_XX] 时，Show Notes 里的【本期嘉宾】不能被当成说话人。"""
        text = "【本期嘉宾】张三\n\n[SPEAKER_00] 内容\n"
        turns = transcript_turns(text)
        assert turns == [("00", "内容")]

    def test_transcript_region_extracted(self):
        md = "# t\n\n## 摘要\n\n概览\n\n## 原文转录\n\n【甲】正文\n\n## 人物简介\n\nx\n"
        assert "【甲】正文" in transcript_region(md)
        assert "概览" not in transcript_region(md)
