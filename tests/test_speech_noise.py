"""口语噪音确定性清洗的用例（``src.processor.speech_noise``）。

锁定的判据来自连漪 2026-10-26 的裁决：删掉不影响原意就删，承载实义或语气的留。
每条用例都对应一条边界——尤其是「不能误伤」的那些（刚刚/看看/慢慢/好好/哈哈哈/
对对碰/酒吧/哦豁/呃逆）。
"""

from src.processor.speech_noise import (
    clean_speech_noise,
    clean_transcript_block,
    count_speech_noise,
)


class TestPureNoise:
    def test_uh_and_mm_removed(self):
        assert clean_speech_noise("呃，我觉得可以")[0] == "我觉得可以"
        assert clean_speech_noise("嗯嗯，好的")[0] == "好的"

    def test_repeated_oh_removed(self):
        # 连漪点名的例子：开口前三个「哦」
        assert clean_speech_noise("哦哦哦我觉得反而不是")[0] == "我觉得反而不是"

    def test_noise_between_punct_removed(self):
        out, _ = clean_speech_noise("我也不知道，呃，反正就是这样。")
        assert out == "我也不知道，反正就是这样。"

    def test_guard_words_kept(self):
        # 实词不能被拆
        assert "哦豁" in clean_speech_noise("哦豁，这个不行了")[0]
        assert "呃逆" in clean_speech_noise("呃逆是一种症状")[0]
        assert "唉声" in clean_speech_noise("他唉声叹气的")[0]


class TestPositional:
    def test_isolated_ah_removed(self):
        out, _ = clean_speech_noise("那个时候啊，正可能你没有啊，可能我有点。")
        # 「啊」前后都是标点时删；跟在实词后的保留（避免误伤「好啊」）
        assert "那个时候，" in out

    def test_sentence_final_kept(self):
        # 「嘛/呢/吧」确定性层不动
        for s in ("该怎么办呢？", "走吧。", "本来就是嘛。"):
            assert clean_speech_noise(s)[0] == s

    def test_ah_after_verb_removed(self):
        # 「好啊」删成「好」：语气变硬但句意不变，书面稿里「啊」是噪音
        assert clean_speech_noise("好啊，那就这样")[0] == "好，那就这样"

    def test_exclamation_guard(self):
        # 「天啊」「妈呀」删掉语气字就不成词，必须守住
        assert clean_speech_noise("天啊，这也太贵了")[0] == "天啊，这也太贵了"
        assert clean_speech_noise("妈呀，吓死我了")[0] == "妈呀，吓死我了"

    def test_laughter_not_eaten(self):
        # 「哈哈哈」是笑声不是语气，不能被位置规则吞掉
        assert clean_speech_noise("哈哈哈，太逗了")[0] == "哈哈哈，太逗了"
        assert clean_speech_noise("哇，这个厉害")[0] == "哇，这个厉害"


class TestRedundancy:
    def test_stutter_single_char(self):
        assert clean_speech_noise("我我换句话说")[0] == "我换句话说"
        assert clean_speech_noise("就是就是这个问题")[0] == "就是这个问题"
        assert clean_speech_noise("因为因为如果你的产品很大")[0] == "因为如果你的产品很大"

    def test_stutter_extra_chars(self):
        # 「从」「给」这类虚词的 2 连也是口吃
        assert clean_speech_noise("从从左另外朋友")[0] == "从左另外朋友"

    def test_word_redup_three_times(self):
        assert clean_speech_noise("这个这个这个产品")[0] == "这个产品"

    def test_answer_run_collapsed(self):
        assert clean_speech_noise("对对对，是这样")[0] == "对，是这样"
        assert clean_speech_noise("好好好，我知道了")[0] == "好，我知道了"

    def test_answer_pair_kept(self):
        # 2 连不动：「好好」「对对」在正常语境里不是噪音
        assert clean_speech_noise("好好说")[0] == "好好说"
        assert clean_speech_noise("是对对吧？")[0] == "是对对吧？"

    def test_normal_reduplication_never_touched(self):
        for s in ("刚刚说的", "看看这个", "慢慢来", "常常这样", "偏偏是他", "明明知道"):
            assert clean_speech_noise(s)[0] == s

    def test_onomatopoeia_kept(self):
        assert clean_speech_noise("哈哈哈这个好好笑")[0] == "哈哈哈这个好好笑"


class TestBoundaries:
    def test_filler_only_line_dropped(self):
        assert clean_speech_noise("呃，嗯，对。")[0] == "对。"

    def test_empty_input(self):
        assert clean_speech_noise("") == ("", {})

    def test_idempotent(self):
        text = "哦哦哦我觉得反而不是啊，就是但是我反而是觉得就是所有做这个的，我我换句话说。"
        once, _ = clean_speech_noise(text)
        twice, stats = clean_speech_noise(once)
        assert once == twice
        assert sum(stats.values()) == 0

    def test_no_dirty_punct_left(self):
        out, _ = clean_speech_noise("我觉得啊，呃，这个，嗯，不错。")
        for bad in ("，，", "。，", "，。", "、。"):
            assert bad not in out


class TestTranscriptBlock:
    def test_turn_cleaned(self):
        block = "\n【徐文浩】哦哦哦我觉得反而不是啊。\n\n【任鑫】我我换句话说，嗯。\n"
        out, stats = clean_transcript_block(block)
        assert "哦哦哦" not in out
        assert "我我换句话说" not in out
        assert stats["pure_noise"] >= 2

    def test_emptied_turn_dropped(self):
        block = "\n【甲】呃，嗯。\n\n【乙】正常内容。\n"
        out, stats = clean_transcript_block(block)
        assert "【甲】" not in out
        assert "【乙】正常内容。" in out
        assert stats.get("dropped_turn") == 1


class TestCount:
    def test_clean_text_counts_zero(self):
        counts = count_speech_noise("我觉得这个产品不错。")
        assert sum(counts.values()) == 0

    def test_dirty_text_counts_up(self):
        counts = count_speech_noise("哦哦哦我我觉得呃这个产品不错")
        assert counts["pure_noise"] >= 2
        assert counts["stutter"] >= 1

    def test_count_matches_after_clean(self):
        text = "呃，我我觉得哦哦哦这个东西对对吧。"
        cleaned, _ = clean_speech_noise(text)
        assert sum(count_speech_noise(cleaned).values()) == 0
