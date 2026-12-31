"""An opening has an owner before any later social turn or retrieval decision."""
from itertools import product

from core.intent_echo import parse_intent


def test_a_number_is_optional_only_inside_a_complete_personal_or_reported_question():
    for intro, verb, count in product(("私にも", "わたしは", "僕たちも", "こちらとしては",
                                       "先生にも", "彼女も", "向こうは", "親戚としては"),
                                      ("確認し", "伺い", "尋ね", "確かめ", "聞き"), ("", "一つ", "あと一点")):
        statement = intro + count + verb + "たいことがあります。"
        link = parse_intent(statement).next_question
        assert link and link.personal == intro.startswith(("私", "わたし", "僕たち", "こちら")), statement
        assert not parse_intent("「" + statement + "」").next_question
        assert not parse_intent(statement + "取り下げて。").next_question


def test_no_count_does_not_remove_the_subject_or_finite_predicate():
    for part in ("確認したいことがあります。", "僕にも尋ねたいことが。", "彼の報告を聞きたい。",
                 "彼女にも質問かな？", "確認したいことがあるらしい。", "私も今日の天気が気になる。"):
        assert not parse_intent(part).next_question
