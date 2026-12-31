"""An utterance can mention a decision and make a different one."""
import pytest

from core.intent_echo import parse_intent
from test_intent_echo import sources, observe


@pytest.mark.parametrize("record,report,keep,stop", [
    ("Sketch a glass lobster on the pier.", 'The note reads “Drop the glass lobster.”',
     "I'd like to stick with the glass lobster.", "Please drop the glass lobster."),
    ("A wool pennant hangs outside.", 'The memo says "Cancel the wool pennant!"',
     "I’d like to resume the wool pennant.", "I want to cancel the wool pennant."),
    ("There is a silk engine at the fair.", "The card reads ‘He said “drop the silk engine.”’",
     "My instruction: keep the silk engine.", "My instruction: withdraw the silk engine."),
    ("紅葉の砂絵を川岸に展示して。", "余白に『紅葉の砂絵は撤回』とあるけど、",
     "実際は紅葉の砂絵を続けよう。", "実際は紅葉の砂絵をやめて。"),
    ("琉璃の陶器を運んで。", "資料は「『琉璃の陶器を中止』との伝言」と記している。",
     "私は琉璃の陶器を再開したい。", "私は琉璃の陶器を中止したい。"),
])
def test_report_is_inert_even_if_it_supplies_the_full_stop(record, report, keep, stop):
    field, records = sources(record)
    for query in (report + " " + keep, keep + " " + report):
        assert parse_intent(query).disposition == "continue"
        assert [x.seed_id for x in observe(field.fork(), query).emergent_ideas] == [records[0].seed_id]
    for query in (report, report + " " + stop, stop + " " + report):
        assert parse_intent(query).blocked
        assert not observe(field.fork(), query).emergent_ideas


@pytest.mark.parametrize("question", [
    "He said “keep the mint sundial”.",
    "The archivist asked me to keep “the mint sundial”.",
    "The card reads «resume the mint sundial».",
    "The manual says: Continue “the mint sundial”.",
    "「ミントの日時計」を続けた人を取材して。",
    "“Keep the mint sundial.”",
    'The memo says "drop the mint sundial." Maybe keep the mint sundial.',
    "It reads “Keep the mint sundial.” Cancel the mint sundial.",
    "'Keep the mint sundial.' Please do not continue the mint sundial.",
    "Please continue “cancel the mint sundial”. The mint sundial is green.",
    "Translate ‘Cancel it.’ Keep the mint sundial.",
    "“Drop the mint sundial.” Continue the mint sundial. Cancel the mint sundial.",
    "“Drop the mint sundial. Keep the mint sundial.",
    "「ミントの日時計は撤回』実際はミントの日時計を継続。",
    "『ミントの日時計を再開』とだけ書いてある。",
    "「ミントの日時計を再開」でも私はミントの日時計を中止。",
    "「ミントの日時計を再開」その後ミントの日時計を続けるか迷っている。",
    "「ミントの日時計は中止」実際はミントの日時計を続けないで。",
])
def test_quoting_an_action_does_not_authorize_it(question):
    assert parse_intent(question).blocked
    field, _ = sources("The mint sundial is green.", "ミントの日時計を飾る。")
    assert not observe(field, question).emergent_ideas


@pytest.mark.parametrize("query,expected", [
    ('The file says “Drop it.” Resume “the copper pin”.', "the copper pin"),
    ("The file says ‘Cancel it.’ I would like to resume the brass rail.", "the brass rail"),
    ("The file says 'Keep it.' But I'd like to continue the brass rail.", "the brass rail"),
    ("記録には「中止」とある。私の指示は『銅の留め針』を再開。", "銅の留め針"),
])
def test_label_quoted_as_an_object_remains_a_target(query, expected):
    intent = parse_intent(query)
    assert intent.disposition == "continue" and intent.named and intent.content == expected
    assert expected not in str(intent.summary())
