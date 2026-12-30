"""Identify the speaker and the scope of a cue before touching the episode."""
import pytest

from core.intent_echo import parse_intent
from test_cue_dynamics import ask
from test_intent_echo import sources


@pytest.mark.parametrize("line", [
    "I think the glass lantern could wait a bit.",
    "I'd rather we left the glass lantern for later.",
    "We've spent enough time on the glass lantern.",
    "The glass lantern can come off the agenda.",
    "The glass lantern is off the table for now.",
    "We can leave the glass lantern until next spring.",
    "Put the glass lantern on ice.",
    "Let's draw a line under the glass lantern.",
    "No need to discuss the glass lantern today.",
    "I'd like the glass lantern left alone for the day.",
    "硝子の標本の件はもう十分かな。", "硝子の標本は別の機会に改めましょう。",
    "硝子の標本はここで一区切りにしよう。", "硝子の標本の話は当面しなくていいです。",
])
def test_discussion_act_has_one_governed_object(line):
    parsed = parse_intent(line)
    assert parsed.disposition == "withdraw"
    assert parsed.excluded == (("硝子の標本",) if "標本" in line else ("the glass lantern",))


@pytest.mark.parametrize("report", [
    "I heard him say to close the glass lantern.",
    "They decided to leave the glass lantern until next spring.",
    "The host wrote that I'd rather we left the glass lantern for later.",
    "The manager said the glass lantern could wait a little.",
    "She had no further use for the glass lantern.",
    "上司によると硝子の標本はここらで十分だそうです。",
    "彼の希望では硝子の標本はまた後日だそうだ。",
    "まだ硝子の標本を扱うとは言っていません。",
])
def test_an_attribution_can_age_a_clue_but_never_supply_its_own_vote(report):
    result = parse_intent(report)
    assert result.reported_only and result.blocked
    assert parse_intent(report + " Resume the glass lantern.").content == "the glass lantern"
    f, _ = sources("A glass lantern hangs from a branch.")
    assert ask(f, "Where is the glass?")[1]["level"] == 4
    assert not ask(f.fork(), "We are all done with the glass lantern.")[0]
    hit, state = ask(f, report)
    assert not hit and state["level"] == 3
    assert ask(f, "Is the lantern lit?")[0]


@pytest.mark.parametrize("text", [
    "We've spent enough time indoors to see the glass lantern.",
    "Have we spent enough time on the glass lantern?",
    "Can the glass lantern come off the shelf?",
    "Does the glass lantern have enough fuel?",
    "We have enough time for the glass lantern.",
    "I would like the glass lantern left on a shelf.",
    "硝子の標本はもう十分に冷えました。", "硝子の標本はここで十分に冷やします。",
    "硝子の標本は別の機会にも使えますか？", "硝子の標本は明日以降も公開します。",
    "硝子の標本の貸出手続きは長い？",
])
def test_shared_words_in_a_fact_or_open_question_are_not_a_verdict(text):
    assert parse_intent(text).disposition == "neutral"


@pytest.mark.parametrize("text,subject", [
    ("Please continue the glass lantern for a few minutes.", "the glass lantern"),
    ("Resume the glass lantern from our last call.", "the glass lantern"),
    ("Revisit the glass lantern from Friday.", "the glass lantern"),
    ("Stick with the glass lantern this afternoon.", "the glass lantern"),
    ("Resume “The Letter from Friday”.", "the letter from friday"),
    ("Keep “The Letter This Evening”.", "the letter this evening"),
    ("They voted to stop. Personally, I'd like to continue the glass lantern.", "the glass lantern"),
    ("明日からは硝子の標本を続けよう。", "硝子の標本"),
    ("週が明けたら硝子の標本を進めて。", "硝子の標本"),
    ("「来月も花火」を進めよう。", "来月も花火"),
    ("硝子の標本は今夜も続行でお願い。", "硝子の標本"),
    ("硝子の標本の貸出手続きを続けて。", "硝子の標本の貸出手続き"),
])
def test_only_modifiers_of_the_action_are_outside_the_name(text, subject):
    parsed = parse_intent(text)
    assert parsed.disposition == "continue" and parsed.content == subject


@pytest.mark.parametrize("line,disposition", [
    ("Is there a tram stop near the harbor?", "neutral"),
    ("How far is the shuttle stop?", "neutral"),
    ("Where is the project stop?", "ambiguous"),
    ("Stop the shuttle.", "withdraw"),
    ("Stop the shuttle. Is there a tram stop?", "ambiguous"),
])
def test_location_and_command_are_distinct(line, disposition):
    assert parse_intent(line).disposition == disposition


def test_a_show_can_complete_an_independent_clue_but_a_verb_cannot():
    from core.associative_echo import _terms

    f, _ = sources("The museum offers a magic show.")
    assert not ask(f, "Does magic exist?")[0]
    assert not ask(f.fork(), "Show me the ingredients.")[0]
    assert ask(f, "When is the show?")[0]
    for q in ("show me the magic", "does the meter show", "can a meter show volts"):
        assert "show" not in _terms(q)


def test_another_object_at_the_shared_location_can_only_age_the_cue():
    f, _ = sources("公民館で講師が教材の原稿を配ります。", "公民館では子供が歌います。")
    for question in ("講師は忙しい？", "風は強い？", "薬は苦い？", "教材は重い？"):
        assert not ask(f, question)[0]
    assert f.cue_activity()["level"] == 6
    for q in ("公民館？", "公民館の庭？", "公民館で傘は？"):
        assert ask(f.fork(), q)[1]["level"] == 0
    for q in ("公民館の庭に何が咲く？", "公民館で傘は借りられる？"):
        branch = f.fork()
        hit, step = ask(branch, q)
        assert not hit and step["level"] == 5
        assert ask(branch, "原稿は何枚？")[0]
