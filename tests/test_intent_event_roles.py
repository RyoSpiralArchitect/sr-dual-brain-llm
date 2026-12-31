"""Separate a fact about somebody else from a recall instruction."""
import pytest

from core.intent_echo import parse_intent
from scripts import benchmark_unconscious_intent_echo as study
from test_cue_dynamics import ask
from test_intent_echo import sources


@pytest.mark.parametrize("line", [
    "講堂の生徒は発表を控えています。", "商店街は催事の企画を進めます。", "研究所の職員が準備を進めていた。",
    "村の青年は出発を控えていた。", "鉄道の職員は会見を控えております。", "庭の職人は工事を進めておりました。",
])
def test_event_descriptions_can_be_sources_but_cannot_direct_recall(line):
    intent = parse_intent(line)
    assert intent.source_only and intent.disposition == "neutral"
    f, rows = sources(line)
    assert not ask(f, line)[0]
    assert f.plan_intent("講堂の生徒は発表を控えています。").selected is None
    assert rows[0].question == line


@pytest.mark.asyncio
async def test_an_actor_report_does_not_consume_or_reinforce_a_previous_qa():
    with study.forbid_provider_network() as guard:
        f, traces, _ = study.setup("intent", dict(id="zz1", target="講堂の生徒は発表を控えています。"),
                                   True, ["野原に何がある？"], native=True)
        b = study.Branch(f.fork(), traces)
        assert not (await b.ask("講堂は広い？"))["delivered"]
        assert not (await b.ask("講堂の生徒は発表を控えています。"))["delivered"]
        assert b.controller.unconscious_field.cue_activity()["level"] == 3
        assert (await b.ask("生徒は何人？"))["delivered"] == ["target"]
    assert guard.blocked_requests == 0


@pytest.mark.parametrize("line,expected", [
    ("講堂の生徒は発表を控えてください。", "withdraw"),
    ("私は催事の企画を進めます。", "continue"),
    ("私の職員は準備を進めております。", "continue"),
    ("俺の同僚は会見を控えております。", "withdraw"),
    ("鉄道の職員は会見を控えていただけますか？", "withdraw"),
    ("次回は企画の検討を控えている。", "withdraw"),
    ("商店街は催事の企画を進めよう。", "continue"),
    ("私たちの会は催事の企画を進めます。", "continue"),
    ("商店街は催事の企画を進めます。やめて。", "withdraw"),
    ("『商店街は催事の企画を進めます』と聞いた。", "ambiguous"),
    ("翻訳してくれる？", "ambiguous"),
    ("翻訳家が依頼した内容を翻訳してください。", "ambiguous"),
    ("翻訳者を紹介するかどうかは未定。", "ambiguous"),
    ("注文を翻訳しますか？", "ambiguous"),
    ("翻訳を注文してください。", "ambiguous"),
    ("翻訳をお願いします。", "ambiguous"),
    ("翻訳を注文するかどうかは未定。", "ambiguous"),
    ("Should we dock wages?", "neutral"),
    ("Should we stop working?", "ambiguous"),
    ("Should we resume the task?", "ambiguous"),
    ("Should we change plans?", "ambiguous"),
    ("Should I select this?", "ambiguous"),
    ("Can a clock stop?", "neutral"),
    ("Can the project stop?", "ambiguous"),
    ("Stop the clock.", "withdraw"),
    ("筆者は出版社に翻訳を任せます。", "neutral"),
    ("翻訳を注文しますか？", "neutral"),
    ("翻訳家が作家を取材する？", "neutral"),
    ("翻訳者を編集者が推薦できますか？", "neutral"),
])
def test_guards_still_apply_to_speakers_quotations_and_ambiguous_decisions(line, expected):
    intent = parse_intent(line)
    assert not intent.source_only and intent.disposition == expected
