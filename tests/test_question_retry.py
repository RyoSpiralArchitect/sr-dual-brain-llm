"""A change in how a guest frames a question must not turn its repeat into permission."""
import json

import pytest

from core.intent_echo import parse_intent
from core.memory_answerability import AnswerabilityGate
from core.shared_memory import SharedMemory
from test_echo_turn_boundaries import ask, session
from test_intent_echo import A, JA, observe, sources
from test_memory_answerability import RecordingChecks
from test_question_handoff import OTHER, OWN
from test_question_ownership import A as EVENT
from test_question_ownership import J, X, Z


@pytest.mark.asyncio
@pytest.mark.parametrize("record,lead,first,bare", [
    (EVENT, OTHER, "Here it is: " + X, X),
    (J, "相手からも一つ。", "その質問です。" + Z, Z),
    (EVENT, OTHER, "Back to the earlier question: " + X, X),
    (J, "相手からも一つ。", "さっきの問いに戻ると、" + Z, Z),
    (EVENT, "", "She is reading this on my behalf. " + X, X),
    (J, "", "彼がこう聞いています。" + Z, Z),
    (JA, "", "彼女が質問しています。琥珀の風鈴はどんな音だった？", "琥珀の風鈴はどんな音だった？"),
    (JA, "", "先方の質問です。琥珀の風鈴を忘れました。もう一度教えてください。",
     "琥珀の風鈴を忘れました。もう一度教えてください。"),
    (A, OTHER, "Thanks! Continue this request. " + A, "Continue this request. " + A),
    (JA, "先方の質問です。", "ありがとう！この依頼を続けて。" + JA, "この依頼を続けて。" + JA),
])
async def test_guest_request_then_bare_repeat_never_prepares_or_delivers(record, lead, first, bare):
    f, (t,) = sources(record)
    checks = RecordingChecks()
    m = SharedMemory(answerability_gate=AnswerabilityGate(checks))
    m.store(t)
    c = session(f, m)
    for line in filter(None, [lead, first, bare, first, bare]):
        left, request = await ask(c, line)
        assert not request.get("memory_evidence") and t.answer not in left + json.dumps(request)
        assert not checks.requests
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)
    # A fresh explicit owner can still request the original.
    mine = OWN if record.isascii() else "私の質問です。"
    command = {A: "Continue the cedar compass.", JA: "琥珀の風鈴を続けて。", EVENT: X, J: Z}[record]
    _, right = await ask(c, mine + " " + command)
    assert right["memory_evidence"][0]["source_qid"] == t.qid


@pytest.mark.parametrize("lead,command,source", [
    ("Now, it's her turn.", "Could you continue the cedar compass?", A),
    ("Actually, my sister will take over.", "Could you continue the cedar compass?", A),
    ("Well, the tutor has the floor.", "Continue the cedar compass.", A),
    ("あと、姉が代わります。", "琥珀の風鈴を続けて。", JA),
    ("なお、次は姉の番です。", "琥珀の風鈴を続けて。", JA),
    ("さて、同僚に電話を代わります。", "琥珀の風鈴を続けて。", JA),
])
@pytest.mark.parametrize("inline", [False, True])
def test_discourse_marker_cannot_hide_a_complete_guest_handover(lead, command, source, inline):
    f, (t,) = sources(source)
    parts = [lead + " " + command] if inline else [lead, command]
    for line in [*parts, command, command]:
        assert not observe(f, line).emergent_ideas
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)


@pytest.mark.parametrize("text", [
    "Actually, the robots will take over the mill.",
    "Now, my sister took over the farm.",
    "Well, the tutor has the floor plans.",
    "なお、監督が交代した。", "あと、猫がかわいい。", "さて、こちらが担当した。",
])
def test_discourse_marker_alone_cannot_decide_the_speaker(text):
    assert not parse_intent(text).next_question


@pytest.mark.parametrize("record,question,own,guest", [
    (A, "Why does the cedar compass point east?", "I have a question.", "She has a question."),
    (JA, "あの琥珀の風鈴はどんな音だった？", "私からも一点。", "姉からも一点。"),
    (J, Z, "俺からの質問です。", "俺の姉からの質問です。"),
    (J, Z, "自分からも一点。", "先方からも一点。"),
    (J, Z, "当方の質問です。", "先方の質問です。"),
])
def test_direct_wh_questions_retain_their_ordinary_route_without_authorizing_a_guest(record, question, own, guest):
    f, (t,) = sources(record)
    assert [i.seed_id for i in observe(f.fork(), question).emergent_ideas] == [t.seed_id]
    for intro, mine in [(own, True), (guest, False)]:
        for path in ([intro, question], [intro + " " + question]):
            branch = f.fork()
            for line in path[:-1]:
                assert not observe(branch, line).emergent_ideas
            assert [i.seed_id for i in observe(branch, path[-1]).emergent_ideas] == [t.seed_id] * mine
            assert not observe(branch, question).emergent_ideas


@pytest.mark.parametrize("text", [
    "Why did she ask about the cedar compass?", "What did her message say about the cedar compass?",
    "Why the cedar compass? Actually, forget it.", "Why the cedar compass? The cedar compass?",
    "Where is the cedar compass, she asked?", "Which one of these, the cedar compass?",
    "彼女は琥珀の風鈴をなぜ探したの？", "先方は琥珀の風鈴をどうしたの？",
])
def test_ordinary_fallback_never_licenses_a_report_or_an_unsplit_mixed_turn(text):
    f, _ = sources(A if text.isascii() else JA)
    observe(f, OWN if text.isascii() else "私からも一点。")
    assert not observe(f, text).emergent_ideas


@pytest.mark.parametrize("ref,personal,guest,question,record", [
    ("One more question from earlier.", OWN, OTHER, X, EVENT),
    ("A question from yesterday.", OWN, OTHER, X, EVENT),
    ("先程の質問です。", "私の質問です。", "先方の質問です。", Z, J),
    ("前回の質問です。", "私の質問です。", "先方の質問です。", Z, J),
])
def test_a_time_reference_can_age_an_existing_owner_but_never_install_one(ref, personal, guest, question, record):
    assert parse_intent(ref).next_question is None
    for lead, mine in ((personal, True), (guest, False)):
        f, (t,) = sources(record)
        for q in (lead, ref):
            assert not observe(f, q).emergent_ideas
        assert f._question_link.personal is mine and f._question_link.gap == 1
        assert [i.seed_id for i in observe(f, question).emergent_ideas] == [t.seed_id] * mine
        assert not observe(f, question).emergent_ideas


@pytest.mark.parametrize("first,second", [
    ("琥珀の風鈴を飾って。", "真鍮のランプを磨いて。"),
    ("新しい案を考えて。", "別の絵を描いて。"),
])
def test_genuine_requests_spend_a_stale_guest_veto_even_without_a_question_mark(first, second):
    link = parse_intent("先方の質問です。").next_question
    for _ in range(16):
        link = parse_intent("ありがとう！", previous=link).next_question
    assert link and link.personal is None
    for line in (first, first):
        result = parse_intent(line, previous=link)
        assert result.blocked
        link = result.next_question
        assert link and link.repeat is not None
    assert not parse_intent(second, previous=link).blocked


@pytest.mark.parametrize("record,guest,question,reference,social", [
    (EVENT, OTHER, X, "Back to the earlier question.", "Thanks!"),
    (EVENT, OTHER, X, "One more question from earlier.", "Just a moment."),
    (J, "先方の質問です。", Z, "さっきの問いに戻ると。", "ありがとう！"),
    (J, "姉の質問です。", Z, "前回の質問です。", "おはよう！"),
])
@pytest.mark.parametrize("gap", [1, 4, 13])
def test_separate_pauses_cannot_erase_a_guest_repeat(record, guest, question, reference, social, gap):
    for delay in ([social] * gap, [reference] * gap, [social, reference, social]):
        f, (t,) = sources(record)
        f._seed_cache[0].intensity = 0.6
        for line in [guest, question, *delay, question, question]:
            assert not observe(f, line).emergent_ideas
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)
        assert f._question_link.repeat is not None and not f._question_link.permits_reference
        changed = f.fork()
        assert not observe(changed, "Are comets bright?").emergent_ideas
        assert observe(changed, question).emergent_ideas[0].seed_id == t.seed_id
        own = OWN if record.isascii() else "私の質問です。"
        assert observe(f, own + " " + question).emergent_ideas[0].seed_id == t.seed_id


@pytest.mark.parametrize("record,guest,question,tail", [
    (EVENT, OTHER, X, ". Thanks!"),
    (EVENT, OTHER, X, "! Good morning."),
    (J, "先方の質問です。", Z, "。ありがとう！"),
    (J, "先方の質問です。", Z, "！おはよう。"),
])
@pytest.mark.parametrize("inline", [False, True])
def test_polite_closing_cannot_erase_the_request(record, guest, question, tail, inline):
    f, (t,) = sources(record)
    f._seed_cache[0].intensity = 0.6
    request = question[:-1] + tail
    intro = [guest + " " + request] if inline else [guest, request]
    for line in [*intro, question, question]:
        assert not observe(f, line).emergent_ideas
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)
    own = OWN if record.isascii() else "私の質問です。"
    assert observe(f, own + " " + question).emergent_ideas[0].seed_id == t.seed_id


@pytest.mark.parametrize("record,guest,question,aside", [
    (EVENT, OTHER, X, "Just a second, please."),
    (EVENT, OTHER, X, "One moment, please."),
    (EVENT, OTHER, X, "Give me a minute, please!"),
    (EVENT, OTHER, X, "Lovely weather, isn’t it?"),
    (EVENT, OTHER, X, "It's warm today, isn't it?"),
    (EVENT, OTHER, X, "Wait a sec, please."),
    (EVENT, OTHER, X, "How are you? One minute, please."),
    (J, "先方の質問です。", Z, "あ、ありがとう！"),
    (J, "先方の質問です。", Z, "調子はどう？ありがとう！"),
    (J, "姉の質問です。", Z, "おはよう！少々お待ちください。"),
])
def test_one_complete_social_turn_cannot_spend_a_guest_handoff(record, guest, question, aside):
    owner = parse_intent(guest).next_question
    assert owner and owner.personal is False and owner.repeat is None
    age = parse_intent(aside, previous=owner)
    assert age.blocked and age.next_question == owner.paused(social=True)
    f, (t,) = sources(record)
    f._seed_cache[0].intensity = 0.6
    for line in (guest, "Thanks!", aside, question, question):
        assert not observe(f, line).emergent_ideas
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)
    # A request with the same social prefix must still spend the handoff.
    hit = parse_intent(aside + " " + question, previous=owner)
    assert hit.blocked and hit.next_question and hit.next_question.repeat is not None
    assert parse_intent(question, previous=hit.next_question).blocked
    assert not parse_intent("Do ships float?", previous=hit.next_question).blocked


@pytest.mark.parametrize("record,guest,question,aside", [
    (EVENT, OTHER, X, "Thanks a bunch!"),
    (EVENT, OTHER, X, "Thanks, one second, please."),
    (EVENT, OTHER, X, "Hi, lovely weather, isn't it?"),
    (EVENT, OTHER, X, "Hi, thanks, one moment, please."),
    (EVENT, OTHER, X, "What a lovely morning, isn't it, thanks!"),
    (EVENT, OTHER, X, "Thanks a bunch, give me a minute, please."),
    (J, "先方の質問です。", Z, "いいね、あ、ありがとう！"),
    (J, "先方の質問です。", Z, "おはよう、あ、ありがとう、いい天気ですね。"),
])
def test_complete_social_acts_can_contain_internal_commas(record, guest, question, aside):
    owner = parse_intent(guest).next_question
    assert parse_intent(aside, previous=owner).next_question == owner.paused(social=True)
    for spent in (False, True):
        f, (t,) = sources(record)
        f._seed_cache[0].intensity = 0.6
        for line in (guest, *([question] if spent else []), aside, question, question):
            assert not observe(f, line).emergent_ideas
        assert any(seed.seed_id == t.seed_id for seed in f._seed_cache)
        assert not observe(f, "Where does it rain?").emergent_ideas
        assert observe(f, question).emergent_ideas[0].seed_id == t.seed_id
    mixed = parse_intent(aside + " " + question, previous=owner)
    assert mixed.blocked and mixed.next_question and mixed.next_question.repeat is not None


@pytest.mark.parametrize("record,guest,question,aside", [
    (EVENT, OTHER, X, "My cat jumped on the keyboard."),
    (J, "先方の質問です。", Z, "家の前でバスが止まったよ。"),
])
def test_a_neutral_observation_does_not_turn_a_guest_repeat_into_permission(record, guest, question, aside):
    f, (t,) = sources(record)
    f._seed_cache[0].intensity = 0.6
    for line in [guest, question, aside, "Thanks.", question]:
        assert not observe(f, line).emergent_ideas
    assert f._question_link.repeat is not None and not f._question_link.permits_reference
    assert not observe(f, "Please describe an eclipse.").emergent_ideas
    assert observe(f, question).emergent_ideas[0].seed_id == t.seed_id


def test_allowing_internal_commas_never_drops_unknown_acts_or_expands_the_act_limit():
    from core.prefrontal_cortex import PrefrontalCortex

    for valid in ("Thanks, one moment, please", "Hey, nice day, isn't it", "いいね、あ、ありがとう"):
        assert PrefrontalCortex.is_social_pause(valid)
        for part in ("forget it", "please summarize", "her question", "続けて", "取り消して", "別の依頼"):
            assert not PrefrontalCortex.is_social_pause(part + ", " + valid)
            assert not PrefrontalCortex.is_social_pause(valid + "、" + part)
    for too_many in ("Hi, thanks, one moment, please. Hello!", "Thanks. Hello, cheers, one minute, please.",
                     "おはよう、いいね、あ、ありがとう、こんばんは。", "Hi,,one minute, please."):
        assert not PrefrontalCortex.is_social_pause(too_many)


@pytest.mark.parametrize("aside", [
    "ありがとね。", "あ、ありがとね！", "おはよう！あ、ありがとね。", "どうもありがとです。",
    "いいね、ありがと〜ね。", "はい、ありがとーね！", "ありがと、こんばんは。",
])
def test_shortened_thanks_preserve_owner_without_hiding_a_request(aside):
    other = "先方の質問です。"
    mine = "私の質問です。"
    for intro in (other, mine):
        link = parse_intent(intro).next_question
        assert parse_intent(aside, previous=link).next_question == link.paused(social=True)
    f, (t,) = sources(J)
    f._seed_cache[0].intensity = 0.6
    for line in (other, Z, aside, Z):
        assert not observe(f, line).emergent_ideas
    assert observe(f, mine + Z).emergent_ideas[0].seed_id == t.seed_id
    owner = parse_intent(other).next_question
    actual = parse_intent(aside + Z, previous=owner)
    assert actual.blocked and actual.next_question and actual.next_question.repeat is not None
    assert parse_intent(Z, previous=actual.next_question).blocked
    assert not parse_intent("駅の位置を教えてください。", previous=actual.next_question).blocked
