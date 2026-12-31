"""Bind a complete unquoted question to its introductory clause.

Input is normalized, with balanced reports already replaced by a single
NUL. Only an entire, bounded frame can introduce a question. Pronouns in
an event or its report cannot vote on the owner of the surrounding turn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal

from .hippocampal_roles import relation

Owner = Literal["self", "other", "dependent"]


@dataclass(frozen=True)
class QuestionFrame:
    owner: Owner
    language: str
    event: str | None = field(default=None, repr=False)
    opens: bool = False


_EN_REPORT = re.compile(
    r"(?:she|he|they|(?:the|that) (?:note|message|record|letter|log|report)) "
    r"(?:asks?|asked|says?|said|reads?|wrote|writes?|states?|stated)[:,]?\s*\0[.]?"
)
_JA_REPORT = re.compile(
    r"(?:(?:彼女|彼|先方|相手)(?:は|が)|(?:記録|メモ|議事録|手紙|資料)(?:には?|は))"
    r"\s*\0\s*と(?:ある|あります|書いてある|書いてあります|書いた|聞いた|尋ねた|言った|質問した)[。.]"
)

# A subject, possessor or prepositional object can own the question. Keep
# each template in one voice throughout (no "her ... I ..." by majority).
_POINT = r"(?:(?:just |only )?(?:one|a|another)(?: more| other| small| last| further)? (?:question|thing|point))"
_WANT = r"(?: wants? to| would like to|'d like to| needs? to) (?:ask|know|check|confirm|clarify|find out|understand)"
_CURIOUS = r"(?:'m|'s|'re| am| is| are) (?:wondering|curious about)"


def _english(subject, possessor, obj):
    return re.compile(
        rf"{possessor} (?:own )?question(?: (?:is|now is))?|"
        rf"{subject}{_WANT}|"
        rf"(?:(?:here is|here's) )?what {subject}(?:{_WANT}|{_CURIOUS})(?: is (?:this|the following))?|"
        rf"{_POINT} from (?:{obj}|{possessor} (?:end|side))|"
        rf"(?:from {possessor} (?:end|side)|as for {obj}|for {obj}),? {_POINT}|"
        rf"(?:there(?:'s| is)|{subject} (?:have|has)) {_POINT} (?:that )?{subject}{_WANT}|"
        rf"{subject}(?: have| has|'ve got|'s got) {_POINT}(?: to (?:ask|check|clarify))?|"
        rf"{_POINT} (?:that )?(?:has been|is|'s) on {possessor} mind|"
        rf"let {obj} (?:ask|check|clarify) {_POINT}|"
        rf"(?:now )?(?:it(?:'s| is) )?{possessor} turn(?: to ask)?|"
        rf"{subject}{_CURIOUS} {_POINT}|"
        rf"(?:that|this|which) leaves {obj} with {_POINT}|"
        rf"{_POINT} (?:still )?(?:puzzles|troubles|bothers) {obj}"
    )


_COUNT = r"(?:あと|もう)?(?:一[つ点件]|ひとつ|1[つ点件])(?:だけ)?"
_DETAIL = r"(?:ここ|これ|こちら|次の(?:点|こと|質問)|この(?:点|こと)|以下)(?:です|だ)?"


def _japanese(person):
    return re.compile(
        rf"{person}(?:の質問(?:です|は)|が(?:聞きたい|知りたい|尋ねたい|気にな(?:る|っている))のは(?:{_DETAIL})?)|"
        rf"{person}(?:の(?:方|ほう))?から(?:も|は)?[、,]?{_COUNT}"
        r"(?:(?:伺い|お聞きし|聞き|尋ね|確認し)たい(?:です|のですが|のです)?|"
        r"(?:質問|確認)(?:があります|です))?|"
        rf"{_COUNT}[、,]?{person}(?:の(?:方|ほう))?から(?:です)?|"
        rf"(?:今度は|次は)?{person}の番(?:です|だ)?|"
        rf"{person}(?:としては|にも|は|も){_COUNT}(?:確認し|伺い|聞き|尋ね|確かめ)たいことが(?:あります|ある)|"
        rf"{person}(?:にも|からも?)(?:{_COUNT})?(?:質問|疑問|確認事項)が(?:あります|ある)"
    )


_EN_SELF = _english(r"(?:i|we)", r"(?:my|our)", r"(?:me|us)")
_NAMED = r"(?:(?:the|my|our|your) [a-z-]{2,28}|[a-z-]{3,28})"
_EN_OTHER = _english(rf"(?:he|she|they|you|{_NAMED})", rf"(?:his|her|their|your|{_NAMED}'s)",
                     rf"(?:him|her|them|you|{_NAMED})")
_JA_SELF = _japanese(r"(?:私|僕|わたし|こちら|私たち|僕たち|我々)")
_JA_OTHER = _japanese(r"(?:彼女?|先方|あの人|向こう|そちら|あちら|(?:私の)?[一-鿿々]{2,12}(?:さん)?)")
_EN_BRIDGE = re.compile(r"(?:here it is|here(?:'s| is) the (?:question|point)|it(?:'s| is) this|this is it)")
_JA_BRIDGE = re.compile(r"(?:内容は(?:こちら|これ)(?:です)?|それは(?:ですね)?|その質問(?:です)?|こういうことです)")
_EN_QUESTION = re.compile(r"(.+[.,:])\s*([a-z][a-z -]{0,159})\?")
_JA_QUESTION = re.compile(r"(.+[。:、,.])\s*([ぁ-ん一-鿿々ァ-ヺー]{1,64})\?")
# Weak attribution can veto an unbound question, never license an answer.
# Otherwise one lexical match could win simply because no rival is stored.
_RELAY = re.compile(
    r"\b(?:asks?|asked|asking|wonders?|wondering|questions?|says?|said|writes?|wrote|"
    r"reading|on (?:someone's |[a-z]+ )?behalf|(?:his|her|their) (?:turn|side|end))\b|"
    r"伝言|代読|尋ね|聞いて|質問|疑問|知りた|聞きた|確認した|気にな|代わりに|とのこと"
)
_OTHER = re.compile(
    r"\b(?:she|her|hers|he|his|him|they|them|their|someone|somebody|on behalf of|"
    r"(?:my|our|the|your) [a-z-]+ (?:asks?|asked|is|was|wants?|has|would))\b|"
    r"彼女?|先方|あの人|相手|向こう|そちら|あちら|代読|伝言|(?:からの|の)(?:質問|疑問)|そうです|とのこと"
)
_INQUIRY = re.compile(r"\b(?:asks?|asking|wonders?|wondering|questions?)\b|疑問|質問|代読|知りた|聞きた|確認した|気にな")


def _outside(text: str, report: re.Pattern) -> str | None:
    if "\0" not in text:
        return text
    match = report.search(text)
    if not match or (match.start() and match.end() != len(text)):
        return None
    return (text[:match.start()] or text[match.end():]).strip()


def _event(text: str) -> str | None:
    frame = relation(text)
    return text if frame and frame.actor else None


def question_frame(masked: str) -> QuestionFrame | None:
    """Distinguish a lead, a lead plus a question, and a dependent question."""
    text = re.sub(r"\s+", " ", masked).strip()
    if not text or len(text) > 512 or text.count("\0") > 1:
        return None
    for lang, report, shape, personal, third, dependent in (
        ("en", _EN_REPORT, _EN_QUESTION, _EN_SELF, _EN_OTHER, _EN_BRIDGE),
        ("ja", _JA_REPORT, _JA_QUESTION, _JA_SELF, _JA_OTHER, _JA_BRIDGE),
    ):
        outside = _outside(text, report)
        if not outside:
            continue
        match = shape.fullmatch(outside)
        intro = match[1] if match else outside
        lead = intro[:-1].strip() if intro[-1] in "。.:、," else intro
        if lead.isascii() != (lang == "en"):
            continue
        if lang == "ja":
            lead = re.sub(r"^(?:では|それでは)[、,]?", "", lead, count=1)
        if personal.fullmatch(lead):
            owner = "self"
        elif third.fullmatch(lead):
            owner = "other"
        elif dependent.fullmatch(lead):
            owner = "dependent"
        elif _RELAY.search(lead) and (match or intro[-1] == ":" or _OTHER.search(lead) and _INQUIRY.search(lead)):
            owner = "other"
        else:
            continue
        event = _event(match[2]) if match else None
        # A report after the lead interrupts its handoff to the next turn.
        opens = not match and "?" not in lead and owner != "dependent" and text.endswith(outside)
        return QuestionFrame(owner, lang, event, opens=opens)
    return None


@dataclass(frozen=True)
class QuestionLink:
    """One adjacent handoff. A repeated refusal can only veto an identical input."""
    language: str
    personal: bool
    repeat: int | None = field(default=None, repr=False)


@dataclass(frozen=True)
class QuestionDecision:
    # No event means withhold. No next link means close this handoff.
    event: str | None = field(default=None, repr=False)
    next_turn: QuestionLink | None = None


def resolve_question(masked: str, previous: QuestionLink | None) -> QuestionDecision | None:
    """Resolve the current clause first. None leaves normal intent handling intact."""
    frame = question_frame(masked)
    text = " ".join(masked.split())
    if frame is not None:
        if frame.opens:
            return QuestionDecision(next_turn=QuestionLink(frame.language, frame.owner == "self"))
        if frame.owner == "self":
            return QuestionDecision(frame.event)
        if (frame.owner == "dependent" and previous and previous.personal
                and previous.language == frame.language and "\0" not in text):
            return QuestionDecision(frame.event)
        return QuestionDecision()

    if previous is None or "\0" in text:
        return None
    if not previous.personal:
        # Keep no question text or event slots. This process-local equality
        # key is negative-only and expires on the first different utterance.
        key = hash(re.sub(r"\s+", "", text.rstrip(".。?!")))
        if previous.repeat is not None and previous.repeat != key:
            return None
        return QuestionDecision(next_turn=QuestionLink(previous.language, False, key))
    if text.endswith("?"):
        body = text[:-1].strip()
        language = "en" if body.isascii() else "ja"
        if previous.language == language:
            return QuestionDecision(_event(body))
        return QuestionDecision()
    return None
