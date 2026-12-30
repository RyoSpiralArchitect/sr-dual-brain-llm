"""Local word use in an episode's question. Nothing here scores or stores a QA."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from .hippocampal_lexicon import content_tokens


@dataclass(frozen=True)
class WordUse:
    """One occurrence and, where explicit, the noun it is bound to."""
    slot: str
    partner: str | None = field(default=None, repr=False)

    @property
    def predicative(self) -> bool:
        return self.slot in {"predicate", "attribute", "action", "agent_question"}


# Match the entire small clause. Marking one token lets the same patterns
# describe a stored question and a new one without learning topic names.
_EN = re.compile(r"[a-z]+(?:[- ][a-z]+){0,15}")
_COORD = re.compile(r"\b(?:or|and|nor|but|then|while|whereas|versus|vs|either|both|also|plus|except|unless|without|"
                    r"although|because|instead|including|before|after|alongside)\b")
_DET = r"(?:an?|the|this|that|my|our|your|its|these|those)"
_AUX = r"(?:can|could|will|would|should|may|might|do|does|did)"
_BE = r"(?:is|are|was|were)"
_PREAMBLE = r"(?:(?:when|where|why|(?:who|what)(?: else)?|which way|how(?: [a-z]+)?) )?"
_N = r"[a-z]+(?:-[a-z]+)?"
_NP = rf"(?:{_DET} )?({_N})"
_START = rf"{_PREAMBLE}{_AUX} "
_PERSON = r"(?:i|we|you|he|she|it|they)"
_UNNAMED = re.compile(r"(?:any|some|no|every)(?:one|body|thing)|others?|each|either|neither|none|one")
_PARTICIPLE = r"[a-z]{3,}(?:ing|ed)"
# Strip a bounded adjunct only if the marked word is outside it. A second
# occurrence, even inside a qualifier, is checked on the original text.
_LEAD = re.compile(rf"^(?:in|on|at|during) (?:{_DET} )?{_N} (?={_AUX} )")
_TIME = re.compile(r" (?:after|before) (?:dawn|sunrise|sunset|dusk|noon|midnight|lunch|dinner)$")


def _english(text: str) -> WordUse | None:
    # Which noun performs the action? An unbound pronoun gives no referent.
    if m := re.fullmatch(rf"{_START}{_DET} ({_N}) be @", text):
        return WordUse("attribute", m[1])
    if m := re.fullmatch(rf"{_START}{_DET} ({_N}) {_PERSON} [a-z]+ed @(?: .+)?", text):
        return WordUse("predicate", m[1])
    # A bare object in "can a supplier ship furniture" is not a second
    # predicate. Allow a longer subject only with a marked modifier.
    adjunct = rf"(?: (?:in|on|to|at|from|by) {_NP})?"
    if m := re.fullmatch(rf"{_START}{_DET} {_PARTICIPLE} ({_N}) @{adjunct}", text):
        return WordUse("predicate", m[1])
    if re.fullmatch(rf"{_START}{_DET} {_PARTICIPLE} @ {_N}{adjunct}", text):
        return WordUse("subject")
    if m := re.fullmatch(_START + _NP + r" @(?: .+)?", text):
        if _UNNAMED.fullmatch(m[1]):
            return WordUse("action")
        if not re.fullmatch(rf"{_PERSON}|{_DET}", m[1]):
            return WordUse("predicate", m[1])
    if m := re.fullmatch(rf"(?:{_START}{_PERSON}|who {_AUX}) @ (?:up )?{_NP}", text):
        return WordUse("action", m[1])
    if re.fullmatch(rf"(?:{_START}{_PERSON}|who {_AUX}) @(?: .+)?", text):
        return WordUse("action")
    if m := re.fullmatch(rf"who @ (?:{_DET} |{_N} )({_N})", text):
        return WordUse("agent_question", m[1])
    # Explicit subject/object pairs, and the subject of a copular property.
    if m := re.fullmatch(rf"{_START}{_DET} @ {_N} {_DET} ({_N})", text):
        return WordUse("subject", m[1])
    if m := re.fullmatch(rf"{_START}{_DET} ({_N}) {_N} {_DET} @", text):
        return WordUse("object", m[1])
    if m := re.fullmatch(rf"{_START}{_DET} ({_N}) {_N} {_DET} {_N} of @", text):
        return WordUse("dependent", m[1])
    if m := re.fullmatch(rf"(?:has|have) {_DET} @ been [a-z]+ed (?:to|for) {_NP}(?: yet)?", text):
        return WordUse("subject", m[1])
    if m := re.fullmatch(rf"(?:which|what) @ {_AUX} {_N} {_DET} ({_N})(?: {_PERSON} {_N})?", text):
        return WordUse("subject", m[1])
    # "a cost for the item", "the width of a table"
    if m := re.fullmatch(rf"(?:.+ )?{_DET} (?:[a-z]+est )?@ (?:for|of) {_NP}(?: be| still {_N})?", text):
        return WordUse("property", m[1])
    if m := re.fullmatch(rf"(?:what|which) @ {_AUX} {_PERSON} give {_DET} ({_N})(?: {_N})?", text):
        return WordUse("property", m[1])
    if re.fullmatch(rf"(?:what|which) @ {_N} {_DET} .+", text):
        return WordUse("subject")
    if re.fullmatch(rf"{_PREAMBLE}{_BE} {_DET} {_N} @", text):
        return WordUse("subject")
    if re.fullmatch(rf"{_PREAMBLE}(?:{_AUX}|{_BE}) {_DET} @(?: .+)?", text):
        return WordUse("subject")
    if (re.search(rf"(?:^| ){_DET} @(?: |$)", text)
            or re.search(rf"(?:^| ){_DET} {_N} @ (?:of |for )", text)
            or re.fullmatch(rf"who {_N} {_DET} (?:{_N} ){{1,2}}@", text)):
        return WordUse("noun")
    if re.fullmatch(rf"who {_N} (?:{_DET} )?@ {_N}", text):
        return WordUse("modifier")
    return None


_JA_WORD = r"(?:[一-鿿々]+|[ァ-ヺー]+)"
_JA = re.compile(r"[ぁ-ん一-鿿々ァ-ヺー]{1,64}")
_JA_PREDICATE = re.compile(r"(?:す[るれべ]|し[たてなまよ]|され|でき)")
_JA_BOUNDARY = re.compile(r"(?:または|あるいは|それとも|および|それから|もしくは|けれど|けど|一方|てから|て次に|ついでに|と@|や@|も@)")


_JA_LEAD = re.compile(
    rf"^(?:そもそも|ところで|ちなみに|(?:今[期回季日年月]|先[月日週]|来[月週年]|次回)の|"
    rf"[こそあ]れは(?=(?:この|その|あの)?(?:{_JA_WORD}|@)を))"
)
_JA_PARTNER = re.compile(
    rf"(?:この|その|あの)?({_JA_WORD})"
    rf"(?:(?:を|が|で|は|に|から|では|には)|の(?:様子|状況|過程|状態|姿|経過|進み具合|進捗|仕上がり)を|は{_JA_WORD}(?:に|で))"
)


def _japanese(text: str) -> WordUse | None:
    text = _JA_LEAD.sub("", text, count=1)
    if _JA_BOUNDARY.search(text):
        return None
    left, _, right = text.partition("@")
    if _JA_PREDICATE.match(right):
        m = _JA_PARTNER.fullmatch(left)
        return WordUse("predicate", m[1] if m else None)
    if not right or right.startswith(("は", "が", "の", "に", "を", "で", "から", "って", "も")):
        if m := re.fullmatch(rf"(?:この|その|あの)?({_JA_WORD})の", left):
            return WordUse("property", m[1])
        if not right.startswith("も"):
            return WordUse("noun")
    return None


# A single pass produces disjoint words. Only split a Japanese adverb
# before a case-marked noun, never arbitrary substrings or bare titles.
_JA_ADVERB = re.compile(
    r"(?<![一-鿿々])(?:もう一度(?=[一-鿿々]{2,}(?:を|は|の|が|に|で))|"
    r"毎(?:週|月|年)(?!末|初)(?=[一-鿿々]{2,}(?:の[一-鿿々]{2,})?(?:に|で(?!す|した|ある)|へ)))"
)
_PLAN_MODIFIER = re.compile(
    rf"\b(?P<article>{_DET}) (?:(?:(?:revised|updated|proposed|new|old|original) )?(?P<noun>[a-z]+) )?$"
)
_PLAN_END = re.compile(r"(?:$|[.,?!]| (?:of|for|from|again|in|on|at|is|was|will|can|has)\b)")


def lexical_boundaries(text: str) -> str:
    return _JA_ADVERB.sub(" ", text)


def nominal_plan(text: str, start: int, end: int) -> bool:
    """Distinguish a named plan from a clause where someone plans an action."""
    m = _PLAN_MODIFIER.search(text, 0, start)
    if not m:
        return False
    if m["noun"] and (m["noun"].endswith("s") or re.search(rf"\b{_AUX} $", text[:m.start()])):
        return False
    # In "a ... plan covers", agreement rules out a finite plural verb.
    return bool(_PLAN_END.match(text, end)
                or m["article"] in {"a", "an"} and re.match(r" [a-z]+s\b", text[end:]))


def word_use(text: str, word: str) -> WordUse | None:
    """Unknown, repeated, coordinated or cross-clause uses supply no override."""
    if len(text) > 160 or not word or len(word) > len(text):
        return None
    if _EN.fullmatch(text) and word.isascii():
        tokens, analyse = _N, _english
    elif _JA.fullmatch(text) and re.fullmatch(_JA_WORD, word):
        tokens, analyse = _JA_WORD, _japanese
    else:
        return None
    hits = [m for m in re.finditer(tokens, text) if m[0] == word]
    if len(hits) != 1:
        return None
    marked = text[:hits[0].start()] + "@" + text[hits[0].end():]
    if analyse is _english:
        marked = _LEAD.sub("", _TIME.sub("", marked), count=1)
        if _COORD.search(marked):
            return None
    return analyse(marked)


def setting_with_object(question: str, anchor: str) -> bool:
    """A locative can introduce a distinct short noun with its own case."""
    if len(anchor) < 2 or not _JA.fullmatch(question) or _JA_BOUNDARY.search(question):
        return False
    return bool(question.count(anchor) == 1 and re.fullmatch(
        rf"(?:この|その|あの)?{re.escape(anchor)}(?:の|で|では|には)[一-鿿々](?:は|が|に|を).{{2,}}", question))


def named_adjective(question: str, word: str) -> bool:
    """A complete predicate can add context even if its stem is just one kanji."""
    return bool(re.fullmatch(_JA_WORD, word) and re.fullmatch(
        rf"(?:この|その|あの)?{word}(?:は|が)[一-鿿々]し?(?:い|かった)(?:です)?(?:ね|か|かな)?", question))


def different_partners(past: WordUse, current: WordUse) -> bool:
    """Compare two explicit content nouns. Unspecified partners never differ."""
    a, b = past.partner, current.partner
    return bool(a and b and not (_UNNAMED.fullmatch(a) or _UNNAMED.fullmatch(b))
                and len(content_tokens([a, b])) == 2)


def action_clause(text: str) -> str:
    """Only a desire to act can be qualified by a short availability check.

    The intent parser preserves a clause break as a dot. The caller must
    also confirm the question has no content votes of its own.
    """
    act, _, tail = text.partition(". ")
    if (act.endswith(("したいんだ", "したいんです", "したいのです"))
            and re.fullmatch(r"時間(?:は|が)?(?:ある|あります)(?:か|かな|でしょうか)?", tail)):
        return act
    return text


def bound_collision(
    query: str, source: str, rival: str, anchor: str, overlap: str,
) -> tuple[WordUse, WordUse] | None:
    """Require the original noun as the new partner of the rival word."""
    original = word_use(source, anchor)
    if not original or original.predicative or content_tokens([anchor, overlap]) != {anchor, overlap}:
        return None
    current = word_use(query, overlap)
    past = word_use(rival, overlap)
    if not current or not past or current.partner != anchor:
        return None
    # A second mention anywhere in the query leaves the binding unclear.
    noun = word_use(query, anchor)
    if not noun or noun.predicative or " with " in query:
        return None
    return past, current


def opposed_uses(question: str, source: str, word: str) -> bool:
    """A named participant must ground the action on the verbal side."""
    current, stored = word_use(question, word), word_use(source, word)
    if not current or not stored or current.predicative == stored.predicative:
        return False
    verb, noun = (current, stored) if current.predicative else (stored, current)
    return bool(verb.slot in {"predicate", "action"} and noun.slot not in {"modifier", "dependent"}
                and verb.partner and not _UNNAMED.fullmatch(verb.partner) and content_tokens([verb.partner]))


def names_noun(question: str, source: str, word: str) -> bool:
    """Positive binding needs an explicit nominal subject, not a bare mention."""
    stored, current = word_use(source, word), word_use(question, word)
    if not stored or not current or stored.slot not in {"noun", "subject", "object", "property"}:
        return False
    if current.slot == "subject":
        return True
    if current.slot == "noun" and re.fullmatch(_JA_WORD, word):
        head = re.sub(r"^(?:この|その|あの)", "", _JA_LEAD.sub("", question, count=1))
        return head.startswith(word) and head[len(word):].startswith(("は", "が", "を", "の", "で", "に"))
    return False


# Direct retrieval already has multiple lexical votes. Compare the entire
# relation, including the direction of each argument, before spending a QA.
# These transient slots never enter a seed, embedding, trace or cache.
_ACTIVE = re.compile(rf"{_AUX} {_DET} ({_N}) ({_N}) {_NP}")
_FRONTED = re.compile(rf"(?:what|which) ({_N}) {_AUX} {_DET} ({_N}) ({_N})")
_PASSIVE = re.compile(rf"(?:{_BE}|{_AUX}) {_DET} ({_N}) (be )?([a-z]+ed) by {_DET} ({_N})")
_JA_VERB = rf"({_JA_WORD})(?:する|した|できる|している|していた|します|しました|できます)(?:の|か|かな|のか)?"
_AGENT_FIRST = re.compile(rf"(?:({_JA_WORD})が)?({_JA_WORD})を{_JA_VERB}")
_OBJECT_FIRST = re.compile(rf"({_JA_WORD})を({_JA_WORD})が{_JA_VERB}")


@dataclass(frozen=True, repr=False)
class Relation:
    actor: str | None
    action: str
    patient: str
    passive: bool = False

    def agrees(self, other: Relation | None) -> bool | None:
        """Only a confirmed permutation can count as a contradiction."""
        if other is None:
            return None
        if self.passive != other.passive:
            past, base = (self, other) if self.passive else (other, self)
            # The two overt passive arguments leave one possible base
            # form, even when a noun and a verb have traded places.
            remainder = {base.actor, base.action, base.patient} - {past.actor, past.patient}
            if len(remainder) != 1:
                return None
            verb = remainder.pop()
            if not verb or past.action != verb + ("d" if verb.endswith("e") else "ed"):
                return None
            return self.actor == other.actor and self.patient == other.patient
        if {self.actor, self.action, self.patient} != {other.actor, other.action, other.patient}:
            return None
        return self == other


def relation(text: str) -> Relation | None:
    """Bind all nonrepeated roles in one short, uncoordinated question."""
    if len(text) > 160:
        return None
    if _EN.fullmatch(text) and not _COORD.search(text):
        if m := _ACTIVE.fullmatch(text):
            frame = Relation(m[1], m[2], m[3])
        elif m := _FRONTED.fullmatch(text):
            frame = Relation(m[2], m[3], m[1])
        elif (m := _PASSIVE.fullmatch(text)) and bool(m[2]) == bool(re.fullmatch(_AUX, text.split()[0])):
            frame = Relation(m[4], m[3], m[1], passive=True)
        else:
            return None
    elif m := _AGENT_FIRST.fullmatch(text):
        frame = Relation(m[1], m[3], m[2])
    elif m := _OBJECT_FIRST.fullmatch(text):
        frame = Relation(m[2], m[3], m[1])
    else:
        return None
    words = [x for x in (frame.actor, frame.action, frame.patient) if x]
    if len(content_tokens(words)) != len(words) or any(
        _UNNAMED.fullmatch(x) or re.fullmatch(rf"{_DET}|{_AUX}|never|誰|何", x)
        or (x.isascii() and len(x) < 3) for x in words
    ):
        return None
    return frame
