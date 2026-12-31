"""Bind a complete unquoted question to its introductory clause.

Input is normalized, with balanced reports already replaced by a single
NUL. Only an entire, bounded frame can introduce a question. Pronouns in
an event or its report cannot vote on the owner of the surrounding turn.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Literal

from .hippocampal_roles import relation

Owner = Literal["self", "other", "dependent"]
MAX_PAUSE_TURNS = 12


@dataclass(frozen=True)
class QuestionFrame:
    owner: Owner
    language: str
    event: str | None = field(default=None, repr=False)
    opens: bool = False
    body: str | None = field(default=None, repr=False)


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
_ONE = r"(?:just |only )?(?:one|a|another)(?: more| other| small| last| further)?"
_POINT = rf"{_ONE} (?:question|thing|point)"
_WANT = r"(?: wants? to| would like to|'d like to| needs? to) (?:ask|know|check|confirm|clarify|find out|understand)"
_CURIOUS = r"(?:'m|'s|'re| am| is| are| was| were) (?:wondering|curious about)"


def _english(subject, possessor, obj, independent):
    # The person introducing the question ("let me ...") and the
    # possessor of the head noun ("her question") can be different.
    noun = (rf"(?:{possessor} (?:own |next |first |last )?question|"
            rf"{_ONE} question of (?:{independent}|{possessor} own))")
    request = (r"(?:(?:please|let's|let us|let me|(?:can|could|may|would) (?:i|we|you)(?: please)?) )?"
               r"(?:hear|consider|answer|address|take|turn to|ask|put|listen to|look at|help with|go over)")
    return re.compile(
        rf"(?:(?:here is|here's|now for|next up is|this is|there's|there is) )?{noun}"
        r"(?: (?:is|now is|remains|is next|is this))?|"
        rf"{request} {noun}(?: (?:next|now|to you))?(?:,? please)?|"
        rf"{subject}(?:'d| would) (?:appreciate|like) (?:some|your) help with {noun}|"
        rf"{subject}{_WANT}|"
        rf"(?:(?:here is|here's) )?what {subject}(?:{_WANT}|{_CURIOUS})(?: is (?:this|the following))?|"
        rf"{_POINT} from (?:{obj}|{possessor} (?:end|side))|"
        rf"(?:from {possessor} (?:end|side)|as for {obj}|for {obj}),? {_POINT}|"
        rf"(?:there(?:'s| is)|{subject} (?:have|has)) {_POINT} (?:that )?{subject}{_WANT}|"
        rf"{subject}(?: have| has|'ve got|'s got) {_POINT}(?: to (?:ask|check|clarify))?|"
        rf"{_POINT}(?: (?:that )?(?:has been|is)|(?: that)?'s)? on {possessor} minds?|"
        rf"let {obj} (?:ask|check|clarify) {_POINT}|"
        rf"(?:now )?(?:it(?:'s| is) )?{possessor} turn(?: to ask)?|"
        rf"{subject}{_CURIOUS}(?: {_POINT})?|"
        rf"(?:that|this|which) leaves {obj} with {_POINT}|"
        rf"{_POINT} (?:still )?(?:puzzles|troubles|bothers) {obj}"
    )


_COUNT = r"(?:あと|もう)?(?:一[つ点件]|ひとつ|1[つ点件])(?:だけ)?"
_DETAIL = r"(?:ここ|これ|こちら|次の(?:点|こと|質問)|この(?:点|こと)|以下)(?:です|だ)?"


def _japanese(person):
    noun = rf"{person}(?:自身|の方|のほう|から)?の(?:質問|疑問|問い)"
    briefly = r"(?:(?:もう)?(?:少し|ちょっと|しばらく)[、,]?)?"
    polite = r"(?:ください|もらえますか|いただけますか|くれますか|ほしいです)"
    return re.compile(
        rf"{briefly}{noun}(?:です|は|はこちらです|を{_COUNT}|(?:も|で)?(?:よろしい|いい)ですか|"
        rf"に(?:も)?{briefly}(?:お?付き合って|お付き合い|耳を傾けて|お答え|答えて){polite}|"
        rf"を(?:も)?{briefly}(?:聞いて|お聞き|考えて|ご検討){polite})|"
        rf"{person}が(?:聞きたい|知りたい|尋ねたい|気にな(?:る|っている))のは(?:{_DETAIL})?|"
        rf"{person}(?:の(?:方|ほう))?から(?:も|は)?[、,]?{_COUNT}"
        r"(?:(?:伺い|お聞きし|聞き|尋ね|確認し)たい(?:です|のですが|のです)?|"
        r"(?:質問|確認)(?:があります|です))?|"
        rf"{_COUNT}[、,]?{person}(?:の(?:方|ほう))?から(?:です)?|"
        rf"(?:今度は|次は)?{person}の番(?:です|だ)?|"
        rf"{person}(?:としては|にも|は|も)(?:{_COUNT})?(?:確認し|伺い|聞き|尋ね|確かめ)たいことが(?:あります|ある)|"
        rf"{person}(?:にも|からも?)(?:{_COUNT})?(?:質問|疑問|確認事項)が(?:あります|ある)"
    )


_EN_SELF = _english(r"(?:i|we)", r"(?:my|our)", r"(?:me|us)", r"(?:mine|ours)")
_NAMED = r"(?:(?:an?|the|my|our|your) [a-z-]{2,28}|[a-z-]{3,28})"
_EN_OTHER = _english(rf"(?:he|she|they|you|{_NAMED})", rf"(?:his|her|their|your|{_NAMED}'s)",
                     rf"(?:him|her|them|you|{_NAMED})", rf"(?:his|hers|theirs|yours|{_NAMED}'s)")
_SPEAKER = r"(?:私|僕|俺|わたし|ぼく|おれ|自分|当方|こちら|私たち|僕たち|我々)"
_JA_SELF = _japanese(_SPEAKER)
_JA_OTHER = _japanese(rf"(?:彼女?|先方|あの人|向こう|そちら|あちら|"
                      rf"(?:{_SPEAKER}の)?(?:[一-鿿々]{{1,12}}|[ァ-ヺー]{{2,12}})(?:さん)?)")
_EN_BRIDGE = re.compile(r"(?:here it is|here(?:'s| is) the (?:question|point)|it(?:'s| is) this|this is it)")
_JA_BRIDGE = re.compile(r"(?:内容は(?:こちら|これ)(?:です)?|それは(?:ですね)?|その質問(?:です)?|こういうことです)")
_EN_QUESTION = re.compile(r"(.+[.,:?])\s*([a-z][a-z -]{0,159})\?")
_JA_QUESTION = re.compile(r"(.+[。:、,.?])\s*([ぁ-ん一-鿿々ァ-ヺー]{1,64})\?")
_PERMISSION = re.compile(r"^(?:can|could|may|would) (?:you|we|i) |(?:ます|です)か$")
# Weak attribution can veto an unbound question, never license an answer.
# Otherwise one lexical match could win simply because no rival is stored.
_RELAY = re.compile(
    r"\b(?:asks?|asked|asking|wonders?|wondering|questions?|says?|said|writes?|wrote|"
    r"reading|on (?:someone's |[a-z]+ )?behalf|(?:his|her|their) (?:turn|side|end))\b|"
    r"伝言|代読|尋ね|聞いて|質問|疑問|問い|知りた|聞きた|確認した|気にな|代わりに|とのこと"
)
_OTHER = re.compile(
    r"\b(?:she|her|hers|he|his|him|they|them|their|someone|somebody|on behalf of|"
    r"(?:my|our|the|your) [a-z-]+ (?:asks?|asked|is|was|wants?|has|would|wonders?)|"
    r"[a-z-]+'s (?:own )?question)\b|"
    r"彼女?|先方|あの人|相手|向こう|そちら|あちら|代読|伝言|の(?:質問|疑問|問い)|そうです|とのこと"
)
# Look at the end of the clause. "She asks the baker for tea" describes
# an event and does not announce that the next turn belongs to her.
_INQUIRY = re.compile(
    r"(?:\b(?:asks?|asked|asking|wonders?|wondering)(?: (?:this|the following|about something))?|"
    r"\bquestions?(?: (?:for you|next|to ask))?|(?:質問|疑問|問い)(?:です|があります)?|"
    r"(?:代読|伝言)(?:します|です)|(?:知りた|聞きた|確認した|質問した|気にな|聞いて|尋ねて)"
    r"[ぁ-ん一-鿿々]{1,16}(?:ことです|そうです|とのことです|います))$"
)
# A messenger can speak in the first person. Bind the origin of the
# request, and only accept these less specific forms as a veto.
_FORWARDED = re.compile(
    rf"(?:\bquestions? from (?:him|her|them|{_NAMED})|"
    rf"\bon (?:his|her|their|{_NAMED}'s) behalf|"
    r"\basked (?:me|us) to (?:read|pass|forward|relay|ask) (?:you )?(?:this|the following)(?: out| on)?|"
    r"(?:質問|疑問|問い|伝言)を(?:預か|承|受け取)(?:りました|っています|っている|った)|"
    r"(?:に代わって|の代わりに)(?:質問|確認)(?:します|させてください))$"
)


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


def _lead(intro: str, language: str) -> str:
    lead = intro[:-1].strip() if intro[-1] in "。.:、,?" else intro
    if lead.isascii() != (language == "en"):
        return ""
    if intro.endswith("?") and not _PERMISSION.search(lead):
        return ""
    if language == "ja":
        lead = re.sub(r"^(?:では|それでは|すみません|次は|今度は|最後に)[、,]?\s*", "", lead, count=1)
    return lead


def _owner(lead: str, personal: re.Pattern, third: re.Pattern) -> Owner | None:
    if personal.fullmatch(lead):
        return "self"
    if third.fullmatch(lead):
        return "other"
    return None


def _relay(lead: str, *, explicit: bool) -> bool:
    if _FORWARDED.search(lead):
        return True
    return bool(_RELAY.search(lead) and (explicit or _OTHER.search(lead) and _INQUIRY.search(lead)))


_TRANSITION = re.compile(r"^(?:(?:now|actually|well|right|so|anyway|next),|(?:あと|なお|さて|それで|ところで|では|それでは)[、,])\s*")


def question_frame(masked: str) -> QuestionFrame | None:
    """Distinguish a lead, a lead plus a question, and a dependent question."""
    text = re.sub(r"\s+", " ", masked).strip()
    if not text or len(text) > 512 or text.count("\0") > 1:
        return None
    if "\0" not in text and _HANDOVER.fullmatch(_TRANSITION.sub("", text, count=1)):
        # A transfer cannot serve as incidental small talk, even if the
        # departing speaker had a pending personal question.
        return QuestionFrame("other", "en" if text.isascii() else "ja", opens=True)
    for lang, report, shape, personal, third, dependent in (
        ("en", _EN_REPORT, _EN_QUESTION, _EN_SELF, _EN_OTHER, _EN_BRIDGE),
        ("ja", _JA_REPORT, _JA_QUESTION, _JA_SELF, _JA_OTHER, _JA_BRIDGE),
    ):
        outside = _outside(text, report)
        if not outside:
            continue
        # A permission question can itself include a comma. Try the
        # complete lead before interpreting a pause as a clause break.
        # Only a full owner match can open a handoff here. An extra
        # question mark or a subsequent report cannot extend its life.
        match = shape.fullmatch(outside)
        if match and outside.count("?") == 1:
            owner = _owner(_lead(outside, lang), personal, third)
            if owner:
                return QuestionFrame(owner, lang, opens=text.endswith(outside))
        intro = match[1] if match else outside
        lead = _lead(intro, lang)
        if not lead:
            continue
        owner = _owner(lead, personal, third)
        # A discourse marker can precede a complete handover, but
        # removing it must never introduce a positive owner.
        if not owner and third.fullmatch(_TRANSITION.sub("", lead, count=1)):
            owner = "other"
        if not owner and dependent.fullmatch(lead):
            owner = "dependent"
        if not owner and _relay(lead, explicit=bool(match) or intro.endswith(":")):
            owner = "other"
        if not owner:
            continue
        event = _event(match[2]) if match else None
        # A report after the lead interrupts its handoff to the next turn.
        opens = not match and "?" not in lead and owner != "dependent" and text.endswith(outside)
        return QuestionFrame(owner, lang, event, opens=opens, body=match[2] if match else None)
    return None


@dataclass(frozen=True)
class QuestionLink:
    """A pending turn, a spent handoff, or an exact-repeat veto. No conversation text."""
    language: str
    personal: bool | None
    repeat: int | None = field(default=None, repr=False)
    gap: int = 0
    stage: Literal["direct", "dormant", "signalled"] = "direct"

    @property
    def permits_reference(self) -> bool:
        return bool(self.personal and self.stage != "dormant")

    def after_comment(self, text: str) -> QuestionLink | None:
        """A neutral observation may leave a trace, never a right to retrieve."""
        if (self.gap >= MAX_PAUSE_TURNS or not _COMMENT.fullmatch(text)
                or _RELAY.search(text) or _MENTION.search(text)):
            return None
        if not self.personal:
            # An observation is not a new request. Keep a negative key
            # without giving it any of the personal cue's transitions.
            return self if self.repeat is not None else None
        return replace(self, stage="dormant", gap=self.gap + 1)

    def paused(self, *, social: bool = False) -> QuestionLink | None:
        if self.repeat is not None:
            # A pause is neither a different request nor a change of speaker.
            # Keep only the negative key. It cannot grant a new handoff.
            return self
        if self.gap >= MAX_PAUSE_TURNS:
            if self.stage != "direct":
                # The trace only governs explicit references. Expiring
                # it must not change ordinary independent questions.
                return None
            # Forget the owner. Falling straight back to lexical recall
            # would silently change an expired guest question into mine.
            return QuestionLink("", None, gap=MAX_PAUSE_TURNS + 1)
        if social and self.stage == "dormant":
            return replace(self, stage="signalled", gap=self.gap + 1)
        return replace(self, gap=self.gap + 1)


@dataclass(frozen=True)
class QuestionDecision:
    # Withhold unless an event or an independent question was identified.
    # A repeat veto is not a new handoff.
    event: str | None = field(default=None, repr=False)
    next_turn: QuestionLink | None = None
    ordinary: str | None = field(default=None, repr=False)


# A reference to the pending question supplies no person and no event.
# Recognize the whole utterance so that a second instruction cannot hide
# behind a return marker. Commands with a named object keep their own parser.
_EN_RETURN = re.compile(
    r"(?:now,? )?(?:(?:back to|returning to|about|as for|on) "
    r"(?:that|the(?: earlier| original| previous)?) question|"
    rf"(?:{_ONE}|the) question from (?:earlier|before|yesterday|today|above))"
    r"(?:[.,:]\s*([a-z][a-z -]{0,159}\?)?)?"
)
_JA_RETURN = re.compile(
    r"(?:では[、,]?)?(?:(?:さっき|先ほど|先程|先|前|前回|以前|昨日)の|あの)(?:質問|問い)"
    r"(?:に戻(?:ると|って|ります)|なんだけど|ですが|だけど|について|です)"
    r"(?:[、,。.:]\s*([ぁ-ん一-鿿々ァ-ヺー]{1,64}\?)?)?"
)


def resume_question(text: str, previous: QuestionLink | None) -> QuestionDecision | None:
    """A complete event may use a live owner. A bare return cannot refresh one."""
    lang, pattern = ("en", _EN_RETURN) if text.isascii() else ("ja", _JA_RETURN)
    match = pattern.fullmatch(text)
    if not match:
        return None
    tail = match[1]
    if tail is None:
        return QuestionDecision(next_turn=previous.paused() if previous else None)
    if previous and previous.permits_reference and previous.language == lang:
        return QuestionDecision(_event(tail[:-1]))
    return guest_request(previous, tail) or QuestionDecision()


# No topic vocabulary is required. A declarative shape alone is too
# weak to bind a follow-up. Exclude speech and ownership changes.
_COMMENT = re.compile(
    r"(?:a|an|the|my|our|this|that|some) [a-z'-]+ [a-z][a-z' -]{1,72}[.!]?|"
    r"[ぁ-ん一-鿿々ァ-ヺー]{1,24}(?:が|は)[ぁ-ん一-鿿々ァ-ヺー]{1,32}(?:た|てる|でる|ている|です|ます|みたい)(?:ね|よ)?[。.!]?"
)
_MENTION = re.compile(
    r"\b(?:told|tell|request\w*|quer(?:y|ies)|want\w*|wonder\w*|reports?|topic|subject|instead|"
    r"his|her|their|another|next|waiting|mind|wishes|turn|concern\w*)\b|"
    r"私|僕|彼|先方|相手|相談|確認|発言|言って|伝え|頼ん|希望|求め|依頼|報告|話題|別件|順番|交代"
)
_REQUEST = re.compile(
    r"^(?:how|what|when|who|why|which|where|can|could|may|would|is|are|does|do|please|tell|explain|show|"
    r"write|compose|draw|sketch|describe|compare|summari[sz]e|generate|list|make|give|draft|outline|find)\b|"
    r"(?:ますか|ですか|ください|でしょうか|教えて|お願い|書いて|描いて|比べて|作って|まとめて|説明して)[。.!]*$"
)
_OBJECT_REQUEST = re.compile(r"を[一-鿿々]{1,6}[ぁ-ん]{0,5}[てで][。.!]*$")
# A present or impending turn transfer can be elliptical. In a report
# about the past require an explicit conversational object.
_CHANNEL = r"the (?:phone|call|chat|floor)"
_RECIPIENT = r"(?:お|ご)?[一-鿿々ァ-ヺー]{1,12}(?:さん)?(?:に|が|へ)"
_HANDOVER = re.compile(
    rf"(?:(?:sorry|excuse me|pardon me),\s*)?(?:(?:he|she|they|{_NAMED}) (?:"
    rf"(?:will take|takes?|is taking|are taking) over(?: (?:{_CHANNEL}|from me))?|"
    rf"(?:has taken|have taken|took) over (?:{_CHANNEL}|from me)|"
    r"(?:has|have|gets?) the floor|(?:can|will) ask)|"
    r"(?:(?:i|we)(?:'m|'re| am| are| will)? )?(?:hand|pass)"
    rf"(?:(?:ing)? (?:it |this |{_CHANNEL} )?|ed {_CHANNEL} )(?:over )?to (?:him|her|them|{_NAMED}))"
    r"(?: now| next)?[.!]?|"
    r"(?:(?:すみません|失礼します|ごめんなさい)[、,]?\s*)?(?:(?:次は|今度は|今から|これから)?"
    rf"(?:(?:電話を)?{_RECIPIENT}(?:電話を)?(?:(?:代わ|替わ|かわ)(?:ります|る)|交代(?:します|する)|引き継(?:ぎます|ぐ))|"
    rf"(?:電話を{_RECIPIENT}|{_RECIPIENT}電話を)(?:(?:代わ|替わ|かわ)(?:りました|った)|交代しました|引き継ぎました))"
    r"(?:ね|よ)?|(?:次|今度)は(?:彼女?|先方|同僚|友人|上司|先生|姉|妹|兄|弟|母|父|[一-鿿々ァ-ヺー]{1,12}さん)"
    r"(?:の番)?です)[。.!]?"
)


def directive_intro(text: str) -> tuple[QuestionLink, str] | None:
    """Only a leading introduction can grant ownership. A later guest can veto it."""
    if not re.search(r"[。.:;?!、,\n]\s*\S", text):
        return None
    first = None
    start = 0
    for boundary in re.finditer(r"[。.:;?!、,\n]+|$", text):
        intro = text[start:boundary.end()].strip()
        if not intro:
            continue
        frame = question_frame(intro)
        if frame and frame.opens:
            if boundary[0] in (",", "、"):
                # "Would you consider her question, please?" is one
                # permission request, not the start of the guest's turn.
                whole = re.match(r"[^。.:;?!\n]*[。.:;?!\n]?", text[start:])[0]
                complete = question_frame(whole)
                if complete and complete.opens:
                    continue
            rest = text[boundary.end():].strip()
            if frame.owner == "other" and (start or rest):
                return QuestionLink(frame.language, False), rest
            if not start and rest:
                first = QuestionLink(frame.language, True), rest
        # A courtesy or a prepositional phrase may itself have a comma.
        if boundary[0] not in (",", "、") or (frame and frame.opens):
            start = boundary.end()
    return first


def guest_request(previous: QuestionLink | None, text: str) -> QuestionDecision | None:
    """Spend a guest handoff on any request. Only its exact repeat is still blocked."""
    if previous is None or previous.personal:
        return None
    key = hash(re.sub(r"\s+", "", text.rstrip(".。?!")))
    if previous.repeat is not None and previous.repeat != key:
        return None
    return QuestionDecision(next_turn=QuestionLink(previous.language, False, key))


def guest_pause(previous: QuestionLink | None, text: str) -> QuestionLink | None:
    """A brief non-request can maintain a veto, never grant permission."""
    if (previous is not None and not previous.personal and previous.repeat is None
            and len(text) <= 96 and "?" not in text and not _REQUEST.search(text)):
        # A stale handoff still vetoes the first request. A new task
        # with an object and an imperative should spend that veto.
        if previous.personal is None and _OBJECT_REQUEST.search(text):
            return None
        return previous.paused()
    return None


_WH = re.compile(
    r"(?:why|how|where|when|what|which) [a-z][a-z' -]{1,154}|"
    r"[ぁ-ん一-鿿々ァ-ヺー]{0,48}(?:どうして|なぜ|どんな|どのように|どこ|いつ|何)[ぁ-ん一-鿿々ァ-ヺー]{1,32}"
)


def _personal_question(body: str | None, event: str | None) -> QuestionDecision:
    # A complete ordinary question outside the event grammar gets only
    # its own content. The introduction cannot supply matching words.
    if (not event and body and _WH.fullmatch(body)
            and not (_RELAY.search(body) or _OTHER.search(body) or _MENTION.search(body))):
        return QuestionDecision(ordinary=body)
    return QuestionDecision(event)


def resolve_question(masked: str, previous: QuestionLink | None) -> QuestionDecision | None:
    """Resolve the current clause first. None leaves normal intent handling intact."""
    frame = question_frame(masked)
    text = " ".join(masked.split())
    if frame is not None:
        if frame.opens:
            return QuestionDecision(next_turn=QuestionLink(frame.language, frame.owner == "self"))
        if frame.owner == "self":
            return _personal_question(frame.body if "\0" not in text else None, frame.event)
        if (frame.owner == "dependent" and previous and previous.permits_reference
                and previous.language == frame.language and "\0" not in text):
            return QuestionDecision(frame.event)
        if frame.body:
            owner = QuestionLink(frame.language, False) if frame.owner == "other" else previous
            # The repeat may omit the introductory clause. Retain only
            # its veto key, including for a non-event question.
            return guest_request(owner, frame.body) or QuestionDecision()
        return QuestionDecision()

    if previous is None or "\0" in text:
        return None
    if not previous.personal:
        # A non-question can continue a veto even when its wording is
        # too uncertain for a positive trace. Real requests consume it.
        if pause := guest_pause(previous, text):
            return QuestionDecision(next_turn=pause)
        return guest_request(previous, text)
    if previous.stage == "direct" and text.endswith("?"):
        body = text[:-1].strip()
        language = "en" if body.isascii() else "ja"
        if previous.language == language:
            return _personal_question(body, _event(body))
        return QuestionDecision()
    return None
