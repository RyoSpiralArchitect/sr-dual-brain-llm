"""A bounded EN/JA directive grammar. No history, embedding or draft is consulted."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .memory_scope import normalize_name


@dataclass(frozen=True)
class RecallIntent:
    disposition: str
    content: str = ""
    named: bool = False
    excluded: tuple[str, ...] = ()
    current: str | None = None
    alternative: str | None = None
    reported_only: bool = False

    @property
    def blocked(self) -> bool:
        return self.disposition in {"withdraw", "ambiguous"}

    def summary(self) -> dict:
        """Log roles, never the requests, topic names or quoted text."""
        return {"disposition": self.disposition, "current": self.current,
                "alternative": self.alternative, "named": self.named, "excluded": len(self.excluded)}


_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』", "`": "`", "«": "»", "‹": "›"}
_NOT_LABEL = re.compile(r"""[.;!?。,、:\n"“”‘’「」『』«»‹›\x60]|(?<!\w)'|'(?!\w)""")
_UNCERTAIN = re.compile(
    r"\b(?:maybe|perhaps|possibly|unsure|uncertain|undecided|not (?:yet )?(?:decided|sure)|"
    r"whether|either|should (?:we|i)|if (?:we|i|you)|which (?:one|request|idea)|"
    r"can't decide|cannot decide|for example|hypothetically|suppose|translate|translation)\b"
    r"|どちら|どっち|迷って|決めかね|決めていな|未定|未決|保留|かもしれ|例えば|たとえば|翻訳|訳して"
)
_CHANGE = re.compile(
    r"\b(?:(?:switch|change) (?:the )?(?:topics?|subjects?|focus)|(?:new|different|another) topic|"
    r"start (?:over|afresh)|move on|never mind|nevermind|scratch that|forget (?:it|everything))\b"
    r"|話題を変|話を変|別の話|別件に|新しい話題|なかったことに|白紙に戻"
)
_EN_KEEP = (r"keep|continue|retain|resume|revisit|revive|return to|back to|go back to|bring back|pick up|"
            r"carry on with|proceed with|go ahead with|stick (?:to|with)|follow up on|work on")
_EN_DROP = (r"cancel|withdraw|retract|drop|abandon|discard|scrap|ignore|disregard|forget|shelve|"
            r"stop(?: working on)?|skip|ditch|reject|set aside|leave out")
_EN_OBJECT = re.compile(rf"\b(?:{_EN_KEEP}|{_EN_DROP})(?: the)?$")
_JA_OBJECT = re.compile(r"^(?:には?|を|は|へ|だけ)(?:、|,)?(?:そのまま)?"
                        r"(?:継続|続行|再開|続け|戻|撤回|中止|取り?消|取り?下げ|やめ|維持)")
_SPEAKER = re.compile(
    r"^(?:(?:my (?:instruction|decision|request|choice)(?: is)?|i (?:say|ask you to))[:,]?\s+|"
    r"(?:personally|actually|as for me|in fact|on my end)[,:]?\s+|"
    r"(?:実際(?:には|は|に)|私(?:自身)?は|私の(?:指示|希望|判断|依頼)は|こちらとしては|本当は|やはり|やっぱり)[、,: ]*)"
)
_EN_PREFIX = r"(?:(?:please|now|let's|(?:can|could|would) (?:we|you)|i(?:'d like to| would like to| (?:still |actually )?want to)?) )*"
_EN_NEG = r"do not |don't |never |not "
_EN_OPEN = rf"{_EN_PREFIX}(?:{_EN_NEG})?(?:{_EN_KEEP}|{_EN_DROP}|set|put|leave|bring|go)\b"
_EN_ACTION = re.compile(
    rf"^{_EN_PREFIX}(?P<neg>{_EN_NEG})?(?:(?P<keep>{_EN_KEEP})|(?P<drop>{_EN_DROP}))\b\s*(?P<target>.*)$"
)
_EN_SEPARABLE = re.compile(
    rf"^{_EN_PREFIX}(?P<neg>{_EN_NEG})?(?:(?P<keep>bring) (?P<object>.+?) back|"
    r"(?:set|put|leave) (?P<ignored>.+?) (?:aside|out|on hold|alone))$"
)
_EN_PASSIVE = re.compile(
    r"^(?P<target>.+?)\s*(?:[:,]\s*| (?:is |remains |should be |has been )+)"
    r"(?P<neg>not )?(?:(?P<keep>kept|retained|active|continued|keep|continue)|"
    r"cancel(?:l?ed)?|withdrawn?|retracted|dropped|abandoned|drop|ignored)$"
)
_EN_SPLIT = re.compile(rf"(?:,\s*|\s+(?:and|but|then|while|instead)\s+)(?={_EN_OPEN})")
_EN_END = re.compile(
    r"[,—–]|\s+-\s+|\s+(?:then|to|without|so|but|while|instead of|rather than)\s+|"
    r"\s+and\s+(?=(?:add|explain|show|give|draw|write|tell|make|describe|try|change|suggest|"
    r"introduce|include|use|check|find|see|ask|build|create|say|briefly|please)\b)"
)
_JA_ACTION = re.compile(
    r"^(?P<target>.*?)(?:について|の方)?(?:には?|へ|は|を|だけ|も)?"
    r"(?:話を)?(?:、|,)?(?:そのまま)?"
    r"(?:(?P<keep>継続|続行|再開|続け|続き|戻|維持|採用|進め|残し|残す|有効)|"
    r"(?P<drop>撤回|中止|中断|終了|破棄|削除|取り?消|取り?下げ|取り?やめ|キャンセル|"
    r"却下|無視|忘れ|やめ|止め|捨て|廃止|見送|なしに|置いてお|脇に置|棚上げ))(?P<ending>.*)$"
)
_JA_NEG = re.compile(r"^(?:は|を|し|さ|せ|ら|り|る|す|の|て|で|必要|く|欲しく|ほしく|こと|たく|え)*"
                     r"(?:無し|な[いく]|ず|ません|ぬ|やめ|止め)")
# An attributive past verb inside a description is not an instruction.
# For example, 忘れた旅人 describes a traveller who forgot something.
_JA_MODIFIER = re.compile(r"^(?:し|っ|れ|い|てい|してい)?た[一-鿿々ァ-ヺー]")
_JA_SEP = re.compile(r"(?:[、,]|(?:けれども|けど|一方で|その代わり|しかし))\s*")
_EN_CURRENT = re.compile(
    r"(?:(?:the |our |my )?(?:this|current|same|original|main|primary|present|first|above|following|previous|earlier|initial|that)"
    r"(?: (?:current|original|first|main|earlier|previous|initial))?(?: (?:one|request|task|prompt|plan|idea|topic|proposal|question|version|option|project|instruction|draft))?|"
    r"it|the (?:request|task|prompt|plan|topic))"
)
_EN_OTHER = re.compile(
    r"(?:(?:the |our |my |an? |that )?(?:alternative|alternate|other|second|backup|different|secondary|another|new)"
    r"(?: (?:one|request|task|prompt|plan|idea|topic|proposal|question|version|option|project|instruction|draft))?)"
)
_JA_CURRENT = re.compile(r"(?:(?:この|その|元の|もとの|今の|現在の|今のこの|今回の|最初の|本来の|前の|先ほどの|先の|当初の|こちらの|本|上の|以下の)?"
                         r"(?:依頼|お願い|リクエスト|案|話題|話|件|質問|指示|計画|企画|提案|タスク|方針|作業)|これ|それ|こちら|本件|元案)")
_JA_OTHER = re.compile(r"(?:別|別の|ほかの|他の|もう一つの|もうひとつの|もう一方の|第二の|代わりの|代替|代替の|別途の|新しい)"
                       r"(?:依頼|お願い|提案|リクエスト|案|話題|話|件|質問|指示|計画|企画|タスク|方針|方|ほう)?|代案|もう一方|あちら")


def _role(target: str) -> str:
    if not target or _EN_CURRENT.fullmatch(target) or _JA_CURRENT.fullmatch(target):
        return "current"
    if _EN_OTHER.fullmatch(target) or _JA_OTHER.fullmatch(target):
        return "alternative"
    return "named"


def _clauses(text: str):
    for sentence in re.split(r"[.;!?。\n]+", text):
        # A comma may separate two commands, or just a Japanese topic
        # particle from its predicate. Keep the latter attached.
        sentence = re.sub(r"([はをもにへ])[、,]\s*", r"\1", sentence)
        for part in _EN_SPLIT.split(sentence):
            pieces = _JA_SEP.split(part) if re.search(r"[ぁ-ん一-鿿]", part) else [part]
            for piece in pieces:
                piece = re.sub(r"^(?:and |but |then |instead |ただし|そして|でも|一方、?)", "", piece.strip(" ,、"))
                if ":" in piece:
                    command, description = piece.split(":", 1)
                    if _EN_ACTION.fullmatch(command) and description.strip():
                        yield command
                        piece = description.strip()
                if piece:
                    yield piece


def _action(clause: str) -> tuple[str, str] | None:
    # A speaker frame qualifies the act. Keep it out of the noun phrase.
    clause = _SPEAKER.sub("", clause, count=1)
    match = _EN_ACTION.fullmatch(clause) or _EN_PASSIVE.fullmatch(clause)
    if match:
        target = _EN_END.split(match["target"], maxsplit=1)[0].strip(" :")
        target = re.sub(r"^with ", "", target)
        target = re.sub(r" (?:please|instead|going|alive|active|as is|for now)$", "", target)
        keep = bool(match["keep"]) != bool(match["neg"])
    elif match := _EN_SEPARABLE.fullmatch(clause):
        target = match["object"] or match["ignored"]
        keep = bool(match["keep"]) != bool(match["neg"])
    elif match := _JA_ACTION.fullmatch(clause):
        if _JA_MODIFIER.match(match["ending"]) or (match["drop"] == "忘れ" and match["ending"].startswith("物")):
            return None
        target = match["target"].strip(" 、,")
        if _role(target) == "named":
            target = re.sub(r"の(?:話|件|依頼|案|部分)$", "", target)
        keep = bool(match["keep"]) != bool(_JA_NEG.match(match["ending"]))
    else:
        return None
    return ("continue" if keep else "withdraw"), target


def _outside_quotes(text: str) -> tuple[str, bool] | None:
    """Preserve governed labels. Reports form a boundary, even with punctuation inside.

    Scan whole, balanced spans. An inner quote, contraction or an action in a
    report cannot reopen the outer speaker's command. Reject malformed spans
    instead of interpreting any trailing fragment as an instruction.
    """
    parts, stack = [], []
    start = end = 0
    quoted = False
    for pos, char in enumerate(text):
        if (char in "'’" and pos and pos + 1 < len(text)
                and text[pos - 1].isalnum() and text[pos + 1].isalnum()):
            continue
        if stack and stack[-1] == char:
            stack.pop()
            if stack:
                continue
            quoted = True
            label = text[start + 1:pos].strip()
            before, after = text[:start].rstrip(), text[pos + 1:].lstrip()
            governed = (_EN_OBJECT.search(before) or _JA_OBJECT.match(after))
            if governed:
                if (not label or len(label) > 96 or _NOT_LABEL.search(label)
                        or _action(label) or _CHANGE.search(label)):
                    return None
                parts.append(label)
            else:
                parts.append(". ")
            end = pos + 1
        elif char in _QUOTES:
            if not stack:
                parts.append(text[end:pos])
                start = pos
            if len(stack) >= 4:
                return None
            stack.append(_QUOTES[char])
        elif char in _QUOTES.values():
            return None
    if stack:
        return None
    parts.append(text[end:])
    return "".join(parts).replace("’", "'"), quoted


def parse_intent(question: str) -> RecallIntent:
    """Bind actions to local targets. Never infer an unnamed alternative by elimination."""
    if not question or len(question) > 2048:
        return RecallIntent("ambiguous")
    outside = _outside_quotes(normalize_name(question))
    if outside is None:
        return RecallIntent("ambiguous")
    text, quoted = outside
    text = re.sub(r"[^\S\n]+", " ", text).strip()
    if not text or _UNCERTAIN.search(text):
        return RecallIntent("ambiguous")
    roles = {}
    labels = {}
    named = {}
    body = []
    for clause in _clauses(text):
        label, separator, description = clause.partition(":")
        role = _role(label.strip())
        if separator and label.strip() and role != "named":
            if role in labels or not description.strip() or _action(description.strip()):
                return RecallIntent("ambiguous")
            labels[role] = description.strip()
            continue
        action = _action(clause)
        if action is None:
            if _CHANGE.search(clause):
                return RecallIntent("withdraw")
            # Unknown or reported directive syntax cannot fall through as cues.
            if re.search(r"\b(?:never|not|don't|instead|no longer|withdraw\w*|cancel\w*|ignore|forget|"
                         r"disregard|retract\w*|abandon\w*|stop|drop|skip)\b|戻ら|撤回|無視|取り?消|取り?下げ|やめて", clause):
                return RecallIntent("ambiguous")
            body.append(clause)
            continue
        decision, target = action
        role = _role(target)
        choices, key = (named, target) if role == "named" else (roles, role)
        if key in choices and choices[key] != decision:
            return RecallIntent("ambiguous")
        choices[key] = decision

    current, alternative = roles.get("current"), roles.get("alternative")
    wanted = [target for target, choice in named.items() if choice == "continue"]
    dropped = tuple(target for target, choice in named.items() if choice == "withdraw")
    if labels:
        chosen = [key for key, value in roles.items() if key in labels and value == "continue"]
        if body or named or len(chosen) != 1:
            return RecallIntent("ambiguous", current=current, alternative=alternative)
        return RecallIntent("continue", labels[chosen[0]], False,
                            tuple(v for k, v in labels.items() if roles.get(k) == "withdraw"),
                            current, alternative)
    if len(wanted) > 1 or wanted and current == "continue":
        return RecallIntent("ambiguous")
    if wanted:
        if current == "withdraw" and body:
            dropped += (". ".join(body),)
        return RecallIntent("continue", wanted[0], True, dropped, current, alternative)
    content = ". ".join(body)
    if current == "withdraw" or not current and (dropped or alternative == "continue"):
        return RecallIntent("withdraw", current=current, alternative=alternative, excluded=dropped)
    if quoted and not roles and not named:
        return RecallIntent("ambiguous", reported_only=True)
    if not content:
        return RecallIntent("ambiguous", current=current, alternative=alternative)
    return RecallIntent("continue" if roles else "neutral", content, False, dropped, current, alternative)
