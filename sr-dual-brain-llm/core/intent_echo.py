"""Bounded EN/JA directives and question roles. No transcript, embedding or draft."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .memory_scope import normalize_name
from .prefrontal_cortex import PrefrontalCortex, RECALL_OWNER_JA
from .question_ownership import (
    QuestionLink, directive_intro, guest_pause, guest_request, resolve_question, resume_question,
)


@dataclass(frozen=True)
class RecallIntent:
    disposition: str
    content: str = ""
    named: bool = False
    excluded: tuple[str, ...] = ()
    current: str | None = None
    alternative: str | None = None
    reported_only: bool = False
    source_only: bool = False
    question_only: bool = False
    next_question: QuestionLink | None = None

    @property
    def blocked(self) -> bool:
        return self.disposition in {"withdraw", "ambiguous"}

    def summary(self) -> dict:
        """Log roles, never the requests, topic names or quoted text."""
        return {"disposition": self.disposition, "current": self.current,
                "alternative": self.alternative, "named": self.named, "excluded": len(self.excluded),
                **({"question_only": True} if self.question_only else {})}


_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』", "`": "`", "«": "»", "‹": "›"}
_NOT_LABEL = re.compile(r"""[.;!?。,、:\n"“”‘’「」『』«»‹›\x60]|(?<!\w)'|'(?!\w)""")
_UNCERTAIN = re.compile(
    r"\b(?:maybe|perhaps|possibly|unsure|uncertain|undecided|not (?:yet )?(?:decided|sure)|"
    r"whether|either|should (?:we|i)|if (?:we|i|you)|which (?:one|request|idea)|"
    r"can't decide|cannot decide|for example|hypothetically|suppose|translate|translation)\b"
    r"|\b(?:still deciding|haven't (?:yet )?decided|can't (?:choose|tell)|not clear|up in the air)\b"
    r"|どちら|どっち|迷って|決めかね|決めていな|決められな|決めてな|判断がつか|かどうか|未定|未決|保留"
    # A translator marked as actor or patient is not a request to translate.
    r"|かもしれ|例えば|たとえば|翻訳(?![者家][がを])|訳して"
)
_CHANGE = re.compile(
    r"\b(?:(?:switch|change) (?:the )?(?:topics?|subjects?|focus)|(?:new|different|another) topic|"
    r"start (?:over|afresh)|move on|never mind|nevermind|scratch that|forget (?:it|everything))\b"
    r"|話題を変|話を変|別の話|別件に|新しい話題|なかったことに|白紙に戻"
)
_EN_KEEP = (r"keep|continue|retain|resume|revisit|revive|return to|back to|go back to|bring back|pick up|"
            r"carry on with|proceed with|go ahead with|stick (?:to|with)|follow up on|work on")
_EN_DROP = (r"cancel|withdraw|retract|drop|abandon|discard|scrap|ignore|disregard|forget|shelve|"
            r"stop(?: working on)?|skip|ditch|reject|set aside|put aside|leave out|pause|suspend|"
            r"hold off on|move on from|no (?:more|further) (?:work on|discussion of)|put an end to|"
            r"retire|postpone|defer|omit|put off|pass on|(?:that's |that is )?enough (?:about|of)|"
            r"we can do without")
_EN_CONTROL = re.compile(rf"\b(?:{_EN_KEEP}|{_EN_DROP}|set aside|leave|put|work|resum\w*|cancel\w*)\b")
# Uncertainty about a decision differs from a factual question inside a
# task. Exempt only bounded nominal and interrogative contexts, and never
# exempt an action, quoted material or an additional marker of indecision.
_FACTUAL = re.compile(
    r"\b(?:check|determine|confirm|test|verify|measure|establish|find out) whether(?! to\b)\b|"
    r"\b(?:how|what|which|when|who|where|why)(?: [\w-]+){0,4} should (?:we|i)\b|"
    r"\b(?:the|an?|this|that|our|my) (?:[\w-]+ ){0,3}translation\b(?! of\b)"
)
# Admit single, finite descriptions without interpreting the actor as
# the speaker. A qualified noun is required on at least one side.
_JA_HEAD = r"[一-鿿々ァ-ヺー]{2,12}"
_JA_PHRASE = rf"{_JA_HEAD}(?:の{_JA_HEAD})?"
_JA_PROGRESSIVE = r"て(?:い(?:る|た|ます|ました)|おりま(?:す|した))"
_JA_ACTIVITY = re.compile(
    rf"(?:[一-鿿々]の{_JA_HEAD}|{_JA_PHRASE})(?:は|が){_JA_PHRASE}を"
    rf"(?:控え{_JA_PROGRESSIVE}|進め(?:た|ます|ました|{_JA_PROGRESSIVE}))[。.]?"
)
# A description of forgetting is not a request to discard an episode.
# Require both finite clauses, the second explicitly asking for a reminder.
_JA_REMINDER = re.compile(
    rf"(?:例の|あの|前の)?(?P<subject>{_JA_PHRASE}(?:の{_JA_HEAD})?)を忘れ(?:た|ました)[。.]"
    r"\s*(?:もう一度|改めて|もう一回)教えて(?:ください|くれる|もらえますか)?[。.?]?"
)
_JA_SELF_OR_TASK = re.compile(
    r"私|僕|俺|我|自分|当方|弊社|当社|当店|当校|一人称|指示|希望|方針|依頼|意向|判断|決定|"
    r"撤回|中止|中断|終了|無視|継続|再開|保留|検討|話題|議論|別案|本件|今|前回|次回|当面|予定"
)
# A translation can be a work product governed by a second, finite
# predicate. A request to perform the translation is still protected.
_JA_PRODUCT = re.compile(
    rf"(?:(?:これ|それ|{_JA_PHRASE})(?:は|が))?(?:{_JA_PHRASE}(?:に|で))?"
    r"(?P<product>翻訳)を(?:任せ(?:る|た|ます|ました)|(?:注文|発注|購入|納品|出版|校正|管理|提出|担当|販売)"
    r"(?:する|した|します|しました|したほうがいい))(?:か|かな)?[。.?]?"
)
_EN_TRANSITIVE = re.compile(r"(?P<modal>should (?:we|i)) [a-z]{3,} (?:an? |the )?[a-z]{3,}\?")
_EN_STOP_EVENT = re.compile(
    r"(?:(?:why|when|where|how) )?(?:can|could|does|did|will|would) (?:an?|the) ([a-z]{3,}) stop\?"
)
_EN_STOP_LOCATION = re.compile(
    r"(?:is there|where is|how far is) (?:a|the|our|this|that) [a-z-]+ stop"
    r"(?: (?:at|in|on|near|by) (?:the |a |our )?[a-z-]+)?[?]"
)
# A single factual question can describe a failed process or ask for
# operating instructions. A decision about the conversation is excluded.
_EN_NEGATIVE_EVENT = re.compile(
    r"why (?:is|are|was|were) (?:my|the|an?|our) (?:[a-z-]+ ){1,3}not [a-z-]{2,}ing\?"
)
_JA_STOP_METHOD = re.compile(rf"{_JA_PHRASE}を止める(?:方法|手順)(?:は|を教えて(?:ください)?)\?")
_EN_DECISION = re.compile(
    r"\b(?:this|that|them|something|anything|nothing|both|either|another|other|our|your|"
    r"choices?|topics?|projects?|versions?|requests?|proposals?|tasks?|plans?|ideas?|options?|"
    r"now|here|there|later|back|again|talk|discuss|change|switch|stay|choose|decide|wait|proceed)\b"
)


def _event_statement(text: str) -> bool:
    return bool("の" in text and _JA_ACTIVITY.fullmatch(text) and not _JA_SELF_OR_TASK.search(text))


_EN_WAIT = re.compile(r"^(?P<object>.+?) (?:can|will have to|should) wait(?: for\b.*| until\b.*)?$")
_EN_OBJECT = re.compile(rf"\b(?:{_EN_KEEP}|{_EN_DROP})(?: the)?$")
_JA_OBJECT = re.compile(r"^(?:の(?:話|件|案|依頼))?(?:について|に関して)?(?:には?|を|は|へ|だけ)(?:、|,)?"
                        rf"(?:そのまま|{RECALL_OWNER_JA})?"
                        r"(?:継続|続行|再開|続け|引き続き|戻|撤回|中止|取り?消|取り?下げ|やめ|維持|進め|採用|残す|"
                        r"キャンセル|却下|無視|見送|中断|終了|廃止|打ち切)")
# Remove a first-person frame only at the start of its own clause. Neither a
# third-person report nor an embedded possessive licenses an imperative.
_SPEAKER = re.compile(
    r"^(?:(?:my (?:own )?(?:instruction|decision|request|choice|intention)(?: is(?: to)?)?|"
    r"i (?:say|ask you to|intend to)|i(?:'ve| have)? decided to)[:,]?\s+|"
    r"(?:personally|actually|as for me|in fact|on my end|for my part)[,:]?\s+|"
    r"(?:実際(?:には|は|に)|(?:私|僕|こちら)(?:自身|として)?は|(?:今の)?(?:私|僕|こちら)の"
    r"(?:指示|希望|判断|依頼|意向|決定)(?:では|は)|個人的には|次は|本当は|やはり|やっぱり)[、,: ]*)"
)
# Use a proposal as a local operator only. A title can contain the same words.
_EN_PROPOSAL = r"let(?:'s| us)"
_EN_PREFIX = rf"(?:(?:please|now|{_EN_PROPOSAL}|(?:can|could|would) (?:we|you)|i(?:'d like to| would like to| (?:still |actually )?want to)?) )*"
_EN_NEG = r"(?:do not|don't|no longer) (?:(?:wish|want) to )?|never |not |would rather not "
_EN_OPEN = rf"{_EN_PREFIX}(?:{_EN_NEG})?(?:{_EN_KEEP}|{_EN_DROP}|set|put|leave|bring|go)\b"
_EN_ACTION = re.compile(
    rf"^{_EN_PREFIX}(?P<neg>{_EN_NEG})?(?:(?P<keep>{_EN_KEEP})|(?P<drop>{_EN_DROP}))\b\s*(?P<target>.*)$"
)
_EN_SEPARABLE = re.compile(
    rf"^{_EN_PREFIX}(?P<neg>{_EN_NEG})?(?:(?P<keep>bring) (?P<object>.+?) back|"
    r"(?:set|put|leave) (?P<ignored>.+?) (?:aside|out|on hold|alone)(?: (?:of|for) .+)?)$"
)
_EN_PASSIVE = re.compile(
    r"^(?P<target>.+?)\s*(?:[:,]\s*| (?:is |remains |should be |has been )+)"
    r"(?P<neg>not )?(?:(?P<keep>kept|retained|active|continued|keep|continue)|"
    r"cancel(?:l?ed)?|withdrawn?|retracted|dropped|abandoned|drop|ignored)$"
)
_EN_REPORTED = re.compile(
    rf"\b(?:said|says|wrote|writes|asked|suggests?|requested|recommended|told|wants|"
    rf"(?:his|her|their) (?:decision|instruction) is)(?: (?:me|us|you))?(?: to| that)? "
    rf"(?:please )?(?:{_EN_KEEP}|{_EN_DROP})\b"
)
_EN_END = re.compile(
    r"[,—–]|\s+-\s+|\s+(?:then|to|without|so|but|while|instead of|rather than)\s+|"
    r"\s+and\s+(?=(?:add|explain|show|give|draw|write|tell|make|describe|try|change|suggest|"
    r"introduce|include|use|check|find|see|ask|build|create|say|briefly|please)\b)"
)
# Skip attributive verbs inside the noun phrase so a later instruction
# remains visible, including a request to drop a forgotten object.
_JA_PAST = r"(?:し|っ|れ|い|られ|され|してい|てい|られてい|されてい)?た[一-鿿々ァ-ヺー]"
_JA_RETURN_STATUS = re.compile(
    r"[ぁ-ん一-鿿々ァ-ヺー]{1,24}(?:が|は)(?:まだ|もう|すでに|なかなか)?"
    r"戻って(?:い(?:る|た|ます|ない|ません)|こない|きません|きてい(?:ない|ません))(?:ね|よ)?"
)
_JA_ACTION = re.compile(
    r"^(?P<target>.*?)(?:について|の方)?(?:には?|へ|は|を|だけ|も)?"
    r"(?:話を)?(?:、|,)?(?:そのまま)?"
    r"(?:(?P<keep>継続|続行|再開|続け|引き続き|(?<!手)続き|戻|維持|採用|進め|残し|残す|有効)|"
    r"(?P<drop>撤回|中止|中断|終了|破棄|削除|取り?消|取り?下げ|取り?やめ|キャンセル|"
    r"却下|無視|忘れ(?!物)|やめ|止め|捨て|廃止|白紙に戻|見送|見合わ|打ち切|おしまいに|終わりに|"
    r"ここまで(?=$|に(?:し|する)|で(?:す|結構|終)|と(?:し|する))|後回し|休止|触れ(?:ない|ず|ません)|扱わ(?:ない|ず)|控え(?:て|る|よう)|"
    rf"なしに|置いてお|脇に置|棚上げ))(?!{_JA_PAST})(?P<ending>.*)$"
)
_JA_NEG = re.compile(r"^(?:は|を|し|さ|せ|ら|り|る|す|の|て|で|必要|く|欲しく|ほしく|こと|たく|え)*"
                     r"(?:無し|な[いくし]|ず|ません|ぬ|やめ|止め)")
_JA_NO_INTENT = re.compile(
    r"^(?:する|させる|る|す|りたい|したい)?(?:気|つもり|意向|考え|意思|予定|必要)(?:は|が|も)?"
    r"(?:もう|今は|全く|まったく|一切)?(?:無い|ない|ありません)"
)
_JA_REPORTED = re.compile(r"(?:と|って)(?:言|書|語|伝|頼|記|のこと|聞|報告)")
_JA_DISAVOW = re.compile(r"^(?:を|は)(?:、|,)?(?:取り?消し|取り?消す|撤回)(?:する|して|します)?(?:[\s。.!]|$)")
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


# A refusal may state a preference, postpone work, or close discussion.
# Require a local predicate and a governed subject. A bare time expression,
# an occurrence of "enough", or a reference to a later date is not a veto.
_EN_DISCUSS = r"(?:discuss|pursue|revisit|work on|talk about|return to)"
_EN_CLOSING = (
    r"(?:(?:i|we)(?: have|'ve) (?:no (?:more |further )?(?:interest in|use for)|had (?:enough|(?:my|our) fill) of|"
    r"spent (?:quite )?enough time on)|"
    r"(?:i(?: am|'m)|we(?: are|'re)) (?:all )?(?:done|finished|through) with|"
    rf"{_EN_PROPOSAL} (?:draw a line under|call it a day (?:on|for))|"
    r"(?:i|we) (?:wouldn't|would not|won't|will not|don't want to) spend (?:any )?(?:more|further) time on|"
    rf"(?:(?:i|we)(?:'d| would) (?:rather not|prefer not to)|(?:i|we) needn't|no need to) {_EN_DISCUSS})"
)
_EN_SET = (
    rf"(?:(?:i|we)(?:(?:'d| would) (?:prefer to|rather)|'ll| will| can)|please|{_EN_PROPOSAL}|"
    r"(?:can|could|would) (?:you|we))"
)
_EN_DEFER = r"(?:for (?:another day|another time|later|some other time)|until (?:later|tomorrow|next (?:week|month|year|spring|summer|autumn|winter)))"
_EN_SPLIT = re.compile(
    rf"(?:,\s*|\s+(?:and|but|then|while|instead)\s+)(?=(?:{_EN_OPEN}|{_EN_CLOSING}\b|"
    rf"(?:{_EN_SET} )?(?:leave|save|set|put)\b))"
)
_EN_CLOSING_NAME = re.compile(rf"\b{_EN_CLOSING}(?: the)?$")
_EN_LATER_START = re.compile(r"\b(?:leave|save|set|put)(?: the)?$")
_EN_LATER_END = re.compile(rf"^(?:{_EN_DEFER}|aside|on hold|on ice|to one side)\b")
_EN_FINISH = re.compile(rf"^(?:i think )?{_EN_CLOSING} (?P<object>.+?)(?: (?:for )?(?:today|now|tonight))?$")
_EN_POSTPONE = re.compile(
    rf"^(?:i think )?(?:{_EN_SET} )?(?:(?:set|put) (?P<aside>.+?) (?:aside|on hold|on ice|to one side)(?: for (?:now|today|the foreseeable future))?|"
    rf"(?:leave|save) (?P<later>.+?) {_EN_DEFER})$"
)
# In a declarative, a topic can itself be the grammatical subject of
# deferral. Inverted questions and physical actions remain separate.
_EN_TOPIC_STATE = re.compile(
    r"^(?:i think )?(?P<object>(?:the|this|that|our|my) [a-z][a-z' -]{1,95}?) "
    r"(?:(?:can|could|should) (?:come off (?:our|the) agenda|take a back seat|wait(?: a (?:little|while|bit))?)|"
    r"(?:is|are) off the table|(?:has|have) had (?:quite )?enough of (?:our|my) attention)(?: now| for now)?$"
)
_EN_PREFERENCE = re.compile(
    rf"^(?:(?:i|we)(?:'d| would) rather we left (?P<later>.+?) {_EN_DEFER}|"
    r"(?:i|we)(?:'d| would) like (?P<aside>.+?) left alone(?: for (?:the day|now|today))?)$"
)
_JA_END_DISCUSSION = (
    r"(?:について|に関して|の(?:話|件|議論|検討|相談))?(?:には|を|は|も)"
    r"(?:(?:今日|今|今回|当面|しばらく)(?:は|のところは)?|これ以上|もう|ひとまず|いったん)?"
    r"(?:(?:の)?(?:話|議題|候補|検討|予定)(?:の対象)?から外(?:して(?:ください)?|そう|します|す)|"
    r"(?:この(?:へん|辺)で|そろそろ)?(?:切り上げ|終わりにし)(?:よう|て(?:ください)?|ます|ましょう)|"
    r"(?:取り上げ|話さ|触れ|扱わ|掘り下げ|言及し|検討し|進め|続け|やら|し)"
    r"(?:なくて(?:も)?(?:いい|良い|結構)|ずに(?:おこう|しましょう|しておいて))|"
    r"(?:また(?:今度|後日)|後日|次回|明日以降)(?:に(?:して|しよう|しましょう|回そう|回して)|で(?:いい|結構))?)"
    r"(?:です|だ|よ|ね|よね|ください)?$"
)
_JA_CLOSING = re.compile(r"^(?P<object>.+?)" + _JA_END_DISCUSSION)
_JA_TOPIC_STATE = re.compile(
    r"^(?P<object>.+?)(?:について|に関して|の(?:話|件|議論|相談))?(?:は|を|も)"
    r"(?:(?:もう|ここらで|この辺で)(?:いい|十分|結構)(?:かな)?|"
    r"(?:ここで|このあたりで|この辺で)(?:手を引こう|(?:お開き|一区切り)にし(?:よう|ましょう))|"
    r"(?:これくらい|これぐらい)にしてお(?:こう|きます)|(?:いったん|一旦|当面)お休みで|"
    r"(?:また別の日|別の機会|またの機会|(?:また)?(?:次の機会|時間(?:の|が)ある(?:とき|時)))"
    r"(?:でお願い|に(?:改めましょう|しよう|しましょう)?)|(?:当面|しばらく)(?:は)?いいや|"
    r"気が向いた(?:とき|時)にまた)(?:です|だ|します)?(?:よ|ね|よね)?$"
)
_EN_RELAY = re.compile(
    r"\b(?:said|wrote|says|writes|(?:told|asked) (?:me|us)|heard (?:her|him|them) say|"
    r"(?:he|she|they) (?:decided|voted)) (?:that |to )?"
)
_EN_REPORTED_CLOSE = re.compile(rf"^(?:{_EN_PROPOSAL} (?:not )?)?(?:{_EN_KEEP}|{_EN_DROP}|close)\b")
_EN_DISAVOWED_REPORT = re.compile(
    r"(?:the|that|this) (?:note|message|report) about (?:a |the )?(?:cancellation|withdrawal) (?:was|is) (?:wrong|incorrect)"
)
_JA_ATTRIBUTION = re.compile(r"(?:(?:だ)?そう(?:だ|です)|だそう|らしい(?:です)?|とのこと(?:です)?)$")
# A backshifted first-person statement is evidence about a speaker only
# inside an attributed report. Do not turn a past fact into a current act.
_EN_BACKSHIFT = re.compile(
    r"^(?:i was|we were) (?:all )?(?:done|finished|through) with .+$"
)
_EN_OTHER_CLOSING = re.compile(
    r"^(?:she|he|they)(?:(?: is| was| were| are|'s|'re) (?:all )?(?:done|finished|through) with|"
    r"(?: has| have| had|'ve|'s) (?:had (?:enough|(?:their|his|her) fill) of|spent enough time on|"
    r"no (?:more |further )?(?:interest in|use for)))\b"
)
_JA_RELAY = re.compile(r"^(?:彼女|彼|先方|相手|他の人)の(?:意向|希望|判断|決定)(?:では|で|によれば)")


def _soft_stop(clause: str) -> str | None:
    if match := _EN_FINISH.fullmatch(clause) or _EN_TOPIC_STATE.fullmatch(clause):
        return match["object"].strip(" ,")
    if match := _EN_POSTPONE.fullmatch(clause) or _EN_PREFERENCE.fullmatch(clause):
        return match["aside"] or match["later"]
    if match := _JA_CLOSING.fullmatch(clause) or _JA_TOPIC_STATE.fullmatch(clause):
        return match["object"].strip(" 、,")
    return None


def _reports_stop(clause: str) -> bool:
    # Only suppress a report. A quoted or third-person preference never
    # supplies a positive decision or a target to the surrounding speaker.
    relay = _EN_RELAY.search(clause)
    text = clause[relay.end():] if relay else clause
    if _EN_OTHER_CLOSING.match(text) or _EN_DISAVOWED_REPORT.fullmatch(clause):
        return True
    if relay and (_EN_REPORTED_CLOSE.match(text) or _EN_BACKSHIFT.fullmatch(text) or _soft_stop(text)):
        return True
    attributed = _JA_ATTRIBUTION.search(clause)
    if attributed:
        stated = clause[:attributed.start()]
        if _soft_stop(stated) or _JA_ACTION.fullmatch(stated):
            return True
    if (_JA_RELAY.match(clause) and _soft_stop(clause)) or re.search(
            r"(?:と|って)は(?:言って|決めて|頼んで)(?:いない|ない|いません)$", clause):
        return True
    report = _JA_REPORTED.search(clause)
    return bool(report and (_JA_ACTION.fullmatch(clause) or _soft_stop(clause[:report.start()])))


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
                if piece and piece != "引き続き":
                    yield piece


def _action(clause: str, *, labels: tuple[str, ...] = ()) -> tuple[str, str] | None:
    # A speaker frame qualifies the act. Keep it out of the noun phrase.
    if not clause.startswith(labels):
        clause = _SPEAKER.sub("", clause, count=1)
        # A leading adverb cannot mask a later decision, including a veto.
        clause = clause.removeprefix("引き続き").lstrip()
    if subject := _soft_stop(clause):
        return "withdraw", subject
    if _JA_RETURN_STATUS.fullmatch(clause):
        return None
    match = _EN_ACTION.fullmatch(clause) or _EN_PASSIVE.fullmatch(clause)
    if match:
        target = _EN_END.split(match["target"], maxsplit=1)[0].strip(" :")
        target = re.sub(r"^with ", "", target)
        target = re.sub(r" (?:please|instead|going|alive|active|as is|for now)$", "", target)
        keep = bool(match["keep"]) != bool(match["neg"])
    elif match := _EN_SEPARABLE.fullmatch(clause):
        target = match["object"] or match["ignored"]
        keep = bool(match["keep"]) != bool(match["neg"])
    elif match := _EN_WAIT.fullmatch(clause):
        return "withdraw", match["object"]
    elif match := _JA_ACTION.fullmatch(clause):
        target = match["target"].strip(" 、,")
        if _role(target) == "named":
            target = re.sub(r"^(?:この間|こないだ|例|さっき|先ほど|以前|前回)の", "", target)
            target = re.sub(r"の(?:話|件|依頼|案|部分)?$", "", target)
        negative = _JA_NEG.match(match["ending"]) or _JA_NO_INTENT.match(match["ending"])
        keep = bool(match["keep"]) != bool(negative)
    else:
        return None
    return ("continue" if keep else "withdraw"), target


def _outside_quotes(text: str) -> tuple[str, bool, tuple[str, ...]] | None:
    """Preserve governed labels. Reports form a boundary, even with punctuation inside.

    Scan whole, balanced spans. An inner quote, contraction or an action in a
    report cannot reopen the outer speaker's command. Reject malformed spans
    instead of interpreting any trailing fragment as an instruction.
    Only this scanner can insert the reserved NUL marking a report.
    """
    parts, stack, protected = [], [], []
    start = end = 0
    quoted = False
    for pos, char in enumerate(text):
        if (char in "'’" and pos and pos + 1 < len(text)
                and text[pos - 1].isascii() and text[pos + 1].isascii()
                and text[pos - 1].isalnum() and text[pos + 1].isalnum()):
            continue
        if stack and stack[-1] == char:
            stack.pop()
            if stack:
                continue
            quoted = True
            label = text[start + 1:pos].strip()
            before, after = text[:start].rstrip(), text[pos + 1:].lstrip()
            governed = (_EN_OBJECT.search(before) or _JA_OBJECT.match(after)
                        or _EN_CLOSING_NAME.search(before)
                        or (_EN_LATER_START.search(before) and _EN_LATER_END.match(after))
                        or re.match(_JA_END_DISCUSSION, re.split(r"[.。!?]", after, maxsplit=1)[0]))
            if governed and not (_JA_DISAVOW.match(after) and _action(label)):
                if (not label or len(label) > 96 or _NOT_LABEL.search(label)
                        or _action(label) or _CHANGE.search(label)):
                    return None
                parts.append(label)
                protected.append(label.replace("’", "'"))
            else:
                parts.append("\0")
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
    return "".join(parts).replace("’", "'"), quoted, tuple(protected)


def _bound_question(masked: str, previous: QuestionLink | None) -> RecallIntent | None:
    frame = resolve_question(masked, previous)
    if frame is None:
        return None
    if frame.event is not None:
        return RecallIntent("neutral", frame.event, question_only=True)
    if frame.ordinary:
        return RecallIntent("neutral", frame.ordinary)
    return RecallIntent("ambiguous", reported_only=True, next_question=frame.next_turn)


def _after_greeting(masked: str) -> str:
    """Skip only a complete social prefix when looking for a speaker."""
    for boundary in reversed(list(re.finditer(r"[。.!?、,\n]+", masked[:97]))):
        tail = masked[boundary.end():].strip()
        if tail and PrefrontalCortex.is_social_pause(masked[:boundary.start()]):
            return tail
    return masked


def _guest_request_body(text: str) -> str:
    """A complete social aside around a question need not be repeated verbatim."""
    text = _after_greeting(text)
    start = max(0, len(text) - 97)
    for boundary in re.finditer(r"[。.!?]", text[start:]):
        end = start + boundary.end()
        if PrefrontalCortex.is_social_pause(text[end:].strip()):
            return text[:end]
    return text


def _guest_turn(owner: QuestionLink, tail: str, labels: tuple[str, ...]) -> RecallIntent:
    """Keep control of an inline request with its guest, even on a parser early exit."""
    if not tail or PrefrontalCortex.is_social_pause(tail):
        return RecallIntent("ambiguous", reported_only=True, next_question=owner)
    request = _guest_request_body(tail)
    text = re.sub(r"[^\S\n]+", " ", request.replace("\0", ". ")).strip()
    # Use the same key as the split-turn directive path. A report or a
    # greeting can surround an imperative but cannot take ownership of it.
    commands = [(part, act) for part in _clauses(text) if (act := _action(part, labels=labels))]
    factual = (_JA_STOP_METHOD.fullmatch(text) or _JA_REMINDER.fullmatch(text)) and not _JA_SELF_OR_TASK.search(text)
    if commands and all(act[0] == "withdraw" for _, act in commands) and not factual:
        return RecallIntent("withdraw")
    if len(commands) == 1:
        part, (decision, target) = commands[0]
        if decision == "continue" and _role(target) == "named":
            text = part
    pause = None if commands else guest_pause(owner, request)
    if pause is None:
        pause = guest_request(owner, text).next_turn
    return RecallIntent("ambiguous", reported_only=True, next_question=pause)


def parse_intent(question: str, *, previous: QuestionLink | None = None) -> RecallIntent:
    """Bind actions to local targets. Never infer an unnamed alternative by elimination."""
    if not question or len(question) > 2048 or "\0" in question:
        return RecallIntent("ambiguous")
    outside = _outside_quotes(normalize_name(question))
    if outside is None:
        return RecallIntent("ambiguous")
    masked, quoted, protected = outside
    # Test the entire act before peeling off a greeting. Splitting
    # "One moment, please" would turn "please" into the guest's request.
    if previous is not None and not quoted and PrefrontalCortex.is_social_pause(masked):
        return RecallIntent("ambiguous", reported_only=True, next_question=previous.paused(social=True))
    if previous and not previous.personal and not quoted:
        # Use the same repeat identity as an inline handoff. A shorter
        # reading may only veto, never grant permission or ignore a stop.
        bare = _guest_request_body(masked)
        if bare != masked:
            veto = _parse_visible(bare, False, (), previous)
            if veto.blocked and veto.next_question and veto.next_question.repeat is not None:
                return veto
    return _parse_visible(masked, quoted, protected, previous)


def _parse_visible(masked: str, quoted: bool, protected: tuple[str, ...],
                   previous: QuestionLink | None) -> RecallIntent:
    text = re.sub(r"[^\S\n]+", " ", masked.replace("\0", ". ")).strip()
    if not text:
        return RecallIntent("ambiguous")
    if not quoted:
        # A reference to the pending question is not a named continue
        # directive. Require the event itself to pass ordinary intent checks.
        if resumed := resume_question(text, previous):
            if resumed.event and parse_intent(resumed.event + "?").disposition == "neutral":
                return RecallIntent("neutral", resumed.event, question_only=True)
            return RecallIntent("ambiguous", reported_only=True, next_question=resumed.next_turn)
    # Capture a veto before handling uncertainty, reports and negation.
    # Personal authority always requires the complete request below.
    owner_text = _after_greeting(masked)
    lead = directive_intro(owner_text)
    if lead and not lead[0].personal:
        if _CHANGE.search(text):
            return RecallIntent("withdraw")
        return _guest_turn(*lead, protected)
    pause = guest_pause(previous, text)
    withheld = RecallIntent("ambiguous", next_question=pause)
    if _UNCERTAIN.search(text):
        if quoted or _EN_CONTROL.search(text):
            return withheld
        factual = {m.end() for m in _FACTUAL.finditer(text)}
        if (m := _EN_TRANSITIVE.fullmatch(text)) and not _EN_DECISION.search(text):
            factual.add(m.end("modal"))
        if (m := _JA_PRODUCT.fullmatch(text)) and not _JA_SELF_OR_TASK.search(text):
            factual.add(m.end("product"))
        if any(m.end() not in factual for m in _UNCERTAIN.finditer(text)):
            return withheld
    if not quoted and _event_statement(text):
        if pause:
            return RecallIntent("ambiguous", reported_only=True, next_question=pause)
        return RecallIntent("neutral", text.rstrip("。."), source_only=True)
    # These forms have special meanings for "forget" and "stop", but
    # remain subject to the same speaker check as any other question.
    if not quoted and (request := _JA_REMINDER.fullmatch(text)) and not _JA_SELF_OR_TASK.search(text):
        return _bound_question(masked, previous) or RecallIntent("neutral", request["subject"])
    if not quoted and (
        (_EN_STOP_EVENT.fullmatch(text) and not _EN_DECISION.search(text))
        or (_EN_STOP_LOCATION.fullmatch(text) and not _EN_DECISION.search(text.removeprefix("is there ")))
        or (_EN_NEGATIVE_EVENT.fullmatch(text) and not _EN_DECISION.search(text)
            and not _EN_CONTROL.search(text) and not re.search(r"\b(?:continu|resum|withdraw|cancel)\w*", text))
        or (_JA_STOP_METHOD.fullmatch(text) and not _JA_SELF_OR_TASK.search(text))
    ):
        return _bound_question(masked, previous) or RecallIntent("neutral", text[:-1])
    # A named continuation still belongs to the speaker who introduced
    # it. Parse the same instruction whether the lead was inline or on
    # the preceding turn. Quoted reports never introduce an owner.
    if lead:
        rest = re.sub(r"[^\S\n]+", " ", lead[1].replace("\0", ". ")).strip()
        if any(_action(part, labels=protected) for part in _clauses(rest)):
            previous, text = lead[0], rest
    roles = {}
    labels = {}
    named = {}
    body = []
    commands = []
    for clause in _clauses(text):
        # Indirect speech cannot select a source. An explicit first-person
        # request ("I want to ...", "I say ...") is still an instruction.
        if (_event_statement(clause)
                or (_EN_REPORTED.search(clause) and not (_EN_ACTION.fullmatch(clause) or _SPEAKER.match(clause)))
                or _reports_stop(clause)):
            quoted = True
            continue
        label, separator, description = clause.partition(":")
        role = _role(label.strip())
        if separator and label.strip() and role != "named":
            if role in labels or not description.strip() or _action(description.strip()):
                return withheld
            labels[role] = description.strip()
            continue
        action = _action(clause, labels=protected)
        if action is None:
            if _CHANGE.search(clause):
                return RecallIntent("withdraw")
            # Unknown or reported directive syntax cannot fall through as cues.
            if re.search(r"\b(?:never|not|don't|instead|no longer|withdraw\w*|cancel\w*|ignore|forget|"
                         r"disregard|retract\w*|abandon\w*|stop|drop|skip)\b|戻ら|撤回|無視|取り?消|取り?下げ|やめて", clause):
                return withheld
            body.append(clause)
            continue
        decision, target = action
        commands.append(clause)
        target = PrefrontalCortex.focus_recall_object(target, labels=protected)
        role = _role(target)
        choices, key = (named, target) if role == "named" else (roles, role)
        if key in choices and choices[key] != decision:
            return withheld
        choices[key] = decision

    current, alternative = roles.get("current"), roles.get("alternative")
    wanted = [target for target, choice in named.items() if choice == "continue"]
    dropped = tuple(target for target, choice in named.items() if choice == "withdraw")
    if wanted or "continue" in roles.values():
        # Compare the complete command, excluding any surrounding greeting.
        repeat = commands[0] if len(commands) == 1 and wanted else text
        if veto := guest_request(previous, repeat):
            return RecallIntent("ambiguous", reported_only=True, next_question=veto.next_turn)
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
    if not roles and not named and not protected and (not quoted or "\0" in masked):
        if bound := _bound_question(owner_text, previous):
            return bound
    if quoted and not roles and not named:
        return RecallIntent("ambiguous", reported_only=True, next_question=pause)
    if not content:
        return RecallIntent("ambiguous", current=current, alternative=alternative)
    background = None
    if previous and not (quoted or protected or roles or named):
        background = previous.after_comment(text)
    return RecallIntent("continue" if roles else "neutral", content, False, dropped, current, alternative,
                        next_question=background)
