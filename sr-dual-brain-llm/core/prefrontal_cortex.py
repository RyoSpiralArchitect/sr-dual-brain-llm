# ============================================================================
#  SpiralReality Proprietary
#  Copyright (c) 2025 SpiralReality. All Rights Reserved.
#
#  NOTICE: This file contains confidential and proprietary information of
#  SpiralReality. ANY USE, COPYING, MODIFICATION, DISTRIBUTION, DISPLAY,
#  OR DISCLOSURE OF THIS FILE, IN WHOLE OR IN PART, IS STRICTLY PROHIBITED
#  WITHOUT THE PRIOR WRITTEN CONSENT OF SPIRALREALITY.
#
#  NO LICENSE IS GRANTED OR IMPLIED BY THIS FILE. THIS SOFTWARE IS PROVIDED
#  "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
#  NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
#  PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL SPIRALREALITY OR ITS
#  SUPPLIERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN
#  AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
#  CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# ============================================================================

"""Simplified executive-control heuristics inspired by the prefrontal cortex."""

from __future__ import annotations

import time
import re
import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .hippocampal_roles import (
    bound_collision, different_partners, named_adjective, names_noun, opposed_uses, relation,
    setting_with_object, word_use,
)
from .memory_clarification import MissingEvidenceCondition, record_choice_clarifications
from .memory_evidence import request_memory_context


# A cheap turn for routing can still contain a decision ("No.", "やめて。").
# Carrying a question across it needs a whole social act, never mere brevity.
_COURTESY = re.compile(
    r"(?:(?:oh|ah|well),? )?(?:hi|hey|hello|cheers|thanks|great|nice|lovely|"
    r"ok(?:ay)?|right|all right|got it|fine|sure|cool|brb|i see|perfect)|"
    r"うん+|はい|了解|オッケー|やあ|どうも|ふう|ふぅ|いいねえ?|なるほどね?|ただいま|わかったよ?"
)
_PHATIC_EMOJI = re.compile(r"(?:[👍👏🙏🙂😊😄😂🙌👋💛❤☕🌤☀🐈✨🌀😺😸](?:\ufe0f|[🏻-🏿])?(?:\u200d⬛)?){1,4}")
_ASIDE_INTRO = re.compile(
    r"^(?:(?:by the way|on a side note|quick aside|as an aside|btw)[,:]?\s+|"
    r"(?:ちなみに|ところで|(?:ちょっと)?余談(?:ですが|だけど))[、,]?\s*)"
)
_EN_CHAT = re.compile(
    r"(?:(?:hey|hello|hi) there|good (?:morning|afternoon|evening)|"
    r"(?:many )?thanks(?: a lot| a bunch| so much| very much)?|thank you(?: so much| very much)?|"
    r"(?:very |pretty )?(?:well|fine|good)(?:,? thanks)?|wonderful|not bad|(?:that )?sounds good|that's better|"
    r"how (?:are you(?: doing)?|is (?:it|your day) going)|how's (?:it|your day) going|"
    r"(?:(?:what )?a |(?:it is|it's) a )?(?:nice|lovely|beautiful|great) (?:day|morning|evening|weather)|"
    r"(?:it's|it is) (?:sunny|raining|rainy|snowing|cold|chilly|warm|hot|cloudy|windy))"
    r"(?: here| outside| today)?(?:,? isn't it)?|"
    r"(?:(?:just |wait |hold on |give me )?(?:one|a) (?:sec|second|moment|minute))(?:,? please)?|"
    r"(?:i'll|i will|let me) (?:just )?(?:grab|get|make|refill) (?:a cup of |some |my )?(?:tea|coffee|water)|"
    r"(?:time for )?(?:a )?(?:quick )?(?:tea|coffee) break|(?:tea|coffee) time|"
    r"(?:(?:i'm|i am) )?back(?: now| again)?"
)
_JA_CHAT = re.compile(
    r"(?:あ[、,]?|どうも)?ありがと(?:う(?:ございます|ございました)|[う〜~ー]?(?:ね|です)?)|"
    r"こんにちは|こんばんは|おはよう(?:ございます)?|どうもです|いいですね|素敵ですね|すてき|"
    r"了解しました|元気(?:だよ|ですか)?|調子はどう|(?:ぼちぼち|まあまあ)(?:だよ|です)?|"
    r"(?:(?:今日|こっち|こちら|外)は)?(?:いい天気|晴れ|雨|曇り|雪|寒い|涼しい|暖かい|暑い|"
    r"気持ち(?:の)?いい(?:朝|日))(?:だ|です)?(?:ね|よ)?|"
    r"(?:少し|ちょっと|一瞬|ちょい)(?:だけ)?待って(?:ね|ください)?|少々お待ちください|"
    r"(?:少し|ちょっと)?(?:お?茶|コーヒー|お?水)(?:を(?:入れ|いれ|取っ)て(?:くる|きます)|休憩|の時間(?:だ|です)?)(?:ね|よ)?|"
    r"戻(?:った|りました)(?:よ|ね)?"
)

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u4e00-\u9fff]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_EN_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "for",
    "from",
    "he",
    "her",
    "him",
    "his",
    "i",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "my",
    "not",
    "of",
    "on",
    "or",
    "our",
    "she",
    "so",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "us",
    "was",
    "we",
    "were",
    "with",
    "you",
    "your",
}


# Boundaries in an already classified directive. These phrases limit the
# speaker's request, not the identity of the memory. Never apply them to
# stored narrative, unconstrained questions or a literal name in quotes.
_RECALL_TAIL = re.compile(
    r" (?:after all|as (?:we )?(?:agreed|discussed)|"
    r"for (?:a|one|another) (?:minute|moment|second|while|bit|little (?:while|longer)|few (?:minutes|moments|seconds))|"
    r"for (?:the moment|the time being|today|tonight|the rest of (?:the )?(?:day|week|evening))|"
    r"this (?:morning|afternoon|evening)|until (?:lunch(?:time)?|dinner|noon|tonight)|"
    r"from (?:earlier (?:today|on)|(?:this|yesterday) (?:morning|afternoon|evening)|last (?:night|week)|"
    r"(?:our |the )?(?:previous|last) (?:call|meeting|conversation|chat|session|discussion)|(?:mon|tues|wednes|thurs|fri|satur|sun)day)|"
    r"in (?:play|the running)(?: despite (?:that|the) (?:old|earlier|previous))?)$"
)
_RECALL_FRAME = re.compile(
    r"^(?:(?:それでも|とは別に|とはいえ|それなら|その上で|改めて|やっぱり)[、, ]*)?"
    r"(?:(?:今日|本日|今夜|今朝|今度|今回|今後|明日|当面|来週|来月|次の(?:日|週|月|年))(?:から)?(?:は|も|こそ)|"
    r"(?:週|年)が明けたら|"
    r"(?:私|僕|こちら)(?:自身|として)?(?:は|の方では|の意向では))[、, ]*"
)
RECALL_OWNER_JA = r"(?:私|僕|こちら)(?:自身)?の(?:判断|意向|希望|決定)(?:で|として)"
_RECALL_QUALIFIER = re.compile(
    rf"(?:について|に関して)?(?:は|を|には)(?:{RECALL_OWNER_JA}|今後|今夜|今朝|今回|来週|来月)$"
)


def _tokenise(text: str) -> List[str]:
    lowered = (text or "").replace("\n", " ").lower()
    return [tok for tok in _WORD_RE.findall(lowered) if tok]


def _tokenise_match(text: str) -> List[str]:
    """Tokenise for overlap scoring (adds CJK n-grams for Japanese-style text)."""

    surface = _tokenise(text)
    tokens: List[str] = list(surface)
    for tok in surface:
        if _CJK_RE.search(tok) and len(tok) >= 4:
            grams_added = 0
            for i in range(len(tok) - 1):
                tokens.append(tok[i : i + 2])
                grams_added += 1
                if grams_added >= 32:
                    break
    return tokens


def _top_keywords(tokens: Sequence[str], *, limit: int = 6) -> Tuple[str, ...]:
    seen = []
    for tok in tokens:
        if len(tok) < 2:
            continue
        if tok.isascii() and tok.isalpha() and tok in _EN_STOPWORDS:
            continue
        if tok in seen:
            continue
        seen.append(tok)
        if len(seen) >= limit:
            break
    return tuple(seen)


def _line_relevance(line: str, keywords: Sequence[str]) -> float:
    if not keywords:
        return 0.0
    keyword_tokens: set[str] = set()
    for kw in keywords:
        if not kw:
            continue
        keyword_tokens.update(_tokenise_match(str(kw)))
        if len(keyword_tokens) >= 96:
            break
    if not keyword_tokens:
        return 0.0

    tokens = set(_tokenise_match(line))
    if not tokens:
        return 0.0
    overlap = len(tokens & keyword_tokens)
    if not overlap:
        return 0.0
    return overlap / max(len(tokens), 1)


_USER_SCHEMA_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "abandonment": (
        "abandon",
        "leave",
        "leaves",
        "leaving",
        "alone",
        "lonely",
        "forsaken",
        "reject",
        "everyone",
        "everybody",
        "孤独",
        "見捨",
        "失う",
    ),
    "mistrust": (
        "betray",
        "lie",
        "deceive",
        "trick",
        "裏切",
        "騙",
        "信用",
    ),
    "failure": (
        "fail",
        "failure",
        "useless",
        "worthless",
        "loser",
        "inept",
        "失敗",
        "無価値",
        "役立たず",
    ),
    "perfectionism": (
        "perfect",
        "must",
        "should",
        "always",
        "never",
        "absolutely",
        "ought",
        "完璧",
        "絶対",
        "べき",
    ),
    "vulnerability": (
        "danger",
        "unsafe",
        "harm",
        "threat",
        "scared",
        "afraid",
        "怖",
        "危険",
    ),
    "self_sacrifice": (
        "sacrifice",
        "please",
        "others",
        "serve",
        "give",
        "助け",
        "尽く",
    ),
}


_USER_MODE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "vulnerable_child": (
        "sad",
        "alone",
        "hurt",
        "scared",
        "worried",
        "anxious",
        "lonely",
        "不安",
        "悲しい",
        "怖い",
    ),
    "angry_child": (
        "angry",
        "furious",
        "rage",
        "irritated",
        "mad",
        "怒",
        "苛立",
    ),
    "compliant_surrender": (
        "sorry",
        "obey",
        "should",
        "must",
        "please",
        "従",
        "べき",
        "申し訳",
    ),
    "healthy_adult": (
        "plan",
        "balance",
        "consider",
        "reflect",
        "step",
        "整える",
        "整理",
        "進め",
    ),
}


_AGENT_MODE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "healthy_adult": (
        "consider",
        "together",
        "let's",
        "we",
        "balance",
        "step",
        "plan",
        "進め",
        "一緒",
    ),
    "nurturing_parent": (
        "support",
        "care",
        "understand",
        "comfort",
        "compassion",
        "empath",
        "励ま",
        "寄り添",
    ),
    "scientist": (
        "analysis",
        "evidence",
        "data",
        "logic",
        "derive",
        "解析",
        "論理",
        "証拠",
    ),
    "coach": (
        "goal",
        "practice",
        "exercise",
        "action",
        "habit",
        "課題",
        "目標",
    ),
}


_ABSOLUTE_PATTERN = re.compile(r"\b(always|never|everybody|nobody|必ず|絶対)\b", re.IGNORECASE)
_LABEL_PATTERN = re.compile(
    r"\b(i am|i'm|we are|you are|they are|私は|俺は|私は)\s+(?:a\s+)?(failure|loser|worthless|stupid|useless|無価値|ダメ)\b",
    re.IGNORECASE,
)

_WM_INTERNAL_PREFIXES = (
    "qid ",
    "architecture path",
    "telemetry",
)

_WM_INTERNAL_TOKENS = (
    "left brain",
    "right brain",
    "coherence",
    "unconscious",
    "linguistic",
    "cognitive",
    "psychoid",
    "hemisphere",
    "collaboration",
    "architecture",
    "metrics",
    "trace",
)


def _looks_like_working_memory_noise(line: str) -> bool:
    raw = str(line or "").strip()
    if not raw:
        return False

    lowered = raw.lower()
    if any(lowered.startswith(prefix) for prefix in _WM_INTERNAL_PREFIXES):
        return True
    if lowered.startswith("[") and any(token in lowered for token in _WM_INTERNAL_TOKENS):
        return True

    # Writing-coach style lines should never be fed back as "memory context".
    if "if the user" in lowered:
        return True
    if lowered.startswith(("- add a ", "- add an ", "add a ", "add an ")):
        return True
    if lowered.startswith(("consider noting the time", "- consider noting the time")):
        return True
    if raw.startswith("-") and ("もう少し" in raw or "時間帯" in raw or "推測" in raw or "例：" in raw):
        return True

    return False


def _sanitize_working_memory_text(text: str) -> str:
    if not text:
        return ""
    kept: List[str] = []
    for line in str(text).splitlines():
        if _looks_like_working_memory_noise(line):
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    return cleaned or str(text).strip()


@dataclass
class SchemaProfile:
    """Heuristic schema/mode profile for a single dialogue turn."""

    user_schemas: Tuple[str, ...] = tuple()
    user_modes: Tuple[str, ...] = tuple()
    agent_modes: Tuple[str, ...] = tuple()
    schema_scores: Dict[str, float] = field(default_factory=dict)
    mode_scores: Dict[str, float] = field(default_factory=dict)
    agent_mode_scores: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_schemas": list(self.user_schemas),
            "user_modes": list(self.user_modes),
            "agent_modes": list(self.agent_modes),
            "schema_scores": dict(self.schema_scores),
            "mode_scores": dict(self.mode_scores),
            "agent_mode_scores": dict(self.agent_mode_scores),
            "confidence": float(self.confidence),
            "notes": list(self.notes),
        }

    def is_neutral(self) -> bool:
        return not (self.user_schemas or self.user_modes or self.agent_modes)

    def tags(self) -> Iterable[str]:
        tags = {"schema_profile"}
        if self.user_schemas:
            tags.update(f"schema_user_{schema}" for schema in self.user_schemas)
        else:
            tags.add("schema_user_neutral")
        if self.user_modes:
            tags.update(f"mode_user_{mode}" for mode in self.user_modes)
        else:
            tags.add("mode_user_neutral")
        if self.agent_modes:
            tags.update(f"mode_agent_{mode}" for mode in self.agent_modes)
        else:
            tags.add("mode_agent_neutral")
        if self.confidence >= 0.65:
            tags.add("schema_confidence_high")
        elif self.confidence >= 0.4:
            tags.add("schema_confidence_mid")
        else:
            tags.add("schema_confidence_low")
        tags.add(f"schema_conf_{int(self.confidence * 100):02d}")
        return tuple(sorted(tags))


class SchemaProfiler:
    """Infer CBT-style schemas and modes using lightweight keyword heuristics."""

    def __init__(
        self,
        *,
        schema_threshold: float = 0.18,
        mode_threshold: float = 0.22,
        agent_threshold: float = 0.22,
        schema_keywords: Optional[Dict[str, Sequence[str]]] = None,
        mode_keywords: Optional[Dict[str, Sequence[str]]] = None,
        agent_keywords: Optional[Dict[str, Sequence[str]]] = None,
    ) -> None:
        self.schema_threshold = schema_threshold
        self.mode_threshold = mode_threshold
        self.agent_threshold = agent_threshold
        self.schema_keywords = self._normalise_mapping(
            schema_keywords or _USER_SCHEMA_KEYWORDS
        )
        self.mode_keywords = self._normalise_mapping(
            mode_keywords or _USER_MODE_KEYWORDS
        )
        self.agent_keywords = self._normalise_mapping(
            agent_keywords or _AGENT_MODE_KEYWORDS
        )

    @staticmethod
    def _normalise_mapping(mapping: Dict[str, Sequence[str]]) -> Dict[str, Tuple[str, ...]]:
        normalised: Dict[str, Tuple[str, ...]] = {}
        for key, values in mapping.items():
            normalised[key] = tuple(sorted({value.lower() for value in values if value}))
        return normalised

    @staticmethod
    def _score(tokens: Sequence[str], keywords: Tuple[str, ...]) -> float:
        if not keywords:
            return 0.0
        token_set = set(tokens)
        hits = len(token_set & set(keywords))
        if not hits:
            return 0.0
        base = hits / max(len(keywords), 1)
        coverage = hits / max(len(token_set), 1)
        score = 0.65 * base + 0.35 * coverage
        return max(0.0, min(1.0, score))

    def _score_map(
        self, tokens: Sequence[str], mapping: Dict[str, Tuple[str, ...]]
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for label, keywords in mapping.items():
            score = self._score(tokens, keywords)
            if score > 0.0:
                scores[label] = score
        return scores

    def _select_labels(
        self, scores: Dict[str, float], threshold: float
    ) -> Tuple[str, ...]:
        filtered = [(label, score) for label, score in scores.items() if score >= threshold]
        filtered.sort(key=lambda item: item[1], reverse=True)
        return tuple(label for label, _ in filtered)

    def profile_turn(
        self,
        *,
        question: str,
        answer: str,
        focus: Optional["FocusSummary"] = None,
        affect: Optional[Dict[str, float]] = None,
    ) -> SchemaProfile:
        q_tokens = _tokenise(question)
        a_tokens = _tokenise(answer)
        q_lower = question.lower()
        a_lower = answer.lower()
        notes: List[str] = []

        schema_scores = self._score_map(q_tokens, self.schema_keywords)
        if _ABSOLUTE_PATTERN.search(q_lower):
            boost = max(0.28, schema_scores.get("perfectionism", 0.0))
            schema_scores["perfectionism"] = boost
            notes.append("Detected absolute language suggesting perfectionism")
        if _LABEL_PATTERN.search(q_lower):
            boost = max(0.35, schema_scores.get("failure", 0.0))
            schema_scores["failure"] = boost
            notes.append("Detected negative self-labelling")

        mode_scores = self._score_map(q_tokens, self.mode_keywords)
        agent_mode_scores = self._score_map(a_tokens, self.agent_keywords)

        if focus and focus.keywords:
            focus_set = {kw.lower() for kw in focus.keywords}
            for label, keywords in self.schema_keywords.items():
                if focus_set & set(keywords):
                    schema_scores[label] = max(
                        schema_scores.get(label, 0.0),
                        self.schema_threshold + 0.05 * focus.relevance,
                    )
                    notes.append(f"Focus keyword overlap with schema '{label}'")
            for label, keywords in self.mode_keywords.items():
                if focus_set & set(keywords):
                    mode_scores[label] = max(
                        mode_scores.get(label, 0.0),
                        self.mode_threshold + 0.05 * focus.hippocampal_overlap,
                    )

        if affect:
            valence = float(affect.get("valence", 0.0))
            arousal = float(affect.get("arousal", 0.0))
            if valence < -0.25:
                mode_scores["vulnerable_child"] = max(
                    mode_scores.get("vulnerable_child", 0.0), 0.28 - valence * 0.2
                )
                notes.append("Negative valence nudged vulnerable-child mode")
            if arousal > 0.55:
                mode_scores["angry_child"] = max(
                    mode_scores.get("angry_child", 0.0), 0.22 + (arousal - 0.55)
                )
                notes.append("High arousal nudged angry-child mode")

        if "let us" in a_lower or "let's" in a_lower or "we can" in a_lower:
            agent_mode_scores["healthy_adult"] = max(
                agent_mode_scores.get("healthy_adult", 0.0), 0.32
            )
            notes.append("Collaborative language implies healthy adult mode")
        if "i care" in a_lower or "i understand" in a_lower or "お力" in a_lower:
            agent_mode_scores["nurturing_parent"] = max(
                agent_mode_scores.get("nurturing_parent", 0.0), 0.3
            )

        user_schemas = self._select_labels(schema_scores, self.schema_threshold)
        user_modes = self._select_labels(mode_scores, self.mode_threshold)
        agent_modes = self._select_labels(agent_mode_scores, self.agent_threshold)

        confidence = max(
            [0.0]
            + [schema_scores.get(label, 0.0) for label in user_schemas]
            + [mode_scores.get(label, 0.0) for label in user_modes]
            + [agent_mode_scores.get(label, 0.0) for label in agent_modes]
        )

        return SchemaProfile(
            user_schemas=user_schemas,
            user_modes=user_modes,
            agent_modes=agent_modes,
            schema_scores=schema_scores,
            mode_scores=mode_scores,
            agent_mode_scores=agent_mode_scores,
            confidence=confidence,
            notes=notes,
        )
@dataclass
class FocusSummary:
    """Compact representation of the current executive focus."""

    keywords: Tuple[str, ...]
    relevance: float
    hippocampal_overlap: float

    def to_dict(self) -> Dict[str, float | Sequence[str]]:
        return {
            "keywords": list(self.keywords),
            "relevance": float(self.relevance),
            "hippocampal_overlap": float(self.hippocampal_overlap),
        }

@dataclass(frozen=True)
class WorkingMemoryTrace:
    question: str
    answer: str
    qid: Optional[str] = None
    timestamp: float = field(default_factory=lambda: time.time())
    truncated: bool = False


class PrefrontalCortex:
    """Approximate the gating and focusing role of the prefrontal cortex."""

    @staticmethod
    def reference_context(resolution: str | None, *, approved_qa_supplied: bool) -> str:
        """Keep declared reference identity separate from historical evidence."""
        if not resolution:
            return ""
        return (
            "Conversation reference metadata (identity only, not factual evidence): "
            + json.dumps({"reference": resolution, "approved_qa_supplied": approved_qa_supplied})
            + ". A resolved reference or multiple explicitly named projects must not be re-identified. "
            "Missing approved evidence means requested facts cannot be confirmed from this context, "
            "not that the project name is ambiguous. Acknowledge missing facts or request their source; "
            "do not guess values. For an ambiguous reference, ask which project is intended. "
            "This metadata does not verify any project fact."
        )

    @staticmethod
    def refresh_record_replay_context(memory, question: str, context: str | None, *, request=None) -> str | None:
        """Recheck literal replay before generation, including delayed workers.

        Only an exact, still-approved block already admitted to this context may
        survive. Rebuild identity/clarification metadata and revalidate copied
        seed evidence without new calls or restoration after a memory drop.
        Ordinary semantic context keeps its existing behavior.
        """
        restriction = getattr(memory, "echo_restriction", None)
        selective_turn = getattr(memory, "selective_echo_sources", None) is not None
        selective = selective_turn and request is not None and bool(request.get("unconscious_seed_ids"))
        if selective_turn and request is not None and request.get("context") == "":
            # A direct fallback may still hold the old local copy. Respect
            # the previous dispatch check even after the evidence was removed.
            context = ""
        if restriction and restriction.exclusive:
            # The only eligible context on this path is the checked evidence
            # packet below. Never retain a previously rendered copy across waits.
            refreshed = ""
        else:
            resolve = getattr(memory, "replay_resolution", None)
            replay = getattr(memory, "conversation_context", False) and callable(resolve) and resolve(question).requested
            if not replay and not selective:
                return context
            refreshed = context
            if replay:
                current = memory.retrieve_related(question)
                retained = current if current and current in (context or "") else ""
                reference = getattr(memory, "reference_resolution", None)
                missing = getattr(memory, "missing_evidence", None)
                refreshed = "\n".join(part for part in (
                    retained,
                    PrefrontalCortex.reference_context(reference(question) if callable(reference) else None,
                                                      approved_qa_supplied=bool(retained)),
                    PrefrontalCortex.clarification_context(missing(question) if callable(missing) else None),
                ) if part)
        if request is not None:
            previous = request.get("memory_evidence")
            if isinstance(previous, (list, tuple)):
                resolver = getattr(memory, "evidence_for_seeds", None)
                seed_ids = [item["seed_id"] for item in previous
                            if isinstance(item, dict) and isinstance(item.get("seed_id"), str)]
                available = resolver(seed_ids, question=question) if callable(resolver) else []
                current_evidence = [item for item in previous if item in available]
                if current_evidence:
                    request["memory_evidence"] = current_evidence
                else:
                    request.pop("memory_evidence", None)
                    request.pop("memory_evidence_format", None)
            if selective and set(request["unconscious_seed_ids"]) != {
                item["seed_id"] for item in request.get("memory_evidence", [])
            }:
                # This consult may have been deferred across an integration.
                # The earlier context can already contain the expired QA,
                # both as plain text and as a serialized evidence block.
                refreshed = ""
                request.pop("memory_evidence", None)
                request.pop("memory_evidence_format", None)
            if (selective or restriction and restriction.exclusive) and not request.get("memory_evidence"):
                request.pop("unconscious_hints", None)
                request.pop("unconscious_seed_ids", None)
            request["context"] = refreshed
            refreshed = request_memory_context(request)
        return refreshed

    @staticmethod
    def clarification_context(condition: MissingEvidenceCondition | None) -> str:
        """Render an explicit missing condition without inventing its content."""
        if condition is None:
            return ""
        instructions = {
            "reselect_record": (
                "The previous record selection is unavailable or has changed. Ask the caller to choose "
                "again from the current record choices. Do not substitute a different or newer record, "
                "claim that all records are absent, or ask the user to paste the stored text."),
            "request_current_source": (
                "The project and requested parameter are explicit. Ask for a current source for that parameter. "
                "Do not re-identify the project or ask which measure an explicit parameter means."),
            "clarify_parameter": (
                "The project is resolved, but retention alone does not identify a measure. "
                "Ask which measure is meant, such as a data-retention period or a retention rate."),
            "clarify_reference": (
                "The intended project/reference is unresolved or ambiguous. Ask the user to identify it "
                "or supply its current source; do not select one by recency."),
            "clarify_record": (
                "The project is resolved but several current records exist in that scope. "
                "Ask which complete record is intended; do not select by recency or quote a partial record."),
            "request_current_record": (
                "The request is to replay complete stored wording. Ask for a current complete record/source; "
                "do not reconstruct missing wording or substitute a semantic answer."),
            "preserve_unknown": (
                "Current records exist, but support for this request could not be established. "
                "State that uncertainty. Do not claim that the stored text or requested value is absent, "
                "or require the user to re-enter it as though it were missing."),
        }
        replay_instruction = (
            " This recorded-answer request remains unresolved for the stated reason. "
            "Prior draft text, reviewer notes and earlier quotations do not select or approve a record. "
            "Preserve this condition in review and revision; do not silently use that text as the replay target."
            if condition.operation == "recorded_answer_replay" else ""
        )
        choices = record_choice_clarifications(condition)
        concise_reply = (" For this bounded selection clarification, return exactly one of these replies "
                         "in the input language, without adding claims: "
                         + json.dumps(choices, ensure_ascii=False) if choices else "")
        return ("Conversation missing-evidence condition:\n"
                + json.dumps(condition.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
                + instructions[condition.action]
                + replay_instruction
                + concise_reply
                + " This describes this turn's available memory, not whether a fact exists elsewhere. "
                "It supplies no factual value or verification. Do not infer values, units or parameter "
                "identity from unavailable historical records.")

    def __init__(
        self,
        *,
        min_keywords: int = 2,
        gating_threshold: float = 0.25,
        schema_profiler: Optional[SchemaProfiler] = None,
        working_memory_turns: int = 4,
        working_memory_max_chars: int = 420,
    ) -> None:
        self.min_keywords = min_keywords
        self.gating_threshold = gating_threshold
        self.schema_profiler = schema_profiler or SchemaProfiler()
        self._working_memory: "deque[WorkingMemoryTrace]" = deque(
            maxlen=max(1, int(working_memory_turns))
        )
        self.working_memory_max_chars = max(120, int(working_memory_max_chars))

    @staticmethod
    def _alnum_stats(text: str) -> Dict[str, int]:
        q = text or ""
        alnum = 0
        digits = 0
        latin = 0
        kanji = 0
        for ch in q:
            if ch.isalnum():
                alnum += 1
                if ch.isdigit():
                    digits += 1
                code = ord(ch)
                if 0x4E00 <= code <= 0x9FFF:
                    kanji += 1
                if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                    latin += 1
        return {"alnum": alnum, "digits": digits, "latin": latin, "kanji": kanji}

    def remember_working_memory(
        self,
        *,
        question: str,
        answer: str,
        qid: Optional[str] = None,
    ) -> None:
        q = _sanitize_working_memory_text(question or "").strip()
        a = _sanitize_working_memory_text(answer or "").strip()
        if not q or not a:
            return
        truncated = len(q) > self.working_memory_max_chars or len(a) > self.working_memory_max_chars
        if len(q) > self.working_memory_max_chars:
            q = q[: self.working_memory_max_chars] + "..."
        if len(a) > self.working_memory_max_chars:
            a = a[: self.working_memory_max_chars] + "..."
        self._working_memory.append(WorkingMemoryTrace(question=q, answer=a, qid=qid, truncated=truncated))

    def working_memory_context(self, *, turns: int = 2,
                               allowed: Callable[[WorkingMemoryTrace], bool] | None = None) -> str:
        if not self._working_memory:
            return ""
        turns = max(1, min(int(turns), len(self._working_memory)))
        parts: List[str] = []
        for trace in list(self._working_memory)[-turns:]:
            if trace.truncated or (allowed is not None and not allowed(trace)):
                # A prefix can retain a rule while losing its exception. Keep
                # bounded bookkeeping, but never deliver that prefix as recall.
                continue
            parts.append(f"Q:{trace.question}")
            parts.append(f"A:{trace.answer}")
        return "\n".join(parts)

    @staticmethod
    def focus_recall_object(target: str, *, labels: tuple[str, ...] = ()) -> str:
        """Keep the governed span, without looking up likely records or padding keywords."""
        focused = target
        # A speaker and a time frame can occur in either order. Check
        # each boundary separately so an outer qualifier can still go
        # when the literal name itself looks like a second qualifier.
        for rule in (_RECALL_TAIL, _RECALL_FRAME, _RECALL_FRAME, _RECALL_QUALIFIER):
            shorter = rule.sub("", focused, count=1).strip()
            if not shorter:
                return target
            if all(shorter.count(label) == focused.count(label) for label in labels):
                focused = shorter
        return focused

    @staticmethod
    def episode_agreement(question: str, candidates: dict[int, str]) -> dict[int, bool | None]:
        """Distinguish a known reversal from unresolved roles in direct matches."""
        current = relation(question)
        if current is None:
            return {}
        return {i: current.agrees(relation(source)) for i, source in candidates.items()}

    # A role can invalidate a pending episode's own vote as well as a rival's.
    conflicts_with_episode = staticmethod(opposed_uses)
    has_nominal_predicate = staticmethod(named_adjective)
    incidental_setting = staticmethod(setting_with_object)

    @staticmethod
    def incidental_recall_role(question: str, source: str, rival: str, anchor: str, overlap: str) -> bool:
        """Can this occurrence be discounted as a vote for a different episode?"""
        if anchor == overlap:
            # One surface form with two owners. The current utterance must
            # name the pending noun and contradict the other word use.
            return names_noun(question, source, anchor) and opposed_uses(question, rival, overlap)
        roles = bound_collision(question, source, rival, anchor, overlap)
        if not roles:
            return False
        past, current = roles
        if past.predicative != current.predicative:
            return True
        # The same action can describe a different concrete subject. With
        # a pronoun alone, swapping a direct object is too weak to decide.
        if current.slot == "predicate" and past.slot in {"predicate", "action"}:
            return different_partners(past, current)
        if current.slot == past.slot == "property":
            return different_partners(past, current)
        # A previous subject is now secondary to the named anchor.
        return past.slot == "subject" and current.slot in {"object", "dependent"}

    @staticmethod
    def repeated_recall_frame(question: str, rival: str, overlap: str) -> bool:
        """A repeated 'who did X' frame can age a cue but never release one."""
        if not overlap.endswith(("ed", "s")):
            return False
        past, current = word_use(rival, overlap), word_use(question, overlap)
        return bool(past and current and past.slot == current.slot == "agent_question"
                    and different_partners(past, current))

    @staticmethod
    def compact_recall_question(question: str, content: str) -> bool:
        """A short clause, not a greeting, bare clue, quotation or URL.

        This shape is useful only after independent evidence binds a single
        episode. It cannot itself select a source or contribute another vote.
        """
        if not question.strip().endswith(("?", "？")) or not 4 <= len(content) <= 16:
            return False
        return bool(
            re.fullmatch(r"[ぁ-ん一-鿿々ァ-ヺー]*[一-鿿々ァ-ヺー]{2,}(?:は|を|が|の|に|で)[ぁ-ん一-鿿々ァ-ヺー]+", content)
            or re.fullmatch(r"(?:is|are|can|did|does|who|why|how|what|when|where) [a-z]+(?: [a-z]+)*", content)
        )

    @staticmethod
    def should_include_working_memory(question: str) -> bool:
        """Return True when short-term context is likely needed.

        Avoids language-specific trigger dictionaries; relies on structural cues
        (question marks, length, etc.).
        """

        q = (question or "").strip()
        if not q:
            return False
        if "http://" in q or "https://" in q:
            return False
        if ("?" in q) or ("？" in q):
            return True

        stats = PrefrontalCortex._alnum_stats(q)
        # Follow-ups with limited lexical content often refer to the immediately
        # prior turn even when they aren't phrased as a question.
        return 6 <= stats["alnum"] <= 40

    @staticmethod
    def should_include_long_term_memory(question: str) -> bool:
        """Return True when episodic recall is likely helpful."""

        q = (question or "").strip()
        if not q:
            return False
        if "http://" in q or "https://" in q:
            return False

        stats = PrefrontalCortex._alnum_stats(q)
        if stats["digits"] > 0:
            return True
        if ("?" in q) or ("？" in q):
            # For ultra-short follow-ups, long-term recall tends to be noisy.
            return stats["alnum"] >= 12
        return stats["alnum"] >= 10

    def synthesise_focus(
        self,
        *,
        question: str,
        memory_context: str,
        hippocampal_context: str = "",
    ) -> FocusSummary:
        q_tokens = _tokenise(question)
        keywords = _top_keywords(q_tokens)

        memory_lines = [ln for ln in memory_context.split("\n") if ln.strip()]
        hippocampal_lines = [ln for ln in hippocampal_context.split("\n") if ln.strip()]

        if not keywords and memory_lines:
            # Derive fallback keywords from memory if question is sparse.
            memory_tokens: List[str] = []
            for line in memory_lines:
                memory_tokens.extend(_tokenise(line))
            keywords = _top_keywords(memory_tokens)

        if len(keywords) < self.min_keywords:
            # Pad with most informative memory tokens when available.
            aggregate_tokens: List[str] = []
            for line in memory_lines:
                aggregate_tokens.extend(_tokenise(line))
            for tok in aggregate_tokens:
                if tok in keywords:
                    continue
                if len(tok) < 3:
                    continue
                keywords = tuple(list(keywords) + [tok])
                if len(keywords) >= self.min_keywords:
                    break

        line_scores = [_line_relevance(line, keywords) for line in memory_lines]
        if line_scores:
            relevance = sum(line_scores) / max(len(memory_lines), 1)
        else:
            relevance = 0.0

        hippocampal_scores = [_line_relevance(line, keywords) for line in hippocampal_lines]
        if hippocampal_scores:
            hippocampal_overlap = sum(hippocampal_scores) / max(len(hippocampal_lines), 1)
        else:
            hippocampal_overlap = 0.0

        # Normalise to [0, 1]
        relevance = max(0.0, min(1.0, relevance))
        hippocampal_overlap = max(0.0, min(1.0, hippocampal_overlap))

        return FocusSummary(keywords=keywords, relevance=relevance, hippocampal_overlap=hippocampal_overlap)

    @staticmethod
    def is_social_pause(question: str) -> bool:
        """Conservative EN/JA aside classification, independent of stored topics."""
        if not question or len(question) > 96:
            return False
        text = " ".join(question.casefold().replace("’", "'").split()).rstrip(".。!?！？")
        if _PHATIC_EMOJI.fullmatch(text):
            return True

        def social(act):
            return (_COURTESY.fullmatch(act) and PrefrontalCortex.is_trivial_chat_turn(act)
                    or _EN_CHAT.fullmatch(act) or _JA_CHAT.fullmatch(act))

        # Try a complete act first ("nice day, isn't it?"). Then allow
        # short combinations, accounting for every word on both sides
        # of an emoji or separator. One message still costs one turn.
        text = _ASIDE_INTRO.sub("", text)
        if social(text):
            return True
        def act_count(unit: str, remaining: int) -> int:
            # A comma or wave mark can occur inside an act ("one moment,
            # please", "ありがと〜ね"). Cover every word in at most three acts.
            if social(unit):
                return 1
            count = remaining + 1
            if remaining > 1:
                for boundary in re.finditer("[,、]|[〜~]+", unit):
                    if social(unit[:boundary.start()].strip()):
                        tail = unit[boundary.end():].strip()
                        count = min(count, 1 + act_count(tail, remaining - 1))
            return count

        units = re.split(r"[.。!?！？…—–]+", _PHATIC_EMOJI.sub("。", text))
        acts = 0
        for unit in (s.strip().strip("〜~").strip() for s in units):
            if not unit:
                continue
            acts += act_count(unit, 3 - acts)
            if acts > 3:
                return False
        return acts > 0

    @staticmethod
    def is_trivial_chat_turn(question: str) -> bool:
        """Return True when the user input is likely lightweight chit-chat.

        This is used as an executive override to avoid unnecessary consults
        (latency/cost) and reduce "split voice" failure modes on greetings.
        """

        q = (question or "").strip()
        if not q:
            return True

        q_lower = q.lower()
        if "http://" in q_lower or "https://" in q_lower:
            return False
        if re.search(r"\d", q_lower):
            return False

        stats = PrefrontalCortex._alnum_stats(q)
        if stats["alnum"] <= 0:
            # Emoji / punctuation-only inputs ("...") are treated as trivial turns.
            return True

        # Pure punctuation (including "??") should not trigger long reasoning.
        if re.fullmatch(r"[\W_]+", q, flags=re.UNICODE):
            return True

        # Low-information short turns (greetings / acknowledgements) tend to live here.
        tokens = re.findall(r"[\w']+", q_lower, flags=re.UNICODE)
        token_count = len([t for t in tokens if t])

        # Questions are usually non-trivial, but ultra-short follow-ups like
        # "??" / "and you?" / "そっちは？" should still be treated as trivial.
        if ("?" in q) or ("？" in q):
            if stats["alnum"] <= 3:
                return True
            if token_count <= 2 and stats["alnum"] <= 8:
                return True
            return False

        if token_count <= 2 and stats["alnum"] <= 8:
            return True
        if token_count == 1 and stats["alnum"] <= 5:
            return True

        return False

    def gate_context(self, context: str, focus: FocusSummary) -> str:
        """Retain opaque text intact; stream boundaries are needed for selection.

        Call ``gate_context_parts`` when independently selectable streams are
        available. Newlines alone cannot distinguish records from qualifications.
        """
        return context

    def context_relevance(self, parts: Dict[str, str], focus: FocusSummary) -> Dict[str, float]:
        """Score whole streams by their strongest query anchor, without editing them."""
        scores = {}
        for kind, text in parts.items():
            scores[kind] = max((_line_relevance(line, focus.keywords)
                                for line in str(text or "").splitlines()), default=0.0)
            if text and kind in {"hippocampal", "replay"}:
                scores[kind] = max(scores[kind], focus.hippocampal_overlap)
        return scores

    def gate_context_parts(self, parts: Dict[str, str], focus: FocusSummary,
                           *, protected: Iterable[str] = ()) -> Dict[str, str]:
        """Select complete streams, preserving Q/A pairing and late conditions.

        Upstream approved evidence can be protected from lexical reclassification.
        Explicit controller/director drops still take precedence. With no useful
        selection signal retain the original streams, as the legacy gate did.
        """
        if not focus.keywords or focus.relevance < self.gating_threshold:
            return dict(parts)
        protected = set(protected)
        scores = self.context_relevance(parts, focus)
        selected = {kind: text if kind in protected or scores[kind] >= self.gating_threshold / 2 else ""
                    for kind, text in parts.items()}
        return selected if any(selected.values()) else dict(parts)

    def adjust_consult_bias(self, current_bias: float, focus: FocusSummary) -> float:
        """Adjust the consult bias based on perceived focus quality."""

        # If focus is diffuse, encourage right-brain consultation slightly more.
        if focus.relevance < 0.2:
            current_bias += 0.1
        # Strong hippocampal overlap implies supportive episodic cues; reduce bias.
        if focus.hippocampal_overlap > 0.45:
            current_bias -= 0.05
        return max(-1.0, min(1.0, current_bias))

    def focus_metric(self, focus: FocusSummary) -> float:
        """Return a scalar coherence metric useful for policy state."""

        combined = 0.6 * focus.relevance + 0.4 * focus.hippocampal_overlap
        return max(0.0, min(1.0, combined))

    def tags(self, focus: FocusSummary) -> Iterable[str]:
        if focus.relevance >= 0.5:
            yield "focus_high"
        elif focus.relevance < 0.2:
            yield "focus_low"
        if focus.hippocampal_overlap >= 0.5:
            yield "hippocampal_supported"
        if focus.keywords:
            for kw in focus.keywords[:3]:
                yield f"focus_{kw}"

    def profile_turn(
        self,
        *,
        question: str,
        answer: str,
        focus: Optional[FocusSummary] = None,
        affect: Optional[Dict[str, float]] = None,
    ) -> SchemaProfile:
        """Delegate schema/mode inference to the configured profiler."""

        return self.schema_profiler.profile_turn(
            question=question,
            answer=answer,
            focus=focus,
            affect=affect,
        )
