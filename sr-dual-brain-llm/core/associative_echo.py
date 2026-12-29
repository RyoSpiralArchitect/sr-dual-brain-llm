"""Question-only source competition and a short-lived cue for intent echo."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import re
from typing import TYPE_CHECKING

from .intent_echo import RecallIntent, parse_intent
from .memory_scope import MemoryScopeResolver, normalize_name
from .selective_echo import _TERM, _NOISE

if TYPE_CHECKING:
    from .unconscious_field import LatentSeed


# Closed-class words, generic task instructions and discourse cues cannot supply
# an independent association. Do not construct overlapping Japanese n-grams.
_STOP = _NOISE | frozenset((
    "it its they their at by from as be been being have has had could would should can will "
    "may might did does where why when who whom there here now still any some more very new "
    "just into then than me we us time about during after before under over through near "
    "first last next back return continue remember tell add write draw sketch create imagine "
    "design plan request prompt task proposal question version option one another scene set "
    "story project using use change revise find see recall answer detail details color place "
    "件 案 依頼 話題 質問 提案 場面 説明 教 描 書 考 作 見 使 前 後 今 続 頃 時 今回"
).split())
_CLAUSE = re.compile(r"[.,;:!?、。\n—]")


def _windows(text: str):
    for clause in _CLAUSE.split(text):
        words = [w for w in _TERM.findall(clause) if w not in _STOP and not w.isdigit()]
        if not words:
            continue
        for i in range(max(1, len(words) - 7)):
            yield frozenset(words[i:i + 8])


def _terms(text: str) -> frozenset[str]:
    return frozenset(w for w in _TERM.findall(text) if w not in _STOP and not w.isdigit())


@dataclass(frozen=True)
class WeakCue:
    identity: tuple[str, str]
    scope: str | None
    term: str
    remaining: int = 2


@dataclass(frozen=True)
class IntentPlan:
    """An admission proposal, never a support approval. Indexed in cache order."""
    selected: tuple[str, str] | None
    route: str
    vetoes: tuple[str | None, ...]
    pending: WeakCue | None = None

    @property
    def related(self) -> bool:
        # A stale or foreign seed alone must not disable ordinary unrelated QA.
        ignore = {"intent_unrelated", "echo_source_unbound", "scope_mismatch_or_ambiguity",
                  "intent_source_withheld"}
        return any(reason not in ignore for reason in self.vetoes)


def screen_intent(intent: RecallIntent, question: str, seeds: list[LatentSeed],
                  resolver: MemoryScopeResolver | None, pending: WeakCue | None) -> IntentPlan:
    """Compute a non-mutating proposal before scoring, preparation or reading any QA answer."""
    def withhold(reason):
        return IntentPlan(None, "intent_withheld", (reason,) * len(seeds))

    if intent.blocked:
        return withhold("intent_" + intent.disposition)
    query = resolver.query(question) if resolver else None
    if query and (query.ambiguous or len(query.scopes) > 1 or resolver.mentions_unknown_project(question)):
        return withhold("intent_ambiguous_scope")
    scope = next(iter(query.scopes), None) if query else None

    def strip_scope(text):
        return normalize_name(resolver.query(text).content if resolver else text).strip(" .?!。")

    content = strip_scope(intent.content)
    focus = _terms(content)
    excluded = [_terms(strip_scope(text)) for text in intent.excluded]
    if not content or intent.named and not 2 <= len(focus) <= 6:
        return withhold("intent_insufficient_focus")
    reasons = ["intent_unrelated"] * len(seeds)
    sources, exact, matches, single = {}, [], {}, {}
    seed_ids = Counter(seed.seed_id for seed in seeds)
    qids = Counter(seed.source_qid for seed in seeds)
    for i, seed in enumerate(seeds):
        identity = seed.seed_id, seed.source_qid
        if resolver:
            source = resolver.source_for_seed(seed.question, *identity)
            if not resolver.compatible(query, source):
                reasons[i] = "scope_mismatch_or_ambiguity"
                continue
        if (not all(identity) or seed.question_vector is None or seed_ids[identity[0]] != 1
                or qids[identity[1]] != 1 or resolver and not resolver.seed_sources.get(identity)):
            reasons[i] = "echo_source_unbound"
            continue
        old = parse_intent(seed.question)
        if old.blocked:
            reasons[i] = "intent_source_withheld"
            continue
        source_text = strip_scope(old.content)
        source_terms = _terms(source_text)
        overlap = source_terms & focus
        sources[i] = source_text
        if any(terms and terms <= source_terms for terms in excluded):
            reasons[i] = "intent_withdrawn_target"
        if not intent.named and content == source_text:
            exact.append(i)
        elif (focus <= source_terms if intent.named else len(overlap) >= 2):
            matches[i] = overlap
        elif len(overlap) == 1:
            single[i] = next(iter(overlap))
            if reasons[i] == "intent_unrelated":
                reasons[i] = "intent_single_cue"

    # Competition precedes age, proximity, decay, semantic scoring and support.
    # An exact whole request is stronger than an incidental shared phrase.
    route = "question_intent"
    if exact:
        plausible = exact
    elif matches:
        # A third distinguishing cue can separate two common motifs. Neither
        # cache order nor a larger score breaks a tie between distinct sets.
        plausible = [i for i, terms in matches.items() if not any(terms < other for other in matches.values())]
        route = "question_intent" if intent.disposition == "continue" else "question_association"
    else:
        plausible = []
    weak = None
    if not plausible and intent.disposition == "neutral":
        if pending and pending.scope == scope and pending.remaining > 1 and any(
                (seeds[i].seed_id, seeds[i].source_qid) == pending.identity for i in sources):
            weak = replace(pending, remaining=pending.remaining - 1)
        if len(single) == 1:
            i, term = next(iter(single.items()))
            seed = seeds[i]
            identity = seed.seed_id, seed.source_qid
            specific = len(term) >= (3 if term.isascii() else 2)
            if specific and seed.exposures >= 1:
                if pending and pending.scope == scope and pending.identity == identity:
                    if term != pending.term:
                        matches[i] = frozenset((term, pending.term))
                        plausible, route = [i], "question_accumulated"
                else:
                    weak = WeakCue(identity, scope, term)
        elif single:
            weak = None
    if not plausible:
        return IntentPlan(None, "intent_withheld", tuple(reasons), weak)
    if len(plausible) > 1:
        return withhold("echo_ambiguous_source")
    winner = plausible[0]
    if reasons[winner] == "intent_withdrawn_target":
        return withhold("intent_conflicting_target")
    if not exact:
        common = matches[winner]
        if intent.named or route == "question_accumulated":
            local = any(common <= window for window in _windows(sources[winner]))
        else:
            windows = [window & common for window in _windows(sources[winner]) if len(window & common) >= 2]
            local = any(len(a & b) >= 2 for a in _windows(content) for b in windows)
        if not local:
            return withhold("intent_dispersed_cues")
    reasons[winner] = None
    selected = seeds[winner]
    return IntentPlan((selected.seed_id, selected.source_qid), route, tuple(reasons))
