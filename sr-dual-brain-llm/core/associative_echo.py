"""Question-only source competition and a short-lived cue for intent echo."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import re
from typing import TYPE_CHECKING

from .hippocampal_lexicon import content_tokens
from .hippocampal_roles import action_clause, lexical_boundaries, nominal_plan
from .intent_echo import RecallIntent, parse_intent
from .memory_scope import MemoryScopeResolver, ScopeCue, normalize_name
from .prefrontal_cortex import PrefrontalCortex
from .selective_echo import _TERM, _NOISE

if TYPE_CHECKING:
    from .unconscious_field import LatentSeed


# Closed-class words, generic task instructions and discourse cues cannot supply
# an independent association. Do not construct overlapping Japanese n-grams.
_STOP = _NOISE | frozenset((
    "it its they their at by from as be been being have has had could would should can will "
    "may might did does where why when who whom there here now still any some more very new "
    "just into then than me we us time about during after before under over through near "
    "inside outside alongside within against toward towards across next past above below between behind beside "
    "first last back return continue remember tell add write draw sketch create imagine "
    "need needs needed require requires required include includes included contain contains contained "
    "many much anything usually often already else other also even only anyone ever so too each both "
    "look looks looked looking seem seems seemed feel feels felt saw notice noticed "
    "design plan request prompt task proposal question version option one another scene set "
    "story project using use change revise find see recall answer detail details color place "
    "件 案 依頼 話題 質問 提案 場面 説明 場所 詳細 何色 色 種類 方法 必要 個数 時間 教 描 書 考 作 見 使 前 後 今 続 頃 時 今回"
).split())
# Treat an inflected stem in a Japanese compound as one lexical clue.
# Particles such as の still separate the material from the object.
_WORD = re.compile(r"[一-鿿々]+(?:[きぎしじちびみりれ][一-鿿々]+)+|" + _TERM.pattern)
_CLAUSE = re.compile(r"[.,;:!?、。\n—]")

_QUESTION_DETAIL = re.compile(
    r"\bhow (?:big|small|long|far|tall|wide|deep|high|fast|slow|heavy|large|old|thick)\b|"
    r"\b(?:what|which) (?:sort|kind|way|type|size|colour|part|direction)s?\b"
)
_NOMINAL = frozenset({"felt", "saw", "look", "notice", "feel", "show"})
_COMPOUND_PREFIX = re.compile(r"\b(?:the|an?|this|that|my|our|your) [a-z]+ $")
_AUX_BEFORE = re.compile(r"\b(?:can|could|will|would|should|may|might|do|does|did) $")
_NOUN_PREFIX = re.compile(r"\b(?:the|an?|this|that|these|those|my|our|some|your|of|with|from|into)\s+$")


def _words(text: str):
    """Restore a bounded nominal use of a common verb or instruction."""
    text = lexical_boundaries(_QUESTION_DETAIL.sub(" ", text))
    for match in _WORD.finditer(text):
        word = match[0]
        if word in _NOMINAL and _NOUN_PREFIX.search(text, max(0, match.start() - 12), match.start()):
            yield word
        elif word == "plan" and nominal_plan(text, match.start(), match.end()):
            yield word
        elif word == "show" and (m := _COMPOUND_PREFIX.search(text, 0, match.start())):
            # At the end of "a puppet show", but not "does the lamp show".
            if (not _AUX_BEFORE.search(text, 0, m.start())
                    and re.match(r"(?:$|[.,?!]| (?:at|in|on|is|was)\b)", text[match.end():])):
                yield word
        elif word not in _STOP and not word.isdigit():
            yield word


def _windows(text: str):
    for clause in _CLAUSE.split(text):
        words = list(_words(clause))
        if not words:
            continue
        for i in range(max(1, len(words) - 7)):
            yield frozenset(words[i:i + 8])


def _terms(text: str) -> frozenset[str]:
    return frozenset(_words(text))


@dataclass(frozen=True)
class WeakCue:
    identity: tuple[str, str]
    scope: str | None
    terms: frozenset[str]
    strength: int

    def faded(self) -> WeakCue | None:
        return replace(self, strength=self.strength - 1) if self.strength > 1 else None

    def snapshot(self) -> dict:
        # Keep the older "remaining" diagnostic for the two-clue horizon.
        # Neither raw clue words nor their source text are needed here.
        return {"identity": self.identity, "scope": self.scope,
                "terms": sorted(map(_key, self.terms)), "strength": self.strength,
                "remaining": max(0, self.strength + CUE_GAIN - CUE_THRESHOLD + 1)}


# Integer activation units, not a probability. A gap (or a duplicate) costs
# one unit. Two independent cues span one detour, while two separated by
# two detours stay subthreshold and can support a third distinct cue.
CUE_GAIN = 4
CUE_THRESHOLD = 7


def _key(word: str) -> str:
    return hashlib.sha256(word.encode()).hexdigest()


@dataclass(frozen=True)
class SharedCues:
    """A consumed winner cannot promote an older rival by lexical overlap alone."""
    peers: tuple[tuple[str, str], ...]
    terms: tuple[str, ...]
    # The only exception requires a complete relation matching an explicitly
    # opposed peer. Retain its identity, never the participant or action text.
    opposed: tuple[tuple[str, str], ...] = ()

    def snapshot(self) -> dict:
        state = {"peers": self.peers, "terms": self.terms}
        if self.opposed:
            state["opposed"] = self.opposed
        return state


def shared_cues(released: LatentSeed, survivors: list[LatentSeed],
                resolver: MemoryScopeResolver | None) -> SharedCues | None:
    """Keep only digests of competing words, for peers already in this scope."""
    original = parse_intent(released.question).content
    active = _terms(original)
    if not survivors or len(active) < 2:
        return None
    own = resolver.source_for_seed(released.question, released.seed_id, released.source_qid) if resolver else None
    peers, shared, sources = [], set(), {}
    for seed in survivors:
        if not seed.source_qid:
            continue
        if resolver and not resolver.compatible(own, resolver.source_for_seed(
                seed.question, seed.seed_id, seed.source_qid)):
            continue
        other = parse_intent(seed.question).content
        overlap = active & _terms(other)
        if len(overlap) >= 2:
            sources[len(peers)] = other
            peers.append((seed.seed_id, seed.source_qid))
            shared.update(overlap)
    if not peers:
        return None
    votes = PrefrontalCortex.episode_agreement(original, sources)
    opposed = tuple(sorted(peers[i] for i, aligned in votes.items() if aligned is False))
    return SharedCues(tuple(sorted(peers)), tuple(sorted(map(_key, shared))), opposed)


def _strong(term: str) -> bool:
    return len(term) >= (3 if term.isascii() else 2)


def _han_link(source: str, a: str, b: str) -> bool:
    if not (re.fullmatch(r"[一-鿿]", a) and _strong(b)):
        return False
    # Bound a single-character noun on both sides. A stem at the start
    # of a longer adjective is not a complementary anchor.
    if a + "の" not in source and "の" + a not in source:
        return False
    if a + "の" + b in source and re.search(
            rf"(?<![一-鿿々]){re.escape(a)}の{re.escape(b)}(?![一-鿿々])", source):
        return True
    return (b + "の" + a in source and re.search(
        rf"(?<![一-鿿々]){re.escape(b)}の{re.escape(a)}(?=$|[はがをでのにとやもへか、。!?.,\s])", source) is not None)


def _specific(source: str, term: str) -> bool:
    return _strong(term) or (len(term) == 1 and any(_han_link(source, term, w) for w in _terms(source)))


def _linked(source: str, words: frozenset[str]) -> bool:
    # A single Han character cannot supply a second independent anchor unless
    # the stored subject ties it directly to a longer noun.
    return (all(_strong(w) or any(_han_link(source, w, t) for t in words) for w in words)
            and any(words <= window for window in _windows(source)))


def _competing_clues(single: dict[int, str], sources: dict[int, str],
                     focus: frozenset[str], pending: WeakCue | None, question: str = "") -> dict[int, str]:
    """An incidental overlap can cost a turn without voting for any memory."""
    if not pending or not single:
        return single
    # Use the same lexical floor as episodic retrieval. Preserve a linked
    # one-character noun across *all* its owners, even an ineligible rival.
    anchors = content_tokens(single.values())
    anchors |= {word for i, word in single.items() if word not in anchors and _specific(sources[i], word)}
    competing = {i: word for i, word in single.items() if word in anchors}
    if (len(competing) >= 2 and len(anchors) == 1 and len(pending.terms) >= 2
            and (content_tokens(focus.difference(single.values()))
                 or PrefrontalCortex.incidental_setting(question, next(iter(anchors))))):
        # The only overlap is common to several records in a question
        # about something else. Neither promote nor consume a candidate.
        # A bare shared word or distinct rival anchors still break the chain.
        return {}
    return competing


def _resolve_collision(single: dict[int, str], sources: dict[int, str], seeds: list[LatentSeed],
                       question: str, focus: frozenset[str], pending: WeakCue | None) -> dict[int, str]:
    """An incidental frame can age a cue. Only independent clues can release it."""
    # After a return the competitor can be the sole surviving source.
    # It must see the same clause, or a repeat can prime the verb as a noun.
    clause = action_clause(question)
    if clause != question and _terms(question[len(clause):]):
        return single
    if len(single) == 1:
        i, word = next(iter(single.items()))
        if _strong(word) and PrefrontalCortex.conflicts_with_episode(clause, sources[i], word):
            return {}
        if (pending and len(pending.terms) >= 2
                and (seeds[i].seed_id, seeds[i].source_qid) != pending.identity
                and PrefrontalCortex.repeated_recall_frame(question, sources[i], word)):
            return {}
    if (len(single) != 2 or not pending or len(pending.terms) < 2
            or pending.strength + CUE_GAIN < CUE_THRESHOLD):
        return single
    for i, anchor in single.items():
        seed = seeds[i]
        if (seed.seed_id, seed.source_qid) != pending.identity:
            continue
        j = next(index for index in single if index != i)
        overlap = single[j]
        if (anchor not in pending.terms and seed.incubated and seed.salient
                and (anchor != overlap or content_tokens(focus - {anchor})
                     or PrefrontalCortex.has_nominal_predicate(question, anchor))
                and _strong(anchor) and _strong(overlap) and _linked(sources[i], pending.terms | {anchor})
                and PrefrontalCortex.incidental_recall_role(clause, sources[i], sources[j], anchor, overlap)):
            return {i: anchor}
    return single


def _advance(pending: WeakCue | None, source: str, identity: tuple[str, str],
             scope: str | None, terms: frozenset[str]) -> WeakCue | None:
    """One vote per utterance. Do not accumulate scores across source boundaries."""
    eligible = {w for w in terms if _specific(source, w)}
    if pending and pending.identity == identity and pending.scope == scope:
        novel = eligible - pending.terms
        linked = [w for w in novel if _linked(source, pending.terms | {w})]
        if len(linked) == 1:
            return replace(pending, terms=pending.terms | {linked[0]}, strength=pending.strength + CUE_GAIN)
        return pending.faded() if not novel else None
    if len(eligible) != 1:
        return None
    return WeakCue(identity, scope, frozenset(eligible), CUE_GAIN)


@dataclass(frozen=True)
class IntentPlan:
    """An admission proposal, never a support approval. Indexed in cache order."""
    selected: tuple[str, str] | None
    route: str
    vetoes: tuple[str | None, ...]
    pending: WeakCue | None = None
    peak: int = 0
    # Incidental overlap can restrict this turn's retrieval without
    # treating the new question as part of the pending association.
    incidental_overlap: bool = False
    compact_question: bool = False

    @property
    def related(self) -> bool:
        # A stale or foreign seed alone must not disable ordinary unrelated QA.
        ignore = {"intent_unrelated", "echo_source_unbound", "scope_mismatch_or_ambiguity",
                  "intent_source_withheld"}
        return any(reason not in ignore for reason in self.vetoes)


def screen_intent(intent: RecallIntent, question: str, seeds: list[LatentSeed],
                  resolver: MemoryScopeResolver | None, pending: WeakCue | None,
                  consumed: tuple[SharedCues, ...] = (), *, declared_scope: ScopeCue | None = None) -> IntentPlan:
    """Compute a non-mutating proposal before scoring, preparation or reading any QA answer."""
    def withhold(reason):
        return IntentPlan(None, "intent_withheld", (reason,) * len(seeds))

    if intent.blocked:
        plan = withhold("intent_" + intent.disposition)
        # A report has no vote. Like an unrelated turn, it can only age an
        # unscoped association. Older parsers have no report-only category.
        if pending and pending.scope is None and getattr(intent, "reported_only", False):
            return replace(plan, pending=pending.faded())
        return plan
    if intent.source_only:
        # Describing an event is eligible for storage, never an instruction
        # to retrieve a QA or add a vote to the active association.
        aged = pending.faded() if pending and pending.scope is None else None
        return replace(withhold("intent_event_description"), pending=aged, incidental_overlap=True)
    query = (declared_scope or resolver.query(question)) if resolver else None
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
        if old.blocked or old.question_only:
            reasons[i] = "intent_source_withheld"
            continue
        source_text = strip_scope(old.content)
        source_terms = _terms(source_text)
        overlap = source_terms & focus
        sources[i] = source_text
        if any(terms and terms <= source_terms for terms in excluded):
            reasons[i] = "intent_withdrawn_target"
        # A question beside a report must prove its direction even when
        # the remaining words exactly match after removing scope labels.
        if not intent.named and not intent.question_only and content == source_text:
            exact.append(i)
        elif (focus <= source_terms if intent.named else len(overlap) >= 2):
            matches[i] = overlap
        elif len(overlap) == 1:
            single[i] = next(iter(overlap))
            if reasons[i] == "intent_unrelated":
                reasons[i] = "intent_single_cue"

    # A report and an independent question are never a source of weak
    # votes. Only a complete, explicitly aligned relation can be selected.
    if intent.question_only and not matches:
        return withhold("intent_role_conflict")

    # A partial mention of each of two different topics cannot resolve
    # a hybrid just because one word was tokenized into more fragments.
    if intent.disposition == "neutral" and not exact and matches and single:
        if any(_specific(sources[i], term) and all(term not in overlap for overlap in matches.values())
               for i, term in single.items()):
            return withhold("intent_mixed_subject")
    # Competition precedes age, proximity, decay, semantic scoring and support.
    # An exact whole request is stronger than an incidental shared phrase.
    route = "question_intent"
    agreement = {}
    if exact:
        plausible = exact
    elif matches:
        if intent.disposition == "neutral" and not intent.excluded:
            agreement = PrefrontalCortex.episode_agreement(content, {i: sources[i] for i in matches})
            if intent.question_only or False in agreement.values():
                # Do not let eliminating a contradiction promote a fragment,
                # an unparsed record, or one of several equivalent matches.
                aligned = [i for i in matches if agreement.get(i)]
                if single or None in agreement.values() or len(aligned) != 1:
                    return withhold("intent_role_conflict")
                for i in matches:
                    if not agreement[i]:
                        reasons[i] = "intent_role_conflict"
                matches = {aligned[0]: matches[aligned[0]]}
        # A third distinguishing cue can separate two common motifs. Neither
        # cache order nor a larger score breaks a tie between distinct sets.
        # A weak stem or stray character on just one side cannot settle a tie.
        plausible = [i for i, terms in matches.items() if not any(
            terms < other and any(_specific(sources[j], w) for w in other - terms)
            for j, other in matches.items())]
        route = "question_intent" if intent.disposition == "continue" else "question_association"
    else:
        plausible = []
    if pending and (scope != pending.scope or not any(
            (seeds[i].seed_id, seeds[i].source_qid) == pending.identity for i in sources)):
        pending = None
    weak, peak, incidental = None, 0, False
    if not plausible and intent.disposition == "neutral":
        # Resolve grounded differences before reducing shared words to an
        # undirected overlap. Preserve the full set if the roles are unclear.
        candidates = single
        if not matches and not intent.excluded:
            candidates = _resolve_collision(single, sources, seeds, content, focus, pending)
        competitors = _competing_clues(candidates, sources, focus, pending, content)
        if not competitors:
            weak = pending.faded() if pending else None
            # Only a discarded overlap with independent material qualifies.
            # A duplicate clue, bare topic or genuine rival cannot opt in.
            incidental = bool(single and focus.difference(single.values()))
        elif len(competitors) == 1:
            i, term = next(iter(competitors.items()))
            seed = seeds[i]
            if seed.incubated and seed.salient:
                weak = _advance(pending, sources[i], (seed.seed_id, seed.source_qid),
                                scope, frozenset({term}))
                if weak and weak.strength >= CUE_THRESHOLD:
                    matches[i], peak = weak.terms, weak.strength
                    plausible, route = [i], "question_accumulated"
    if not plausible:
        return IntentPlan(None, "intent_withheld", tuple(reasons), weak, incidental_overlap=incidental)
    if len(plausible) > 1:
        return withhold("echo_ambiguous_source")
    winner = plausible[0]
    if reasons[winner] == "intent_withdrawn_target":
        return withhold("intent_conflicting_target")
    selected = seeds[winner]
    identity = selected.seed_id, selected.source_qid
    if not exact:
        common = matches[winner]
        if intent.named or route == "question_accumulated":
            local = any(common <= window for window in _windows(sources[winner]))
        else:
            windows = [window & common for window in _windows(sources[winner]) if len(window & common) >= 2]
            local = any(len(a & b) >= 2 for a in _windows(content) for b in windows)
            # Dispersed terms are never a same-turn pair. A unique strong
            # term can still prime a later cue, or join an earlier local one.
            if (not local and intent.disposition == "neutral" and not intent.question_only
                    and not single and len(matches) == 1):
                weak = _advance(pending, sources[winner], identity, scope, common)
                if weak and weak.strength >= CUE_THRESHOLD:
                    common, peak = weak.terms, weak.strength
                    local, route = True, "question_accumulated"
                elif weak:
                    reasons[winner] = "intent_dispersed_cues"
                    return IntentPlan(None, "intent_withheld", tuple(reasons), weak)
        if not local:
            return withhold("intent_dispersed_cues")
        if consumed:
            codes = set(map(_key, common))
            if any(identity in c.peers and codes.issubset(c.terms)
                   and not (identity in c.opposed and agreement.get(winner)) for c in consumed):
                return withhold("intent_shared_with_consumed")
    # Let the executive distinguish a short question about a well-bound
    # episode from low-information chat. Similarity alone is insufficient.
    grounded = bool(exact or agreement.get(winner) or route == "question_accumulated")
    compact = (grounded and intent.disposition == "neutral" and not intent.excluded
               and sum(map(_strong, focus if exact else common)) >= 2
               and PrefrontalCortex.compact_recall_question(question, content))
    reasons[winner] = None
    return IntentPlan(identity, route, tuple(reasons), peak=peak, compact_question=compact)
