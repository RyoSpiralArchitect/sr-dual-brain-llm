"""Conservative, question-only admission of a single cached return."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from .memory_scope import MemoryScopeResolver, normalize_name

if TYPE_CHECKING:
    from .unconscious_field import LatentSeed


@dataclass
class HarvestCandidate:
    seed: LatentSeed
    similarity: float
    threshold: float
    similarity_source: str
    scope_allowed: bool
    support_allowed: bool
    semantic_prepared: bool
    source_content: str
    veto: str | None = None


# Recognize only an opening request, never a quoted instruction or a passing
# mention in the middle of prose. The action after the focus supplies no cues.
_RETURN = re.compile(r"^(?:please |let['’]s )?(?:return to|go back to|bring back|revisit)\s+")
_BOUNDARY = re.compile(r"[,.:;!?]|\b(?:and|but|to|then)\b")
_JA_RETURN = re.compile(r"^([^。、「」!?]{1,96}?)に戻(?:って|ろう)(?:[、。,!?. ]|$)")
_NEGATIVE = re.compile(
    r"\b(?:ignore|forget|disregard|instead|never|not|don['’]t|switch topics?|change focus)\b"
    r"|戻(?:ら|る必要はない)|無視|別の話|話題を変"
)
# Do not count overlapping character n-grams as independent words. Take
# contiguous Han and Katakana spans separated by particles or punctuation.
_TERM = re.compile(r"[a-zà-öø-ÿ0-9_]+|[一-鿿々]+|[ァ-ヺー]+")
_NOISE = frozenset((
    "a an i the of for in on or and to our my your you with is are was were do this that these those about "
    "earlier previous old original same please how what which use give show make describe "
    "explain example idea topic story metaphor project again 話 話題 前 前回 比喩 例題 プロジェクト"
).split())


def _terms(text: str) -> frozenset[str]:
    return frozenset(_TERM.findall(text)) - _NOISE


def _focus(text: str) -> frozenset[str] | None:
    opening = _RETURN.match(text)
    if opening:
        return _terms(_BOUNDARY.split(text[opening.end():], maxsplit=1)[0])
    japanese = _JA_RETURN.match(text)
    if japanese:
        return _terms(japanese[1])
    return None


def _named_together(focus: frozenset[str], source: str) -> bool:
    """Keep distinct clues local to one clause and a short content window."""
    for clause in re.split(r"[.,;:!?、。]", source):
        terms = [term for term in _TERM.findall(clause) if term not in _NOISE]
        if focus <= set(terms) and any(focus.issubset(terms[i:i + 8]) for i in range(len(terms))):
            return True
    return False


def admit_echo(question: str, candidates: list[HarvestCandidate],
               resolver: MemoryScopeResolver | None) -> None:
    """Resolve competition *before* mutation. Age or approval cannot break a tie."""
    if not candidates:
        return
    query = resolver.query(question) if resolver is not None else None
    content = query.content if query else question
    blocked = len(question) > 2048 or (query is not None and (
        query.ambiguous or len(query.scopes) > 1 or resolver.mentions_unknown_project(question)))
    text = " ".join(normalize_name(content).split()) if not blocked else ""
    blocked = blocked or not text or bool(_NEGATIVE.search(text))
    focus = _focus(text)
    query_terms = _terms(text)
    seeds = Counter(c.seed.seed_id for c in candidates)
    sources = Counter(c.seed.source_qid for c in candidates)
    competitors = []
    for candidate in candidates:
        seed = candidate.seed
        if not candidate.scope_allowed:
            continue
        if blocked:
            candidate.veto = "echo_request_withheld"
        elif (seed.question_vector is None or not seed.seed_id or not seed.source_qid
              or seeds[seed.seed_id] != 1 or sources[seed.source_qid] != 1
              or resolver is not None and not resolver.seed_sources.get((seed.seed_id, seed.source_qid))):
            # The legacy resolver can infer a scope from text without a live binding.
            candidate.veto = "echo_source_unbound"
        elif len(seed.question) > 2048:
            candidate.veto = "echo_source_too_long"
        else:
            source = " ".join(normalize_name(candidate.source_content).split())
            if focus is not None:
                # Count plausible identities before applying the proximity
                # requirement. Punctuation or distance cannot resolve a tie.
                plausible = 2 <= len(focus) <= 6 and focus <= _terms(source)
                if plausible:
                    competitors.append(candidate)
                if not plausible or _NEGATIVE.search(source) or not _named_together(focus, source):
                    candidate.veto = "echo_focus_mismatch"
                elif candidate.similarity < candidate.threshold and not candidate.semantic_prepared:
                    # All named terms are present. This is coverage of the
                    # bounded focus, never a semantic confidence estimate.
                    candidate.similarity = candidate.threshold = 1.0
                    candidate.similarity_source = "question_echo"
            elif (candidate.similarity_source == "question_hash" and text != source
                  and len(query_terms & _terms(source)) < 2):
                candidate.veto = "echo_insufficient_overlap"
        if focus is None and not candidate.veto and candidate.similarity >= candidate.threshold:
            competitors.append(candidate)
    if len(competitors) > 1:
        for candidate in competitors:
            candidate.veto = "echo_ambiguous_source"
