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

"""
Unconscious Field (Archetopos Integration)
==========================================

A pluggable subsystem that maps narratives to archetypal intensities and
provides a compact summary suitable for enriching the dual-brain controller
with an "unconscious" perspective.

Highlights (v0.2-inspired):
- Deterministic hash-based embedding with optional NumPy/Matplotlib upgrades.
- Tunable softmax temperature, embedding dimension, and curvature probing.
- Prototype catalogue with JSON persistence helpers.
- Polar projection for trajectory inspection (if Matplotlib is available).
- CLI-compatible entry points for demo, mapping, plotting, and tuning.

Author: SpiralReality / Archetopos Team
Version: 0.2-adapted
"""

from __future__ import annotations

import argparse
import csv
import copy
import dataclasses
import json
import math
import os
import random
import re
import sys
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .associative_echo import CUE_THRESHOLD, IntentPlan, SharedCues, WeakCue, screen_intent, shared_cues
from .intent_echo import RecallIntent, parse_intent
from .memory_scope import ScopeCue, normalize_name
from .question_ownership import QuestionLink
from .selective_echo import HarvestCandidate, admit_echo
from .schema import (
    ArchetypeActivation,
    AttentionBiasEntry,
    EmergentIdeaModel,
    GeometryModel,
    HarvestAttemptModel,
    PsychoidSignalModel,
    UnconsciousSummaryModel,
)

try:  # Optional imports (graceful)
    import numpy as np  # type: ignore

    HAVE_NUMPY = True
except Exception:  # pragma: no cover
    HAVE_NUMPY = False

plt = None
HAVE_MPL = False


def _lazy_import_mpl():  # pragma: no cover - optional dependency
    global HAVE_MPL, plt
    if HAVE_MPL and plt is not None:
        return plt
    try:
        import matplotlib.pyplot as plt_mod  # type: ignore
    except Exception:
        HAVE_MPL = False
        plt = None
        return None
    HAVE_MPL = True
    plt = plt_mod
    return plt_mod


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Prototype:
    id: str
    label: str
    keywords: List[str]
    motifs: List[str] = dataclasses.field(default_factory=list)
    notes: str = ""

    def keyword_set(self) -> List[str]:
        """Return a deduplicated list of canonical keywords + motifs."""

        merged = list(dict.fromkeys([kw.lower() for kw in self.keywords + self.motifs]))
        return merged


@dataclass
class Geometry:
    r: float
    theta: float
    curvature_proxy: float


@dataclass
class ArchetypeScore:
    id: str
    label: str
    similarity: float
    intensity: float


@dataclass
class EventMapping:
    event_id: str
    text: str
    embedding_dim: int
    geometry: Geometry
    archetype_map: List[ArchetypeScore]
    top_k: List[str]


@dataclass
class LatentSeed:
    """Cached trace for unresolved material incubating in the unconscious."""

    question: str
    draft: str
    archetype_id: str
    archetype_label: str
    intensity: float
    novelty: float
    vector: List[float]
    created_at: float
    exposures: int = 0
    seed_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    source_qid: str | None = None
    question_vector: List[float] | None = None

    def short_origin(self) -> str:
        base = self.question.strip() or self.draft.strip()
        return base[:120]

    @property
    def incubated(self) -> bool:
        return self.exposures + 1 >= 2

    @property
    def salient(self) -> bool:
        return self.intensity >= 0.08


class PsychoidArchetypeSampler:
    """Project archetypal intensities into an attention-bias style signal."""

    def __init__(
        self,
        prototypes: Dict[str, Prototype],
        *,
        qkv_dim: int = 16,
        max_chain: int = 24,
        smoothing: float = 0.72,
    ) -> None:
        self.prototypes = prototypes
        self.qkv_dim = max(4, qkv_dim)
        self.smoothing = smoothing
        self._chain: Deque[str] = deque(maxlen=max_chain)
        self._latent_resonance = 0.0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _keyword_overlap(self, archetype_id: str, tokens: Sequence[str]) -> Tuple[int, int]:
        proto = self.prototypes.get(archetype_id)
        if not proto:
            return 0, 0
        keywords = proto.keyword_set()
        if not keywords:
            return 0, 0
        overlap = sum(1 for kw in keywords if kw in tokens)
        return overlap, len(keywords)

    def sample_signal(
        self,
        mapping: EventMapping,
        *,
        question: str,
        draft: Optional[str] = None,
        qkv_dim: Optional[int] = None,
    ) -> PsychoidSignalModel:
        qkv = max(4, qkv_dim or self.qkv_dim)
        tokens = self._tokenize(f"{question} {draft or ''}")
        weighted: List[Tuple[ArchetypeScore, float, float]] = []
        for score in mapping.archetype_map:
            overlap, keyword_total = self._keyword_overlap(score.id, tokens)
            resonance = 0.0
            if keyword_total:
                resonance = overlap / keyword_total
            psychoid_weight = score.intensity * (1.0 + 0.6 * resonance)
            weighted.append((score, psychoid_weight, resonance))

        weighted.sort(key=lambda item: item[1], reverse=True)
        total_weight = sum(item[1] for item in weighted) or 1.0
        attention_bias: List[AttentionBiasEntry] = []
        bias_vector: List[float] = []
        top_entries = weighted[: max(1, min(4, len(weighted)))]
        for score, weight, resonance in top_entries:
            attention_bias.append(
                AttentionBiasEntry(
                    archetype=score.id,
                    label=score.label,
                    weight=float(weight / total_weight),
                    resonance=float(resonance),
                )
            )
        if attention_bias:
            for idx in range(qkv):
                entry = attention_bias[idx % len(attention_bias)]
                bias_vector.append(float(entry.weight))
        else:
            bias_vector = [0.0 for _ in range(qkv)]

        psychoid_tension = 0.0
        if weighted:
            peak = weighted[0][1]
            trough = weighted[-1][1]
            psychoid_tension = float(max(0.0, peak - trough))
        max_resonance = max((item[2] for item in weighted), default=0.0)
        self._latent_resonance = (
            self.smoothing * self._latent_resonance + (1.0 - self.smoothing) * max_resonance
        )

        if top_entries:
            top_score, _, _ = top_entries[0]
            overlap_tokens = [
                kw
                for kw in self.prototypes.get(top_score.id, Prototype("", "", [])).keywords
                if kw.lower() in tokens
            ]
            excerpt = overlap_tokens[0] if overlap_tokens else top_score.label
            self._chain.append(f"{top_score.id}:{excerpt}")

        return PsychoidSignalModel(
            attention_bias=attention_bias,
            bias_vector=bias_vector,
            psychoid_tension=psychoid_tension,
            resonance=float(self._latent_resonance),
            signifier_chain=list(self._chain),
        )

    def integrate_feedback(self, *, success: bool, reward: Optional[float]) -> None:
        decay = 0.78 if success else 0.62
        self._latent_resonance *= decay
        if reward is not None:
            self._latent_resonance += 0.12 * max(0.0, 0.75 - reward)
        self._latent_resonance = max(0.0, min(1.0, self._latent_resonance))
        if not success:
            self._chain.append("rupture")


# ---------------------------------------------------------------------------
# Embedding (pluggable)
# ---------------------------------------------------------------------------


class TextEmbedder:
    """Interface for text embedding."""

    def encode(self, texts: Sequence[str]) -> List[List[float]]:  # pragma: no cover - interface
        raise NotImplementedError


class HashEmbedder(TextEmbedder):
    """Deterministic pseudo-embedding via hashing (dependency-free)."""

    def __init__(self, dim: int = 128, slots: int = 8, seed: int = 0):
        self.dim = dim
        self.slots = slots
        self.seed = seed

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _vec(self, text: str) -> List[float]:
        tokens = self._tokenize(text)
        vec = [0.0] * self.dim
        for tok in tokens:
            h = _sha256_hex(tok)
            mix = int(h[:16], 16) ^ (self.seed & 0xFFFFFFFF)
            rng = random.Random(mix)
            for _ in range(self.slots):
                idx = rng.randrange(self.dim)
                val = rng.random() * 2.0 - 1.0
                vec[idx] += val
        return _l2_normalize(vec)

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _sha256_hex(s: str) -> str:
    import hashlib

    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _l2(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _l2_normalize(v: Sequence[float]) -> List[float]:
    n = _l2(v) or 1.0
    return [x / n for x in v]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denom = (_l2(a) * _l2(b)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / denom


def softmax(xs: Sequence[float], beta: float) -> List[float]:
    m = max(xs)
    exps = [math.exp(beta * (x - m)) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


# ---------------------------------------------------------------------------
# Prototypes I/O and defaults
# ---------------------------------------------------------------------------


DEFAULT_PROTOTYPES: Dict[str, Prototype] = {
    "self": Prototype(
        id="self",
        label="Self",
        keywords=[
            "center",
            "circle",
            "mandala",
            "integration",
            "quaternity",
            "coordinate_origin",
            "equilibrium",
            "taiji",
            "spiritual_center",
        ],
        notes="Integrative core; potential well minimum.",
    ),
    "persona": Prototype(
        id="persona",
        label="Persona",
        keywords=[
            "mask",
            "stage",
            "role",
            "business_card",
            "presentation",
            "festival",
            "society",
            "disguise",
            "spotlight",
            "reputation",
            "manners",
        ],
        notes="Social interface boundary with pronounced curvature.",
    ),
    "shadow": Prototype(
        id="shadow",
        label="Shadow",
        keywords=[
            "shadow",
            "pursuit",
            "hunter",
            "darkness",
            "monster",
            "fear",
            "concealment",
            "conflict",
            "denial",
            "envy",
            "destructive_impulse",
        ],
        notes="Negative curvature; bridge-like edges with tension.",
    ),
    "syzygy": Prototype(
        id="syzygy",
        label="Syzygy (Anima/Animus)",
        keywords=[
            "mirror",
            "water",
            "surface",
            "moon",
            "twin",
            "pair",
            "intersection",
            "fusion",
            "symmetry",
            "bride",
            "groom",
            "moonlight",
        ],
        notes="Double helix torsion with heightened twist.",
    ),
    "sage": Prototype(
        id="sage",
        label="Sage",
        keywords=[
            "sage",
            "mentor",
            "book",
            "library",
            "lighthouse",
            "guidepost",
            "insight",
            "prophecy",
            "mountaintop",
        ],
        notes="Knowledge hub with high betweenness centrality.",
    ),
    "trickster": Prototype(
        id="trickster",
        label="Trickster",
        keywords=[
            "fox",
            "jester",
            "transformation",
            "mischief",
            "misdirection",
            "reversal",
            "boundary_crossing",
            "chaos",
            "disruption",
        ],
        notes="Short-period loops and local phase transitions.",
    ),
    "hero": Prototype(
        id="hero",
        label="Hero",
        keywords=[
            "sword",
            "shield",
            "gate",
            "trial",
            "dragon",
            "journey",
            "quest",
            "return",
            "courage",
            "fire",
            "crossing",
            "victory_cry",
        ],
        notes="Momentum toward overcoming potential barriers.",
    ),
    "great_mother": Prototype(
        id="great_mother",
        label="Great Mother",
        keywords=[
            "mother",
            "nurturing",
            "sea",
            "earth",
            "cave",
            "embrace",
            "womb",
            "milk",
            "abundance",
            "harvest",
            "soil",
            "shell",
        ],
        notes="Enveloping basin; bowl-shaped potential well.",
    ),
    "child": Prototype(
        id="child",
        label="Child",
        keywords=[
            "egg",
            "sprout",
            "rebirth",
            "dawn",
            "hope",
            "innocence",
            "play",
            "birth",
        ],
        notes="Generative endpoint with positive curvature.",
    ),
}


def _tokenise(text: str) -> List[str]:
    if not text:
        return []
    return [tok for tok in re.findall(r"\w+", text.lower()) if tok]


def load_prototypes(path: Optional[str]) -> Dict[str, Prototype]:
    if not path:
        return {
            pid: Prototype(
                id=proto.id,
                label=proto.label,
                keywords=list(proto.keywords),
                motifs=list(proto.motifs),
                notes=proto.notes,
            )
            for pid, proto in DEFAULT_PROTOTYPES.items()
        }
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prototype file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        items = raw.items()
    else:
        items = [(r.get("id"), r) for r in raw]
    out: Dict[str, Prototype] = {}
    for pid, rec in items:
        if not pid:
            continue
        out[pid] = Prototype(
            id=pid,
            label=rec.get("label", pid),
            keywords=list(rec.get("keywords", [])),
            motifs=list(rec.get("motifs", [])),
            notes=rec.get("notes", ""),
        )
    return out


def save_prototypes(path: str, protos: Dict[str, Prototype]) -> None:
    arr = []
    for proto in protos.values():
        record = dataclasses.asdict(proto)
        # Maintain backwards compatibility for callers that expect keywords only.
        record.setdefault("motifs", list(proto.motifs))
        arr.append(record)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)


class ArchetypeRegistry:
    """Registry that manages archetype prototypes and motif metadata."""

    def __init__(
        self,
        prototypes: Optional[Dict[str, Prototype]] = None,
    ) -> None:
        self._prototypes: Dict[str, Prototype] = {}
        if prototypes is None:
            prototypes = load_prototypes(None)
        self._ingest(prototypes)
        self._rebuild_indexes()

    @classmethod
    def from_path(cls, path: str) -> "ArchetypeRegistry":
        return cls(load_prototypes(path))

    def _ingest(self, prototypes: Dict[str, Prototype]) -> None:
        for proto in prototypes.values():
            self.register(proto)

    def _rebuild_indexes(self) -> None:
        self._motif_index: Dict[str, Tuple[str, ...]] = {}
        for pid, proto in self._prototypes.items():
            keywords = proto.keyword_set()
            if keywords:
                self._motif_index[pid] = tuple(sorted(dict.fromkeys(keywords)))

    @property
    def prototypes(self) -> Dict[str, Prototype]:
        return self._prototypes

    def register(self, prototype: Prototype) -> Prototype:
        clone = Prototype(
            id=prototype.id,
            label=prototype.label,
            keywords=list(prototype.keywords),
            motifs=list(prototype.motifs),
            notes=prototype.notes,
        )
        self._prototypes[clone.id] = clone
        self._rebuild_indexes()
        return clone

    def extend(
        self,
        archetype_id: str,
        *,
        keywords: Iterable[str] | None = None,
        motifs: Iterable[str] | None = None,
        label: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Prototype:
        proto = self._prototypes.get(archetype_id)
        if proto is None:
            proto = Prototype(
                id=archetype_id,
                label=label or archetype_id,
                keywords=list(keywords or []),
                motifs=list(motifs or []),
                notes=notes or "",
            )
        else:
            proto = Prototype(
                id=proto.id,
                label=label or proto.label,
                keywords=list(proto.keywords),
                motifs=list(proto.motifs),
                notes=notes if notes is not None else proto.notes,
            )
            if keywords:
                proto.keywords = list(
                    dict.fromkeys(list(proto.keywords) + [kw for kw in keywords if kw])
                )
            if motifs:
                proto.motifs = list(
                    dict.fromkeys(list(proto.motifs) + [mt for mt in motifs if mt])
                )
        self._prototypes[proto.id] = proto
        self._rebuild_indexes()
        return proto

    def resolve(self, archetype_id: str) -> Optional[Prototype]:
        return self._prototypes.get(archetype_id)

    def motif_tags(self, tokens: Sequence[str]) -> Tuple[str, ...]:
        token_set = {tok.lower() for tok in tokens if tok}
        tags: List[str] = []
        for archetype_id, keywords in self._motif_index.items():
            overlap = len(token_set & set(keywords))
            if overlap:
                tags.append(f"archetype_match_{archetype_id}")
                tags.append(f"archetype_overlap_{archetype_id}_{overlap}")
        return tuple(sorted(set(tags)))

    def to_payload(self) -> Dict[str, object]:
        return {
            "count": len(self._prototypes),
            "archetypes": [dataclasses.asdict(proto) for proto in self._prototypes.values()],
        }


# ---------------------------------------------------------------------------
# Core mapping pipeline
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    dim: int = 128
    beta: float = 10.0
    k_curv: int = 3
    seed: int = 0


class Archetopos:
    def __init__(
        self,
        prototypes: Dict[str, Prototype],
        cfg: PipelineConfig,
        embedder: Optional[TextEmbedder] = None,
    ):
        self.prototypes = prototypes
        self.cfg = cfg
        self.embedder = embedder or HashEmbedder(dim=cfg.dim, seed=cfg.seed)
        self._proto_ids: List[str] = list(prototypes.keys())
        proto_texts = [
            " ".join(prototypes[pid].keyword_set()) for pid in self._proto_ids
        ]
        self._proto_vecs = self.embedder.encode(proto_texts)

    def map_events(self, texts: Sequence[str]) -> List[EventMapping]:
        vecs = self.embedder.encode(texts)
        sims = self._pairwise_proto_sims(vecs)
        intensities = [softmax(row, beta=self.cfg.beta) for row in sims]
        geom = self._geometry(vecs)
        out: List[EventMapping] = []
        for i, txt in enumerate(texts):
            amap = [
                ArchetypeScore(
                    id=self._proto_ids[j],
                    label=self.prototypes[self._proto_ids[j]].label,
                    similarity=float(sims[i][j]),
                    intensity=float(intensities[i][j]),
                )
                for j in range(len(self._proto_ids))
            ]
            amap.sort(key=lambda x: x.intensity, reverse=True)
            topk = [a.id for a in amap[:3]]
            out.append(
                EventMapping(
                    event_id=f"E{i+1:02d}",
                    text=txt,
                    embedding_dim=self.cfg.dim,
                    geometry=geom[i],
                    archetype_map=amap,
                    top_k=topk,
                )
            )
        return out

    def _pairwise_proto_sims(self, vecs: Sequence[Sequence[float]]) -> List[List[float]]:
        sims: List[List[float]] = []
        for v in vecs:
            row = [cosine(v, p) for p in self._proto_vecs]
            sims.append(row)
        return sims

    def _geometry(self, vecs: Sequence[Sequence[float]]) -> List[Geometry]:
        sim_matrix = _pairwise_sims(vecs)
        curvatures = [_curvature_proxy(sim_matrix, i, k=self.cfg.k_curv) for i in range(len(vecs))]
        xy_points = _project_2d(vecs)
        out: List[Geometry] = []
        for (x, y), kappa in zip(xy_points, curvatures):
            r = math.sqrt(x * x + y * y)
            theta = math.atan2(y, x)
            out.append(Geometry(r=r, theta=theta, curvature_proxy=kappa))
        return out


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _pairwise_sims(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(vecs)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            s = cosine(vecs[i], vecs[j])
            matrix[i][j] = s
            matrix[j][i] = s
    return matrix


def _curvature_proxy(sim_matrix: List[List[float]], i: int, k: int = 3) -> float:
    sims = [(s, j) for j, s in enumerate(sim_matrix[i]) if j != i]
    sims.sort(key=lambda t: t[0], reverse=True)
    top = [s for s, _ in sims[:k]] or [0.0]
    far = [s for s, _ in sims[-k:]] or [0.0]
    return (sum(top) / len(top)) - (sum(far) / len(far))


def _project_2d(vecs: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
    if HAVE_NUMPY:  # PCA via SVD
        X = np.array(vecs, dtype=float)
        Xc = X - X.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        take = min(2, Vt.shape[0])
        coords = Xc @ Vt.T[:, :take]
        if coords.shape[1] < 2:
            coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])), mode="constant")
        norms = np.linalg.norm(coords, axis=1, keepdims=True) + 1e-9
        coords = coords / norms
        return [(float(c[0]), float(c[1])) for c in coords]
    out: List[Tuple[float, float]] = []
    for v in vecs:
        x = sum(v[::2])
        y = sum(v[1::2])
        n = math.sqrt(x * x + y * y) or 1.0
        out.append((x / n, y / n))
    return out


# ---------------------------------------------------------------------------
# JSON/CSV/Plot outputs
# ---------------------------------------------------------------------------


def export_json(path: str, events: List[EventMapping], prototypes: Dict[str, Prototype]) -> None:
    payload = {
        "version": "0.2",
        "generated_at": _utcnow(),
        "events": [
            {
                "event_id": ev.event_id,
                "timestamp": _utcnow(),
                "modality": "text",
                "text": ev.text,
                "embedding_dim": ev.embedding_dim,
                "geometry": dataclasses.asdict(ev.geometry),
                "archetype_map": [dataclasses.asdict(a) for a in ev.archetype_map],
                "top_k": list(ev.top_k),
                "links": [],
            }
            for ev in events
        ],
        "archetype_definitions": [dataclasses.asdict(p) for p in prototypes.values()],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def export_csv(path: str, events: List[EventMapping]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "event_id",
                "top1",
                "top1_intensity",
                "top2",
                "top2_intensity",
                "top3",
                "top3_intensity",
                "r",
                "theta",
                "curvature_proxy",
                "text",
            ]
        )
        for ev in events:
            top = ev.archetype_map[:3]
            writer.writerow(
                [
                    ev.event_id,
                    getattr(top[0], "id", ""),
                    f"{getattr(top[0], 'intensity', 0.0):.4f}",
                    getattr(top[1], "id", ""),
                    f"{getattr(top[1], 'intensity', 0.0):.4f}",
                    getattr(top[2], "id", ""),
                    f"{getattr(top[2], 'intensity', 0.0):.4f}",
                    f"{ev.geometry.r:.4f}",
                    f"{ev.geometry.theta:.4f}",
                    f"{ev.geometry.curvature_proxy:.4f}",
                    ev.text,
                ]
            )


def plot_polar(path: str, events: List[EventMapping], title: str = "SpiralArchetopos — Polar (r, θ)") -> None:
    plt_mod = _lazy_import_mpl()
    if plt_mod is None:  # pragma: no cover
        raise RuntimeError("matplotlib is not available for plotting")
    thetas = [ev.geometry.theta for ev in events]
    rs = [ev.geometry.r for ev in events]
    labels = [ev.event_id for ev in events]
    plt_mod.figure(figsize=(6, 6))
    ax = plt_mod.subplot(111, projection="polar")
    ax.plot(thetas, rs, marker="o")
    for th, r, lab in zip(thetas, rs, labels):
        ax.text(th, r, lab)
    ax.set_title(title)
    plt_mod.tight_layout()
    plt_mod.savefig(path, dpi=160)
    plt_mod.close()


# ---------------------------------------------------------------------------
# Convenience / CLI
# ---------------------------------------------------------------------------


DEMO_EVENTS = [
    "In a dream, someone chases me through a dark forest. My legs grow heavier the more I run.",
    "At a festival I dance with a mask and laugh with the crowd.",
    "In an old library a mentor-like woman shows me the way.",
    "At the bottom of the sea, a gigantic motherly presence holds me in a cave.",
    "When I fix a broken clock, time runs backward and I meet my younger self.",
    "A cunning fox offers to guide me but leads me astray on purpose.",
    "Standing at the center of a meditation circle, I feel united with the world.",
    "I face the shadow of a dragon while holding a sword.",
]


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f]
    return [ln for ln in lines if ln]


def cmd_demo(args: argparse.Namespace) -> None:
    protos = load_prototypes(args.prototypes)
    cfg = PipelineConfig(dim=args.dim, beta=args.beta, k_curv=args.k, seed=args.seed)
    arc = Archetopos(protos, cfg)
    events = arc.map_events(DEMO_EVENTS)
    if args.out_json:
        export_json(args.out_json, events, protos)
    if args.out_csv:
        export_csv(args.out_csv, events)
    if args.plot:
        plot_polar(args.plot, events, title=f"SpiralArchetopos — Polar (β={args.beta})")
    _print_summary(events)


def cmd_map(args: argparse.Namespace) -> None:
    if args.texts:
        texts = _read_lines(args.texts)
    else:
        print("[map] No --texts provided; reading stdin (one line per event)...", file=sys.stderr)
        texts = [ln.strip() for ln in sys.stdin if ln.strip()]
    protos = load_prototypes(args.prototypes)
    cfg = PipelineConfig(dim=args.dim, beta=args.beta, k_curv=args.k, seed=args.seed)
    arc = Archetopos(protos, cfg)
    events = arc.map_events(texts)
    if args.out_json:
        export_json(args.out_json, events, protos)
    if args.out_csv:
        export_csv(args.out_csv, events)
    if args.plot:
        plot_polar(args.plot, events, title=f"SpiralArchetopos — Polar (β={args.beta})")
    _print_summary(events)


def cmd_plot(args: argparse.Namespace) -> None:
    if not args.in_json:
        raise ValueError("--in-json is required for plot command")
    with open(args.in_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    events = []
    for ev in payload.get("events", []):
        geom = ev.get("geometry", {})
        g = Geometry(
            r=float(geom.get("r", 0.0)),
            theta=float(geom.get("theta", 0.0)),
            curvature_proxy=float(geom.get("curvature_proxy", 0.0)),
        )
        amap = [ArchetypeScore(**a) for a in ev.get("archetype_map", [])]
        events.append(
            EventMapping(
                event_id=ev.get("event_id", "E00"),
                text=ev.get("text", ""),
                embedding_dim=int(ev.get("embedding_dim", 0)),
                geometry=g,
                archetype_map=amap,
                top_k=list(ev.get("top_k", [])),
            )
        )
    if args.plot:
        plot_polar(args.plot, events, title=args.title or "SpiralArchetopos — Polar")


def cmd_tune(args: argparse.Namespace) -> None:
    protos = load_prototypes(args.prototypes)
    if args.add:
        pid = args.add[0]
        extra = args.add[1:]
        if pid not in protos:
            protos[pid] = Prototype(id=pid, label=pid, keywords=[])
        merged = list(dict.fromkeys(list(protos[pid].keywords) + list(extra)))
        protos[pid].keywords = merged
        print(f"[tune] Added {len(extra)} keywords to '{pid}'.")
    if args.save_to:
        save_prototypes(args.save_to, protos)
        print(f"[tune] Saved prototypes -> {args.save_to}")
    else:
        print(json.dumps([dataclasses.asdict(p) for p in protos.values()], ensure_ascii=False, indent=2))


def _print_summary(events: List[EventMapping]) -> None:
    print("Top-1 archetype per event:")
    for ev in events:
        top1 = ev.archetype_map[0]
        print(f"  {ev.event_id}: {top1.label} ({top1.id}) — intensity={top1.intensity:.3f}")


# ---------------------------------------------------------------------------
# Argparse wiring
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SpiralArchetopos v0.2 — map narratives to archetypal fields"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--prototypes", type=str, default=None, help="Path to prototypes.json")
        sp.add_argument("--dim", type=int, default=128, help="Embedding dimension for HashEmbedder")
        sp.add_argument("--beta", type=float, default=10.0, help="Softmax temperature")
        sp.add_argument("--k", type=int, default=3, help="k for curvature proxy")
        sp.add_argument("--seed", type=int, default=0, help="Embedding RNG seed mix-in")
        sp.add_argument("--out-json", type=str, default=None, help="Export mapping JSON path")
        sp.add_argument("--out-csv", type=str, default=None, help="Export mapping CSV path")
        sp.add_argument("--plot", type=str, default=None, help="Save polar plot PNG path")

    demo = sub.add_parser("demo", help="Run on built-in demo events")
    add_common(demo)

    map_parser = sub.add_parser("map", help="Map events from --texts file or stdin")
    add_common(map_parser)
    map_parser.add_argument(
        "--texts",
        type=str,
        default=None,
        help="UTF-8 text file (one event per line); if omitted, read stdin",
    )

    plot_parser = sub.add_parser("plot", help="Plot polar from an existing mapping JSON")
    plot_parser.add_argument("--in-json", type=str, required=True, help="Input JSON path")
    plot_parser.add_argument("--plot", type=str, required=True, help="Output PNG path")
    plot_parser.add_argument("--title", type=str, default=None, help="Optional plot title")

    tune = sub.add_parser("tune", help="Modify prototypes (add keywords; print or save)")
    tune.add_argument("--prototypes", type=str, default=None, help="Path to prototypes.json")
    tune.add_argument("--add", nargs="+", help="Usage: --add <proto_id> <kw1> <kw2> ...")
    tune.add_argument("--save-to", type=str, default=None, help="Write prototypes to this path")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        cmd_demo(args)
    elif args.cmd == "map":
        cmd_map(args)
    elif args.cmd == "plot":
        cmd_plot(args)
    elif args.cmd == "tune":
        cmd_tune(args)
    else:  # pragma: no cover
        parser.print_help()
        return 2
    return 0


# ---------------------------------------------------------------------------
# Integration helper for the dual-brain controller
# ---------------------------------------------------------------------------


class UnconsciousField:
    """Wrapper that provides archetypal summaries for controller integration."""

    def __init__(
        self,
        *,
        prototypes: Optional[Dict[str, Prototype]] = None,
        registry: Optional[ArchetypeRegistry] = None,
        config: Optional[PipelineConfig] = None,
        embedder: Optional[TextEmbedder] = None,
        recall_mode: str = "question",
        semantic_index=None,
        selective_echo: bool = False,
        intent_echo: bool = False,
    ) -> None:
        if registry is None:
            registry = ArchetypeRegistry(prototypes)
        elif prototypes:
            for proto in prototypes.values():
                registry.register(proto)
        self.registry = registry
        self.prototypes = self.registry.prototypes
        self.config = config or PipelineConfig()
        self.pipeline = Archetopos(self.prototypes, self.config, embedder=embedder)
        if recall_mode not in {"question", "legacy_payload"}:
            raise ValueError("Unknown recall mode")
        if type(selective_echo) is not bool or (selective_echo and recall_mode != "question"):
            raise ValueError("Selective echo requires a boolean flag and question recall")
        if type(intent_echo) is not bool or (intent_echo and recall_mode != "question"):
            raise ValueError("Intent echo requires a boolean flag and question recall")
        self.recall_mode = recall_mode
        self.selective_echo = selective_echo
        self.intent_echo = intent_echo
        self._weak_cue: WeakCue | None = None
        self._cue_event = "idle"
        self._cue_peak = 0
        self._echo_partial = False
        self._prevent_redeposit = False
        self._question_link: QuestionLink | None = None
        self._question_advanced = False
        self._consumed_cues: tuple[SharedCues, ...] = ()
        self.semantic_index = semantic_index
        self.recall_scope_resolver = None
        self.declared_scope: ScopeCue | None = None
        self.recall_query = None
        self.recall_evidence_allowlist = None
        self._question_embedder = HashEmbedder(dim=self.config.dim, seed=self.config.seed)
        self._seed_cache: List[LatentSeed] = []
        self._staging: list[LatentSeed] | None = None
        self._max_cache = 24
        self._pending_stress_release = 0.0
        self._last_emergent: List[EmergentIdeaModel] = []
        self._last_harvest_attempts: List[HarvestAttemptModel] = []
        self._last_stress_release = 0.0
        self._last_cache_depth = 0
        self._psychoid_sampler = PsychoidArchetypeSampler(self.prototypes)
        self._last_psychoid_signal: Optional[PsychoidSignalModel] = None

    def fork(self) -> "UnconsciousField":
        """Independent in-memory snapshot of all field/pipeline/sampler state.

        This clones the field, not controller history, model clients or sessions.
        Custom embedders must support deepcopy; no snapshot is deserialized.
        """
        return copy.deepcopy(self)

    def memory_state(self) -> Dict[str, Any]:
        """Auditable cache/sampler state; not a fingerprint of model weights."""
        return {
            "scope": "unconscious_cache_and_sampler",
            "recall_mode": self.recall_mode,
            **({"selective_echo": True} if self.selective_echo else {}),
            **({"intent_echo": True, "shared_cues": [c.snapshot() for c in self._consumed_cues],
                "weak_cue": self._weak_cue.snapshot()
                if self._weak_cue else None} if self.intent_echo else {}),
            "question_embedding": {"kind": "deterministic_hash", "dim": self._question_embedder.dim,
                                   "seed": self._question_embedder.seed},
            "semantic_index": self.semantic_index.snapshot() if self.semantic_index is not None else None,
            "recall_scope": self.recall_scope_resolver.snapshot() if self.recall_scope_resolver is not None else None,
            "recall_evidence_allowlist": sorted(self.recall_evidence_allowlist) if self.recall_evidence_allowlist is not None else None,
            "seeds": [dataclasses.asdict(seed) for seed in self._seed_cache],
            "pending_stress_release": self._pending_stress_release,
            "sampler_chain": list(self._psychoid_sampler._chain),
            "sampler_resonance": self._psychoid_sampler._latent_resonance,
        }

    @staticmethod
    def _payload(question: str, draft: Optional[str]) -> str:
        payload = f"Question: {question.strip()}"
        if draft:
            payload = f"{payload}\nDraft: {draft.strip()}"
        return payload

    def _vectorize(self, payload: str) -> List[float]:
        return list(self.pipeline.embedder.encode([payload])[0])

    def _trim_cache(self) -> None:
        if len(self._seed_cache) <= self._max_cache:
            return
        self._seed_cache.sort(key=lambda seed: seed.created_at)
        self._seed_cache = self._seed_cache[-self._max_cache :]

    def clear_cue(self) -> None:
        """Drop a partial association without deleting the original QA."""
        self._question_link = None
        self._weak_cue = None
        self._cue_event, self._cue_peak = "withdrawn", 0

    def cue_activity(self) -> dict:
        """A bounded decision trace. No source IDs, questions or clue words."""
        return {"event": self._cue_event, "threshold": CUE_THRESHOLD, "peak": self._cue_peak,
                "level": self._weak_cue.strength if self._weak_cue else 0}

    @contextmanager
    def question_turn(self, *, scoped: bool):
        """Only a completed introduction or recognized pause may pass the floor on."""
        prior = self._question_link
        prior_veto = prior if prior and not prior.personal else None
        # A declaration breaks positive carry-over. It cannot turn a
        # third-party introduction into permission to consult a scoped QA.
        if scoped and self._question_link and self._question_link.personal:
            self._question_link = None
        self._question_advanced = False
        try:
            yield
        except BaseException:
            # A failed turn cannot grant a handoff, or spend an existing
            # guest/expiry veto and let a retry fall through to lexical recall.
            self.clear_cue()
            self._question_link = prior_veto
            self._cue_event = "cleared"
            raise
        else:
            if not self._question_advanced:
                self._question_link = prior_veto
            elif scoped and self._question_link and self._question_link.personal:
                self._question_link = None
        finally:
            self.declared_scope = None

    def resolve_intent(self, question: str) -> RecallIntent:
        """A preview cannot consume the speaker cue or consult earlier answers."""
        return parse_intent(question, previous=self._question_link)

    def plan_intent(self, question: str, intent: RecallIntent | None = None) -> IntentPlan:
        """Preview admission without advancing incubation or spending a cue."""
        plan = screen_intent(intent or self.resolve_intent(question), self.recall_query or question,
                             self._seed_cache, self.recall_scope_resolver, self._weak_cue, self._consumed_cues,
                             declared_scope=self.declared_scope)
        if plan.selected:
            seed = self._seed_cache[plan.vetoes.index(None)]
            if not seed.incubated or not seed.salient:
                # The identity was unambiguous but cannot be exposed or sent
                # for support preparation on this turn.
                return dataclasses.replace(plan, selected=None, compact_question=False)
        return plan

    def _intent_candidates(self, question: str, intent: RecallIntent) -> List[HarvestCandidate]:
        plan = self.plan_intent(question, intent)
        previous, current = self._weak_cue, plan.pending
        # Retrieval remains exclusive on incidental overlap. Only a
        # genuine partial cue must be barred from becoming its own seed.
        self._echo_partial = plan.related and not plan.incidental_overlap
        # A failed support check must not turn a bound follow-up into a
        # substitute record that could answer its own repetition.
        self._prevent_redeposit = intent.blocked or intent.question_only or plan.selected is not None
        self._cue_peak = current.strength if current else plan.peak
        if intent.disposition == "withdraw":
            self._cue_event = "withdrawn"
        elif current is None:
            self._cue_event = "cleared" if previous else "idle"
        elif previous is None or current.identity != previous.identity or current.scope != previous.scope:
            self._cue_event = "primed"
        else:
            self._cue_event = "strengthened" if current.strength > previous.strength else "faded"
        self._weak_cue = current
        candidates = []
        for seed, veto in zip(self._seed_cache, plan.vetoes):
            route, similarity, threshold = "intent_withheld", 0.0, 1.0
            semantic = None
            allowed = (self.recall_evidence_allowlist is None
                       or (seed.seed_id, seed.source_qid) in self.recall_evidence_allowlist)
            if veto is None:
                # The question-only decision must precede even a cached semantic
                # comparison. A prepared negative comparison cannot be rescued.
                route, similarity = plan.route, 1.0
                if plan.selected and allowed and self.semantic_index is not None:
                    scope = None
                    if self.recall_scope_resolver is not None:
                        scope = self.recall_scope_resolver.seed_sources[plan.selected][1]
                    query = self.recall_query or question
                    options = {"source_scope": scope}
                    if self.declared_scope is not None:
                        options["query_scope"] = self.declared_scope
                    semantic = self.semantic_index.similarity(query, seed.question, **options)
                    if semantic is not None:
                        route, similarity = "question_semantic", semantic
                        threshold = self.semantic_index.threshold_for(query, seed.question, **options)
            candidates.append(HarvestCandidate(
                seed, similarity, threshold, route, veto != "scope_mismatch_or_ambiguity", allowed,
                semantic is not None, "", veto,
            ))
        return candidates

    def _similarity_candidates(self, vector: List[float], question: str) -> List[HarvestCandidate]:
        question = self.recall_query if self.recall_query is not None else question
        question_vector = self._question_embedder.encode([question])[0] if self.recall_mode == "question" else None
        candidates: List[HarvestCandidate] = []
        for seed in self._seed_cache:
            similarity = cosine(vector, seed.vector)
            similarity_source = "legacy_payload"
            if self.recall_mode == "question" and seed.question_vector is not None:
                similarity = cosine(question_vector, seed.question_vector)
                similarity_source = "question_hash"
            threshold = 0.68 + 0.12 * min(1.0, seed.novelty)
            scope_allowed = True
            source_scope = None
            source_content = seed.question
            if self.recall_mode == "question" and self.recall_scope_resolver is not None:
                resolver = self.recall_scope_resolver
                source = resolver.source_for_seed(seed.question, seed.seed_id, seed.source_qid)
                scope_allowed = resolver.compatible(self.declared_scope or resolver.query(question), source)
                source_scope = next(iter(source.scopes)) if len(source.scopes) == 1 else None
                if self.selective_echo:
                    source_content = source.content
            semantic = None
            if self.recall_mode == "question" and self.semantic_index is not None:
                options = {"source_scope": source_scope}
                if self.declared_scope is not None:
                    options["query_scope"] = self.declared_scope
                semantic = self.semantic_index.similarity(question, seed.question, **options)
                semantic_threshold = self.semantic_index.threshold_for(question, seed.question, **options)
                if (semantic is not None and semantic >= semantic_threshold
                        and similarity < threshold):
                    similarity = semantic
                    threshold = semantic_threshold
                    similarity_source = "question_semantic"
            support_allowed = (self.recall_evidence_allowlist is None
                               or (seed.seed_id, seed.source_qid) in self.recall_evidence_allowlist)
            candidates.append(HarvestCandidate(
                seed, similarity, threshold, similarity_source, scope_allowed, support_allowed,
                semantic is not None, source_content,
            ))
        if self.selective_echo:
            admit_echo(question, candidates, self.recall_scope_resolver)
            # A skipped or unsupported return should not become a competing
            # duplicate of the still-live original.
            self._prevent_redeposit = any(
                not c.veto and c.scope_allowed and not c.support_allowed and c.similarity >= c.threshold
                for c in candidates
            )
        return candidates

    @contextmanager
    def stage_consult(self):
        """A completion-aware review may be deferred after the field is read."""
        staged = []
        prior = self._weak_cue
        self._staging = staged
        try:
            yield staged
        finally:
            self._staging = None
            if staged and self._cue_event == "released":
                # Until dispatch, keep only the old association with one
                # turn of decay. The proposed match cannot reinforce itself.
                self._cue_event = "withheld"
                if prior and any((s.seed_id, s.source_qid) == prior.identity and
                                 any(s is t for t in self._seed_cache) for s in staged):
                    self._weak_cue = prior.faded()

    def _record_consumption(self, released: LatentSeed | None) -> None:
        if self.intent_echo:
            live = {(s.seed_id, s.source_qid) for s in self._seed_cache}
            self._consumed_cues = tuple(c for c in self._consumed_cues if live.intersection(c.peers))
            if released and (overlap := shared_cues(released, self._seed_cache, self.recall_scope_resolver)):
                self._consumed_cues = (*self._consumed_cues, overlap)[-self._max_cache:]

    def spend_staged(self, staged: list[LatentSeed], evidence: list[dict]) -> None:
        """Spend only the same live objects and only on an actual dispatch."""
        sent = {(item["seed_id"], item["source_qid"]) for item in evidence}
        for seed in staged:
            if (seed.seed_id, seed.source_qid) in sent and any(seed is s for s in self._seed_cache):
                self._seed_cache = [s for s in self._seed_cache if s is not seed]
                self._record_consumption(seed)
                if self.intent_echo and self._cue_peak >= CUE_THRESHOLD:
                    self._weak_cue = None
                    self._cue_event = "released"
        self._last_cache_depth = len(self._seed_cache)
        staged.clear()

    def _harvest_emergent(self, vector: List[float], *, question: str,
                          intent: RecallIntent | None) -> List[EmergentIdeaModel]:
        ideas: List[EmergentIdeaModel] = []
        attempts: List[HarvestAttemptModel] = []
        survivors: List[LatentSeed] = []
        released = None
        candidates = (self._intent_candidates(question, intent) if intent is not None
                      else self._similarity_candidates(vector, question))
        for candidate in candidates:
            seed = candidate.seed
            similarity, threshold = candidate.similarity, candidate.threshold
            similarity_source = candidate.similarity_source
            incubation = seed.exposures + 1
            similarity_pass = (similarity >= threshold and candidate.scope_allowed
                               and candidate.support_allowed and not candidate.veto)
            incubation_pass = seed.incubated
            intensity_pass = seed.salient
            emerged = similarity_pass and incubation_pass and intensity_pass
            failure_reasons: List[str] = []
            if not candidate.scope_allowed:
                failure_reasons.append("scope_mismatch_or_ambiguity")
            if not candidate.support_allowed:
                failure_reasons.append("evidence_support_not_approved")
            if candidate.veto and candidate.veto not in failure_reasons:
                failure_reasons.append(candidate.veto)
            if self.intent_echo:
                below_threshold = not candidate.veto and similarity < threshold
            else:
                below_threshold = similarity < threshold or (not self.selective_echo and not similarity_pass)
            if below_threshold:
                failure_reasons.append("similarity_below_threshold")
            if not incubation_pass:
                failure_reasons.append("insufficient_incubation")
            if not intensity_pass:
                failure_reasons.append("low_intensity")
            decayed_intensity = seed.intensity * 0.96
            status = "emerged" if emerged else ("survived" if decayed_intensity >= 0.05 else "decayed")
            attempts.append(
                HarvestAttemptModel(
                    seed_id=seed.seed_id,
                    source_qid=seed.source_qid,
                    similarity_source=similarity_source,
                    archetype=seed.archetype_id,
                    label=seed.archetype_label,
                    intensity=round(seed.intensity, 4),
                    novelty=round(seed.novelty, 4),
                    incubation_rounds=incubation,
                    trigger_similarity=round(similarity, 4),
                    threshold=round(threshold, 4),
                    threshold_gap=round(max(0.0, threshold - similarity), 4),
                    threshold_margin=round(similarity - threshold, 4),
                    emerged=emerged,
                    similarity_pass=similarity_pass,
                    incubation_pass=incubation_pass,
                    intensity_pass=intensity_pass,
                    failure_reasons=failure_reasons,
                    status=status,
                    origin=seed.short_origin() if emerged or not self.intent_echo else "",
                )
            )
            if emerged:
                released = seed
                ideas.append(
                    EmergentIdeaModel(
                        seed_id=seed.seed_id,
                        source_qid=seed.source_qid,
                        archetype=seed.archetype_id,
                        label=seed.archetype_label,
                        intensity=round(seed.intensity, 4),
                        incubation_rounds=incubation,
                        trigger_similarity=round(similarity, 4),
                        origin=seed.short_origin(),
                    )
                )
                if self._staging is not None:
                    self._staging.append(seed)
                    self._prevent_redeposit = True
                    released = None
            if not emerged or self._staging is not None:
                seed.exposures = incubation
                seed.intensity = decayed_intensity
                if seed.intensity >= 0.05:
                    survivors.append(seed)
        self._seed_cache = survivors
        self._record_consumption(released)
        if self._weak_cue and not any(self._weak_cue.identity == (s.seed_id, s.source_qid) for s in survivors):
            self._weak_cue = None
            self._cue_event = "cleared"
        if self.intent_echo and self._cue_peak >= CUE_THRESHOLD:
            self._cue_event = "released" if ideas else "withheld"
        self._last_harvest_attempts = attempts
        return ideas

    def analyse(
        self,
        *,
        question: str,
        draft: Optional[str] = None,
    ) -> EventMapping:
        """Return the archetypal profile while surfacing emergent insights."""

        payload = self._payload(question, draft)
        mapping = self.pipeline.map_events([payload])[0]
        vector = self._vectorize(payload)
        intent = self.resolve_intent(question) if self.intent_echo else None
        emergent = self._harvest_emergent(vector, question=question, intent=intent)
        stress_release = self._pending_stress_release
        self._pending_stress_release = 0.0
        self._last_emergent = emergent
        self._last_stress_release = stress_release
        self._last_cache_depth = len(self._seed_cache)
        self._last_psychoid_signal = self._psychoid_sampler.sample_signal(
            mapping, question=question, draft=draft
        )
        if self.intent_echo:
            # Earlier signifiers have no source approval or scope binding.
            self._last_psychoid_signal.signifier_chain = self._last_psychoid_signal.signifier_chain[-1:]
        if intent is not None:
            self._question_link = intent.next_question
            # A comment that actually engaged another memory is a
            # competing context. Do not revive the earlier speaker.
            if (self._question_link and self._question_link.stage != "direct"
                    and (emergent or self._weak_cue)):
                self._question_link = None
            self._question_advanced = True
        return mapping

    def integrate_outcome(
        self,
        *,
        mapping: Optional[EventMapping],
        question: str,
        draft: str,
        final_answer: str,
        success: bool,
        decision_state: Optional[Dict[str, Any]] = None,
        affect: Optional[Dict[str, float]] = None,
        novelty: Optional[float] = None,
        reward: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Update caches after the conscious processing loop completes."""

        decision_state = decision_state or {}
        if mapping is None:
            return {
                "seed_cached": False,
                "stress_delta": 0.0,
                "cache_depth": len(self._seed_cache),
            }

        payload = self._payload(question, draft)
        vector = self._vectorize(payload)
        top_score: Optional[ArchetypeScore] = mapping.archetype_map[0] if mapping.archetype_map else None
        archetype_id = top_score.id if top_score else (mapping.top_k[0] if mapping.top_k else "unknown")
        archetype_label = top_score.label if top_score else archetype_id
        intensity = top_score.intensity if top_score else 0.0
        novelty_value = novelty if novelty is not None else float(decision_state.get("novelty", 0.0))
        left_conf = float(decision_state.get("left_conf_raw", 1.0))
        right_source = decision_state.get("right_source")

        stress_val = 0.0
        if affect:
            stress_val += max(0.0, -float(affect.get("valence", 0.0)))
            stress_val += max(0.0, float(affect.get("risk", 0.0)) - 0.5)
        if not success:
            stress_val += 0.2
        if reward is not None and reward < 0.5:
            stress_val += 0.1

        should_cache = False
        seed: LatentSeed | None = None
        if affect and float(affect.get("valence", 0.0)) < -0.25:
            should_cache = False
        else:
            should_cache = (
                (not success)
                or left_conf < 0.55
                or novelty_value > 0.65
                or right_source == "right_model_fallback"
            ) and intensity >= 0.1

        if self.selective_echo and self._prevent_redeposit:
            should_cache = False
        if self.intent_echo and should_cache:
            admission = parse_intent(question)
            # A repeated observation must not compete with its own source
            # on a later cue. Keep the existing identity and its incubation.
            repeated = admission.source_only and any(
                normalize_name(item.question).strip(" .。") == admission.content for item in self._seed_cache)
            if (self._last_emergent or self._prevent_redeposit or (self._echo_partial and self._weak_cue is not None)
                    or admission.disposition != "neutral" or admission.question_only or repeated):
                # A control utterance, partial cue or recalled answer must not
                # turn into another source that could confirm itself.
                should_cache = False
        if should_cache:
            seed = LatentSeed(
                question=question,
                draft=draft or "",
                archetype_id=archetype_id,
                archetype_label=archetype_label,
                intensity=float(intensity),
                novelty=float(novelty_value),
                vector=vector,
                created_at=time.time(),
                source_qid=decision_state.get("source_qid"),
                question_vector=list(self._question_embedder.encode([question])[0]),
            )
            self._seed_cache.append(seed)
            self._trim_cache()

        if stress_val:
            self._pending_stress_release += stress_val

        self._last_cache_depth = len(self._seed_cache)
        self._psychoid_sampler.integrate_feedback(success=success, reward=reward)
        return {
            "seed_cached": should_cache,
            "seed_id": seed.seed_id if seed is not None else None,
            "source_qid": seed.source_qid if seed is not None else None,
            "stress_delta": stress_val,
            "cache_depth": len(self._seed_cache),
        }

    def summary(self, mapping: EventMapping, top_k: int = 3) -> UnconsciousSummaryModel:
        motifs: List[str] = []
        for archetype_id in mapping.top_k[:top_k]:
            proto = self.registry.resolve(archetype_id)
            if proto and proto.motifs:
                motifs.extend(proto.motifs[:3])
        if mapping.text:
            motif_tags = self.registry.motif_tags(_tokenise(mapping.text))
            motifs.extend(motif_tags)
        deduped_motifs = list(dict.fromkeys([m for m in motifs if m]))
        return UnconsciousSummaryModel(
            top_k=list(mapping.top_k[:top_k]),
            geometry=GeometryModel(**dataclasses.asdict(mapping.geometry)),
            archetype_map=[
                ArchetypeActivation(
                    id=score.id,
                    label=score.label,
                    intensity=score.intensity,
                )
                for score in mapping.archetype_map[:top_k]
            ],
            emergent_ideas=list(self._last_emergent),
            harvest_attempts=list(self._last_harvest_attempts),
            stress_released=self._last_stress_release,
            cache_depth=self._last_cache_depth,
            psychoid_signal=self._last_psychoid_signal,
            motifs=deduped_motifs or None,
        )


__all__ = [
    "Archetopos",
    "ArchetypeRegistry",
    "ArchetypeScore",
    "DEMO_EVENTS",
    "EmergentIdeaModel",
    "EventMapping",
    "Geometry",
    "HashEmbedder",
    "HarvestAttemptModel",
    "LatentSeed",
    "PsychoidArchetypeSampler",
    "PsychoidSignalModel",
    "PipelineConfig",
    "Prototype",
    "TextEmbedder",
    "UnconsciousField",
    "UnconsciousSummaryModel",
    "build_parser",
    "cmd_demo",
    "cmd_map",
    "cmd_plot",
    "cmd_tune",
    "cosine",
    "export_csv",
    "export_json",
    "load_prototypes",
    "main",
    "plot_polar",
    "save_prototypes",
    "softmax",
]
