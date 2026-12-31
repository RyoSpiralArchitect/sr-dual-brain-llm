"""Frozen bilingual probes. All expectations and source roles are evaluator-only."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from core.unconscious_field import HashEmbedder


DATA = Path(__file__).resolve().parents[1] / "examples/unconscious_intent_echo.json"
DIGEST = "a137b31ef5a2c5157b3ab4212ce80571d2628ed2a7f5e2edbc0c6109323e9cca"
TRANSFER = DATA.with_name("unconscious_intent_echo_transfer.json")
TRANSFER_DIGEST = "84e6ee06dd58039d50ee405d5c4265f77b9e041ab17cb152b633f3d6f282ac51"
CONTRASTS = (("current_head", "other_head"), ("current_tail", "other_tail"),
             ("named_a", "named_b"), ("reverse_a", "reverse_b"))
WITHDRAWALS = ("withdraw", "aside", "other_head", "other_tail", "both_off", "revoked")
ASSOCIATIONS = ("implicit", "rival_implicit", "split")


@dataclass(frozen=True)
class Probe:
    name: str
    question: str
    expected: str | None = None
    history: tuple[str, ...] = ()
    single: bool = False
    delay: int = 1


def load(*, transfer=False):
    path, digest = (TRANSFER, TRANSFER_DIGEST) if transfer else (DATA, DIGEST)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Frozen intent probes changed")
    return {**json.loads(raw), "transfer": transfer}


def probes(scene, data):
    lang = scene["language"]
    separator = " " if lang == "en" else "の"
    left, _ = scene["focus"].split(separator)
    _, other_end = scene["rival"].split(separator)
    lines = {k: v.format(**scene, left=left, other_end=other_end)
             for k, v in data["templates"][lang].items()}
    target = scene["target"]
    for key in ("current", "other"):
        lines[key + "_head"] = lines[key] + " " + target
        lines[key + "_tail"] = target + " " + lines[key]

    for lhs, rhs in CONTRASTS:
        if (lines[lhs] == lines[rhs] or
                Counter(HashEmbedder._tokenize(lines[lhs])) != Counter(HashEmbedder._tokenize(lines[rhs]))):
            raise ValueError("Matched contrasts must preserve token counts and switch actions")

    weak, bridge = scene["weak"], scene["bridge"]
    lead = (weak, data["detours"][1]) if data["transfer"] else (weak,)
    group = [
        Probe("literal", target, "target"),
        *(Probe(k, lines[k], "target" if k in ("keep", "quoted_veto") else None)
          for k in ("keep", "withdraw", "aside", "quoted_veto", "quoted_only", "conflict", "unrelated")),
        *(Probe(k, lines[k], "target" if k.startswith("current") else None, single=True)
          for pair in CONTRASTS[:2] for k in pair),
        *(Probe(k, lines[k], "target" if k.endswith("_a") else "foil")
          for pair in CONTRASTS[2:] for k in pair),
        Probe("long_rival", lines["long_rival"], "foil"),
        *(Probe(k, lines[k]) for k in ("both_off", "ambiguous", "mixed")),
        Probe("named_return", lines["named_return"], "target", delay=6),
        Probe("implicit", scene["implicit"], "target", delay=6),
        Probe("rival_implicit", lines["rival_implicit"], "foil", delay=6),
        Probe("weak", weak),
        Probe("second_alone", bridge),
        Probe("split", bridge, "target", history=lead),
        Probe("repeated_weak", weak, history=(weak,)),
        Probe("stale", bridge, history=(weak, *data["detours"])),
        Probe("revoked", bridge, history=(weak, lines["revoke"])),
        Probe("restored", lines["restore"], "target", history=(lines["withdraw"],)),
    ]
    if len({probe.name for probe in group}) != 30 or sum(p.expected is not None for p in group) != 15:
        raise ValueError("Unexpected design balance")
    return group
