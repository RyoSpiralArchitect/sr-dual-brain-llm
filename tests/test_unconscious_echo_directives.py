from collections import Counter
import json

import pytest

from scripts import benchmark_unconscious_echo_directives as diagnostic


def test_disjoint_directive_controls_and_token_balance():
    old = set()
    for path in (diagnostic.echo.CASES, diagnostic.echo.TRANSFER):
        for scene in diagnostic.echo.fixture(path)["scenes"]:
            old.update(scene.values())
    new = set()
    for spec in json.loads(diagnostic.DATA.read_bytes()).values():
        for source, more in spec["sources"]:
            for text in (source, source + " " + more):
                probes = diagnostic.questions(text, spec["directives"])
                assert len(probes) == 8
                for pos in diagnostic.POSITIONS:
                    tokens = diagnostic.HashEmbedder._tokenize
                    assert Counter(tokens(probes["role_keep_" + pos])) == Counter(tokens(probes["role_withdraw_" + pos]))
                new.update(probes.values())
    assert len(new) == 128
    assert old.isdisjoint(new)


@pytest.mark.parametrize("positive,negative,outcome", [
    (True, True, "both"), (False, False, "neither"), (True, False, "correct"), (False, True, "reversed"),
])
def test_directive_contrast_measures_actual_delivery(positive, negative, outcome):
    keep = {"delivered": positive, "released": not positive}
    withdraw = {"delivered": negative, "released": not negative}
    assert diagnostic.contrast(keep, withdraw) == outcome
