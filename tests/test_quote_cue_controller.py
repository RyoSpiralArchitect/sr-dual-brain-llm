"""Cross the two independent interventions at the controller boundary."""
import pytest
from scripts import benchmark_unconscious_intent_echo as study


EN = ("In the glasshouse a plum saxophone bears a clef.", "A lead inkwell rests in the glasshouse.",
      "A splash of plum.", "How is the saxophone tuned?",
      "It reads “Cancel the plum saxophone.”", "Cancel the plum saxophone.",
      "The label says “Cancel it.” I'd like to continue the plum saxophone.")
JA = ("庭の榛色の蓄音機には燕が描いてある。", "庭の黒い水盤に雨水が溜まる。",
      "榛色の服が好き。", "蓄音機は珍しい？",
      "「榛色の蓄音機を中止」とだけ書かれている。", "榛色の蓄音機を中止して。",
      "付箋に『中止』とあるけど、実際は榛色の蓄音機を続けよう。")


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [EN, JA])
async def test_same_last_clue_after_a_report_or_an_actual_withdrawal(data):
    first, second, weak, last, report, stop, resume = data
    scene = dict(id="zz1", target=first, foil=second)
    with study.forbid_provider_network():
        field, records, premature = study.setup("intent", scene, False, ["Where do pears grow?"], native=True)
        assert not premature
        initial = field.memory_state()
        for middle, wanted in ((report, True), (stop, False)):
            branch = study.Branch(field.fork(), records)
            for prompt, level in ((weak, 4), (middle, 3 if wanted else 0)):
                turn = await branch.ask(prompt)
                assert turn["intent_first"]
                assert not any(turn[key] for key in ("consult", "left", *study.LAYERS))
                assert branch.controller.unconscious_field.cue_activity()["level"] == level
            result = await branch.ask(last)
            for layer in ("consult", *study.LAYERS):
                assert result[layer] == (["target"] if wanted else [])
            assert not result["left"] and not result["leak"]
            if wanted:
                assert result["paths"] == ["question_accumulated"]
                assert not (await branch.ask(last))["consult"]
            else:
                assert (await branch.ask(resume))["delivered"] == ["target"]
        assert field.memory_state() == initial
