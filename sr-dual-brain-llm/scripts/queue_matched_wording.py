"""Replay the two wording controls on their original native draft and critique."""

from benchmark_event_queue_check import FINAL, local_answer
from benchmark_queue_order import QueueOrderTrial
from critic_e2e_score import grade


def compare_wording(cases, raw_rows):
    by_id = {case["id"]: case for case in cases}
    canonical = {case["pair_id"]: case for case in cases
                 if case.get("pair_id") and case.get("group") == "canonical"}
    results = []
    for row in raw_rows:
        case = by_id[row["case_id"]]
        if case.get("group") != "paraphrase":
            continue
        twin = canonical[case["pair_id"]]
        # Replace only the rule statement. The trace, output contract and oracle must agree.
        if (case["question"].partition("\n\n")[2] != twin["question"].partition("\n\n")[2]
                or case["expected"] != twin["expected"]):
            raise ValueError("Wording control must preserve the trace and answer")
        stages = row["stages"]
        decision = QueueOrderTrial.candidate_check(
            twin["question"], sorted(case["expected"]), stages["draft"], stages["critic"],
        )
        downstream = [name for name in ("verifier", FINAL) if stages[name]["admission"]]
        local_grade = (grade(case["expected"], local_answer(decision))["grade"]
                       if decision.output is not None else None)
        results.append({
            "case_id": case["id"], "canonical_case_id": twin["id"],
            "draft_grade": grade(case["expected"], stages["draft"])["grade"],
            "observed_final_grade": grade(case["expected"], stages["candidate"])["grade"],
            "canonical_local_route": decision.status, "canonical_local_grade": local_grade,
            "observed_downstream": downstream,
            "omitted_if_local": downstream if decision.output is not None else [],
        })
    return results
