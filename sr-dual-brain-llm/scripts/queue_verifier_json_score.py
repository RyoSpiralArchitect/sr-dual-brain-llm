"""Audit narrow verifier JSON recovery against the original strict verifier route."""
from benchmark_critic_e2e import NEUTRAL
from benchmark_event_queue_check import CALL_STAGES, FINAL, summarize
from benchmark_queue_matched import FIELDS, VERIFIER_JSON_CAP, row_stop_reason
from coordinated_policy import answer_fields, inspect_draft, inspect_verification, select_answer, select_route, usable_values
from critic_claim_gate import render_notes
from critic_e2e_score import grade
from queue_incomplete_retention_score import _audit_regeneration, _downstream, old_regeneration_stop_reason, record_shadow_regeneration
from queue_verifier_response import normalize_verifier_response


def _recovered_route(question, row):
    """Describe the strict comparison only when the native response is normalizable."""
    stages = row["stages"]
    verifier = stages["verifier"]
    if verifier["output_status"] != "complete":
        return None
    raw = verifier["output"]
    fixed = normalize_verifier_response(raw)
    if fixed == raw:
        return None
    draft = answer_fields(stages["draft"]["output"], FIELDS)
    if draft is None:
        raise ValueError("Normalized verifier has no admitted draft")
    strict_checks, strict_approved = inspect_verification(question, draft, raw, row["claims"])
    _, new_approved = inspect_verification(question, draft, raw, row["claims"],
                                           normalize=normalize_verifier_response)
    strict_route = select_route(draft, strict_checks, strict_approved)
    strict_notes = render_notes(strict_approved) or NEUTRAL
    new_notes = render_notes(new_approved) or NEUTRAL
    shadow_needed = not strict_route.retain and (
        stages[FINAL]["terminal"] == "not_attempted" or strict_notes != new_notes
    )
    return draft, fixed, len(new_approved), strict_route, strict_notes, shadow_needed


async def record_strict_regeneration(trial, row):
    if row_stop_reason(row):
        return
    recovery = _recovered_route(trial.question, row)
    if recovery is not None and recovery[-1]:
        await record_shadow_regeneration(trial, row, recovery[-2])


def _comparison_row(case, row, matched, response_ids):
    stages = row["stages"]
    recovery = _recovered_route(case["question"], row)
    old = matched["candidate"]
    downstream = _downstream(stages)
    old_downstream = downstream.copy()
    usable = {}
    approved = 0
    shadow = None
    requires_shadow = recovery is not None and recovery[-1]
    actual_shadow = "previous_regeneration" in row
    if actual_shadow != (requires_shadow and row_stop_reason(row) is None):
        raise ValueError("Missing or unexpected strict v3 regeneration")
    if recovery is not None:
        draft, fixed, approved, strict_route, strict_notes, requires_shadow = recovery
        usable = usable_values(inspect_draft(case["question"], draft, fixed))
        final = stages[FINAL]
        if actual_shadow:
            shadow = final = _audit_regeneration(row, case, response_ids, notes=strict_notes)
        if requires_shadow and not actual_shadow:
            old = old_downstream = None
        else:
            old_downstream[FINAL] = int(not strict_route.retain and bool(final["admission"]))
            terminal, _, text, status, _ = select_answer(strict_route, stages["draft"], draft, final)
            old = grade(case["expected"], {"output": text, "output_status": status, "terminal": terminal})
    shadow_admitted = int(bool(shadow and shadow["admission"]))
    physical = sum(s["admitted"] for s in matched["stages"].values()) + shadow_admitted
    if physical > 8:
        raise ValueError("Physical provider admissions exceed the per-case cap")
    comparable = (matched["matched"] and old is not None and old_regeneration_stop_reason(row) is None
                  and old["grade"] != "unavailable" and matched["candidate"]["grade"] != "unavailable")
    answer = case["expected"]
    return {
        "case_id": case["id"], "group": matched["group"], "comparable": comparable,
        "draft": matched["draft"], "candidate": matched["candidate"], "previous": old,
        "baseline": matched["baseline"], "matched": matched["matched"],
        "previous_downstream": old_downstream, "candidate_downstream": downstream,
        "physical_admissions": physical, "normalized": recovery is not None,
        "recovered_usable_fields": len(usable),
        "recovered_exact_fields": sum(type(v) is type(answer[k]) and v == answer[k] for k, v in usable.items()),
        "recovered_approved_claims": approved,
        "strict_shadow": actual_shadow, "strict_regeneration_needed": requires_shadow,
    }, shadow


def compare_strict(cases, journal, metrics, response_ids):
    from queue_matched_score import _cost, _observed

    by_id = {c["id"]: c for c in cases}
    rows, extras = [], []
    for row, matched in zip(journal["rows"], metrics["rows"], strict=True):
        comparison, shadow = _comparison_row(by_id[row["case_id"]], row, matched, response_ids)
        rows.append(comparison)
        if shadow is not None:
            extras.append(_observed(shadow))
    primary = [stage for row in metrics["rows"] for stage in row["stages"].values()]
    physical = _cost(primary + extras)
    shadow_cost = _cost(extras)
    if (physical["admissions"] != sum(r["physical_admissions"] for r in rows)
            or physical["admissions"] != metrics["calls"]["physical"]["admissions"] + shadow_cost["admissions"]
            or physical["admissions"] > VERIFIER_JSON_CAP):
        raise ValueError("Physical provider admissions exceed cap or fail to reconcile")
    previous_calls = []
    for row, comparison in zip(metrics["rows"], rows, strict=True):
        previous_calls.extend(row["stages"][name] for name in CALL_STAGES if name in row["stages"]
                              and (name != FINAL or not comparison["strict_regeneration_needed"]))
    return {"rows": rows, "all_physical_cost": physical, "shadow_only_cost": shadow_cost,
            "previous_policy_cost": _cost(previous_calls + extras)}


def summarize_pairs(rows):
    comparable = [r for r in rows if r["comparable"]]
    matched = [r for r in rows if r["matched"]]
    old = {key: sum(r["previous_downstream"][key] for r in comparable) for key in ("verifier", FINAL)}
    new = {key: sum(r["candidate_downstream"][key] for r in comparable) for key in old}

    def wins(pairs, a, b):
        return [r["case_id"] for r in pairs if r[a]["grade"] == "exact" and r[b]["grade"] != "exact"]

    return {
        "recorded": len(rows), "matched_pairs": len(matched), "comparable_pairs": len(comparable),
        "candidate": summarize(matched, "candidate"),
        "solo": summarize(matched, "baseline"), "v3": summarize(comparable, "previous"),
        "paired_vs_v3": {"candidate_only_exact": wins(comparable, "candidate", "previous"),
                         "v3_only_exact": wins(comparable, "previous", "candidate")},
        "paired_vs_solo": {"candidate_only_exact": wins(matched, "candidate", "baseline"),
                           "solo_only_exact": wins(matched, "baseline", "candidate")},
        "old_downstream": old, "new_downstream": new,
        "net_omitted": {key: old[key] - new[key] for key in old},
        "normalization": {
            "normalized": sum(r["normalized"] for r in rows),
            "usable_fields": sum(r["recovered_usable_fields"] for r in rows),
            "exact_fields": sum(r["recovered_exact_fields"] for r in rows),
            "supported_claims": sum(r["recovered_approved_claims"] for r in rows),
            "used_responses": sum(r["recovered_approved_claims"] > 0 for r in rows),
            "shadow_regenerations": sum(r["strict_shadow"] for r in rows),
        },
    }
