"""Measure the existing v3 regeneration on the same verification evidence."""
from datetime import datetime

from benchmark_critic_e2e import NEUTRAL
from benchmark_critic_reviewer_only import now
from benchmark_event_queue_check import CALL_STAGES, FINAL, summarize
from benchmark_queue_matched import EFFORT, FIELDS, MAX_PHYSICAL_CALLS, row_stop_reason
from coordinated_policy import RETAIN_INCOMPLETE_REASON
from coordinated_receipt import validate_revision
from critic_e2e_score import grade


DOWNSTREAM = ("verifier", FINAL)


async def record_previous_regeneration(trial, row):
    if row["route_reason"] != RETAIN_INCOMPLETE_REASON or row_stop_reason(row):
        return
    # The old policy uses the same draft/critic/verifier and no approved notes.
    # Delay this measurement until both equally funded primary arms have finished.
    await record_shadow_regeneration(trial, row, NEUTRAL)


async def record_shadow_regeneration(trial, row, notes):
    started_at = now()
    final = await trial.stage(FINAL, draft=row["stages"]["draft"], note=notes)
    trial.check_finals({"draft": row["stages"]["draft"], FINAL: final}, {FINAL: notes}, (FINAL,))
    row["previous_regeneration"] = {"started_at": started_at, "stage": final}


def old_regeneration_stop_reason(row):
    shadow = row.get("previous_regeneration")
    if shadow and shadow["stage"]["fatal"]:
        return "previous_regeneration:" + shadow["stage"]["fatal"]
    return None


def _audit_regeneration(row, case, response_ids, *, notes=NEUTRAL):
    shadow = row["previous_regeneration"]
    if set(shadow) != {"started_at", "stage"}:
        raise ValueError("Unexpected v3 regeneration record")
    stage = shadow["stage"]
    validate_revision(stage, FINAL, case["question"], row["stages"]["draft"], notes,
                      response_ids=response_ids, reasoning_effort=EFFORT)
    if not stage["admission"] and not stage["fatal"]:
        raise ValueError("Missing v3 regeneration admission without fatal marker")
    started = datetime.fromisoformat(shadow["started_at"])
    sealed = [row["stages"][name] for name in CALL_STAGES] + row["revisions"]
    request_times = [datetime.fromisoformat(s["admission"]["requested_at"]) for s in sealed if s["admission"]]
    if (started.tzinfo is None or any(t > started for t in request_times)
            or (stage["admission"] and datetime.fromisoformat(stage["admission"]["requested_at"]) < started)):
        raise ValueError("The v3 regeneration must follow the sealed primary pair")
    return stage


def _downstream(stages):
    return {name: int(bool(stages[name]["admission"])) for name in DOWNSTREAM}


def compare_v3(cases, journal, metrics, response_ids):
    """Bind v3 to the actual old regeneration and the shared upstream calls."""
    from queue_matched_score import _cost, _observed

    by_id = {case["id"]: case for case in cases}
    rows, primary, extra = [], [], []
    for row, matched in zip(journal["rows"], metrics["rows"], strict=True):
        stages = row["stages"]
        verifier = stages["verifier"]
        triggered = row["route_reason"] == RETAIN_INCOMPLETE_REASON
        present = "previous_regeneration" in row
        if present != (triggered and row_stop_reason(row) is None):
            raise ValueError("Missing or unexpected v3 regeneration")
        if triggered and (row["approved_fields"] or stages[FINAL]["admission"]):
            raise ValueError("Retention did not omit an unapproved regeneration")
        primary.extend(matched["stages"].values())
        stage = _audit_regeneration(row, by_id[row["case_id"]], response_ids) if present else None
        shadow_admitted = bool(stage and stage["admission"])
        candidate_downstream = _downstream(stages)
        previous_downstream = candidate_downstream.copy()
        if stage is not None:
            previous_downstream[FINAL] = int(shadow_admitted)
            extra.append(_observed(stage))
        previous = (grade(by_id[row["case_id"]]["expected"], stage) if stage is not None else
                    None if triggered else matched["candidate"])
        comparable = (matched["matched"] and previous is not None and not old_regeneration_stop_reason(row)
                      and all(g["grade"] != "unavailable" for g in (previous, matched["candidate"])))
        physical = sum(s["admitted"] for s in matched["stages"].values()) + int(shadow_admitted)
        if physical > (6 if triggered else 7):
            raise ValueError("Physical admission count exceeds per-pair cap")
        rows.append({
            "case_id": row["case_id"], "group": matched["group"], "triggered": triggered,
            "previous_stage_source": ("shared" if not triggered else "measured_regeneration" if present
                                      else "unobserved_after_primary_failure"),
            "verifier_terminal": verifier["terminal"], "verifier_output_status": verifier["output_status"],
            "verifier_transport": (verifier["admission"] or {}).get("transport"),
            "draft": matched["draft"], "candidate": matched["candidate"], "previous": previous,
            "previous_downstream": previous_downstream if not triggered or present else None,
            "candidate_downstream": candidate_downstream, "comparable": comparable, "physical_admissions": physical,
        })

    comparable = [r for r in rows if r["comparable"]]
    old = {key: sum(row["previous_downstream"][key] for row in comparable) for key in DOWNSTREAM}
    new = {key: sum(row["candidate_downstream"][key] for row in comparable) for key in DOWNSTREAM}
    physical = _cost(primary + extra)
    extra_cost = _cost(extra)
    if (physical["admissions"] != metrics["calls"]["physical"]["admissions"] + extra_cost["admissions"]
            or physical["admissions"] != sum(row["physical_admissions"] for row in rows)
            or physical["admissions"] > MAX_PHYSICAL_CALLS):
        raise ValueError("Physical provider admissions fail to reconcile")
    previous_only = [r for r in comparable if r["previous"]["grade"] == "exact" and r["candidate"]["grade"] != "exact"]
    return {
        "comparable_recorded_pairs": len(comparable), "unobserved_pairs": len(rows) - len(comparable),
        "triggered": sum(r["triggered"] for r in rows),
        "previous_finals": summarize(comparable, "previous"), "candidate_finals": summarize(comparable, "candidate"),
        "previous_only_exact": [r["case_id"] for r in previous_only],
        "candidate_only_exact": [r["case_id"] for r in comparable
                                 if r["candidate"]["grade"] == "exact" and r["previous"]["grade"] != "exact"],
        "previous_repairs_lost": [r["case_id"] for r in previous_only if r["draft"]["grade"] == "semantic_wrong"],
        "previous_downstream": old, "candidate_downstream": new,
        "net_omitted": {name: old[name] - new[name] for name in DOWNSTREAM},
        "previous_policy_cost": _cost([r["stages"][n] for r in metrics["rows"] for n in CALL_STAGES if n in r["stages"]] + extra),
        "shadow_only_cost": extra_cost, "all_physical_cost": physical, "rows": rows,
    }
