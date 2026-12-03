"""Measure downstream admissions of the old queue policy on the same native review."""
from datetime import datetime

from benchmark_critic_e2e import unavailable
from benchmark_critic_reviewer_only import now
from benchmark_event_queue_check import CALL_STAGES, FINAL, local_answer, summarize
from coordinated_receipt import validate_coordinated_row
from critic_e2e_score import grade


DOWNSTREAM = ("verifier", FINAL)
POLICY_FIELDS = ("checks", "approved_fields", "applied_fields", "route_reason")
SHADOW_STAGES = (*DOWNSTREAM, "coordinated")


def _primary_failed(row):
    return any(row["stages"][name]["fatal"] for name in CALL_STAGES) or any(
        stage["fatal"] for stage in row["revisions"])


def _previous_decision(question, row):
    from benchmark_queue_matched import FIELDS, QueueWordingTrial

    return QueueWordingTrial.candidate_check(question, FIELDS, row["stages"]["draft"], row["stages"]["critic"])


def _coordination_inputs(row):
    return {key: row[key] for key in ("arm_order", "claims", "parse_rejections")}


def _shared_stages(row):
    return {name: row["stages"][name] for name in ("draft", "critic")}


async def record_previous_route(trial, row):
    """After both primary arms, execute only the divergent old downstream route."""
    from benchmark_queue_matched import FIELDS

    if "previous_route_shadow" in row:
        raise ValueError("Previous policy shadow already recorded")
    if _primary_failed(row) or row["stages"]["coordinated"]["terminal"] != "not_attempted":
        return
    if _previous_decision(trial.question, row).output is not None:
        return
    shadow = _coordination_inputs(row)
    shadow["stages"] = {**_shared_stages(row), **{name: unavailable() for name in ("unfiltered", *SHADOW_STAGES)}}
    started_at = now()
    await trial.coordinate(shadow, FIELDS, measure_retained=False)
    row["previous_route_shadow"] = {
        "started_at": started_at, "stages": {name: shadow["stages"][name] for name in SHADOW_STAGES},
        **{name: shadow[name] for name in POLICY_FIELDS},
    }


def shadow_stop_reason(row):
    shadow = row.get("previous_route_shadow")
    if shadow is not None:
        for name in DOWNSTREAM:
            reason = shadow["stages"][name]["fatal"]
            if reason:
                return "previous_route_shadow:" + reason
    return None


def _primary_stages(row):
    yield from (row["stages"][name] for name in CALL_STAGES)
    yield from row["revisions"]


def _validate_shadow(row, question, complete, response_ids):
    from benchmark_queue_matched import EFFORT, FIELDS

    shadow = row["previous_route_shadow"]
    if (not isinstance(shadow, dict) or set(shadow) != {"started_at", "stages", *POLICY_FIELDS}
            or set(shadow["stages"]) != set(SHADOW_STAGES)):
        raise ValueError("Unexpected previous policy shadow shape")
    stages = {**_shared_stages(row), "unfiltered": unavailable(), **shadow["stages"]}
    branch = {**_coordination_inputs(row), **{k: shadow[k] for k in POLICY_FIELDS}, "stages": stages}
    # The primary scorer validated the shared inputs. Validate only new network
    # calls here, using a single response-ID registry for primary and shadow.
    validate_coordinated_row(branch, question, FIELDS, injected=True, complete=complete,
                             response_ids=response_ids, reasoning_effort=EFFORT)
    started = datetime.fromisoformat(shadow["started_at"])
    primary_times = [datetime.fromisoformat(item["admission"]["requested_at"])
                     for item in _primary_stages(row) if item["admission"]]
    downstream_times = [datetime.fromisoformat(stages[n]["admission"]["requested_at"])
                        for n in DOWNSTREAM if stages[n]["admission"]]
    if (started.tzinfo is None or any(t > started for t in primary_times)
            or [started, *downstream_times] != sorted([started, *downstream_times])):
        raise ValueError("Shadow must follow the sealed primary pair")
    return stages


def _admissions(stages):
    return {name: int(bool(stages[name]["admission"])) for name in DOWNSTREAM}


def _incomplete_reason(stages, final_grade):
    for name in CALL_STAGES:
        if name in stages and stages[name]["fatal"]:
            return f"{name}:{stages[name]['fatal']}"
    if final_grade is None:
        return "route_unobserved"
    if final_grade["grade"] == "unavailable":
        return "final_unavailable"
    return None


def audit_stages(cases, journal, metrics):
    """Audit native shadow calls after the matched scorer validates the primary pairs."""
    from benchmark_queue_matched import MAX_PHYSICAL_CALLS
    from queue_matched_score import _cost, _observed

    by_id = {case["id"]: case for case in cases}
    # All primary IDs, including later waves, take part in duplicate detection.
    seen = set()
    for row in journal["rows"]:
        for stage in _primary_stages(row):
            response = (stage["admission"] or {}).get("response")
            if isinstance(response, dict) and response.get("id"):
                seen.add(response["id"])

    primary, extra, rows = [], [], []
    for row, scored in zip(journal["rows"], metrics["rows"], strict=True):
        if scored["case_id"] != row["case_id"]:
            raise ValueError("Mismatched primary row in shadow audit")
        case = by_id[row["case_id"]]
        old = _previous_decision(case["question"], row)
        new_local = scored["candidate_fallback_reason"] is None
        divergent = new_local and old.output is None
        present = "previous_route_shadow" in row
        if present != (divergent and not _primary_failed(row)):
            raise ValueError("Missing or unexpected previous policy shadow")
        actual = _admissions(row["stages"])
        primary.extend(scored["stages"].values())
        previous_stages = _shared_stages(row)
        if present:
            previous_stages = _validate_shadow(row, case["question"], journal["complete"], seen)
            extra.extend(_observed(previous_stages[name]) for name in DOWNSTREAM
                         if previous_stages[name]["terminal"] != "not_attempted")
            previous, origin, final = _admissions(previous_stages), "measured_shadow", previous_stages["coordinated"]
        elif divergent:
            previous, origin, final = None, "unobserved_after_primary_failure", None
        elif old.output is None:
            previous_stages = row["stages"]
            previous, origin, final = actual.copy(), "shared_fallback", row["stages"]["coordinated"]
        else:
            previous, origin, final = dict.fromkeys(DOWNSTREAM, 0), "previous_local", local_answer(old)
        physical_count = sum(s["admitted"] for s in scored["stages"].values()) + (sum(previous.values()) if present else 0)
        if physical_count > 2 * len(CALL_STAGES) - 1:
            raise ValueError("Physical provider admissions exceed the per-question cap")
        previous_grade = grade(case["expected"], final) if final is not None else None
        result = {
            "case_id": row["case_id"], "previous_decision": old.status, "extended_decision": scored["candidate_route"],
            "previous_stage_source": origin, "previous_downstream": previous, "extended_downstream": actual,
            "draft": scored["draft"], "previous_final": previous_grade,
            "extended_final": scored["candidate"], "physical_admissions": physical_count,
        }
        # A failed verifier still incurred a call. Its receipt does not say
        # whether regeneration would have been admitted on a completed route.
        for arm, stages, final_grade in (("previous", previous_stages, previous_grade),
                                         ("extended", row["stages"], scored["candidate"])):
            reason = _incomplete_reason(stages, final_grade)
            if reason is not None:
                result.setdefault("incomplete_comparison", {})[arm] = {
                    "reason": reason, "observed_downstream": result[f"{arm}_downstream"],
                }
                result[f"{arm}_downstream"] = None
        rows.append(result)

    comparable = [r for r in rows if "incomplete_comparison" not in r]
    previous = {n: sum(r["previous_downstream"][n] for r in comparable) for n in DOWNSTREAM}
    current = {n: sum(r["extended_downstream"][n] for r in comparable) for n in DOWNSTREAM}
    physical = _cost(primary + extra)
    if (physical["admissions"] != metrics["calls"]["physical"]["admissions"] + sum(c["admitted"] for c in extra)
            or physical["admissions"] > MAX_PHYSICAL_CALLS):
        raise ValueError("Physical provider admissions exceed the frozen budget or fail to reconcile")
    return {
        "comparable_recorded_pairs": len(comparable), "unobserved_pairs": len(rows) - len(comparable),
        "previous_finals": summarize(comparable, "previous_final"),
        "extended_finals": summarize(comparable, "extended_final"),
        "previous_downstream": previous, "extended_downstream": current,
        "net_omitted": {n: previous[n] - current[n] for n in DOWNSTREAM},
        "shadow_only_cost": _cost(extra), "all_physical_cost": physical, "rows": rows,
    }
