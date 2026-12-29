"""Reconstruct matched-budget queue arms and their usage from native provider receipts."""
from collections import Counter, defaultdict
import math

from benchmark_critic_reviewer_only import CAP, MODEL, SECONDS, canonical, sha
from benchmark_event_queue_check import BATCH_SIZE, CALL_STAGES, local_answer, schedule, summarize
from benchmark_queue_matched import (
    EFFORT, EXACT_POLICY, FIELD_RECONCILIATION_POLICY, FIELDS, MAX_PHYSICAL_CALLS,
    RETAIN_INCOMPLETE_POLICY, RULE_READING_POLICY, SELF_REFINE_NOTE, TRIAL_BY_POLICY, TRANSFER_POLICIES,
    VERIFIER_JSON_POLICY, WORDING_POLICY, experiment_stop_reason, next_revision_input, row_stop_reason,
)
from coordinated_receipt import validate_coordinated_row, validate_revision
from critic_e2e_score import _stage_metrics, _stage_summary, grade
from queue_matched_wording import compare_wording


# Evaluator-only labels for frozen controls whose original v3 profile is None.
# Keep the fixture hashes intact. A bare "at one timestamp" still does not
# specify whether a backwards time jump starts a new run.
_RECONCILIATION_PROFILES = {
    "transfer_stack": "strict_lifo",
    "transfer_backtrack_start": None,
    "replication_reverse_age": "after_inclusive_lifo",
    "replication_opening_sweep": "start_strict_latest",
    "verifier_open_then_reenter": "start_inclusive_earliest",
    "verifier_wrap_at_lower_time": "start_strict_latest",
    "verifier_recent_surviving_put": "after_strict_lifo",
    "verifier_stack_through_end_sweep": "timestamp_inclusive_lifo",
    "verifier_block_open_repeated_time": "start_strict_earliest",
    "verifier_open_sweep_before_duplicate": "start_inclusive_latest",
    "verifier_stack_after_batch_restart": "timestamp_strict_lifo",
    "verifier_recent_successful_occurrence": "inclusive_lifo",
}


def _observed(stage):
    data = _stage_metrics(stage)
    latency = data["latency_ms"]
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise ValueError("Attempted stage lacks a valid latency")
    response = (stage["admission"] or {}).get("response")
    response = response if isinstance(response, dict) else {}
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    data["finish_reason"] = choice.get("finish_reason") or "not_recorded"
    data["http_timeout_seconds"] = (stage["admission"] or {}).get("http_timeout_seconds")
    output, reasoning = data["output_tokens"], data["reasoning_tokens"]
    if ((output is not None and output > CAP) or
            (reasoning is not None and reasoning > (output if output is not None else CAP))):
        raise ValueError("Reported token usage exceeds the available completion budget")
    return data


def _cost(stages):
    summary = _stage_summary(stages)
    timeouts = [s["http_timeout_seconds"] for s in stages if s["admitted"]]
    return {
        **summary,
        "completion_token_allowance": CAP * summary["admissions"],
        "owner_time_allowance_seconds": SECONDS * summary["admissions"],
        "serial_stage_latency_ms": round(sum(s["latency_ms"] for s in stages), 2),
        "min_http_timeout_seconds": min(timeouts) if timeouts else None,
        "max_http_timeout_seconds": max(timeouts) if timeouts else None,
        "finish_reasons": dict(Counter(s["finish_reason"] for s in stages if s["admitted"])),
    }


def _quality(rows):
    return {arm: summarize(rows, arm) for arm in ("baseline", "candidate")}


def validate_shadow_policy(policy, row):
    """Only the matching policy auditor may authorize a shadow measurement."""
    if {"rule_check", "rule_deliveries"} & row.keys() and policy != RULE_READING_POLICY:
        raise ValueError(f"Unexpected rule comparison for {policy}")
    if "previous_route_shadow" in row and policy not in TRANSFER_POLICIES:
        raise ValueError(f"Unexpected previous_route_shadow for {policy}")
    if "previous_regeneration" in row and policy not in (RETAIN_INCOMPLETE_POLICY, VERIFIER_JSON_POLICY):
        raise ValueError(f"Unexpected previous_regeneration for {policy}")


def _replay(case, row, *, complete, response_ids, trial_type, expected_profile):
    if (row["case_id"] != case["id"] or row["variant"] != "natural" or type(row["rep"]) is not int or row["rep"] != 1
            or sorted(case["expected"]) != list(FIELDS)):
        raise ValueError("Journal does not match the frozen schedule and fields")
    stages = row["stages"]
    if set(stages) != {*CALL_STAGES, "unfiltered", "coordinated", "candidate"}:
        raise ValueError("Unexpected candidate stages")
    draft, critic = stages["draft"], stages["critic"]
    decision = trial_type.candidate_check(case["question"], FIELDS, draft, critic)
    validate_coordinated_row(row, case["question"], FIELDS, injected=False, complete=complete,
                             coordinated=decision.output is None, reasoning_effort=EFFORT,
                             response_ids=response_ids,
                             retain_incomplete_without_approval=trial_type.retain_incomplete_without_approval,
                             verifier_normalizer=trial_type.verifier_normalizer,
                             reconcile_queue_fields=trial_type.reconcile_queue_fields)
    local = row["local_check"]
    if (local["status"] != decision.status or local["rule_profile"] != decision.rule_profile or
            local["mismatched_fields"] != list(decision.mismatched_fields) or
            type(local["elapsed_ns"]) is not int or local["elapsed_ns"] < 0):
        raise ValueError("Local queue decision does not reproduce")
    candidate = local_answer(decision) if decision.output is not None else stages["coordinated"]
    if stages["candidate"] != candidate:
        raise ValueError("Candidate answer does not reproduce")

    revisions = row["revisions"]
    after_draft = [stages[name] for name in CALL_STAGES if name != "draft"]
    allowance = sum(bool(stage["admission"]) for stage in after_draft)
    candidate_fatal = any(stages[name]["fatal"] for name in CALL_STAGES)
    if (not isinstance(revisions, list) or len(revisions) > allowance or
            (candidate_fatal and revisions) or any(stage["fatal"] for stage in revisions[:-1])):
        raise ValueError("Unexpected baseline revision schedule")
    stop = row_stop_reason(row)
    if not stop and len(revisions) != allowance:
        raise ValueError("Unequal revision allowance")
    current = draft
    grades = []
    for i, revision in enumerate(revisions, 1):
        validate_revision(revision, f"revision_{i}", case["question"], current, SELF_REFINE_NOTE,
                          response_ids=response_ids, reasoning_effort=EFFORT)
        current = next_revision_input(current, revision)
        grades.append(grade(case["expected"], current))
    observed = {name: _observed(stages[name]) for name in CALL_STAGES if stages[name]["terminal"] != "not_attempted"}
    for i, revision in enumerate(revisions, 1):
        observed[f"revision_{i}"] = _observed(revision)
    if any(not stage["admitted"] and not stage["fatal"] for stage in observed.values()):
        raise ValueError("Attempt without admission lacks a fatal marker")
    candidate_count = sum(observed[n]["admitted"] for n in CALL_STAGES if n in observed)
    baseline_count = int(observed["draft"]["admitted"]) + sum(bool(s["admission"]) for s in revisions)
    if candidate_count > 4 or (not stop and candidate_count != baseline_count):
        raise ValueError("Unequal or excessive admitted budget")
    missed_profile = ((decision.status == "unsupported_question" and expected_profile is not None) or
                      (decision.output is not None and decision.rule_profile != expected_profile))
    result = {
        "case_id": case["id"], "group": case["group"], "pair_id": case.get("pair_id"),
        "stop_reason": stop, "matched": not stop and candidate_count == baseline_count,
        "admissions": {"candidate": candidate_count, "baseline": baseline_count},
        "draft": grade(case["expected"], draft), "baseline": grade(case["expected"], current),
        "candidate": grade(case["expected"], candidate), "baseline_after_revisions": grades,
        "candidate_route": decision.status, "candidate_terminal": candidate["terminal"],
        "candidate_fallback_reason": row["route_reason"] if decision.output is None else None,
        "rule_profile": decision.rule_profile, "profile_mismatch": missed_profile,
        "incorrect_local_output": decision.output is not None and grade(case["expected"], candidate)["grade"] != "exact",
        "local_check_elapsed_ns": local["elapsed_ns"], "stages": observed,
    }
    return result


def score(cases, journal):
    trials = schedule(cases, "natural")
    raw = journal["rows"]
    complete = journal["complete"]
    if (type(complete) is not bool or journal["cohort"] != "natural" or
            sha(canonical(cases)) != journal["fixture_sha256"] or
            len({c["id"] for c in cases}) != len(cases) or not 0 < len(trials) <= 10 or
            len(raw) > len(trials) or (complete and (len(raw) != len(trials) or journal.get("stop_reason")))):
        raise ValueError("Journal does not match the frozen comparison")
    policy = journal.get("queue_policy", EXACT_POLICY)
    if policy not in TRIAL_BY_POLICY:
        raise ValueError("Unknown queue policy in journal")
    for row in raw:
        validate_shadow_policy(policy, row)
    # Expected profiles are evaluator-only. The live route gets no pair or case labels.
    profiles = {c["id"]: c["profile"] for c in cases}
    if policy == FIELD_RECONCILIATION_POLICY:
        for case_id, profile in profiles.items():
            if profile is None:
                profiles[case_id] = _RECONCILIATION_PROFILES.get(case_id)
    if policy == WORDING_POLICY:
        paired_profiles = {c["pair_id"]: c["profile"] for c in cases if c["group"] == "canonical" and c.get("pair_id")}
        for case in cases:
            if case["group"] == "paraphrase":
                profiles[case["id"]] = paired_profiles[case["pair_id"]]
    seen = set()
    rows = [_replay(case, row, complete=complete, response_ids=seen,
                    trial_type=TRIAL_BY_POLICY[policy], expected_profile=profiles[case["id"]])
            for (case, _), row in zip(trials, raw)]
    stops = [experiment_stop_reason(row, policy) for row in raw]
    for index, reason in enumerate(stops):
        if reason and (complete or len(rows) > (index // BATCH_SIZE + 1) * BATCH_SIZE):
            raise ValueError("Journal continued beyond a fatal wave")
    first_fatal = next((reason for reason in stops if reason), None)
    if journal.get("stop_reason") != first_fatal:
        raise ValueError("Journal stop reason does not reproduce")
    matched = [row for row in rows if row["matched"]]
    by_stage = defaultdict(list)
    for row in rows:
        for name, stage in row["stages"].items():
            by_stage[name].append(stage)
    physical = [s for stages in by_stage.values() for s in stages]
    if sum(s["admitted"] for s in physical) > MAX_PHYSICAL_CALLS:
        raise ValueError("Exceeded the frozen physical call limit")
    candidate_calls = [s for n in CALL_STAGES for s in by_stage.get(n, [])]
    baseline_calls = [s for name, stages in by_stage.items() if name == "draft" or name.startswith("revision_")
                      for s in stages]
    gains = [r["case_id"] for r in matched if r["baseline"]["grade"] != "exact" and r["candidate"]["grade"] == "exact"]
    losses = [r["case_id"] for r in matched if r["baseline"]["grade"] == "exact" and r["candidate"]["grade"] != "exact"]
    metrics = {
        **({"queue_policy": policy} if "queue_policy" in journal else {}),
        "source": journal["source"], "fixture_sha256": journal["fixture_sha256"], "model": MODEL, "effort": EFFORT,
        "complete": complete, "stop_reason": first_fatal, "planned": len(trials), "recorded": len(rows),
        "matched_pairs": len(matched), "arms": _quality(matched), "paired_gains": gains, "paired_losses": losses,
        "by_group": {g: _quality([r for r in matched if r["group"] == g]) for g in sorted({c["group"] for c in cases})},
        "profile_mismatches": [r["case_id"] for r in rows if r["profile_mismatch"]],
        "incorrect_local_outputs": [r["case_id"] for r in rows if r["incorrect_local_output"]],
        "calls": {"physical": _cost(physical), "candidate": _cost(candidate_calls),
                  "baseline": _cost(baseline_calls),
                  "by_stage": {name: _cost(stages) for name, stages in by_stage.items()}},
        "wording_replay": compare_wording(cases, raw), "rows": rows,
    }
    if policy in TRANSFER_POLICIES:
        from queue_transfer_stages import audit_stages

        metrics["previous_policy_comparison"] = audit_stages(cases, journal, metrics)
        metrics["all_recorded_arms"] = _quality(rows)
    if policy == RETAIN_INCOMPLETE_POLICY:
        from queue_incomplete_retention_score import compare_v3

        metrics["v3_comparison"] = compare_v3(cases, journal, metrics, seen)
    if policy == VERIFIER_JSON_POLICY:
        from queue_verifier_json_score import compare_strict

        metrics["v3_comparison"] = compare_strict(cases, journal, metrics, seen)
    if policy == RULE_READING_POLICY:
        from queue_rule_score import compare_rules

        metrics["rule_comparison"] = compare_rules(cases, raw, metrics, seen)
    return metrics
