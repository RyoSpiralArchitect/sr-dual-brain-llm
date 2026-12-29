"""Offline receipt audit and paired comparisons for the rule-reading trial."""

from collections import Counter

from benchmark_critic_reviewer_only import canonical
from benchmark_event_queue_check import FINAL
from benchmark_queue_matched import (
    EFFORT, FIELDS, RULE_READING_POLICY, QueueReconciliationTrial, QueueVerifierJSONTrial,
    experiment_stop_reason, row_stop_reason,
)
from coordinated_receipt import _check_call, _check_output
from critic_e2e_score import grade
from queue_matched_score import _cost, _observed
from queue_rule_arms import ARMS, READ, deliver_arms
from queue_rule_reader import RULE_SYSTEM, parse_read, requested_read, rule_prompt


HISTORICAL = {
    "verifier_json": (QueueVerifierJSONTrial, False),
    "source": (QueueReconciliationTrial, False),
    "fields": (QueueVerifierJSONTrial, True),
    "source_fields": (QueueReconciliationTrial, True),
}


def _audit_read(case, raw, seen, observed):
    question = case["question"]
    request = None if row_stop_reason(raw) else requested_read(question, FIELDS, raw)
    if (request is not None) != (READ in raw):
        raise ValueError("Missing or unexpected rule request")
    if request is None:
        return None, {}
    stage = raw[READ]
    text = _check_call(stage, READ, prompt=rule_prompt(request), system=RULE_SYSTEM,
                       response_ids=seen, reasoning_effort=EFFORT)
    _check_output(stage, READ, text)
    if not stage["admission"] and not stage["fatal"]:
        raise ValueError("Missing rule admission")
    observed[READ] = _observed(stage)
    status, labels = parse_read(request, stage)
    correct = {key: label == case[key] for key, label in labels.items()}
    return request, {"status": status, "requested": list(request.missing), "labels": labels,
                     "correct": correct, "misread": status == "read" and not all(correct.values())}


def _paired(answer, uses, case, matched, reason):
    n = len(uses)
    if n < 2 or n > 4 or len(set(uses)) != n or uses[:2] != ["draft", "critic"]:
        raise ValueError("Invalid arm schedule")
    solo = matched["baseline_after_revisions"]
    if len(solo) < n - 1 or any(not matched["stages"][f"revision_{i}"]["admitted"] for i in range(1, n)):
        raise ValueError("Missing matched solo prefix")
    quality = grade(case["expected"], answer)
    return {"grade": quality["grade"], "wrong_fields": quality["wrong_fields"],
            "solo": solo[n - 2]["grade"], "uses": uses, "terminal": answer["terminal"], "reason": reason}


def _historical(case, raw, matched):
    from replay_queue_field_reconciliation import project

    results = {}
    for key, (trial_type, fields) in HISTORICAL.items():
        answer, reason, _, needed = project(case, raw, trial_type=trial_type, reconcile_queue_fields=fields)
        if answer is None:
            results[key] = {"grade": "unobserved", "reason": reason}
        else:
            uses = ["draft", "critic"] + [name for name, count in needed.items() if count]
            results[key] = _paired(answer, uses, case, matched, reason)
    current = results["source_fields"]
    if current["grade"] != matched["candidate"]["grade"] or len(current["uses"]) != matched["admissions"]["candidate"]:
        raise ValueError("Reference and historical replay disagree")
    return results


def _check_usage(raw):
    """Report a failed provider identity without filling missing values."""
    stages = raw["stages"]
    for stage in (stages["draft"], stages["critic"], stages["verifier"], stages[FINAL],
                  *raw["revisions"], raw.get(READ, {})):
        response = (stage.get("admission") or {}).get("response")
        usage = response.get("usage") if isinstance(response, dict) else None
        if not isinstance(usage, dict) or "total_tokens" not in usage:
            continue
        prompt, completion, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if any(type(n) is not int or n < 0 for n in (prompt, completion, total)) or prompt + completion != total:
            return False
    return True


def compare_rules(cases, raw, metrics, seen):
    """Validate acquisition, then grade. No alternative may use a solo completion."""
    indexed = {c["id"]: c for c in cases}
    rows = []
    for native, matched in zip(raw, metrics["rows"], strict=True):
        case = indexed[native["case_id"]]
        observed = dict(matched["stages"])
        parsed, audit = _audit_read(case, native, seen, observed)
        stop = experiment_stop_reason(native, RULE_READING_POLICY)
        if (not stop) != ("rule_deliveries" in native):
            raise ValueError("Missing or unexpected rule deliveries")
        row = {"case_id": case["id"], "group": case["group"], "draft": matched["draft"]["grade"],
               "wrong_fields": matched["draft"]["wrong_fields"], "read": audit, "stages": observed,
               "usage_consistent": _check_usage(native), "stop_reason": stop, "arms": {}, "historical": {}}
        if len(observed) > 8:
            raise ValueError("Rule comparison exceeds the physical cap")
        if not stop:
            deliveries = deliver_arms(case["question"], native["stages"], parsed, native.get(READ))
            if canonical(deliveries) != canonical(native["rule_deliveries"]):
                raise ValueError("Rule deliveries do not reproduce")
            for name, answer in deliveries.items():
                if any(not observed[k]["admitted"] for k in answer["uses"]):
                    raise ValueError("Arm contains an unobserved request")
                row["arms"][name] = _paired(answer, answer["uses"], case, matched, answer["reason"])
            row["historical"] = _historical(case, native, matched)
            if row["arms"]["reference"]["grade"] != matched["candidate"]["grade"]:
                raise ValueError("Reference grade mismatch")
        rows.append(row)
    return {"rows": rows, "physical": _cost([s for r in rows for s in r["stages"].values()])}


def _totals(stages):
    data = _cost(stages)
    return {k: data[k] for k in ("admissions", "usage", "terminal_counts", "finish_reasons",
                                  "completion_token_allowance", "owner_time_allowance_seconds")}


def _outcomes(pairs, key):
    return {
        "grades": dict(Counter(arm[key] for _, arm in pairs)),
        "exact": sum(arm[key] == "exact" for _, arm in pairs),
        "exact_drafts": sum(r["draft"] == "exact" for r, _ in pairs),
        "wrong_drafts": sum(r["draft"] == "semantic_wrong" for r, _ in pairs),
        "wrong_to_exact": sum(r["draft"] == "semantic_wrong" and arm[key] == "exact" for r, arm in pairs),
        "exact_to_nonexact": sum(r["draft"] == "exact" and arm[key] != "exact" for r, arm in pairs),
    }


def _diff(pairs, reference):
    wins, losses = [], []
    for r, arm in pairs:
        old = r["arms"][reference]["grade"] if reference else arm["solo"]
        if (old == "exact") != (arm["grade"] == "exact"):
            (wins if arm["grade"] == "exact" else losses).append(r["case_id"])
    return {"paired": len(pairs), "wins": wins, "losses": losses}


def _summary(rows, name, section="arms"):
    pairs = [(r, r[section][name]) for r in rows if r[section] and r[section][name]["grade"] != "unobserved"]
    stages = [r["stages"][k] for r, arm in pairs for k in arm["uses"]]
    solo = [r["stages"]["draft" if i == 0 else f"revision_{i}"] for r, arm in pairs
            for i in range(len(arm["uses"]))]
    if len(stages) != len(solo) or any(not s["admitted"] for s in stages + solo):
        raise ValueError("Unmatched physical admissions")
    uses = Counter(k for _, arm in pairs for k in arm["uses"])
    return {
        "observed": len(pairs), "missing": len(rows) - len(pairs),
        **_outcomes(pairs, "grade"), "solo": {**_outcomes(pairs, "solo"), "cost": _totals(solo)},
        "calls": {k: uses[k] for k in ("draft", "critic", "verifier", FINAL, READ)},
        "cost": _totals(stages), "vs_solo": _diff(pairs, None), "vs_reference": _diff(pairs, "reference"),
        "reasons": dict(Counter(arm["reason"] for _, arm in pairs)),
    }


def summarize_rules(rows):
    read = [r for r in rows if r["read"]]
    measured = [r for r in rows if r["arms"]]
    arms = {name: _summary(rows, name) for name in ARMS}
    physical = [s for r in rows for s in r["stages"].values()]
    by_stage = Counter(k for r in rows for k, s in r["stages"].items() if s["admitted"])
    grammar = [(r, r["arms"]["grammar"]) for r in measured
               if len(r["arms"]["grammar"]["uses"]) < len(r["arms"]["reference"]["uses"])]
    substituted = [(r, r["arms"]["combined"]) for r in measured if READ in r["arms"]["combined"]["uses"]]
    return {
        "recorded": len(rows), "paired": len(measured),
        "drafts": dict(Counter(r["draft"] for r in measured)), "arms": arms,
        "physical": {**_totals(physical), "by_stage": dict(by_stage)},
        "grammar_shortcuts": _diff(grammar, "reference"),
        "combined_substitutions": _diff(substituted, "grammar"),
        "reading": {
            "requested": len(read), "status": dict(Counter(r["read"]["status"] for r in read)),
            "misread": [r["case_id"] for r in read if r["read"]["misread"]],
            "axes": {axis: {"requested": sum(axis in r["read"]["requested"] for r in read),
                            "correct": sum(r["read"]["correct"].get(axis, False) for r in read)}
                     for axis in ("phase", "tie")},
            "commits": {name: [r["case_id"] for r in measured
                               if r["arms"][name]["terminal"] == "commit_rule_read"] for name in ARMS},
        },
        "usage_mismatches": [r["case_id"] for r in rows if not r["usage_consistent"]],
    }


def verdict(pooled, complete, planned, receipts):
    phys = pooled["physical"]
    accounted = (complete and pooled["paired"] == planned and phys["admissions"] > 0
                 and phys["admissions"] == receipts["checkpointed_requests"] == receipts["terminal_receipts"]
                 == receipts["unique_response_ids"] and not pooled["usage_mismatches"]
                 and not any(u["missing_admissions"] for u in phys["usage"].values()))
    ref, new = (pooled["arms"][k] for k in ("reference", "combined"))
    flags = {
        "full_accounting": accounted,
        "preservation": new["exact_to_nonexact"] == 0 if new["exact_drafts"] else None,
        "no_lost_reference_exact": not new["vs_reference"]["losses"] if ref["exact"] else None,
        "more_repairs": new["wrong_to_exact"] > ref["wrong_to_exact"] if new["wrong_drafts"] else None,
        "verifications_not_increased": (new["calls"]["verifier"] <= ref["calls"]["verifier"]
                                        if ref["calls"]["verifier"] else None),
        "fewer_calls_including_reads": (new["cost"]["admissions"] < ref["cost"]["admissions"]
                                        if ref["calls"]["verifier"] else None),
        "grammar_exercised": True if pooled["grammar_shortcuts"]["paired"] else None,
        "reader_exercised": True if pooled["combined_substitutions"]["paired"] else None,
    }
    return {"criteria": flags, "passes": all(flags.values()) if None not in flags.values() else None}


def pooled_report(rows):
    pooled = summarize_rules(rows)
    pooled["historical"] = {name: _summary(rows, name, "historical") for name in HISTORICAL}
    pooled["by_group"] = {group: summarize_rules([r for r in rows if r["group"] == group])
                          for group in sorted({r["group"] for r in rows})}
    return pooled
