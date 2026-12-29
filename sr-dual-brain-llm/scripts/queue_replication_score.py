"""Offline scoring for three fresh draws with disjoint native response IDs."""
from collections import Counter, defaultdict
import hashlib
import json

from benchmark_critic_reviewer_only import CAP, MODEL
from benchmark_event_queue_check import CALL_STAGES, FINAL, schedule, summarize
from benchmark_queue_matched import EFFORT, EXACT_POLICY, MAX_PHYSICAL_CALLS, TRANSFER_POLICY
from queue_matched_score import score, validate_shadow_policy


ROUNDS = 3
CASES = 10
DOWNSTREAM = ("verifier", FINAL)


def admitted_stages(row, policy):
    validate_shadow_policy(policy, row)
    for name in CALL_STAGES:
        yield name, row["stages"][name]
    for revision in row["revisions"]:
        yield "revision", revision
    if "previous_route_shadow" in row:
        for name in DOWNSTREAM:
            yield name, row["previous_route_shadow"]["stages"][name]
    if "previous_regeneration" in row:
        yield FINAL, row["previous_regeneration"]["stage"]
    if "rule_check" in row:
        yield "rule_check", row["rule_check"]


def _record_id(receipt, identifiers):
    response = receipt.get("response")
    if isinstance(response, dict) and "id" in response:
        identifier = response["id"]
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Missing or repeated native response ID across admissions")
        identifiers.add(identifier)
        return 1
    return 0


def _record_journal_ids(journal, identifiers):
    for row in journal["rows"]:
        for _, stage in admitted_stages(row, journal.get("queue_policy", EXACT_POLICY)):
            _record_id(stage["admission"], identifiers)


def prior_ids(paths):
    identifiers = set()
    for path in paths:
        _record_journal_ids(json.loads(path.read_bytes()), identifiers)
    return identifiers


def read_audited_journal(folder, expected_sha, identifiers):
    """Replay only the bytes the scorer audited and keep IDs unique across cohorts."""
    raw = (folder / "journal.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Journal changed after receipt audit")
    journal = json.loads(raw)
    _record_journal_ids(journal, identifiers)
    return journal


def _audit_receipts(path, cases, journal, identifiers, *, max_per_case=7):
    """Bind each scored admission to both checkpoints, including shadow calls."""
    checks = path / "checkpoints"
    if not checks.is_dir():
        raise ValueError("Missing native checkpoints")
    if any(not (checks / p.name.replace("-after.json", "-before.json")).is_file()
           for p in checks.glob("*-after.json")):
        raise ValueError("Terminal receipt has no matching start")
    grouped = defaultdict(list)
    known_ids = before_count = after_count = 0
    schedule_ids = [c["id"] for c, _ in schedule(cases, "natural")]
    for p in sorted(checks.glob("*-before.json")):
        parts = p.name.split("-")
        index, sequence = int(parts[0]), int(parts[1])
        before = json.loads(p.read_bytes())
        if (not 0 <= index < min(CASES, len(schedule_ids))
                or before["case_id"] != schedule_ids[index] or before["phase"] != "before"
                or sequence != len(grouped[index]) + 1 or sequence > max_per_case):
            raise ValueError("Checkpoint sequence differs from frozen schedule or cap")
        receipt = before["receipt"]
        request = receipt["request"]
        if (request["model"] != MODEL or request["reasoning_effort"] != EFFORT or
                request["max_completion_tokens"] != CAP or not 0 < receipt["http_timeout_seconds"] <= 24):
            raise ValueError("Checkpoint request exceeds frozen settings")
        before_count += 1
        after_path = checks / p.name.replace("-before.json", "-after.json")
        if after_path.is_file():
            after = json.loads(after_path.read_bytes())
            if (after["case_id"] != before["case_id"] or after["stage"] != before["stage"] or after["phase"] != "after"
                    or any(after["receipt"].get(k) != v for k, v in receipt.items())):
                raise ValueError("Native terminal receipt disagrees with request")
            receipt = after["receipt"]
            after_count += 1
            known_ids += _record_id(receipt, identifiers)
        grouped[index].append((before["stage"], receipt))
    for i, row in enumerate(journal["rows"]):
        native = [(n, s["admission"]) for n, s in admitted_stages(row, journal["queue_policy"]) if s["admission"]]
        if grouped[i] != native:
            raise ValueError("Scored stages do not reproduce the native request sequence")
        if json.loads((checks / f"{i:02d}-row.json").read_bytes()) != row:
            raise ValueError("Journal disagrees with completed row checkpoint")
    if journal["complete"] and (before_count != after_count or any(i >= len(journal["rows"]) for i in grouped)):
        raise ValueError("Complete journal has unaccounted provider activity")
    return {"checkpointed_requests": before_count, "terminal_receipts": after_count, "unique_response_ids": known_ids,
            "requests_without_terminal_receipt": before_count - after_count,
            "terminal_receipts_without_id": after_count - known_ids,
            "requests_outside_scored_prefix": sum(len(s) for i, s in grouped.items() if i >= len(journal["rows"])),
            "completed_rows_outside_scored_prefix": sum(int(p.name[:2]) >= len(journal["rows"])
                                                        for p in checks.glob("*-row.json"))}


def _quality(rows, arm):
    return summarize(rows, arm)


def _outcomes(rows):
    matched = [r for r in rows if r["matched"]]
    previous = [r for r in rows if r["comparable"]]
    return {"recorded": len(rows), "matched": len(matched), "unmatched": len(rows) - len(matched),
            "v1_comparable": len(previous), "v1_unknown": len(rows) - len(previous),
            "candidate": _quality(matched, "candidate"), "solo": _quality(matched, "baseline"),
            "all_recorded_candidate": _quality(rows, "candidate"), "all_recorded_solo": _quality(rows, "baseline"),
            "v1": _quality(previous, "previous_final"),
            "candidate_only_exact": sum(r["candidate"]["grade"] == "exact" and r["baseline"]["grade"] != "exact" for r in matched),
            "solo_only_exact": sum(r["baseline"]["grade"] == "exact" and r["candidate"]["grade"] != "exact" for r in matched),
            "local_answers": sum(r["local"] for r in rows), "fallbacks": sum(not r["local"] for r in rows)}


def _costs(scores):
    result = {}
    for arm in ("candidate", "baseline", "shadow_only_cost", "all_physical_cost"):
        costs = [(s["calls"] if arm in ("candidate", "baseline") else s["previous_policy_comparison"])[arm] for s in scores]
        usage = {token: {field: sum(c["usage"][token][field] for c in costs)
                         for field in ("known_total", "missing_admissions")}
                 for token in ("reasoning_tokens", "output_tokens", "input_tokens")}
        result[arm] = {"admissions": sum(c["admissions"] for c in costs), "usage": usage,
                       "completion_token_allowance": sum(c["completion_token_allowance"] for c in costs)}
    return result


def _summary(rows, scores, planned):
    comparable = [r for r in rows if r["comparable"]]
    old = {n: sum(r["previous_downstream"][n] for r in comparable) for n in DOWNSTREAM}
    new = {n: sum(r["extended_downstream"][n] for r in comparable) for n in DOWNSTREAM}
    return {"planned": planned, "not_recorded": planned - len(rows), **_outcomes(rows),
            "by_group": {g: _outcomes([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
            "by_route": {k: _outcomes([r for r in rows if r["candidate_route"] == k])
                         for k in sorted({r["candidate_route"] for r in rows})},
            "previous_downstream": old, "extended_downstream": new,
            "net_omitted": {n: old[n] - new[n] for n in DOWNSTREAM}, "calls": _costs(scores)}


def _compact_rows(metrics):
    result = []
    for row, comparison in zip(metrics["rows"], metrics["previous_policy_comparison"]["rows"], strict=True):
        result.append({**{k: row[k] for k in ("case_id", "group", "matched", "admissions", "draft", "candidate",
                                               "baseline", "candidate_route", "candidate_fallback_reason")},
                       **{k: comparison[k] for k in ("previous_final", "previous_downstream", "extended_downstream",
                                                     "previous_stage_source")},
                       "local": row["candidate_fallback_reason"] is None,
                       "comparable": "incomplete_comparison" not in comparison})
    return result


def score_root(cases, digest, root, *, excluded_journals=()):
    manifest = json.loads((root / "protocol.json").read_bytes())
    if len(cases) != CASES or manifest != {"rounds": ROUNDS, "fixture_sha256": digest,
                                           "source": manifest.get("source"), "policy": TRANSFER_POLICY} or not manifest["source"]:
        raise ValueError("Unrecognized replication protocol")
    identifiers = prior_ids(excluded_journals)
    rounds, all_rows, scores = [], [], []
    completed_prefix = True
    for number in range(1, ROUNDS + 1):
        path = root / f"round-{number}"
        if not path.exists():
            completed_prefix = False
            rounds.append({"round": number, "status": "not_started"})
            continue
        if not completed_prefix:
            raise ValueError("Round started after a missing or incomplete draw")
        if not (path / "journal.json").is_file():
            if list(path.glob("checkpoints/*.json")):
                raise ValueError("Checkpoints exist without a journal header")
            completed_prefix = False
            rounds.append({"round": number, "status": "missing_journal"})
            continue
        raw = (path / "journal.json").read_bytes()
        journal = json.loads(raw)
        if (journal["source"] != manifest["source"] or journal["queue_policy"] != TRANSFER_POLICY
                or journal["fixture_sha256"] != digest):
            raise ValueError("Round source, policy or fixture differs from protocol")
        metrics = score(cases, journal)
        receipts = _audit_receipts(path, cases, journal, identifiers)
        count = receipts["checkpointed_requests"]
        physical = metrics["previous_policy_comparison"]["all_physical_cost"]["admissions"]
        if count > MAX_PHYSICAL_CALLS or count - receipts["requests_outside_scored_prefix"] != physical:
            raise ValueError("Native requests exceed round cap or fail to reconcile")
        rows = _compact_rows(metrics)
        summary = _summary(rows, [metrics], CASES)
        complete = journal["complete"] and summary["matched"] == CASES
        completed_prefix = complete
        flags = {"repair_and_preservation": complete and summary["candidate"]["exact_drafts"] > 0
                 and summary["candidate"]["wrong_to_exact"] > 0 and summary["candidate"]["exact_to_nonexact"] == 0,
                 "stage_savings": complete and summary["v1_comparable"] == CASES
                 and all(summary["net_omitted"][n] > 0 for n in DOWNSTREAM),
                 "accuracy_advantage": complete and summary["candidate"]["exact_finals"] > summary["solo"]["exact_finals"]}
        rounds.append({"round": number, "status": "complete" if complete else "incomplete",
                       "stop_reason": journal.get("stop_reason"), "interruption": (journal.get("interrupted") or {}).get("type"),
                       "journal_sha256": hashlib.sha256(raw).hexdigest(), "source": journal["source"],
                       "fixture_sha256": digest, "receipts": receipts, **summary, "criteria": flags, "rows": rows})
        all_rows.extend(rows)
        scores.append(metrics)
    complete = all(r["status"] == "complete" for r in rounds)
    flags = {name: complete and all(r["criteria"][name] for r in rounds)
             for name in ("repair_and_preservation", "stage_savings", "accuracy_advantage")}
    native = Counter()
    for r in rounds:
        native.update(r.get("receipts", {}))
    if native["checkpointed_requests"] > ROUNDS * MAX_PHYSICAL_CALLS:
        raise ValueError("Replication physical request limit exceeded")
    return {"source": manifest["source"], "fixture_sha256": digest, "model": MODEL, "effort": EFFORT,
            "policy": TRANSFER_POLICY, "rounds_planned": ROUNDS, "complete": complete, "criteria": flags,
            "rounds": rounds, "pooled": {**_summary(all_rows, scores, ROUNDS * CASES), "receipts": dict(native)}}
