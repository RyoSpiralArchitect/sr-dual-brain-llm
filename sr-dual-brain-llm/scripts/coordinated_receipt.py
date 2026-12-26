"""Replay the matched coordinated route from recorded single-call receipts."""

from benchmark_critic_e2e import NEUTRAL, unavailable
from benchmark_critic_reviewer_only import CAP, MODEL, SECONDS
from coordinated_policy import answer_fields
from core.models import (
    _INTEGRATION_GUARDRAILS, _RIGHT_CRITIC_GUARDRAILS, _SYSTEM_GUARDRAILS, _validated_critic_response,
)
from critic_claim_gate import CRITIC_CONTEXT, VERIFIER_SYSTEM, parse_claims, verify_prompt
from queue_coordination import plan_coordination

FINAL = "verified_regenerate"


def _completion(response):
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    message = choice.get("message")
    if (str(choice.get("finish_reason")).lower() != "stop" or not isinstance(message, dict)
            or message.get("refusal") not in (None, "") or message.get("tool_calls")
            or message.get("function_call")):
        return None
    content = message.get("content")
    return content.strip() if isinstance(content, str) and content.strip() else None


def _check_call(stage, name, *, prompt=None, system=None, response_ids, reasoning_effort=None):
    if prompt is None:
        if stage != unavailable():
            raise ValueError(f"Unexpected {name} stage")
        return None
    if stage["terminal"] not in {"returned", "owner_deadline"}:
        raise ValueError(f"Missing attempted {name} stage")
    admission = stage["admission"]
    if not isinstance(admission, dict):
        raise ValueError(f"Invalid {name} admission")
    if not admission:
        if stage["fatal"] or stage["terminal"] == "owner_deadline":
            return None
        raise ValueError(f"Missing {name} admission")
    expected = {"model": MODEL, "max_completion_tokens": CAP, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": prompt},
    ]}
    if reasoning_effort is not None:
        expected["reasoning_effort"] = reasoning_effort
    timeout = admission.get("http_timeout_seconds")
    transport = admission.get("transport")
    if (admission.get("request") != expected or type(timeout) not in (int, float)
            or not 0 < timeout <= SECONDS or not isinstance(transport, str) or not transport
            or not isinstance(admission.get("requested_at"), str) or not admission["requested_at"]):
        raise ValueError(f"Unmatched {name} admission")
    response = admission.get("response")
    if transport != "returned":
        if "response" in admission:
            raise ValueError(f"Unexpected {name} response")
        return None
    # Malformed provider completions belong in the denominator, but never
    # establish a completed answer. Check identifiers when the envelope has one.
    if isinstance(response, dict):
        if response.get("model", MODEL) != MODEL:
            raise ValueError(f"Unexpected {name} response model")
        if "id" in response:
            identifier = response["id"]
            if not isinstance(identifier, str) or not identifier or identifier in response_ids:
                raise ValueError(f"Invalid or repeated {name} response ID")
            response_ids.add(identifier)
    text = _completion(response)
    if text is not None and (not response.get("id") or response.get("model") != MODEL):
        raise ValueError(f"Missing {name} response identity")
    return text if stage["terminal"] == "returned" else None


def _check_output(stage, name, text, *, retained=None):
    if stage["terminal"] == "owner_deadline":
        if stage["output_status"] != "owner_deadline" or stage["output"] != "":
            raise ValueError(f"Unmatched {name} deadline output")
    elif text is not None:
        if (stage["generation_status"] != "complete" or stage["output_status"] != "complete"
                or stage["output"] != text):
            raise ValueError(f"Unmatched {name} completion output")
    else:
        if stage["generation_status"] == "complete":
            raise ValueError(f"Missing {name} completion")
        if stage["output_status"] == "complete" and (
            retained is None or retained["output_status"] != "complete" or stage["output"] != retained["output"]
        ):
            raise ValueError(f"Unmatched retained {name} output")


def validate_revision(stage, name, question, draft, notes, *, response_ids, reasoning_effort=None):
    prompt = (f"User message:\n{question}\n\nDraft answer:\n{draft['output']}\n\n"
              f"Internal collaborator notes (do not output directly):\n{notes}\n\nFinal answer:")
    text = _check_call(stage, name, prompt=prompt, system=f"{_SYSTEM_GUARDRAILS}\n\n{_INTEGRATION_GUARDRAILS}",
                       response_ids=response_ids, reasoning_effort=reasoning_effort)
    _check_output(stage, name, text, retained=draft)


def validate_coordinated_row(row, question, fields, *, injected, complete, response_ids,
                             coordinated=True, reasoning_effort=None,
                             retain_incomplete_without_approval=False, verifier_normalizer=None,
                             reconcile_queue_fields=False):
    """Bind comparison output and reported savings to the matched baseline stages."""
    stages = row["stages"]
    if tuple(row["arm_order"]) != (FINAL,) or stages["unfiltered"] != unavailable():
        raise ValueError("Unexpected comparison arm")
    draft, critic, verifier, final = (stages[name] for name in ("draft", "critic", "verifier", FINAL))
    if not injected:
        text = _check_call(draft, "draft", prompt=question, system=_SYSTEM_GUARDRAILS,
                           response_ids=response_ids, reasoning_effort=reasoning_effort)
        _check_output(draft, "draft", text)
        critic_prompt = (
            f"User question:\n{question}\n\nDraft answer (review for correctness):\n"
            f"{draft['output']}\n\nReturn JSON only."
        )
        text = _check_call(critic, "critic", prompt=critic_prompt if not draft["fatal"] else None,
                           system=f"{_RIGHT_CRITIC_GUARDRAILS}\n\nContext:\n{CRITIC_CONTEXT}",
                           response_ids=response_ids, reasoning_effort=reasoning_effort)
        review = critic["output"]
        parsed, _ = _validated_critic_response(text) if text is not None else (None, None)
        if parsed is not None and critic["output_status"] == "ok":
            if (not isinstance(review, dict) or review.get("critic_external_review_valid") is not True
                    or review.get("critic_review_valid") is not True or review.get("critic_kind") != "external"
                    or review.get("critic_status") != "ok" or review.get("critic_validation") != {
                        "initial": {"status": "ok", "error_type": None}, "repair": None,
                    } or (review.get("verdict"), review.get("issues"), review.get("fixes")) != parsed):
                raise ValueError("Unmatched critic completion output")
        elif critic["output_status"] == "ok" or (
            isinstance(review, dict) and review.get("critic_external_review_valid") is True
        ):
            raise ValueError("Unmatched critic completion output")

    claims, rejected = [], []
    if draft["output_status"] == "complete" and isinstance(critic["output"], dict):
        claims, rejected = parse_claims(draft["output"], critic["output"])
    if row["claims"] != claims or row["parse_rejections"] != rejected:
        raise ValueError("Recorded critic claims do not reproduce")

    started = coordinated and not draft["fatal"] and not critic["fatal"]
    original = answer_fields(draft["output"], fields) if started and draft["output_status"] == "complete" else None
    text = _check_call(verifier, "verifier", prompt=verify_prompt(question, sorted(fields)) if original is not None else None,
                       system=VERIFIER_SYSTEM, response_ids=response_ids, reasoning_effort=reasoning_effort)
    if original is not None:
        _check_output(verifier, "verifier", text)
    verifier_text = verifier["output"] if verifier["output_status"] == "complete" else None
    coordination = plan_coordination(
        question, original, verifier_text, claims, normalize=verifier_normalizer,
        retain_incomplete=retain_incomplete_without_approval and not verifier["fatal"],
        reconcile_queue_fields=reconcile_queue_fields and not verifier["fatal"],
    )
    regenerates = started and not verifier["fatal"] and not coordination.route.retain
    if regenerates and not final["admission"] and not final["fatal"]:
        raise ValueError("Missing verified_regenerate admission without fatal marker")
    if regenerates:
        validate_revision(final, FINAL, question, draft, coordination.notes or NEUTRAL,
                          response_ids=response_ids, reasoning_effort=reasoning_effort)
    else:
        _check_call(final, FINAL, response_ids=response_ids)
    baseline, reason, applied = unavailable(), "trial_stopped", []
    if started and (regenerates or coordination.route.retain):
        terminal, reason, text, status, applied = coordination.deliver(draft, original, final)
        baseline.update(terminal=terminal, output=text, output_status=status)
    if (stages["coordinated"] != baseline or row["route_reason"] != reason
            or row["checks"] != coordination.checks or row["applied_fields"] != applied
            or row["approved_fields"] != [item["field"] for item in coordination.approved]):
        raise ValueError("Recorded coordinated baseline does not reproduce")
    if complete and ((coordinated and baseline["terminal"] == "not_attempted") or any(
        stage["fatal"] for stage in (draft, critic, verifier, final)
    )):
        raise ValueError("Complete comparison lacks a baseline route")
