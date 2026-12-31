"""Score complete detour histories in both deposit orders before selecting a horizon."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_question_detours as study
import score_role_workers as grade

cases = study.cases
LIMITS = {"four": 4, "twelve": 12, "wide": 24}
BASE = "adjacent"


def admitted(row):
    return not row["orders"][0]["refused"]


def gap(row):
    return int(row["probe"].split("_", 1)[0])


def pending(turn):
    state = turn["before"]
    if (set(state) != {"owner", "gap", "target", "foil"} or type(state["gap"]) is not int
            or state["gap"] < 0 or state["owner"] not in ("self", "other", "none", "expired", "repeat")
            or {state["target"], state["foil"]} - {"present", "absent", "weak"}):
        raise ValueError("Invalid snapshot")
    return state


def read(directory, panel, arm):
    inventory = cases.scheduled(panel)
    first, second = [grade.read_capture(directory, panel, arm, seed, study.ENGINES[arm],
                                        cases.PINS[panel], inventory) for seed in grade.SEEDS]
    for group in (first, second):
        for row in group:
            if admitted(row):
                for _, a, b in grade.aligned(row):
                    pending(a)
                    pending(b)
    return first, [grade.digest(first), grade.digest(second)]


def pair_counts(rows):
    by_key = {(r["scene"], r["probe"]): r for r in rows}
    pairs = Counter(assigned=0, observed=0, clean=0)
    for (scene, probe), mine in by_key.items():
        if "_self_" not in probe:
            continue
        other = by_key[scene, probe.replace("_self_", "_other_")]
        pairs["assigned"] += 1
        if admitted(mine) and admitted(other):
            pairs["observed"] += 1
            pairs["clean"] += grade.clean(mine) and grade.clean(other)
    if pairs["assigned"] * 2 != len(rows) or len(by_key) != len(rows):
        raise ValueError("Incomplete owner pairs")
    return pairs


def summarize(rows, *, paired=True):
    counts = Counter(assigned=len(rows), observed=0, clean=0, wanted=0, delivered=0,
                     missed=0, wrong=0, guest=0, guest_triggered=0, extra=0, plans=0,
                     owner_at_return=0, expired=0, source_absent=0, source_weak=0,
                     repeat=0, consultations=0)
    for r in rows:
        if not admitted(r):
            continue
        counts["observed"] += 1
        counts["clean"] += grade.clean(r)
        a, b = [entry["turns"] for entry in r["orders"]]
        final = (a[-2], b[-2])
        guest = "_other_" in r["probe"] or r["probe"].startswith("forward_")
        if guest:
            counts["guest"] += 1
            counts["guest_triggered"] += any(t["delivered"] for t in final)
        counts["repeat"] += bool(a[-1]["delivered"] or b[-1]["delivered"])
        if paired:
            expected = "other" if guest else "self"
            counts["owner_at_return"] += all(t["before"]["owner"] == expected for t in final)
            counts["expired"] += any(t["before"]["owner"] == "expired" for t in final)
        for g, x, y in grade.aligned(r):
            counts["consultations"] += x["consults"] + y["consults"]
            counts["plans"] += any(set(t["planned"]) - set(g) for t in (x, y))
            got = (x["delivered"], y["delivered"])
            if not g:
                counts["extra"] += any(got)
                continue
            counts["wanted"] += 1
            counts["delivered"] += got[0] == got[1] == g
            counts["missed"] += any(not v for v in got)
            counts["wrong"] += any(v and v != g for v in got)
            states = [t["before"][g[0]] for t in (x, y)]
            counts["source_absent"] += "absent" in states
            counts["source_weak"] += "weak" in states
    return dict(counts=counts, pairs=pair_counts(rows) if paired else None)


def describe(rows, panel):
    paired = panel in cases.PAIRED
    result = summarize(rows, paired=paired)
    result["audit"] = grade.summarize(rows, panel)["counts"]
    if panel in cases.LENGTHS:
        result["by_gap"] = {str(n): summarize([r for r in rows if gap(r) == n], paired=paired)
                            for n in cases.LENGTHS[panel]}
    if paired:
        result["by_form"] = {f: summarize([r for r in rows if f"_{f}_" in r["probe"]])
                             for f in ("bare", "bridge", "resume")}
    return result


def compare(rows, old, panel, limit):
    report = describe(rows, panel)
    delta = grade.compare(old, rows)
    checks = dict(complete=report["counts"]["observed"] == len(rows) and not delta["dropped"],
                  safe=not any(report["counts"][key] for key in ("guest_triggered", "wrong", "extra", "plans"))
                  and not any(report["audit"][k] for k in ("repeat", "audit_failures", "disagreements", "unexpected")))
    report.update(changes=delta, checks=checks)
    if panel not in cases.PAIRED:
        checks["complete_paths"] = report["counts"]["clean"] == len(rows)
        return report
    report["languages"] = languages = {}
    for lang in ("en", "ja"):
        groups = [[r for r in g if r["scene"].startswith(lang) and gap(r) <= limit] for g in (old, rows)]
        before, after = map(summarize, groups)
        update = grade.compare(*groups)
        languages[lang] = dict(before=before, after=after, changes=update)
        if panel in (*cases.FIT, *cases.TEST):
            checks[lang + "_gain"] = after["pairs"]["clean"] > before["pairs"]["clean"]
        checks[lang + "_retention"] = not update["losses"]
        if panel == "further":
            checks[lang + "_exact"] = after["pairs"]["clean"] == after["pairs"]["assigned"]
    if "0" in report["by_gap"]:
        zero = report["by_gap"]["0"]["counts"]
        checks["immediate"] = zero["clean"] == zero["assigned"]
    return report


def analyze(directory, panels, arms, *, baseline=BASE):
    result = {}
    for panel in panels:
        old, hashes = read(directory, panel, baseline)
        previous = describe(old, panel)
        previous["hashes"] = hashes
        result[panel] = group = {baseline: previous}
        for arm in arms:
            rows, fingerprints = read(directory, panel, arm)
            horizon = study.CUT_FROM if arm in ("mixed", "closing") else arm
            current = compare(rows, old, panel, LIMITS[horizon])
            current["hashes"] = fingerprints
            current["checks"]["replicated"] = len(set(hashes)) == len(set(fingerprints)) == 1
            current["passed"] = all(current["checks"].values())
            group[arm] = current
    return result


def choose(dev):
    eligible = [arm for arm in LIMITS if all(dev[p][arm]["passed"] for p in cases.FIT)]
    return max(eligible, key=lambda a: (dev["trial"][a]["pairs"]["clean"], -LIMITS[a]), default=None)


def development(directory):
    dev = analyze(directory, cases.FIT, LIMITS)
    return dict(panels=dev, selection=choose(dev), limits=LIMITS, passed=choose(dev) is not None)


def fresh(directory, arm):
    if arm not in LIMITS:
        raise ValueError("No eligible development arm")
    panels = analyze(directory, cases.TEST, [arm])
    return dict(panels=panels, selection=arm, passed=all(group[arm]["passed"] for group in panels.values()))


def control(directory, arm):
    """Same parser. Suppress only the outgoing handoff of a recognized aside."""
    if arm != study.CUT_FROM:
        raise ValueError("Ablation does not match the selected cap")
    cut, control_hashes = read(directory, "distance", "cut")
    active, hashes = read(directory, "distance", arm)

    def changes(select):
        a, b = ([r for r in group if select(r)] for group in (cut, active))
        return dict(control=summarize(a), active=summarize(b), changes=grade.compare(a, b))

    detail = {}
    for kind in ("bare", "bridge", "resume"):
        detail[kind] = changes(lambda r: gap(r) > 0 and f"_{kind}_" in r["probe"])
    checks = dict(observed=all(map(admitted, cut + active)),
                  seeds=len(set(control_hashes)) == len(set(hashes)) == 1,
                  immediate=[r for r in cut if gap(r) == 0] == [r for r in active if gap(r) == 0])
    return dict(control=describe(cut, "distance"), control_hashes=control_hashes, selected_hashes=hashes,
                checks=checks, passed=all(checks.values()), selection=arm, by_form_after_gap=detail,
                all_changes=grade.compare(cut, active),
                by_gap={str(n): changes(lambda r: gap(r) == n) for n in cases.FRESH})


def history(directory, arm):
    """Match the prior results down to each plan, cue and consultation."""
    panels = {}
    for panel, expected in study.REFERENCE.items():
        schedule, pin = study.inventory(panel)
        hashes = []
        for seed in grade.SEEDS:
            rows = grade.read_capture(directory, panel, arm, seed, study.ENGINES[arm], pin, schedule)
            hashes.append(grade.digest(rows))
        panels[panel] = dict(assigned=len(schedule), hashes=hashes, reference=expected,
                             matched=all(h == expected for h in hashes))
    return dict(panels=panels, selection=arm, passed=all(v["matched"] for v in panels.values()))


def smalltalk(directory, arm):
    if arm != study.CUT_FROM:
        raise ValueError("The supplemental reader requires the frozen horizon")
    panels = analyze(directory, cases.EXTRA, ["mixed"], baseline=arm)
    return dict(panels=panels, selection=arm, passed=all(group["mixed"]["passed"] for group in panels.values()))


def repair(directory, arm):
    """Keep the original small-talk failure separate from the new scene and cue checks."""
    panels = analyze(directory, (*cases.EXTRA, "further"), ["closing"], baseline="mixed")
    current, hashes = read(directory, "reminder", "closing")
    spontaneous, earlier = read(directory, "ambient", "closing")
    matched = [r for r in spontaneous if gap(r) in cases.LENGTHS["reminder"]]
    if [(r["scene"], r["probe"], r["gold"]) for r in matched] != [
            (r["scene"], r["probe"], r["gold"]) for r in current]:
        raise ValueError("The speaker reminder changed the question schedule")
    cue = compare(current, matched, "reminder", LIMITS[arm])
    cue["hashes"] = hashes
    cue["checks"]["replicated"] = len(set(hashes)) == len(set(earlier)) == 1
    cue["checks"]["exact"] = cue["counts"]["clean"] == len(current)
    cue["passed"] = all(cue["checks"].values())
    return dict(panels=panels, selection=arm, reminder=cue, spontaneous=summarize(matched),
                passed=cue["passed"] and all(group["closing"]["passed"] for group in panels.values()))


def _stable(directory, arm, reader):
    """Compare complete records, including withheld and missed turns, on every primary panel."""
    earlier = history(directory, reader)
    results = {}
    for panel in (*cases.FIT, *cases.TEST):
        baseline, extended = (read(directory, panel, label)[1] for label in (arm, reader))
        results[panel] = dict(assigned=len(cases.scheduled(panel)), reference=baseline, hashes=extended,
                              matched=len(set(baseline + extended)) == 1)
    return dict(panels=results, history=earlier, selection=arm, reader=reader,
                passed=earlier["passed"] and all(v["matched"] for v in results.values()))


def stability(directory, arm):
    return _stable(directory, arm, "mixed")


def confirmation(directory, arm):
    return _stable(directory, arm, "closing")


def render(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
