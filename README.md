# SpiralReality Dual Brain LLM

SpiralReality Dual Brain LLM is a research playground for **dual-agent orchestration**: a “left brain” (drafting/speech) and a “right brain” (deepening/lead) collaborate via an in-memory *corpus callosum* while sharing short-term and long-term memory.

The goal is not “AGI”. The goal is **observability**: make it easy to see *why* the system chose a collaboration pattern via metrics, traces, and an explicit “architecture path” view — without mixing those internals into the chat output.

This repository intentionally optimizes for:
- Experimenting with orchestration policies (when to consult, when to braid, when to stay solo)
- Inspectable runtime behavior (telemetry, inner-dialogue steps, coherence signals, architecture path)
- A stable **REST surface without Python web frameworks** (C# Minimal API gateway → Python engine over stdio/pipes; `pipes` default on macOS/Linux)

## What you can do (today)
- Run a browser UI with **clean chat** + **separate metrics window**.
- Watch policy + module activation change as prompts shift from “small talk” to “hard reasoning”.
- Upload images via `POST /v1/blobs` and reference them on `POST /v1/process` (multimodal plumbing).
- Inspect any turn via `GET /v1/trace/{qid}` (metrics + dialogue flow + telemetry).
- Optionally persist memory/telemetry to Postgres.

## Try it (3 minutes)

### 0) (Optional) Set LLM provider/model + API key
The engine can run without external LLMs (deterministic heuristic fallbacks), but you’ll want real models for quality.

Example (OpenAI-style):
```bash
export LLM_PROVIDER=openai
export LLM_MODEL_ID=gpt-4o-mini
export OPENAI_API_KEY=sk-...
```

Tip: if you plan to use images at all, **start with a vision-capable model** even for text-only turns to keep the “thinking substrate” consistent across the session.

Security note:
- Never paste real API keys into chat logs, issues, or this repository. If a key is ever exposed, revoke/rotate it immediately.

### 1) Install (Python)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional (Postgres-backed state)
pip install -r requirements-pg.txt

# Optional (tests)
pip install -r requirements-dev.txt
```

### 2) Run the gateway (C# REST → Python engine)
Prereqs:
- Python 3.10+
- .NET 8 SDK (`dotnet` on `PATH`; on some macOS setups it may live at `/usr/local/share/dotnet/dotnet`)

Run:
```bash
export DUALBRAIN_REPO_ROOT="$PWD"
dotnet run --project csharp/SrDualBrain.Gateway --urls http://127.0.0.1:8080
```

IPC transport:
- macOS/Linux: defaults to `pipes` (Unix domain sockets under the hood) for fast blob/image uploads.
- Windows: defaults to `stdio` (`pipes` transport is not supported by the current Python engine).

Optional: force a transport explicitly:
```bash
export DUALBRAIN_ENGINE_TRANSPORT=pipes  # macOS/Linux only
export DUALBRAIN_ENGINE_TRANSPORT=stdio  # portable fallback
```

Notes (macOS):
- .NET named pipes use Unix domain sockets under the hood and have a strict path length limit.
- If you hit socket path length issues, set `TMPDIR=/tmp/` before running `dotnet run`.

Optional whole-turn timeout override (useful for long generations / auto-continue):
```bash
export DUALBRAIN_ENGINE_TIMEOUT_SECONDS=120
# Bounded Python RPC admission (running + queued + draining):
export DUALBRAIN_RPC_MAX_PENDING=64
```

Optional engine-side corpus-callosum timeout (bounds right-brain waits):
```bash
# Default: 20000 (20s)
export DUALBRAIN_CALLOSUM_TIMEOUT_MS=20000

# Per-session consultation capacity, including operations draining cancellation:
export DUALBRAIN_CALLOSUM_MAX_PENDING=64

# Trade latency for accuracy (longer right-brain / System2 waits):
export DUALBRAIN_TIMEOUT_MULTIPLIER=1.5
export DUALBRAIN_SYSTEM2_TIMEOUT_MULTIPLIER=1.2   # optional
export DUALBRAIN_TIMEOUT_MAX_MS=180000            # optional safety cap

# Encourage deeper System2 refinement (max supported: 3):
export DUALBRAIN_SYSTEM2_ROUND_TARGET_MIN=3
```

### 3) Open the UI (chat + metrics)
Open:
- `http://127.0.0.1:8080/`

Recommended “research loop”:
- Keep the **main window** chat-only.
- Click **Pop out metrics** to open `/metrics.html` in a separate window and monitor:
  - Trace Theater: replay the recorded left/right/coordinator exchange step by step
  - coherence/tension/routing/policy/latency
  - metacognition (drift / repetition / cleanup)
  - active modules
  - architecture path (stage → modules)
  - executive memo (out-of-band)

### 4) One curl request (sanity check)
```bash
curl -s http://127.0.0.1:8080/v1/process \
  -H 'content-type: application/json' \
  -d '{
    "session_id":"demo",
    "question":"Explain (briefly) what the architecture path is.",
    "leading_brain":"auto",
    "executive_mode":"assist",
    "return_telemetry": true,
    "return_dialogue_flow": true,
    "llm": { "provider":"openai", "model":"gpt-4o-mini" }
  }'
```

Notes:
- API keys are read from environment variables (do not send keys in requests).
- `session_id` scopes memory state inside the Python engine process.

### 5) System2 benchmark (fixed set + trend tracking)
To track model-generated reasoning critic diagnostics over time (`initial_issues -> final_issues`), run:

```bash
python3 sr-dual-brain-llm/scripts/benchmark_system2.py \
  --system2-mode on \
  --questions sr-dual-brain-llm/examples/system2_benchmark_questions_en.json
```

Longer suite:
```bash
python3 sr-dual-brain-llm/scripts/benchmark_system2.py \
  --system2-mode on \
  --questions sr-dual-brain-llm/examples/system2_benchmark_questions_en_xl.json
```

XL2 suite:
```bash
python3 sr-dual-brain-llm/scripts/benchmark_system2.py \
  --system2-mode on \
  --questions sr-dual-brain-llm/examples/system2_benchmark_questions_en_xl2.json
```

Reasoning-heavy (open-ended) suite:
```bash
python3 sr-dual-brain-llm/scripts/benchmark_system2.py \
  --system2-mode on \
  --questions sr-dual-brain-llm/examples/system2_benchmark_questions_reasoning_openended.json
```

Outputs:
- Full report: `sr-dual-brain-llm/samples/system2_benchmark_last.json`
- History rows (for trend over repeated runs): `sr-dual-brain-llm/samples/system2_benchmark_history.jsonl`

Useful flags:
- `--limit 5` (quick smoke run)
- `--shuffle --seed 42` (order randomization)
- `--history-limit 50` (trend window size)
- `--only-tags percent,units` (domain slices; report also includes `summary_by_tag`)
- `--questions a.json,b.json` (comma-separated multi-file suite)
- `--output path.json` (save a named report file)
- `ts=$(date -u +%Y%m%d_%H%M%SZ)` then `--output "..._${ts}.json"` (avoid overwriting)
- `--critic-health-check off` (skip external-critic preflight for micro-only runs)

For mode-to-mode comparison (`off` vs `auto` vs `on`) on the exact same question set:

```bash
python3 sr-dual-brain-llm/scripts/benchmark_system2_ab.py \
  --modes off,auto,on \
  --questions sr-dual-brain-llm/examples/system2_benchmark_questions_en.json
```

Outputs:
- Full comparative report: `sr-dual-brain-llm/samples/system2_ab_last.json`
- History rows: `sr-dual-brain-llm/samples/system2_ab_history.jsonl`
- Pairwise deltas include model-generated critic diagnostics (`issue_reduction_rate`, `resolved_issue_rate`) and observed latency (`avg_latency_ms`, `avg_phase_latency_ms`). These are not independent answer-quality scores.
- `--diagnostics unresolved` records issue details for unresolved cases.
- Reports record source commit/dirty state, question hashes, effective model settings, and mode order without API keys or other credentials.
- `--include-full-answers` stores complete responses only when requested. Keep these local and review them before sharing.
- `--include-traces` stores each dialogue flow for the local [off/on comparison page](csharp/SrDualBrain.Gateway/wwwroot/benchmark-compare.html). Open the page through the gateway or locally, then choose a saved report; the page reads it in the browser.
- `DUALBRAIN_CRITIC_MAX_OUTPUT_TOKENS` (default `520`) and `DUALBRAIN_CRITIC_TIMEOUT_SECONDS` (default `24`) set the critic call budget. Record both when comparing runs. Provider/parse failures appear as `critic_validity=invalid` and are excluded from issue-progress calculations; observed latency still includes them.

For a future counterbalanced, independently scored study, see
[`docs/benchmarks/system2-paired-evaluation-protocol.md`](docs/benchmarks/system2-paired-evaluation-protocol.md).
The local-only `prepare_system2_scoring.py` tool makes blinded answer pairs from
two clean `off,on` and `on,off` reports; it does not call a model.
For the seven fixed-answer questions in the base suite, `score_system2_reference.py`
can score the same two reports against frozen answers. It reports unsupported
wording as indeterminate and leaves open-ended questions unscored. Its output
contains case IDs and scores, not the answer text.

For the bounded `gpt-6-luna` live-provider run and its full case report, see
[`docs/benchmarks/gpt-6-luna-system2-ab-2026-09-27.md`](docs/benchmarks/gpt-6-luna-system2-ab-2026-09-27.md).
The [2026-10-02 paired retest](docs/benchmarks/gpt-6-luna-system2-paired-2026-10-02.md)
adds explicit critic validity, complete local answers and traces, and bounded
fixed-reference scoring. A subsequent
[single-model blind review by Sol-6.1](docs/benchmarks/gpt-6-luna-system2-sol-judge-2026-10-02.md)
scored the 30 paired answers; it is exploratory and does not replace the
two-rater protocol.
For human ratings, `serve_system2_review.py --packets ... --output-dir ...`
opens a private, resumable A/B form at `http://127.0.0.1:8871/`. See the
[scoring instructions](docs/benchmarks/system2-paired-evaluation-protocol.md#score-and-report)
for locking ratings and handling uncertainty.

Unconscious-field benchmark reports live under `target/benchmarks/` by default.
For identical-state recall probes and four controlled memory conditions, see the
[controlled-memory protocol](docs/benchmarks/controlled-memory-protocol.md) and
[2026-10-13 live pilot](docs/benchmarks/controlled-memory-2026-10-13.md).
Question-centered recall, optional semantic retrieval, and source-bearing QA
delivery are described in the [memory recall guide](docs/benchmarks/question-memory-recall.md).
See the [2026-10-16 retrieval pilot](docs/benchmarks/question-memory-2026-10-16.md)
for held-out results, the threshold tradeoff, and live worker-path validation.
Declared project identities, Japanese aliases, and content-only comparison are
covered in the [scope-aware recall guide](docs/benchmarks/scoped-memory-recall.md).
The [2026-10-19 scope/content pilot](docs/benchmarks/scoped-memory-2026-10-19.md)
records the default/calibrated comparisons, remaining Japanese misses, and limits.
The [same-topic precision study](docs/benchmarks/memory-precision-2026-10-19.md)
tests nearby unanswered facets, exposes the lower-threshold false-retrieval cost,
and adds calibration that explicitly reports when its abstention constraint is infeasible.
An [optional question/evidence support check](docs/benchmarks/memory-answerability.md)
verifies quoted support before QA delivery. Its
[2026-10-19 experiment](docs/benchmarks/memory-answerability-2026-10-19.md)
records the candidate-coverage repair, new multilingual evaluation, cost and limits.
Optional [caller-assisted conversation memory](docs/conversation-memory.md) adds
explicit source updates, conservative follow-up binding and complete bounded policy
records. The [2026-10-21 final-answer pilot](docs/benchmarks/conversation-memory-2026-10-21.md)
reports corrected-value/exception coverage, repeated-check cost and grading limits.
The [2026-10-22 live retest](docs/benchmarks/live-memory-2026-10-22.md) measures
support input tokens during source growth and corrections, and retains incomplete
grading alongside confirmed results.
For the creativity and multi-turn incubation suites, see
[`docs/unconscious_benchmark_results.md`](docs/unconscious_benchmark_results.md)
for run commands and metric interpretation.
The experimental [intent echo evaluation](docs/benchmarks/unconscious-intent-echo-2026-12-30.md)
checks which topic survives a withdrawal and whether two clues separated by
a conversation turn can reactivate an eligible record. The option stays
off by default. A [literal replay](docs/benchmarks/unconscious-cue-dynamics-2026-12-30.md)
recovered all 16 previously missed continuations next to a quoted withdrawal.
The [two-order study](docs/benchmarks/unconscious-cue-order-2026-12-30.md)
shows how a new clue strengthens a partial association, intervening turns
weaken it, and an actual withdrawal clears it. On a fresh controlled-source
set that policy was correct in both deposit orders on 984/1,024 decisions.
A [crossed comparison](docs/benchmarks/unconscious-cue-competition.md)
recovered 31 of those 40 errors and improved a separate set from 728 to
928/1,024 with zero lost successes. Separating storage from current
competition preserved the ability to return to a digression. In 24 more
scenes, 191/192 complete paths passed. The broader challenge initially
had 49 omissions, 47 false activations and ten early deliveries.
The [conversation role study](docs/benchmarks/unconscious-cue-roles.md)
recovered those cases and tests who asked about which event when the
words are identical. In additional local worker conversations, clean
paths rose from 80 to 116 of 128 after correcting one contradictory
control. The [speaker handoff study](docs/benchmarks/unconscious-dialogue-flow.md)
recovered the remaining 12 paths. On 64 additional pairs with identical
last questions, remembering who introduced the question raised complete
pairs from 0 to 64.

The [social detour study](docs/benchmarks/unconscious-question-detours.md)
tested the same final question after 1, 2, 4, 8 and 12 social messages.
Preserving the speaker cue raised complete pairs from 0 to 480 of 480.
The [supplementary sweep](docs/benchmarks/unconscious-question-positions.metrics.json)
filled in the seven remaining lengths through 12 on the same scenes.
All 672 additional pairs passed. At 13, the chosen handoff limit
prevented all 96 personal returns. In a [separate test of incidental
remarks](docs/benchmarks/unconscious-question-recovery.md), a later
social cue helped recover 64 personal requests. The final reader
missed 80 of 252 and triggered on none of the 252 guest questions.
These offline tests score delivery of saved evidence to the consult.
The feature remains off by default.

To turn any benchmark JSON report into a Markdown brief with summary metrics,
count breakdowns, tag coverage, and per-case detail rows:
`python3 sr-dual-brain-llm/scripts/summarize_benchmark_report.py path/to/report.json --output path/to/report.md --top 8`.
To compare two reports or summarize a JSONL history trend:
`python3 sr-dual-brain-llm/scripts/compare_benchmark_reports.py before.json after.json --output compare.md`
or
`python3 sr-dual-brain-llm/scripts/compare_benchmark_reports.py --history target/benchmarks/unconscious_incubation_history.jsonl --limit 10 --output trend.md`.

### 6) ACC + Cerebellum controls (optional)
This repo includes an ACC-like conflict monitor + cerebellum-like micro-correction loop.

With conversation memory and answerability enabled, the opt-in ACC consultation
and System2 promotions can also review different recorded answers to the exact
same question in one declared scope. This cue preserves unresolved alternatives;
it does not select a true answer, infer corrections, or adjust temperature.
See [module gating](docs/module-gating.md) and the
[memory review protocol](docs/benchmarks/memory-review-protocol.md).

When the deterministic micro-critic finds a high-confidence inconsistency, ACC can:
- force a right-brain consult (even if policy would skip)
- lower temperature (bias toward precision)
- bump `system2_mode=auto` into System2 when it would otherwise stay off (if both hemispheres have external LLMs configured)

Enable (suggested):
```bash
export DUALBRAIN_ACC_OVERRIDE_CONSULT=1
export DUALBRAIN_ACC_TEMPERATURE_DROP=0.25
export DUALBRAIN_ACC_SYSTEM2_BUMP=1
```

Tuning (optional):
```bash
export DUALBRAIN_ACC_CONFLICT_THRESHOLD=0.75
export DUALBRAIN_ACC_MICRO_MIN_CONFIDENCE=0.86
export DUALBRAIN_ACC_MICRO_MAX_ISSUES=6
```

Benchmark reports now also include summary keys for these loops (when active):
- `acc_override_consult_rate`, `acc_system2_bump_rate`, `acc_temperature_drop_avg`
- `cerebellum_applied_rate`, `cerebellum_issue_reduction_rate`, `cerebellum_resolved_issue_rate`

### Benchmark log (latest runs)

Keep a short log here so benchmark trends are visible without opening JSON files.

| Date (UTC) | Provider / Model | Modes | N | Critic health gate | Key result | Report |
|---|---|---|---:|---|---|---|
| 2026-10-02 | OpenAI / `gpt-6-luna` | `off,on` and `on,off` | 15 × 4 | 2/2 healthy in each mode, no retries | 60/60 turns; 0 invalid critics; fixed-reference: 12 paired correct/correct ties, 2 indeterminate; Sol-6.1 blind judge: 27 ties, on 1, off 2; no stable quality advantage | [`paired retest`](docs/benchmarks/gpt-6-luna-system2-paired-2026-10-02.md), [`blind review`](docs/benchmarks/gpt-6-luna-system2-sol-judge-2026-10-02.md) |
| 2026-09-27 | OpenAI / `gpt-6-luna` | `off,on` | 15 | 2/2 healthy per mode, no retries | Historical 5 → 4 issue count includes a false positive and provider failures; see reassessment | [`docs/benchmarks/gpt-6-luna-system2-ab-2026-09-27.md`](docs/benchmarks/gpt-6-luna-system2-ab-2026-09-27.md) |
| 2026-02-15 | OpenAI / `gpt-4o` | `auto,on` | 15 | enabled (`attempts=3`, `min_successes=1`) | `issue_reduction_rate_delta=+0.125`, `avg_latency_ms_all_cases_delta=-1479.57ms`, `activation: 0.933 -> 1.0` | `sr-dual-brain-llm/samples/system2_ab_reasoning_openai4o_15_latest.json` |
| 2026-02-26 | OpenAI / `gpt-4o-mini` | `auto,on` | 35 | enabled (`attempts=3`, `min_successes=2`) | `issue_reduction_rate_delta=+0.1786`, `avg_latency_ms_all_cases_delta=-1030.03ms`, `activation: 0.857 -> 1.0` | `sr-dual-brain-llm/samples/system2_ab_reasoning_openended_openai_20260226_042832Z.json` |
| 2026-02-26 | (none; micro-only) | `off,auto,on` | 35 | disabled (`--critic-health-check off`) | `activation: 0.0 -> 1.0` (auto no-op), `issue_reduction_rate(on)=1.0` | `sr-dual-brain-llm/samples/system2_ab_reasoning_openended_20260226_000523Z.json` |
| 2026-03-06 | (none; micro-only, Stage 3) | `off,auto,on` | 35 | disabled (`--critic-health-check off`) | `auto` remained a no-op without external LLM capability (`activation: 0.0 -> 0.0`); `on` stayed at `issue_reduction_rate=1.0`, `avg_latency_ms_all_cases=447.44ms` | `sr-dual-brain-llm/samples/system2_ab_reasoning_openended_stage3_20260306_185841Z.json` |

Single-mode runs:

| Date (UTC) | Provider / Model | Mode | N | LLM capable | Critic health gate | Key result | Report |
|---|---|---|---:|---|---|---|---|
| 2026-02-25 | (none; micro-only) | `on` | 15 | false | enabled (`attempts=3`, `min_successes=2`) → FAILED (not configured) | `issue_reduction_rate=0.3529`, `resolved_issue_rate=0.4286`, `avg_latency_ms_all_cases=404.28ms`, `activation=1.0` | `sr-dual-brain-llm/samples/system2_benchmark_last.json` |
| 2026-02-25 | (none; micro-only) | `on` | 70 | false | enabled (`attempts=3`, `min_successes=2`) → FAILED (not configured) | `issue_reduction_rate=0.8143`, `resolved_issue_rate=0.8507`, `avg_latency_ms_all_cases=485.53ms`, `activation=1.0` | `sr-dual-brain-llm/samples/system2_benchmark_last.json` |
| 2026-02-25 | (none; micro-only) | `on` | 151 | false | enabled (`attempts=3`, `min_successes=2`) → FAILED (not configured) | `issue_reduction_rate=0.8919`, `resolved_issue_rate=0.9103`, `avg_latency_ms_all_cases=498.57ms`, `activation=1.0` | `sr-dual-brain-llm/samples/system2_benchmark_last.json` |
| 2026-02-26 | (none; micro-only) | `on` | 35 | false | disabled (`--critic-health-check off`) | `issue_reduction_rate=1.0`, `resolved_issue_rate=1.0`, `avg_latency_ms_all_cases=447.06ms`, `activation=1.0` | `sr-dual-brain-llm/samples/system2_reasoning_openended_20260226_000442Z.json` |
| 2026-02-26 | OpenAI / `gpt-4o-mini` | `on` | 35 | true | enabled (`attempts=3`, `min_successes=2`) | `issue_reduction_rate=0.0294` (`34 -> 33`), `resolved_issue_rate=0.0769`, `avg_latency_ms_all_cases=6407.06ms`, `activation=1.0` | `sr-dual-brain-llm/samples/system2_reasoning_openended_openai_20260226_034800Z.json` |

Repro command:

```bash
PYTHONPATH=sr-dual-brain-llm:/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages \
LLM_PROVIDER=openai LLM_MODEL_ID=gpt-4o OPENAI_API_KEY=... \
python3 -u -S sr-dual-brain-llm/scripts/benchmark_system2_ab.py \
  --modes auto,on \
  --limit 15 \
  --critic-health-check on \
  --critic-health-attempts 3 \
  --critic-health-min-successes 1 \
  --critic-health-retries 1 \
  --critic-health-timeout 40 \
  --critic-health-rate-limit-backoff 3 \
  --output sr-dual-brain-llm/samples/system2_ab_reasoning_openai4o_15_latest.json \
  --history sr-dual-brain-llm/samples/system2_ab_history.jsonl
```

## Architecture (Braided Co-Lead Flow)
```mermaid
flowchart TD
    U[User Input] --> P[Perception Layer<br/>Amygdala + Prefrontal Cortex + Schema Profiler]
    P --> D[Inner Dialogue Loop<br/>Left/Right Brains + Corpus Callosum]
    D --> I[Integration & Auditing<br/>Coherence Resonator + Auditor + Default Mode]
    I --> M[Memory & Consolidation<br/>Working Memory + Shared Memory + Hippocampus]
    M --> R[Final Response]
```

By default, `/v1/process` returns a **clean user-facing answer** (no internal debug blocks).
Everything “internal” lives out-of-band:
- `metrics` (small, stable UI payload)
- `dialogue_flow` (inner steps + architecture path)
- `telemetry` (structured per-module events)
- `/v1/trace/{qid}` (fetch traces later without polluting the chat output)

## The Python engine: roles + interaction

The core orchestration happens in `sr-dual-brain-llm/core/dual_brain.py` (`DualBrainController.process`).
The opt-in [task-goal prototype](docs/task-goal-orchestration.md) carries explicit
user requirements into left/right reasoning, goal-specific critic observations
and integration, while preserving unverified and unresolved states.
Its [first OFF/AUTO comparison](docs/benchmarks/task-goals-2026-11-07.md)
finds no reliable quality gain and retains empty completions and a failed replay.
The [ordinary generation contract](docs/ordinary-answer-generation.md) preserves
complete/partial/unavailable outcomes, retains a complete draft after a failed
integration and bounds shared left-generation allocation without continuation.
The [cleanup and fresh effort pilot](docs/benchmarks/reasoning-effort-2026-11-08.md)
records exact replay and a numeric failure under low effort; provider default remains unchanged.
The [harder cross-domain comparison](docs/benchmarks/reasoning-frontier-2026-11-09.md)
records self-review 5/8, dual AUTO 5/8 and dual ON 6/8 exact answers, shared logical
completion failures, and an explicitly amended calibration rule; all 152 requests replay exactly.
Its cap erratum records that native requests actually used2048 despite a4096
configuration; the original scores and frozen metrics remain unchanged.
The default-OFF [completion-replanning prototype](docs/completion-replanning.md)
uses goal dependencies and remaining allocation. Its subsequent bounded internal
work product can hand one terminally completed, unverified subgoal note into an
existing integration. The separate default-OFF completion-aware critic route
defers review of an unfinished candidate and allocates a bounded owner window
for completed candidates. Neither path has a measured quality gain yet.
Critic reviews share a local window across retries and schema repair; actual
owners retain cancellation without a duplicate HTTP timer at the same deadline.
The [fresh hard-task study](docs/benchmarks/replanning-stress-2026-11-09.md), with
corrected actual4096 generation caps, found self-review6/8, replanning OFF5/8 and
AUTO6/8, with no initial-to-final score gains or completion recovery. Its60
requests replay exactly; the separately stopped12-call parent and failed replay
remain retained. Those historical results are development evidence for the
new mechanisms, not a measurement of them.

Treat “brains” as **roles** with strict I/O contracts:

| Role | Responsibility | Output | Where |
|---|---|---|---|
| **Left brain (speech/draft)** | Produce the primary user-facing answer draft | Draft answer text | `sr-dual-brain-llm/core/models.py` |
| **Right brain (deepener/lead)** | Add missing substance; can create a “lead prelude” | Additive notes (not a second full answer) | `sr-dual-brain-llm/core/models.py` |
| **Corpus callosum** | Bounded consultations with request identity, deadlines and cancellation | `ASK_DETAIL` / `ASK_LEAD` messages | `sr-dual-brain-llm/core/callosum.py` |
| **Right worker** | Shared stdio/interactive pump; cancels abandoned model work | `notes_sum` / `lead_notes` | `sr-dual-brain-llm/core/right_worker.py` |
| **Executive reasoner** | Private meta-control + optional “mix-in” | `memo` (private) + `mix_in` (user-facing micro-addition) + directives | `sr-dual-brain-llm/core/executive_reasoner.py` |
| **Policy + timing** | Decide whether to consult, set temperature/slot/timeouts | `action`, `temperature`, `slot_ms` | `sr-dual-brain-llm/core/policy*.py`, `sr-dual-brain-llm/core/hypothalamus.py` |
| **Thalamic reticular nucleus** | Admit optional modules under their existing controls | Per-turn `on` / `off` / `auto` gate decisions | `sr-dual-brain-llm/core/thalamic_reticular_nucleus.py` |
| **Auditor** | Sanity checks (keep answers clean) | ok/fail | `sr-dual-brain-llm/core/auditor.py` |
| **Coherence + motifs** | Post-hoc scoring + “why it routed” signals | `coherence_signal` + tags | `sr-dual-brain-llm/core/coherence_resonator.py` |

The [consultation lifecycle contract](docs/consultation-lifecycle.md) separates
turn IDs from transport attempts and covers queue limits, deadlines, worker
cancellation and shutdown. Custom workers must echo `request_id` when replying.
The [outer turn lifecycle](docs/turn-lifecycle.md) forwards HTTP disconnection and
deadlines through generation, drains owned work before session reuse, and defers
cancellation once factual memory writes begin.

The [optional-module gating prototype](docs/module-gating.md) centralizes controls
for fourteen optional functions, including the selective consultation router, ACC
and basal consultation controls, cerebellar correction, DMN injection and
Executive/Director observation.
Defaults remain unchanged. New optional switches should follow its naming,
registration, fallback and validation rules.

### Executive “tri-layer” (speech + advice + reasoning)
This is the “3-layer” structure:

1) **Speech brain** (left): produces the final answer
2) **Advice brain** (right): produces additive content that can be blended into the answer
3) **Reasoning brain** (executive): produces:
   - `memo`: private constraints + priorities (out-of-band only)
   - `mix_in`: tiny user-facing addition (blended only when `executive_mode=assist`)

Design intent:
- Keep the **chat transcript clean** (no “writing coach notes”, no internal orchestration talk).
- Still **observe the system** via the metrics panel and `/v1/trace/{qid}`.

## Memory model (short-term vs long-term)

This repo intentionally separates “sticky memory” from “recent context”:

- **Working memory (PrefrontalCortex)**: small, bounded traces of recent turns. Entries clipped by the field limit are withheld from prompt recall. Included only when the question structure suggests it’s needed (language-agnostic heuristics: punctuation, length, digits).
  Code: `sr-dual-brain-llm/core/prefrontal_cortex.py`
- **Shared memory**: lightweight recall of prior Q/A traces.  
  Code: `sr-dual-brain-llm/core/shared_memory.py`
- **Hippocampus (episodic memory)**: embedding-backed episodic recall (powerful, but can be noisy if overused).  
  Code: `sr-dual-brain-llm/core/temporal_hippocampal_indexing.py`
- **Schema memory (optional, Postgres)**: consolidation output from a deterministic “sleep” job. Intended to be slower-changing and less chatty than raw episodic recall.

[Prefrontal attention and thalamic relay](docs/cortical-attention.md) select complete
context streams, preserve late conditions, and use working-memory relevance when
deciding whether to suppress longer-term recall.

Reset behavior:
- `POST /v1/reset` resets in-process state for a `session_id` (and deletes persisted rows when Postgres is enabled).

## Observability (metrics vs traces)

You’ll see three levels of “what happened”:

1) **`metrics`** (small): coherence/policy/latency + active modules and stage→modules  
   - `metrics.modules.active`: union of modules seen in the architecture path
   - `metrics.modules.stages`: ordered stage breakdown (used by the UI “Architecture path” panel)
   - `metrics.latency.phases_ms`: per-turn phase breakdown (e.g. `left_draft`, `right_consult`, `integration`, `metacognition`, `executive`)
2) **`dialogue_flow`** (structured): inner steps + architecture path summary (what modules ran in what order)
3) **`telemetry`** (raw): per-module event payloads for dashboards/evals

If you stream via SSE (`/v1/process/stream`), fetch traces afterward:
- `GET /v1/trace/{qid}?session_id=demo&include_telemetry=true&include_dialogue_flow=true`

## UI tour (chat + metrics without pollution)

Open `http://127.0.0.1:8080/`.

### Chat
- Chat transcript stays **answer-only**.
- Internal data (executive memo, telemetry, dialogue flow) stays in the metrics pane / pop-out.
- Trace Theater replays recorded dialogue steps in the metrics pane. Playback is visual only; it does not rerun a model or alter the answer. The UI loads the completed turn's trace even when inline dialogue flow is unchecked.
- Long traces show the first and last 40 steps with the omitted middle count, so the finalization step remains visible.
- `Restart engine`: restarts the Python engine process (drops all in-process sessions). Useful after code changes or when recovering from an engine error.

### Controls
- `Session`: scopes memory state inside the engine process.
- `Leading brain`: `auto|left|right` (force-leading is useful for experiments).
- `Provider/Model`: optional per-session override (keys still come from env).
- `Max output tokens`: request-time override (not a secret).
- `Executive mode`:
  - `off`: no executive
  - `observe`: executive memo only (answer unchanged)
  - `assist`: memo + **mix-in blended into answer**
  - `polish`: may apply directives as a second-pass rewrite (may reset streams)
- `System2 mode (reasoning)`:
  - `auto`: enables the **right-brain critic** only when both left/right are backed by external LLMs and the turn looks like a reasoning task (structural complexity + loaded context)
  - `on`: force critic mode (left drafts → right critiques → left revises → verify pass)
  - `off`: disable critic mode
  - Metrics panel (`system2`) now shows round progress and issue decay (initial → final) when available.
  - A round is marked `resolved` only when its critic returns a healthy, explicit `ok` verdict with no issues. This is an internally coherent critic signal, not independent proof of correctness. See [`docs/system2-verification-gate.md`](docs/system2-verification-gate.md).
- `Executive observer (experiment)`:
  - `off`: disabled
  - `metrics`: after the turn, the Executive receives a compact metrics/context report and emits an out-of-band memo (never blended into chat)

### Metrics pane
- Key numbers: coherence / tension / routing / action / temperature / latency (including top latency phases when available)
- **Trace Theater**: select a recorded step, or play through the exchange; step content and metadata stay collapsed until opened
- Active modules: quick chip list
- **Architecture path**: stage-by-stage module timeline (the “what ran” view)
- Executive memo: out-of-band `memo` + optional `mix_in` + directives metadata

### Metrics pop-out
Click **Pop out metrics** to open `/metrics.html` in a separate window. This is the recommended “research loop”:
- Main window: chat only
- Pop-out: metrics + executive memo + architecture path + traces

## REST API

### `GET /v1/health`
Returns gateway + engine health.

### `POST /v1/blobs` (multipart upload)
Uploads a binary blob (e.g., an image) into the Python engine.

This endpoint is intended for multimodal experiments and uses a separate named-pipe "blob" channel when `DUALBRAIN_ENGINE_TRANSPORT=pipes` is enabled.

Request (multipart/form-data):
- `session_id` (optional, default `"default"`)
- `file` (required)

Notes:
- The engine stores blobs under `DUALBRAIN_BLOB_DIR` (default: your OS temp dir under `srdb_blobs/`).
- The browser UI uses this endpoint to upload images and then references them via `attachments` on `/v1/process`.
- The engine keeps a small in-memory base64 cache for re-used images (`DUALBRAIN_VISION_CACHE_ITEMS`, default: `4`).

### `GET /v1/trace/{qid}`
Fetches stored `telemetry` and/or `dialogue_flow` for a prior turn (even if `/v1/process` returned only the clean answer + metrics).

The in-process trace cache and dialogue-flow memory retain the same bounded
number of recent turns (`DUALBRAIN_TRACE_CACHE_SIZE`, default `64`, clamped to
`4`–`512`). Older turns return `found: false` from this endpoint.

Query params:
- `session_id` (default: `"default"`)
- `include_telemetry` (default: `true`)
- `include_dialogue_flow` (default: `true`)
- `include_executive` (default: `true`): include executive memo/mix-in/directives and any observer memo (if available)

### `POST /v1/reset`
Resets a session inside the Python engine.

Request:
```json
{ "session_id": "demo" }
```

### `POST /v1/engine/restart`
Restarts the Python engine process. This drops all in-process sessions (equivalent to restarting the gateway for the engine).

### `POST /v1/process`
Runs one orchestration turn.

Request fields:
- `question` (string, required)
- `session_id` (string, default: `"default"`)
- `leading_brain` (`"auto"|"left"|"right"`, default: `"auto"`)
- `answer_mode` (`"plain"|"debug"|"annotated"|"meta"`, default: `"plain"`)
- `executive_mode` (`"off"|"observe"|"assist"|"polish"`, default: `"off"`)
  - `off`: no executive reasoner run
  - `observe`: run executive reasoner and store memo (out-of-band only; does not change the answer)
  - `assist`: run executive reasoner and blend a small **user-facing mix-in** into the final answer (memo stays out-of-band)
  - `polish`: executive directives may trigger a second-pass integration (may reset stream)
- `executive_observer_mode` (`"off"|"director"|"metrics"|"both"`, default: `"off"`)
  - `director`: pre-turn steering (memory gating + optional clarifying question)
  - `metrics`: post-turn feedback memo (out-of-band)
  - `both`: director + post-turn feedback
- `system2_mode` (`"auto"|"on"|"off"`, default: `"auto"`)
  - `auto`: enable critic mode only when both left/right are backed by external LLMs and the turn looks like a reasoning task (structural complexity + loaded context)
  - `on`: force critic mode (left drafts → right critiques → left revises → verify pass)
  - `off`: disable critic mode
  - Optional env tuning (engine):
    - `DUALBRAIN_SYSTEM2_LOW_SIGNAL_FILTER` (`1|0`, default: `1`)
    - `DUALBRAIN_SYSTEM2_MAX_NEW_ISSUES` (`0..8`, default: `2`)
    - `DUALBRAIN_SYSTEM2_FOLLOWUP_MIN_SCORE` (`-1.0..4.0`, default: `1.6`)
    - `DUALBRAIN_SYSTEM2_FOLLOWUP_MIN_OVERLAP` (`0.0..1.0`, default: `0.2`)
    - `DUALBRAIN_SYSTEM2_FOLLOWUP_MAX_REMAINING` (`1..12`, default: `2`)
    - `DUALBRAIN_SYSTEM2_FOLLOWUP_MIN_PROGRESS` (`1..12`, default: `1`)
- `return_telemetry` (bool, default: `false`)
- `return_dialogue_flow` (bool, default: `true`)
- `return_executive` (bool, default: `false`)
- `qid` (string, optional): supply your own ID for dataset runs / trace correlation
- `llm` (object, optional): select provider/model for the *session* (keys still come from env)
  - `provider` (string, required if `llm` provided): `openai|google|anthropic|mistral|xai|huggingface`
  - `model` (string, required if `llm` provided)
  - `left_model` / `right_model` / `executive_model` (string, optional): per-role model override
  - Optional request-time knobs (no secrets): `api_base`, `organization`, `max_output_tokens`, `timeout_seconds`, `auto_continue`, `max_continuations`
- `attachments` (array, optional): references previously uploaded blobs (e.g., images) to include as vision inputs
  - Each item supports: `{ blob_id, content_type, file_name, size_bytes }`
  - Vision is currently implemented for **OpenAI-style providers** (`openai|mistral|xai`) via `data:<mime>;base64,...` URLs generated inside the Python engine.
  - Recommendation: always use a **vision-capable model** even for text-only turns to keep behavior stable across “text-only vs. image” conversations.

Response fields:
- `qid` (string)
- `answer` (string)
- `session_id` (string)
- `metrics` (object): lightweight summary (coherence/policy/latency/modules) for UI dashboards
  - Includes `latency.total_ms`, `latency.phases_ms`, `latency.accounted_ms`, `latency.other_ms`
- `dialogue_flow` (object, optional): inner steps + architecture path captured for this turn
- `telemetry` (array, optional): structured per-module events emitted during the turn
- `executive` / `executive_observer` (object, optional): out-of-band memos (only when `return_executive=true`)

### `POST /v1/process/stream` (SSE)
Streams the answer via Server-Sent Events (SSE).

To avoid “draft → reset → regenerate” artifacts in the browser, streaming mode emits the **final integrated answer only**. `delta` events are chunked slices of the final answer (currently ~512 characters per chunk). No `reset` event is emitted.

SSE events:
- `start`: `{ qid, session_id }`
- `delta`: `{ text }`
- `final`: `{ qid, answer, session_id, metrics, executive?, executive_observer? }`
- `done`: `{}`
- `error`: `{ message }`

Fetch `/v1/trace/{qid}` afterward if you want `telemetry` or `dialogue_flow`.

Example:
```bash
curl -N http://127.0.0.1:8080/v1/process/stream \
  -H 'content-type: application/json' \
  -d '{
    "session_id":"demo",
    "question":"Write a 2 minute explanation of what coherence means here.",
    "leading_brain":"auto",
    "llm": { "provider":"openai", "model":"gpt-4o-mini" }
  }'
```

### `POST /v1/episodes/search`
Searches hippocampal episodic memory for a session.

Request:
```json
{ "session_id": "demo", "query": "coherence audit", "topk": 5 }
```

Response:
- `backend`: `"pgvector" | "postgres" | "memory" | "none"`
- `results`: array of `{ similarity, qid, question, answer, ts, tags, ... }`

### `POST /v1/telemetry/query`
Queries persisted telemetry events (Postgres only).

Request:
```json
{ "session_id": "demo", "limit": 250, "event": "policy_decision" }
```

### `POST /v1/schema/list`
Lists consolidated schema memories (Postgres only).

Request:
```json
{ "session_id": "demo", "limit": 16 }
```

### Concurrency model
The gateway currently runs **one Python engine process** and the engine processes requests sequentially (one line in → one line out). This is intentional for determinism during research runs. Scaling options are in the roadmap.

## LLM configuration

### Environment variables (recommended)
The Python engine can call external providers directly via plain HTTP (no SDK deps).

Example (OpenAI):
```bash
export LLM_PROVIDER=openai
export LLM_MODEL_ID=gpt-4o-mini
export OPENAI_API_KEY=sk-...
```

Optional overrides:
- `LEFT_BRAIN_MODEL`, `RIGHT_BRAIN_MODEL`, `EXECUTIVE_MODEL`
- `LLM_API_BASE` or `<PROVIDER>_API_BASE`
- `LLM_MAX_OUTPUT_TOKENS` / `LEFT_BRAIN_MAX_TOKENS` / `RIGHT_BRAIN_MAX_TOKENS` / `EXECUTIVE_MAX_TOKENS` (default: 1024)
- `LLM_TIMEOUT` / `LEFT_BRAIN_TIMEOUT` / `RIGHT_BRAIN_TIMEOUT` / `EXECUTIVE_TIMEOUT`
- `LLM_AUTO_CONTINUE` / `LEFT_BRAIN_AUTO_CONTINUE` / `RIGHT_BRAIN_AUTO_CONTINUE` / `EXECUTIVE_AUTO_CONTINUE` (default: on)
- `LLM_MAX_CONTINUATIONS` / `LEFT_BRAIN_MAX_CONTINUATIONS` / `RIGHT_BRAIN_MAX_CONTINUATIONS` / `EXECUTIVE_MAX_CONTINUATIONS` (default: 2)
- `DUALBRAIN_ANSWER_TOKEN_BUDGET` (optional lower shared draft/integration ceiling; default: four stage ceilings)
- `DUALBRAIN_ANSWER_REASONING_EFFORT` (opt-in `low`, `medium`, `high`; default: `provider_default`; [scope and limits](docs/ordinary-answer-generation.md))
- `OPENAI_ORGANIZATION`

Ordinary draft, integration and detail requests disable automatic continuation
within their stage budgets, regardless of the general continuation defaults.

For OpenAI GPT-5/6 models such as `gpt-6-luna`, Chat Completions requests use
`max_completion_tokens` and omit `temperature` (the API rejects the older
parameters with reasoning enabled). Other OpenAI-style providers retain their
existing request format.

Auto-continue will issue follow-up calls when a provider reports that output stopped due to token limits (e.g., OpenAI-style `finish_reason=length`, Anthropic `stop_reason=max_tokens`).

### Provider keys
Use provider-specific keys (e.g., `ANTHROPIC_API_KEY`) or the shared `LLM_API_KEY`.

Supported providers: `openai`, `google`, `anthropic`, `mistral`, `xai`, `huggingface`.

## Multimodal (images) without base64 in requests

Why this exists:
- Sending `data:<mime>;base64,...` directly from the browser is slow and bloats logs.
- Switching models when an image appears can change behavior mid-conversation.

Recommended flow:
1) Pick a **vision-capable model** from the start (even for text-only).
2) Upload images via `POST /v1/blobs` (multipart).
3) Reference them via `attachments` on `POST /v1/process`.

Under the hood:
- The engine stores blobs on disk under `DUALBRAIN_BLOB_DIR`.
- The engine converts blobs to data URLs *inside the Python process* (for providers that require it) and keeps a small in-memory cache (`DUALBRAIN_VISION_CACHE_ITEMS`) to avoid repeated base64 work.
- On macOS/Linux the gateway defaults to `DUALBRAIN_ENGINE_TRANSPORT=pipes`, so blob uploads use a dedicated named-pipe channel for higher throughput.

## Postgres-backed stateful memory (optional)

Conversation mode restores active primary sources before applying its working-set
cap, so derived QA traffic cannot bury an older source. The
[PostgreSQL retention experiment](docs/benchmarks/persistent-memory-2026-10-26.md)
reports restart recall, correction consistency and the measured latency/cost tradeoffs.

To persist state across engine restarts, set:
- `DUALBRAIN_PG_DSN` (e.g., `postgresql://user:pass@localhost:5432/dual_brain`)

If your DSN uses a Docker service name like `host` (e.g., `...@host:5432/...`), it will not resolve from your macOS host shell; use `localhost` (or `127.0.0.1`) with the published port instead.

The engine auto-creates tables on startup:
- `SharedMemory` traces
- Hippocampal episodes (+ embedding version)
- Telemetry events
- Schema memory (sleep/consolidation output) + consolidation cursor

### pgvector (optional)
If `pgvector` is installed/enabled in your database, the store will add a `vector_pg` column and use cosine search to accelerate `POST /v1/episodes/search`. If not available, vectors are still stored as JSON and search falls back to a Python similarity scan over recent candidates.

### Telemetry persistence toggle
Set `DUALBRAIN_PG_PERSIST_TELEMETRY=0` to disable telemetry writes (default: enabled when Postgres is enabled).

### Schema memory (sleep/consolidation)
Run the deterministic consolidation job:
```bash
python3 sr-dual-brain-llm/scripts/sleep_consolidate.py --session-id demo
```

On session creation, the engine loads recent schema memories (default: 16) and may inject them into the context as `[Schema memory] ...`. Override with:
- `DUALBRAIN_SCHEMA_MEMORY_LIMIT`

Resetting a session via `POST /v1/reset` will also delete the persisted rows for that session.

## Running without HTTP (engine JSONL)
If you want to debug the engine protocol directly:
```bash
printf '{"id":"1","method":"health","params":{}}\n' | python3 sr-dual-brain-llm/scripts/engine_stdio.py
```

The engine also supports a streaming method (`process_stream`) which emits intermediate event lines before the final `ok` response:
```bash
python3 sr-dual-brain-llm/scripts/engine_stdio.py <<'EOF'
{"id":"1","method":"process_stream","params":{"session_id":"demo","question":"hello"}}
EOF
```

## Running the interactive orchestrator (Python-only)
```bash
python3 sr-dual-brain-llm/scripts/run_server.py
```

## Development
- Python tests: `python3 -m pytest -q`
- C# build: `dotnet build csharp/SrDualBrain.Gateway -c Release`

## Repository layout
```
.
├── csharp/
│   └── SrDualBrain.Gateway/        # C# Minimal API REST gateway (HTTP → Python stdio/pipes)
├── docs/                           # Design notes / playbooks
├── sr-dual-brain-llm/
│   ├── core/                       # Orchestration + memory + telemetry modules
│   └── scripts/
│       ├── engine_stdio.py         # JSONL engine entrypoint (used by the C# gateway)
│       └── run_server.py           # Interactive CLI loop
└── tests/
```

## Roadmap (next research upgrades)
- **Stateful memory backends**:
  - Redis for fast shared state + TTL / decay
  - Postgres for durable episodic traces + queryable analytics
- **Eval harness**: deterministic scenario packs + metrics for coherence, safety, memory retention
- **Scaling**: multi-engine pool behind the gateway (process pool / queue) + per-session routing

## License
See `LICENSE.txt` for third-party notices and licensing information.
