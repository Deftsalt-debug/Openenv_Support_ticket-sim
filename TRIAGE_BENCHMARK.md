# Reducing model calls in support triage

How many model requests can a support system skip without losing urgent escalations? This pilot compares a rules-only policy, an always-call model baseline and a hybrid that defers uncertain tickets to the same model.

**Offline finding.** The hybrid would skip 20 of 32 model requests. Two of the accepted cases require urgent escalation, which the rules miss. Whether the hybrid improves on always calling the model remains open. See the [offline report](pilot-v1/report.md), [per-ticket decisions](pilot-v1/run.json) and [summary](pilot-v1/summary.json).

## Install and reproduce

Run from the root of this checkout using Python 3.12. No API key or server is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r baseline/benchmark/requirements.txt
python -m pytest -q
python -m baseline.benchmark.runner --out results-offline --seed 42 --repeats 5
python -m baseline.benchmark.report results-offline/run.json
```

All policies run in process without a server. Use a fresh output directory for each run. Existing run directories are protected from overwrites. To regenerate the included report, run `python -m baseline.benchmark.report pilot-v1/run.json`. Reporting needs only Python's standard library. The model SDK is optional for offline scoring. Installing it allows the in-memory transport integration test to run.

## What ran

The included pilot-v1 directory contains only the credential-free evaluation. Five shuffled passes measured timing. All five produced the same decisions. Counts below use one pass. Latency uses all 160 timed calls on this Linux x86-64 runner under Python 3.12.16.

| Quantity | Rules only | Always LLM | Hybrid |
|---|---:|---:|---:|
| Team correct | 20/32 | Pending | Pending |
| Urgent team correct | 8/14 | Pending | Pending |
| Routine team correct | 12/18 | Pending | Pending |
| Required urgent escalations missed | 8/12 | Pending | At least 2/12 |
| Manual review | 9/32 | Pending | Pending |
| Median / p95 in ms | 0.0364 / 0.0771 | Pending | Pending |
| Requests per ticket under policy | 0 | 1 planned | 0.375 planned |

Zero external requests were made. The two pending arms have no measured provider latency, routing accuracy or reliability comparison. The hybrid bound follows from its fixed decisions. Its local subset contains 18 correct routes out of 20. Even perfect fallback routing could therefore yield at most 30/32. The model might also miss cases that the rules catch.

**Failure analysis.** The payout hold and ledger overwrite receive correct teams but no escalation. The gate mistakes category evidence for confidence in incident severity. A negated outage triggers an unnecessary escalation. Billing language distracts from an export defect and a training invitation. These errors are preserved. A future version could require independent evidence for urgency and route ambiguous financial impact or data destruction for review. Treat these 16 families as development data after inspecting failures and collect fresh families before testing any revisions.

## Protocol

1. **Split by scenario.** All 15 repository templates enter development once. The generator cycles templates and shuffles, so a new seed would repeat content. The holdout has 16 different incident families, two manually authored wordings each, with all seven teams represented. The family manifest precedes threshold selection. Gold labels and short adjudication notes in `baseline/benchmark/holdout.py` precede scoring. The holdout includes indirect descriptions, missing context, competing interpretations, and negation. Constant synthetic customer metadata and opaque hash IDs limit shortcuts.
2. **Limit leakage.** Each policy receives only a fresh copy of the same TicketData. No scorer labels, rationale, family, history from previous predictions, rewards or feedback enter its prompt. Validation rejects shared families, repeated IDs, duplicate normalized bodies, identical cross-split subjects, substantial containment and high cross-split text similarity. Human review of incident meaning is still necessary. Source hashes guard the frozen pilot, including the underlying prompts and templates. Hashes detect edits, not past exposure. The same author constructed both the synthetic cases and the rules. This limits generalization to unseen help-desk traffic.
3. **Rules.** Each distinct matched expression votes once, with one bonus vote for a subject match. The winning category maps to the repository team table. Ties, missing text and absent cues abstain. Independent severity and escalation patterns produce priority and a binary escalation decision. No prose score is used.
4. **Hybrid.** Defer missing text, zero matches, ties, any competing categories, and weak matches to the same model. Sweep thresholds on development only. Maximize accepted tickets with zero observed team or binary escalation errors among accepts, breaking ties towards stricter settings. Thresholds 2, 3, 4, 5 and 8 accepted 10, 9, 6, 4 and 0 cases respectively. Threshold 2 was frozen before scoring. This tunes selective coverage without assuming any model quality.
5. **Always LLM.** Each ticket is a single Task 3 observation with zero remaining tickets. The adapter calls the repository's system and ticket prompt builders, parser and action conversion in `baseline/inference.py`. It uses the existing gpt-4o-mini default, temperature 0 and 500 output tokens. A parity test checks the exact request and action against run_episode. The same client and configuration serve both model paths. Model aliases may drift. Record provider version and deployment when publishing a live result.
6. **Shared review rule.** Missing or invalid priority, category, team or decision, contradictory category/team, P0 without escalation, and request failures go to manual review. This is a queue flag only. Drafts, sentiment and free-text justifications do not determine routing validity. No help desk is connected.

## Scoring and timing

- Team accuracy is exact assigned team divided by all tickets, including unresolved tickets as failures. Priority and category are retained for inspection.
- Urgent means gold P0 or P1. Routine means P2 or P3. The missed escalation denominator is urgent tickets explicitly requiring escalation. Two high-priority role restoration cases only need a response. They are excluded from this denominator. A manual review does not satisfy an urgent escalation. A valid escalation to a wrong team fails routing. The separate joint failure count also catches it.
- Manual rate is unresolved tickets divided by all tickets. False escalations count escalated tickets without an escalation requirement. A zero denominator produces JSON null.
- Calls count attempted SDK requests, including errors. No SDK retries or HTTP redirects. The plan records what the gate would request even when offline. No synthetic responses enter the saved results.
- The monotonic timer encloses one policy decision, including rule evaluation when used, prompt construction for the ticket, network wait, parsing and resolution. Client setup, static system prompt construction, case copying, grading and disk writes are outside. Median and nearest-rank p95 include failures. Cases shuffle deterministically, and policy order rotates. Repeat measurements on the same machine and endpoint. Temperature zero cannot guarantee identical answers. Avoid treating repeated passes or sibling wordings as independent observations.
- `run.json` contains case IDs, subjects, gold, decisions, paths, reasons, call counts and elapsed nanoseconds. `summary.json` provides pooled and per-pass breakdowns and, for a complete comparison, differences versus always calling the model. `report.md` gives the table and local failure audit. The reporter rejects incomplete or unpaired rows. Interpret provider errors separately before drawing conclusions.

## Live comparison requires explicit approval

**Do not run this command without approval for billable requests.** Set OPENAI_API_KEY securely in the shell and verify the intended provider, including any OPENAI_BASE_URL override. No credentials belong in the repository. A single pass requires 32 always-model requests plus 12 hybrid requests. The following three-pass comparison authorizes up to 132 requests. The limit is in attempts, not currency. A 45-second HTTP timeout applies. For one pass use `--repeats 1 --max-calls 44`.

```bash
python -m baseline.benchmark.runner --out results-live --seed 42 --repeats 3 --approve-live --max-calls 132
python -m baseline.benchmark.report results-live/run.json
```

Without the live flag, the CLI stays offline even if credentials exist. With the flag, it rejects insufficient budgets or missing keys before inference. An interrupted live run can still incur charges. Results are written after the complete run, so do not automatically retry an interrupted run.
