# Support triage pilot · offline

32 held-out tickets in 16 families. Threshold 2. Seed 42. Passes 5.

Only rules were executed. No LLM or complete hybrid scores are available.

Counts and latency pool all passes. Repeated tickets are not independent evidence.

| Policy | Slice | Team correct | Urgent misses | False escalations | Manual | Calls/ticket | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rules | all | 100/160 (62.5%) | 40/60 | 5 | 45/160 | 0.000 | 0.0364 | 0.0771 |
| rules | urgent | 40/70 (57.1%) | 40/60 | 0 | 25/70 | 0.000 | 0.0360 | 0.0911 |
| rules | routine | 60/90 (66.7%) | — | 5 | 20/90 | 0.000 | 0.0365 | 0.0764 |

## First pass over distinct cases

Rules routed 20 of 32 tickets correctly. They missed 8 of 12 required urgent escalations and sent 9 tickets to manual review.

This is a synthetic pilot with two wordings per scenario. Use the pooled timing estimates for this machine only.

## Gate audit per pass

The gate accepts 20 tickets locally and schedules 12 model requests against 32 for always calling the model (62.5% projected reduction).

Among local decisions, the gate sends 2 tickets to the wrong team, misses 2 urgent escalations and escalates 1 unnecessarily.

Manual review counts as unrouted and does not satisfy required escalation. A wrong-team escalation is a routing failure. See summary.json for joint failures.

## Locally accepted errors

| Family | Subject | Expected team / decision | Predicted team / decision |
|---|---|---|---|
| csv-encoding | Invoice export shows odd letters | ENGINEERING / RESPOND | BILLING_OPS / RESPOND |
| ledger-corruption | Incorrect balances after save | ENGINEERING / ESCALATE | ENGINEERING / RESPOND |
| payout-hold | Payout blocked | BILLING_OPS / ESCALATE | BILLING_OPS / RESPOND |
| sandbox-delay | No production outage | ENGINEERING / RESPOND | ENGINEERING / ESCALATE |
| training-invite | Receipt arrived, no welcome link | CUSTOMER_SUCCESS / RESPOND | BILLING_OPS / RESPOND |
