"""Recompute all metrics from one paired run, without a model or test labels on disk."""
import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median


def correct(row):
    return row["review_reason"] is None and row["predicted"]["assigned_team"] == row["gold"]["team"]


def escalated(row):
    return row["review_reason"] is None and row["predicted"]["decision"] == "ESCALATE"


def target(row):
    return row["gold"]["urgent"] and row["gold"]["required"]


def ratio(num, den):
    return num / den if den else None


def summarize(rows):
    n = len(rows)
    times = sorted(r["elapsed_ns"] / 1e6 for r in rows)
    hits = sum(correct(r) for r in rows)
    needed = sum(target(r) for r in rows)
    missed = sum(target(r) and not escalated(r) for r in rows)
    reviews = sum(r["review_reason"] is not None for r in rows)
    calls = sum(r["calls"] for r in rows)
    return dict(
        n=n, unique_tickets=len({r["ticket_id"] for r in rows}),
        correct=hits, routing_accuracy=ratio(hits, n),
        urgent_required=needed, missed_urgent=missed, urgent_miss_rate=ratio(missed, needed),
        urgent_not_correctly_routed=sum(target(r) and not (escalated(r) and correct(r)) for r in rows),
        false_escalations=sum(not r["gold"]["required"] and escalated(r) for r in rows),
        manual=reviews, manual_rate=ratio(reviews, n),
        review_reasons=dict(Counter(r["review_reason"] for r in rows if r["review_reason"])),
        total_calls=calls, calls_per_ticket=ratio(calls, n),
        called_fraction=ratio(sum(r["calls"] > 0 for r in rows), n),
        median_ms=median(times) if n else None,
        p95_ms=times[ceil(.95 * n) - 1] if n else None,
        mean_ms=mean(times) if n else None,
    )


def groups(rows):
    return {"all": summarize(rows), **{
        label: summarize([r for r in rows if r["gold"]["urgent"] == urgent])
        for label, urgent in (("urgent", True), ("routine", False))
    }}


def analyze(raw):
    meta, rows = raw["metadata"], raw["rows"]
    names = ["rules"] if meta["mode"] == "offline" else ["rules", "llm", "hybrid"]
    base = {r["ticket_id"]: r for r in rows if r["policy"] == "rules" and r["run"] == 1}
    if len(base) != meta["llm_calls_per_pass"] or not base:
        raise ValueError("Incomplete first pass")
    expected = {(run, key, name) for run in range(1, meta["repeats"] + 1)
                for key in base for name in names}
    for r in rows:
        key = (r["run"], r["ticket_id"], r["policy"])
        if key not in expected:
            raise ValueError("Unexpected or duplicate record")
        expected.remove(key)
        original = base[r["ticket_id"]]
        if any(r[f] != original[f] for f in ("gold", "family", "hybrid_fallback", "subject")):
            raise ValueError("Unpaired case data")
    if expected:
        raise ValueError("Missing policy predictions")
    locked = [r for r in base.values() if r["hybrid_fallback"] is None]
    fallback = len(base) - len(locked)
    if fallback != meta["hybrid_calls_per_pass"]:
        raise ValueError("Inconsistent plan")
    plan = dict(tickets=len(base), families=len({r["family"] for r in base.values()}),
                accepted=len(locked), fallback=fallback, llm=len(base),
                projected_call_reduction=len(locked) / len(base),
                accepted_wrong_team=sum(not correct(r) for r in locked),
                accepted_missed_urgent=sum(target(r) and not escalated(r) for r in locked),
                accepted_false_escalations=sum(not r["gold"]["required"] and escalated(r) for r in locked))
    results = {}
    for name in names:
        subset = [r for r in rows if r["policy"] == name]
        results[name] = dict(pooled=groups(subset), by_pass=[
            groups([r for r in subset if r["run"] == i]) for i in range(1, meta["repeats"] + 1)])
    contrasts = {}
    if "llm" in names:
        fixed = results["llm"]["pooled"]["all"]
        for name in ("rules", "hybrid"):
            s = results[name]["pooled"]["all"]
            contrasts[name + "_minus_llm"] = {
                k: s[k] - fixed[k] for k in ("routing_accuracy", "missed_urgent", "manual_rate",
                                           "median_ms", "p95_ms", "calls_per_ticket")}
    return dict(metadata=meta, gate_plan=plan, results=results, differences=contrasts)


def render(report, rows):
    meta, p = report["metadata"], report["gate_plan"]
    offline = meta["mode"] == "offline"
    lines = [
        "# Support triage pilot · " + ("offline" if offline else "live"),
        "", f"{p['tickets']} held-out tickets in {p['families']} families. "
        f"Threshold {meta['threshold']}. Seed {meta['seed']}. Passes {meta['repeats']}.",
        "", "Only rules were executed. No LLM or complete hybrid scores are available."
        if offline else f"Shared model {meta['model']}. Request failures count as manual reviews.",
        "", "Counts and latency pool all passes. Repeated tickets are not independent evidence.",
        "", "| Policy | Slice | Team correct | Urgent misses | False escalations | Manual | Calls/ticket | Median ms | p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in report["results"].items():
        for group, s in result["pooled"].items():
            n = s["n"]
            if not n:
                continue
            miss = f"{s['missed_urgent']}/{s['urgent_required']}" if s["urgent_required"] else "—"
            lines.append(f"| {name} | {group} | {s['correct']}/{n} ({s['routing_accuracy']:.1%}) "
                         f"| {miss} | {s['false_escalations']} | {s['manual']}/{n} "
                         f"| {s['calls_per_ticket']:.3f} | {s['median_ms']:.4f} | {s['p95_ms']:.4f} |")
    if offline:
        first = report["results"]["rules"]["by_pass"][0]["all"]
        lines += ["", "## First pass over distinct cases", "",
                  f"Rules routed {first['correct']} of {first['n']} tickets correctly. "
                  f"They missed {first['missed_urgent']} of {first['urgent_required']} "
                  f"required urgent escalations and sent {first['manual']} tickets to manual review.",
                  "", "This is a synthetic pilot with two wordings per scenario. "
                  "Use the pooled timing estimates for this machine only."]
    lines += ["", "## Gate audit per pass", "",
              f"The gate accepts {p['accepted']} tickets locally and schedules {p['fallback']} "
              f"model requests against {p['llm']} for always calling the model "
              f"({p['projected_call_reduction']:.1%} projected reduction).",
              "", f"Among local decisions, the gate sends {p['accepted_wrong_team']} tickets to the wrong team, "
              f"misses {p['accepted_missed_urgent']} urgent escalations and "
              f"escalates {p['accepted_false_escalations']} unnecessarily.",
              "", "Manual review counts as unrouted and does not satisfy required escalation. "
              "A wrong-team escalation is a routing failure. See summary.json for joint failures.",
              "", "## Locally accepted errors", "",
              "| Family | Subject | Expected team / decision | Predicted team / decision |",
              "|---|---|---|---|"]
    for r in rows:
        if r["run"] != 1 or r["policy"] != "rules" or r["hybrid_fallback"] is not None:
            continue
        if not correct(r) or escalated(r) != r["gold"]["required"]:
            g, a = r["gold"], r["predicted"]
            lines.append(f"| {r['family']} | {r['subject']} | {g['team']} / {g['decision']} "
                         f"| {a['assigned_team']} / {a['decision']} |")
    if report["differences"]:
        lines += ["", "## Paired differences from always calling the model", "",
                  "| Policy | Accuracy (pp) | Misses | Manual (pp) | Calls/ticket | Median ms | p95 ms |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for key, delta in report["differences"].items():
            lines.append(f"| {key.split('_')[0]} | {100*delta['routing_accuracy']:+.1f} "
                         f"| {delta['missed_urgent']:+d} | {100*delta['manual_rate']:+.1f} "
                         f"| {delta['calls_per_ticket']:+.3f} | {delta['median_ms']:+.4f} "
                         f"| {delta['p95_ms']:+.4f} |")
        failures = sum(r["path"] == "model" and r["review_reason"] is not None for r in rows)
        if failures:
            lines += ["", f"**Check model failures before interpreting this run.** "
                      f"{failures} model attempts required manual review. See review_reasons in summary.json."]
    return "\n".join(lines) + "\n"


def write_report(path):
    raw = json.loads(path.read_text(encoding="utf8"))
    summary = analyze(raw)
    output = render(summary, raw["rows"])
    path.with_name("summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    path.with_name("report.md").write_text(output, encoding="utf8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(write_report(parser.parse_args().run))
