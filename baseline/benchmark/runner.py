"""Offline by default. CLI entry point for a complete paired run."""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from .cases import development, heldout, validate
from .policies import ModelAdapter, examine, gate, policy
from .selection import sweep
from .report import write_report

MODEL = "gpt-4o-mini"
FROZEN = {
    "cases.py": "667ce8849b3f3ae9a74ee2e137c833f9d68da9dd9b0fe2bd0974487bef056263",
    "../inference.py": "f0ddbb0b8f7f983f25682f00e2adb38b2c58992f5114b5614404356be11c3701",
    "../../models.py": "c5b7c4f95acf5a308718a5d198587ed0c6e67aee850eff47a2a1b45504f47fa4",
    "../../tasks/task_definitions.py": "cf0c93d98965b2a13873c50b7f95b1829b9f4c1508878a3aad91b12a7e6c0013",
    "../../data/tickets.py": "cfa203763dc47ac8347734d35c1d18e34ca96bb618e6b545f3eaf508cc788daa",
    "policies.py": "de599d74cb1da70d90b69c88813ed4e53b24370b5b6e80c8e8a6adfa139c3434",
    "selection.py": "761d9a7f0b45e120d80d6ca91ae8e0090f227a8ed974604fb097255a395dd1b1",
    "holdout.py": "20df58d0c58696da99f27b1e6baf3321fcabde80f23491ebb2dc5c5a41a59c0a",
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=lambda x: x.model_dump(mode='json')).encode()).hexdigest()


def prepare():
    root = Path(__file__).resolve().parent
    for file, expected in FROZEN.items():
        if hashlib.sha256((root / file).read_text(encoding="utf8").encode()).hexdigest() != expected:
            raise ValueError(f"{file} changed. Version a new experiment before reuse.")
    threshold, candidates = sweep()
    dev, test = development(), heldout()
    validate(dev, test)
    if threshold != 2:
        raise ValueError("Development selection differs from pilot v1")
    plan = {c.ticket.ticket_id: gate(examine(c.ticket), threshold) for c in test}
    metadata = dict(
        protocol="triage-v1", threshold=threshold, dev_sweep=candidates,
        files=FROZEN, dev_sha256=digest([asdict(c) for c in dev]),
        holdout_sha256=digest([asdict(c) for c in test]),
        hybrid_calls_per_pass=sum(x is not None for x in plan.values()),
        llm_calls_per_pass=len(test), python=platform.python_version(),
        platform=platform.platform(), pydantic=version("pydantic"),
    )
    return test, plan, metadata


def evaluate(cases, plan, threshold, repeats, seed, model=None, clock=perf_counter_ns):
    """Rotate policy order within a ticket. No treatment sees another's result."""
    policies = {"rules": policy("rules", threshold)}
    if model is not None:
        policies.update({n: policy(n, threshold, model) for n in ("llm", "hybrid")})
    rows = []
    rng = random.Random(seed)
    for run in range(repeats):
        order = list(cases)
        rng.shuffle(order)
        for index, case in enumerate(order):
            ticket = case.ticket
            names = list(policies)
            shift = (index + run) % len(names)
            for name in names[shift:] + names[:shift]:
                public = ticket.model_copy(deep=True)
                before = model.calls if model else 0
                start = clock()
                outcome = policies[name](public)
                elapsed = clock() - start
                calls = model.calls - before if model else 0
                fallback = plan[ticket.ticket_id]
                if calls != int(name == "llm" or (name == "hybrid" and fallback is not None)):
                    raise RuntimeError("Call count diverged from schedule")
                rows.append(dict(
                    run=run + 1, ticket_id=ticket.ticket_id, family=case.family,
                    subject=ticket.subject, policy=name, elapsed_ns=elapsed, calls=calls,
                    path=outcome.path, reason=outcome.reason, strength=outcome.strength,
                    review_reason=outcome.review_reason, hybrid_fallback=fallback,
                    gold=dict(team=case.team, priority=case.priority, category=case.category,
                              decision=case.decision, required=case.required, urgent=case.urgent),
                    predicted=outcome.action.model_dump(mode="json", include={
                        "priority", "category", "assigned_team", "decision"}),
                ))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approve-live", action="store_true",
                        help="Permit actual, potentially billable model requests")
    parser.add_argument("--max-calls", type=int, default=0)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.max_calls < 0 or (args.max_calls and not args.approve_live):
        parser.error("Use positive repeats and only specify a budget with --approve-live")
    cases, plan, meta = prepare()
    total = (len(cases) + meta["hybrid_calls_per_pass"]) * args.repeats
    adapter = None
    meta.update(seed=args.seed, repeats=args.repeats, mode="offline", model=None)
    if args.approve_live:
        if total > args.max_calls:
            parser.error(f"Full run needs {total} calls, budget is {args.max_calls}")
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("OPENAI_API_KEY is required for live inference")
        from openai import OpenAI
        import httpx
        client = OpenAI(max_retries=0, timeout=45.0,
                        http_client=httpx.Client(follow_redirects=False, timeout=45.0))
        adapter = ModelAdapter(client, MODEL, args.max_calls)
        meta.update(mode="live", model=MODEL, endpoint_host=client.base_url.host,
                    sdk=version("openai"), temperature=0, max_tokens=500,
                    timeout_s=45, retries=0, max_calls=args.max_calls)
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        rows = evaluate(cases, plan, meta["threshold"], args.repeats, args.seed, adapter)
    finally:
        if adapter:
            adapter.client.close()
    raw = args.out / "run.json"
    raw.write_text(json.dumps(dict(metadata=meta, rows=rows), indent=2), encoding="utf8")
    print(write_report(raw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
