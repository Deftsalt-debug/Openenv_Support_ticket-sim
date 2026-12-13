"""Scorer-side data. The only object passed into a policy is a TicketData copy."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import hashlib
import re

from data.tickets import ROUTING_TABLE, _TICKET_TEMPLATES, generate_ticket_pool
from models import Category, Priority, ReviewDecision, Team, TicketData

DEV = (
    "api-500", "key-compromise", "checkout-failure", "duplicate-charge",
    "mfa-lockout", "dashboard-speed", "sso-setup", "dark-mode", "docs-typo",
    "annual-pricing", "webhook-delivery", "seat-expansion", "api-regression",
    "health-compliance", "first-api-key",
)
HELD = (
    "tenant-crossover", "retention-purge", "worker-stall", "payout-hold",
    "termination-dispute", "ledger-corruption", "role-restoration", "tax-receipt",
    "ownership-transfer", "calendar-view", "first-import", "language-support",
    "csv-encoding", "training-invite", "sandbox-delay", "audit-retention",
)


@dataclass(frozen=True)
class Case:
    family: str
    ticket: TicketData
    priority: Priority
    category: Category
    team: Team
    decision: ReviewDecision
    required: bool
    rationale: str

    @property
    def urgent(self):
        return self.priority in (Priority.P0_CRITICAL, Priority.P1_HIGH)


def development():
    # generate_ticket_pool shuffles a fixed list. Request every template once.
    if len(DEV) != len(_TICKET_TEMPLATES):
        raise ValueError("Re-audit development families after a template change")
    families = {t["subject"]: key for t, key in zip(_TICKET_TEMPLATES, DEV)}
    result = []
    for item in generate_ticket_pool("task_3", seed=42, num_tickets=len(DEV)):
        g = item.ground_truth
        result.append(Case(families[item.ticket.subject], item.ticket, g.priority,
                           g.category, g.assigned_team, g.decision,
                           g.escalation_required, g.explanation))
    return result


def heldout():
    from .holdout import SCENARIOS

    if set(SCENARIOS) != set(HELD):
        raise ValueError("Unexpected holdout manifest")
    cases = []
    for key, (priority, category, team, decision, why, variants) in SCENARIOS.items():
        if len(variants) != 2:
            raise ValueError(key)
        for subject, body in variants:
            digest = hashlib.sha256((subject + "\n" + body).encode()).hexdigest()
            ticket = TicketData(ticket_id="TKT-" + digest[:12].upper(), subject=subject,
                                body=body, customer_name="Avery", customer_tier="pro",
                                timestamp="2026-11-01T12:00:00Z", channel="email",
                                previous_tickets=1, account_age_days=180)
            cases.append(Case(key, ticket, Priority(priority), Category(category),
                              Team(team), ReviewDecision(decision), decision == "ESCALATE", why))
    return cases


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def validate(dev, test):
    if {x.family for x in dev} & {x.family for x in test}:
        raise ValueError("Shared family")
    ids, seen = set(), set()
    for c in [*dev, *test]:
        t = c.ticket
        body = normalize(t.body)
        if t.ticket_id in ids or body in seen:
            raise ValueError("Duplicate ID or body")
        ids.add(t.ticket_id)
        seen.add(body)
        if c.team != ROUTING_TABLE[c.category] or c.required != (c.decision == ReviewDecision.ESCALATE):
            raise ValueError(f"Inconsistent gold for {c.family}")
    for a in dev:
        for b in test:
            x, y = normalize(a.ticket.body), normalize(b.ticket.body)
            if (normalize(a.ticket.subject) == normalize(b.ticket.subject)
                    or min(len(x), len(y)) >= 40 and (x in y or y in x)
                    or SequenceMatcher(None, x, y, autojunk=False).ratio() >= 0.78):
                raise ValueError(f"Possible leakage: {a.family}, {b.family}")
