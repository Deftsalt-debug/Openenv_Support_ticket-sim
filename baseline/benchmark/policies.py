"""Three stateless policies, sharing one resolution check and one model adapter."""
from dataclasses import dataclass
import re
from typing import Callable

from baseline import inference
from data.tickets import ROUTING_TABLE
from models import (Category, Priority, ReviewDecision, TicketData, TriageAction,
                    TriageObservation)
from tasks.task_definitions import TASK_3


# Each distinct match contributes one vote. A subject match adds one vote.
CUES = {
    Category.SECURITY: r"security|unauthorized|breach|compromised|privacy|hipaa|soc 2|encrypted|data leak|exposed",
    Category.BILLING: r"billing|charg(?:e|ed|es)|refund|invoice|pricing|price|payout|tax|receipt|subscription",
    Category.ACCOUNT: r"account|locked out|mfa|password|permissions?|admin|seats|owner|ownership",
    Category.TECHNICAL: r"outage|500|down|unavailable|production|timeout|slow(?:ly|er)?|latency|offline",
    Category.BUG_REPORT: r"bug|broken|crash(?:ed|es)?|error|incorrect|fails?|failing|webhooks?|checkout",
    Category.FEATURE_REQUEST: r"feature request|suggestion|please add|could you add|wish|would love|dark mode",
    Category.ONBOARDING: r"getting started|set up|setup|onboarding|quickstart|sso|walk me through|tutorial",
    Category.GENERAL: r"documentation|typo|general question|business hours|contact details|languages",
}
PATTERNS = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in CUES.items()}
CRITICAL = re.compile(r"\b(?:breach|unauthorized|compromised|data loss|data leak|"
                      r"production (?:environment is )?down|all (?:customers|users)|outage)\b", re.I)
HIGH = re.compile(r"\b(?:locked out|urgent|asap|broken|blocked|cannot access|charged twice)\b", re.I)
INTERVENTION = re.compile(r"\b(?:legal action|lawsuit|compensation|unresolved|"
                          r"blocking all sales|losing revenue)\b", re.I)


@dataclass(frozen=True)
class Evidence:
    action: TriageAction
    strength: int
    reason: str


def examine(t: TicketData) -> Evidence:
    if not t.subject.strip() or not t.body.strip():
        return Evidence(TriageAction(), 0, "missing_input")
    text = (t.subject + "\n" + t.body).casefold()
    scores = {}
    for category, pattern in PATTERNS.items():
        hits = set(pattern.findall(text))
        if hits:
            scores[category] = len(hits) + int(bool(pattern.search(t.subject)))
    if not scores:
        return Evidence(TriageAction(), 0, "no_cue")
    ranking = sorted(scores, key=scores.get, reverse=True)
    category = ranking[0]
    margin = scores[category] - (scores[ranking[1]] if len(ranking) > 1 else 0)
    if not margin:
        return Evidence(TriageAction(), 0, "tie")
    critical = bool(CRITICAL.search(text))
    escalate = critical or bool(INTERVENTION.search(text))
    if critical:
        priority = Priority.P0_CRITICAL
    elif escalate or HIGH.search(text):
        priority = Priority.P1_HIGH
    elif category in (Category.GENERAL, Category.FEATURE_REQUEST, Category.BILLING):
        priority = Priority.P3_LOW
    else:
        priority = Priority.P2_MEDIUM
    action = TriageAction(priority=priority, category=category, assigned_team=ROUTING_TABLE[category],
                          decision=ReviewDecision.ESCALATE if escalate else ReviewDecision.RESPOND)
    return Evidence(action, margin, "conflict" if len(scores) > 1 else "single")


def gate(e: Evidence, threshold: int) -> str | None:
    if e.reason != "single":
        return e.reason
    if e.strength < threshold:
        return "weak"
    return None


def resolution_error(a: TriageAction) -> str | None:
    if None in (a.priority, a.category, a.assigned_team, a.decision):
        return "incomplete"
    if a.assigned_team != ROUTING_TABLE[a.category]:
        return "inconsistent_team"
    if a.priority == Priority.P0_CRITICAL and a.decision != ReviewDecision.ESCALATE:
        return "inconsistent_p0"
    return None


@dataclass(frozen=True)
class Outcome:
    action: TriageAction
    path: str
    reason: str
    strength: int | None
    review_reason: str | None

    @property
    def manual(self):
        return self.review_reason is not None


class ModelAdapter:
    """One Task 3 request per invocation. Set SDK retries to zero at construction."""
    def __init__(self, client, model: str, limit: int):
        self.client, self.model, self.limit = client, model, limit
        self.calls = 0
        self.system = inference.build_system_prompt(TASK_3.instructions)

    def __call__(self, t: TicketData):
        obs = TriageObservation(ticket=t, task_id="task_3", tickets_remaining=0)
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": inference.build_ticket_prompt(obs)}]
        if self.calls >= self.limit:
            raise RuntimeError("Model call limit reached")
        self.calls += 1
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.0, max_tokens=500)
        except Exception as exc:
            return TriageAction(), "request_" + type(exc).__name__
        try:
            raw = response.choices[0].message.content or ""
            parsed = inference.parse_llm_response(raw)
            if not isinstance(parsed, dict) or not parsed:
                return TriageAction(), "invalid_response"
            return inference.dict_to_action(parsed), None
        except (AttributeError, TypeError, ValueError, IndexError):
            return TriageAction(), "invalid_response"


Policy = Callable[[TicketData], Outcome]


def policy(name: str, threshold: int, model: ModelAdapter | None = None) -> Policy:
    if name not in {"rules", "hybrid", "llm"} or (name != "rules" and model is None):
        raise ValueError("Unknown policy or missing model")

    def decide(t: TicketData) -> Outcome:
        if name == "llm":
            reason, strength = "always", None
        else:
            e = examine(t)
            reason, strength = gate(e, threshold), e.strength
            if name == "rules" or reason is None:
                return Outcome(e.action, "rules", e.reason, strength, resolution_error(e.action))
        action, error = model(t)
        return Outcome(action, "model", reason, strength, error or resolution_error(action))

    return decide
