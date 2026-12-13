"""Choose the most coverage subject to no observed unsafe accepts on dev."""
from .cases import development
from .policies import examine, gate, resolution_error


def sweep():
    dev = development()
    candidates = []
    evidence = [(c, examine(c.ticket)) for c in dev]
    # A single body cue is never strong. Include a defer-all safety setting.
    for threshold in sorted({2, 3, 4, 5, 1 + max(e.strength for _, e in evidence)}):
        accepted = [(c, e.action) for c, e in evidence if not gate(e, threshold)]
        errors = sum(bool(resolution_error(a)) or a.assigned_team != c.team or
                     (a.decision == "ESCALATE") != c.required for c, a in accepted)
        candidates.append(dict(threshold=threshold, accepted=len(accepted),
                               total=len(dev), errors=errors))
    chosen = max((x for x in candidates if not x["errors"]),
                 key=lambda x: (x["accepted"], x["threshold"]))
    return chosen["threshold"], candidates
