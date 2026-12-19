import pytest

from data.tickets import generate_ticket_pool
from models import TriageAction
from server.support_triage_environment import SupportTriageEnvironment
from tasks.graders import grade_action


def test_hard_queue_samples_every_scenario_without_replacement() -> None:
    seen = set()
    for seed in range(100):
        pool = generate_ticket_pool("task_3", seed)
        assert pool == generate_ticket_pool("task_3", seed)
        distinct = {entry.ticket.subject for entry in pool}
        assert len(distinct) == 10
        seen.update(distinct)
    assert len(seen) == 15


def test_labels_are_isolated() -> None:
    first = generate_ticket_pool("task_2")[0]
    first.ground_truth.required_response_elements.append("changed")
    assert (
        "changed" not in generate_ticket_pool("task_2")[0].ground_truth.required_response_elements
    )


@pytest.mark.parametrize("size", [0, -1])
def test_invalid_pool_size(size: int) -> None:
    with pytest.raises(ValueError):
        generate_ticket_pool("task_3", num_tickets=size)


def test_blank_draft_and_no_name() -> None:
    example = next(
        t for t in generate_ticket_pool("task_3") if not t.ground_truth.escalation_required
    )
    empty = grade_action(TriageAction(draft_response="   "), example.ground_truth, "task_3")
    assert empty.total_score == 0
    grade = grade_action(TriageAction(draft_response="Hello"), example.ground_truth, "task_3")
    assert grade.total_score > 0
    grade.field_weights.clear()
    assert grade_action(TriageAction(), example.ground_truth, "task_3").field_weights


def test_mutating_a_snapshot_does_not_change_history() -> None:
    env = SupportTriageEnvironment()
    env.reset()
    env.step(TriageAction())
    env.state.action_history[0]["field_scores"]["priority"] = 99
    assert env.state.action_history[0]["field_scores"]["priority"] == 0
    env.close()
    assert env.state.action_history == []
