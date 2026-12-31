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
    pool = generate_ticket_pool("task_1", num_tickets=10)
    first, repeat = [t for t in pool if t.ticket.subject == pool[0].ticket.subject]
    first.ground_truth.explanation = "changed"
    first.ground_truth.required_response_elements.append("changed")
    fresh = generate_ticket_pool("task_1", num_tickets=10)[0]
    for other in (repeat, fresh):
        assert other.ground_truth.explanation != "changed"
        assert "changed" not in other.ground_truth.required_response_elements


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
    env.reset("task_3")
    obs = env.step(TriageAction(draft_response="Hello"))
    before = env.state.model_dump()
    obs.metadata["field_scores"].clear()
    obs.metadata["penalties"].append("changed")
    snapshot = env.state.action_history[0]
    snapshot["action"].clear()
    snapshot["field_scores"]["priority"] = 99
    snapshot["penalties"].clear()
    snapshot["reward"] = -1
    assert env.state.model_dump() == before
    env.close()
    assert env.state.action_history == []


@pytest.mark.parametrize("task_id", ["task_1", "task_2", "task_3"])
def test_graded_tickets_leave_the_queue_but_stay_in_history(task_id: str) -> None:
    env = SupportTriageEnvironment()
    queue = generate_ticket_pool(task_id)
    total = len(queue)
    obs = env.reset(task_id)
    for completed, entry in enumerate(queue, start=1):
        assert obs.ticket == entry.ticket
        assert obs.tickets_remaining == total - completed
        obs = env.step(TriageAction(priority=entry.ground_truth.priority))
        state = env.state
        assert len(env._ticket_queue) == total - completed
        assert state.total_tickets == state.max_possible_reward == total
        assert state.tickets_completed == state.step_count == completed
        assert state.action_history[-1]["ticket_id"] == entry.ticket.ticket_id
        assert state.done == obs.done == (completed == total)
    assert obs.metadata["total_tickets"] == total
    assert len(env.state.action_history) == total
    env.reset(task_id)
    assert env.state.tickets_completed == 0
    assert env.state.action_history == []
