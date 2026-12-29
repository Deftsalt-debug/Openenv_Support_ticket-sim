# Copyright (c) 2026. Licensed under the BSD-style license.
# Support Triage Environment — Core Environment Logic

"""
Core environment implementing the OpenEnv interface:
  - reset(task_id, seed) → TriageObservation
  - step(action)         → TriageObservation
  - state()              → TriageState

The environment manages episode lifecycle, ticket queues, grading,
and reward computation. Each episode presents a sequence of tickets
for the agent to triage, with rewards computed per-step by the grader.
"""

from __future__ import annotations

import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any

from data.tickets import LabeledTicket, generate_ticket_pool
from models import (
    TriageAction,
    TriageObservation,
    TriageState,
)
from tasks.graders import compute_episode_score, grade_action
from tasks.task_definitions import TaskDefinition, get_task


class SupportTriageEnvironment:
    """
    OpenEnv-compatible environment for customer support ticket triage.

    Lifecycle:
      1. reset(task_id="task_1", seed=42) → first observation
      2. step(action) → next observation + reward + done
      3. Repeat step() until done=True
      4. state() → full episode state at any point

    The environment is stateful per-session. Each reset() starts a new
    episode with a fresh ticket queue.
    """

    # Create a separate environment per concurrent episode.
    CONCURRENCY_SAFE = False

    def __init__(self) -> None:
        """Initialize with empty state. Call reset() before step()."""
        self._clear()

    def _clear(self) -> None:
        self._episode_id: str = ""
        self._task: TaskDefinition | None = None
        self._ticket_queue: deque[LabeledTicket] = deque()
        self._step_count: int = 0
        self._step_rewards: list[float] = []
        self._action_history: list[dict[str, Any]] = []
        self._done: bool = True
        self._cumulative_reward: float = 0.0
        self._start_time: str = datetime.now(timezone.utc).isoformat()

    # ─────────────────────────────────────────────────────────────────────
    # reset() — Start a new episode
    # ─────────────────────────────────────────────────────────────────────

    def reset(
        self,
        task_id: str = "task_1",
        seed: int = 42,
        **kwargs: Any,
    ) -> TriageObservation:
        """
        Initialize a new episode.

        Args:
            task_id: Which task to run ("task_1", "task_2", "task_3").
            seed: Random seed for ticket generation (reproducibility).

        Returns:
            Initial observation with the first ticket and task instructions.
        """
        task = get_task(task_id)
        queue = generate_ticket_pool(
            task_id=task_id,
            seed=seed,
            num_tickets=task.num_tickets,
        )
        self._task = task
        self._episode_id = str(uuid.uuid4())
        self._ticket_queue = deque(queue)
        self._step_count = 0
        self._step_rewards = []
        self._action_history = []
        self._done = False
        self._cumulative_reward = 0.0
        self._start_time = datetime.now(timezone.utc).isoformat()

        # Return the first ticket
        first_ticket = self._ticket_queue[0].ticket

        return TriageObservation(
            done=False,
            reward=None,  # No reward on reset
            metadata={
                "episode_id": self._episode_id,
                "task_id": task_id,
                "task_title": self._task.title,
                "difficulty": self._task.difficulty.value,
                "total_tickets": len(self._ticket_queue),
                "seed": seed,
            },
            ticket=first_ticket.model_copy(),
            task_id=task_id,
            task_instructions=self._task.instructions,
            tickets_remaining=len(self._ticket_queue) - 1,
            step_feedback=None,
            cumulative_reward=0.0,
        )

    # ─────────────────────────────────────────────────────────────────────
    # step() — Process agent action and advance
    # ─────────────────────────────────────────────────────────────────────

    def step(self, action: TriageAction) -> TriageObservation:
        """
        Execute an agent action on the current ticket.

        Args:
            action: The agent's triage action (TriageAction).

        Returns:
            Observation with reward, feedback, and next ticket (or done).

        Raises:
            RuntimeError: If called before reset() or after episode is done.
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")
        if self._task is None:
            raise RuntimeError("No task loaded. Call reset() first.")

        # Get current ticket and its ground truth
        current_labeled = self._ticket_queue[0]
        ground_truth = current_labeled.ground_truth
        customer_name = current_labeled.ticket.customer_name

        # Grade the action
        grade_result = grade_action(
            action=action,
            ground_truth=ground_truth,
            task_id=self._task.task_id,
            customer_name=customer_name,
        )

        # Update state
        step_reward = grade_result.total_score
        self._step_rewards.append(step_reward)
        self._cumulative_reward += step_reward
        self._step_count += 1
        # Retain the grading record, but release the ticket and labels after this step.
        self._ticket_queue.popleft()

        # Log the action
        self._action_history.append(
            {
                "step": self._step_count,
                "ticket_id": current_labeled.ticket.ticket_id,
                "action": action.model_dump(exclude_none=True),
                "reward": step_reward,
                "field_scores": grade_result.field_scores.copy(),
                "feedback": grade_result.feedback,
                "penalties": grade_result.penalties.copy(),
            }
        )

        # Check if episode is done
        self._done = not self._ticket_queue

        # Build next observation
        if self._done:
            episode_score = compute_episode_score(self._step_rewards)
            return TriageObservation(
                done=True,
                reward=step_reward,
                metadata={
                    "episode_id": self._episode_id,
                    "task_id": self._task.task_id,
                    "episode_score": episode_score,
                    "step_count": self._step_count,
                    "total_tickets": self._step_count,
                    "field_scores": grade_result.field_scores,
                    "grade_feedback": grade_result.feedback,
                    "penalties": grade_result.penalties,
                },
                ticket=None,
                task_id=self._task.task_id,
                task_instructions="",
                tickets_remaining=0,
                step_feedback=(
                    f"Step {self._step_count}: {grade_result.feedback}\n"
                    f"Episode complete! Final score: {episode_score:.2%}"
                ),
                cumulative_reward=self._cumulative_reward,
            )
        else:
            next_ticket = self._ticket_queue[0].ticket
            return TriageObservation(
                done=False,
                reward=step_reward,
                metadata={
                    "episode_id": self._episode_id,
                    "task_id": self._task.task_id,
                    "step": self._step_count,
                    "field_scores": grade_result.field_scores,
                    "grade_feedback": grade_result.feedback,
                    "penalties": grade_result.penalties,
                },
                ticket=next_ticket.model_copy(),
                task_id=self._task.task_id,
                task_instructions=self._task.instructions,
                tickets_remaining=len(self._ticket_queue) - 1,
                step_feedback=(f"Step {self._step_count}: {grade_result.feedback}"),
                cumulative_reward=self._cumulative_reward,
            )

    # ─────────────────────────────────────────────────────────────────────
    # state() — Introspect current episode state
    # ─────────────────────────────────────────────────────────────────────

    @property
    def state(self) -> TriageState:
        """
        Return the current episode state.

        Provides full visibility into the episode for debugging,
        logging, and RL training infrastructure.
        """
        total = self._step_count + len(self._ticket_queue)
        # These three containers hold only scalar values. Give callers independent
        # snapshots without recursively walking every action and score at each poll.
        history = [
            {
                **entry,
                "action": entry["action"].copy(),
                "field_scores": entry["field_scores"].copy(),
                "penalties": entry["penalties"].copy(),
            }
            for entry in self._action_history
        ]
        return TriageState(
            episode_id=self._episode_id or "no-episode",
            task_id=self._task.task_id if self._task else "none",
            step_count=self._step_count,
            total_tickets=total,
            tickets_completed=self._step_count,
            cumulative_reward=round(self._cumulative_reward, 4),
            max_possible_reward=float(total),
            done=self._done,
            action_history=history,
            start_time=self._start_time,
            elapsed_steps=self._step_count,
        )

    # ─────────────────────────────────────────────────────────────────────
    # Metadata — for OpenEnv spec
    # ─────────────────────────────────────────────────────────────────────

    def get_metadata(self) -> dict[str, Any]:
        """Return environment metadata for the OpenEnv spec."""
        return {
            "name": "support_triage_env",
            "version": "1.0.0",
            "description": (
                "Customer support ticket triage environment. "
                "Agents classify, route, and respond to support tickets."
            ),
            "tasks": ["task_1", "task_2", "task_3"],
            "action_type": "TriageAction",
            "observation_type": "TriageObservation",
            "state_type": "TriageState",
        }

    def close(self) -> None:
        """Release the queue and history. Another reset is safe."""
        self._clear()
