"""OpenEnv-compatible wrapper around the MediaShield simulation."""

from __future__ import annotations

from typing import Any, Dict
from uuid import uuid4

from environment import MediaShieldEnvironment as CoreMediaShieldEnvironment
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State
from models import (
    MediaShieldAction,
    MediaShieldObservation,
)


class MediaShieldEnvironment(Environment):
    """OpenEnv-facing wrapper for the MediaShield triage simulation."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self._core = CoreMediaShieldEnvironment()
        self._state = State(episode_id=str(uuid4()), step_count=0)

    def reset(self) -> MediaShieldObservation:
        base_state = self._core.reset()
        self._state = State(
            episode_id=f"case-{base_state.current_case['case_id']}",
            step_count=base_state.current_step,
        )
        return self._make_observation(reward=0.0, done=False, info={"reset": True})

    def step(self, action: MediaShieldAction | str) -> MediaShieldObservation:
        action_value = action.action if isinstance(action, MediaShieldAction) else str(action)
        try:
            response = self._core.step(action_value)
        except RuntimeError as exc:
            if "Call reset() first" not in str(exc):
                raise
            self._core.reset()
            self._state = State(episode_id=str(uuid4()), step_count=0)
            response = self._core.step(action_value)
        self._state.step_count = int(response.state.get("current_step", self._state.step_count))
        return self._make_observation(
            reward=float(response.reward),
            done=bool(response.done),
            info=response.info,
        )

    @property
    def state(self) -> State:
        return self._state

    def _make_observation(
        self,
        reward: float,
        done: bool,
        info: Dict[str, Any],
    ) -> MediaShieldObservation:
        current = self._core.state()
        current_case = current.current_case
        return MediaShieldObservation(
            current_case=current_case,
            current_step=current.current_step,
            max_steps=current.max_steps,
            episode_reward=current.episode_reward,
            task_completed=current.task_completed,
            done=done,
            reward=reward,
            info=info,
        )