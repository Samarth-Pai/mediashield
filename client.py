"""MediaShield OpenEnv client."""

from typing import Any, Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import MediaShieldAction, MediaShieldObservation, MediaShieldState
except ImportError:
    from models import MediaShieldAction, MediaShieldObservation, MediaShieldState


class MediaShieldEnv(EnvClient[MediaShieldAction, MediaShieldObservation, MediaShieldState]):
    """Client for interacting with MediaShield over HTTP/WebSocket."""

    def _step_payload(self, action: MediaShieldAction) -> Dict[str, Any]:
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[MediaShieldObservation]:
        obs_data = payload.get("observation", {})
        observation = MediaShieldObservation(**obs_data)
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> MediaShieldState:
        return MediaShieldState(**payload)
