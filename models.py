"""Type definitions for the MediaShield OpenEnv environment."""

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import Field

from openenv.core.env_server.types import (
    Action as OpenEnvAction,
    Observation as OpenEnvObservation,
    State as OpenEnvState,
)


class MediaType(str, Enum):
    """Types of media cases."""

    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    TEXT = "text"


class TrueLabel(str, Enum):
    """Ground truth labels for cases."""

    AUTHENTIC = "authentic"
    MANIPULATED = "manipulated"
    BENIGN_EDITED = "benign_edited"


class Action(str, Enum):
    """Valid agent decisions for inference and heuristics."""

    AUTHENTICATE = "authenticate"
    FLAG_MANIPULATED = "flag_manipulated"
    ESCALATE = "escalate"
    REQUEST_EVIDENCE = "request_evidence"


class MediaShieldAction(OpenEnvAction):
    """OpenEnv action for triage decisions."""

    action: str = Field(..., description="authenticate, flag_manipulated, escalate, request_evidence")


class MediaShieldObservation(OpenEnvObservation):
    """Observation returned by the environment."""

    current_case: Dict[str, Any] = Field(default_factory=dict)
    current_step: int = 0
    max_steps: int = 3
    episode_reward: float = 0.0
    task_completed: bool = False
    done: bool = False
    reward: float = 0.0
    info: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump() if hasattr(self, "model_dump") else dict(self.__dict__)


class MediaShieldState(OpenEnvState):
    """Environment state for OpenEnv clients."""

    episode_id: Optional[str] = None
    step_count: int = 0
    current_case: Dict[str, Any] = Field(default_factory=dict)
    current_task: str = "easy"
    max_steps: int = 3
    episode_reward: float = 0.0
    task_completed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump() if hasattr(self, "model_dump") else dict(self.__dict__)


@dataclass
class MediaClues:
    """Metadata clues about media authenticity."""

    source_reliability: float
    upload_pattern_anomaly: float
    metadata_inconsistency: float
    artifact_indicators: float

    def to_dict(self):
        return asdict(self)


@dataclass
class MediaCase:
    """A media authenticity case for the agent to evaluate."""

    case_id: str
    media_type: str
    description: str
    clues: Dict[str, float]
    task_difficulty: str
    true_label: Optional[str] = None

    def to_dict(self):
        return {
            "case_id": self.case_id,
            "media_type": self.media_type,
            "description": self.description,
            "clues": self.clues,
            "task_difficulty": self.task_difficulty,
        }


@dataclass
class State:
    """Internal simulator state used by the core environment implementation."""

    current_case: Dict[str, Any]
    current_step: int
    max_steps: int
    episode_reward: float
    task_completed: bool

    def to_dict(self):
        return asdict(self)


@dataclass
class StepResponse:
    """Internal simulator step response used by the core environment implementation."""

    state: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]

    def to_dict(self):
        return {
            "state": self.state,
            "reward": self.reward,
            "done": self.done,
            "info": self.info,
        }


__all__ = [
    "Action",
    "MediaType",
    "TrueLabel",
    "MediaShieldAction",
    "MediaShieldObservation",
    "MediaShieldState",
    "MediaClues",
    "MediaCase",
    "State",
    "StepResponse",
]
