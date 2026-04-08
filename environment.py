"""MediaShield: Deepfake Triage RL Environment.

A realistic OpenEnv-compliant environment for training agents in media authenticity triage.

OpenEnv Spec: https://github.com/meta-pytorch/OpenEnv
- reset() -> State: Initialize new episode with random media case
- state() -> State: Get current state
- step(action: str) -> StepResponse: Execute action and receive reward

The environment generates synthetic media authentication tasks with varying difficulty
(easy/medium/hard) and provides structured rewards for correct triage decisions.
"""

import random
import uuid
from typing import Dict, Any, Tuple, Optional
from models import (
    MediaCase, Action, MediaType, TrueLabel, MediaClues, 
    State, StepResponse
)


class MediaShieldEnvironment:
    """Base environment implementing core OpenEnv semantics.
    
    This class manages:
    - Episode state (current case, step count, reward)
    - Case generation with difficulty-aware clue generation
    - Reward calculation based on action correctness
    - Episode termination logic
    
    Attributes:
        current_case: MediaCase currently being evaluated
        current_step: Number of actions taken in current episode
        max_steps: Maximum actions per episode (default: 3)
        episode_reward: Cumulative reward for current episode
        task_completed: Whether episode has ended
        current_task: Difficulty level (easy/medium/hard)
    """
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize the environment."""
        if seed is not None:
            random.seed(seed)
        
        self.current_case: Optional[MediaCase] = None
        self.current_step = 0
        self.max_steps = 3
        self.episode_reward = 0.0
        self.episode_history = []
        self.task_completed = False
        self.current_task = "easy"  # Will cycle through difficulties
        self.episode_count = 0
        
    def reset(self) -> State:
        """Reset the environment and generate a new case."""
        self.episode_count += 1
        # Cycle through difficulty levels before generating the case so the
        # case label and the environment task stay aligned.
        difficulties = ["easy", "medium", "hard"]
        self.current_task = difficulties[(self.episode_count - 1) % 3]

        self.current_case = self._generate_case()
        self.current_step = 0
        self.episode_reward = 0.0
        self.episode_history = []
        self.task_completed = False
        
        return State(
            current_case=self.current_case.to_dict(),
            current_step=self.current_step,
            max_steps=self.max_steps,
            episode_reward=self.episode_reward,
            task_completed=self.task_completed,
        )
    
    def state(self) -> State:
        """Get current environment state."""
        if self.current_case is None:
            self.reset()
        
        return State(
            current_case=self.current_case.to_dict(),
            current_step=self.current_step,
            max_steps=self.max_steps,
            episode_reward=self.episode_reward,
            task_completed=self.task_completed,
        )

    def demo_case(self) -> Dict[str, Any]:
        """Return a compact snapshot for demos and logging."""
        if self.current_case is None:
            self.reset()
        return {
            "case_id": self.current_case.case_id,
            "media_type": self.current_case.media_type,
            "difficulty": self.current_case.task_difficulty,
            "description": self.current_case.description,
            "clues": self.current_case.clues,
        }
    
    def step(self, action: str) -> StepResponse:
        """Execute an action and transition to next state."""
        if self.current_case is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        if self.current_step >= self.max_steps:
            return StepResponse(
                state=self.state().to_dict(),
                reward=0.0,
                done=True,
                info={"error": "Episode already complete"}
            )
        
        # Validate action
        try:
            action_enum = Action(action)
        except ValueError:
            return StepResponse(
                state=self.state().to_dict(),
                reward=-0.1,
                done=False,
                info={"error": f"Invalid action: {action}"}
            )
        
        # Calculate reward based on action and ground truth
        reward, decision_correct, info = self._evaluate_action(
            action_enum, self.current_case
        )
        
        self.episode_reward += reward
        self.current_step += 1
        
        # Episode ends after max_steps or when agent makes final decision
        done = (action_enum != Action.REQUEST_EVIDENCE) or (self.current_step >= self.max_steps)
        
        if done:
            self.task_completed = True
        
        self.episode_history.append({
            "step": self.current_step,
            "action": action,
            "reward": reward,
            "decision_correct": decision_correct,
        })
        
        return StepResponse(
            state=self.state().to_dict(),
            reward=reward,
            done=done,
            info=info
        )
    
    def _generate_case(self) -> MediaCase:
        """Generate a random media authenticity case."""
        difficulty = self.current_task
        case_id = f"case_{uuid.uuid4().hex[:8]}"
        media_type = random.choice(list(MediaType)).value
        true_label = random.choice(list(TrueLabel)).value
        
        # Generate clues based on difficulty and true label
        clues_obj = self._generate_clues(difficulty, true_label)
        
        # Generate description narrative
        description = self._generate_description(media_type, true_label, clues_obj)
        
        case = MediaCase(
            case_id=case_id,
            media_type=media_type,
            description=description,
            clues=clues_obj.to_dict(),
            task_difficulty=difficulty,
            true_label=true_label,
        )
        
        return case
    
    def _generate_clues(self, difficulty: str, true_label: str) -> MediaClues:
        """Generate clues based on difficulty level and true label."""
        if difficulty == "easy":
            if true_label == TrueLabel.AUTHENTIC.value:
                return MediaClues(
                    source_reliability=random.uniform(0.8, 1.0),
                    upload_pattern_anomaly=random.uniform(0.0, 0.2),
                    metadata_inconsistency=random.uniform(0.0, 0.1),
                    artifact_indicators=random.uniform(0.0, 0.1),
                )
            else:
                return MediaClues(
                    source_reliability=random.uniform(0.2, 0.5),
                    upload_pattern_anomaly=random.uniform(0.7, 1.0),
                    metadata_inconsistency=random.uniform(0.6, 1.0),
                    artifact_indicators=random.uniform(0.7, 1.0),
                )
        
        elif difficulty == "medium":
            if true_label == TrueLabel.AUTHENTIC.value:
                return MediaClues(
                    source_reliability=random.uniform(0.6, 0.85),
                    upload_pattern_anomaly=random.uniform(0.1, 0.4),
                    metadata_inconsistency=random.uniform(0.0, 0.2),
                    artifact_indicators=random.uniform(0.0, 0.2),
                )
            else:
                return MediaClues(
                    source_reliability=random.uniform(0.3, 0.6),
                    upload_pattern_anomaly=random.uniform(0.5, 0.8),
                    metadata_inconsistency=random.uniform(0.4, 0.7),
                    artifact_indicators=random.uniform(0.5, 0.8),
                )
        
        else:  # hard
            if true_label == TrueLabel.AUTHENTIC.value:
                return MediaClues(
                    source_reliability=random.uniform(0.5, 0.75),
                    upload_pattern_anomaly=random.uniform(0.2, 0.5),
                    metadata_inconsistency=random.uniform(0.1, 0.3),
                    artifact_indicators=random.uniform(0.1, 0.3),
                )
            elif true_label == TrueLabel.BENIGN_EDITED.value:
                # Close to authentic
                return MediaClues(
                    source_reliability=random.uniform(0.6, 0.8),
                    upload_pattern_anomaly=random.uniform(0.3, 0.5),
                    metadata_inconsistency=random.uniform(0.2, 0.4),
                    artifact_indicators=random.uniform(0.2, 0.4),
                )
            else:
                return MediaClues(
                    source_reliability=random.uniform(0.2, 0.5),
                    upload_pattern_anomaly=random.uniform(0.4, 0.7),
                    metadata_inconsistency=random.uniform(0.3, 0.6),
                    artifact_indicators=random.uniform(0.4, 0.7),
                )
    
    def _generate_description(self, media_type: str, true_label: str, clues: MediaClues) -> str:
        """Generate a narrative description of the media case."""
        descriptions = {
            "image": {
                "authentic": [
                    "Consistent lighting and shadow patterns across the image.",
                    "Natural color grading with proper white balance.",
                    "No visible compression artifacts or editing traces.",
                ],
                "manipulated": [
                    "Edges appear to have been composited; discontinuities visible.",
                    "Unusual lighting inconsistencies suggesting digital alteration.",
                    "Metadata timestamp conflicts with social media upload history.",
                ],
                "benign_edited": [
                    "Minor color correction and cropping applied.",
                    "Standard social media filters applied.",
                    "Legitimate editing for clarity enhancement.",
                ],
            },
            "video": {
                "authentic": [
                    "Consistent frame rates and codec throughout.",
                    "Natural facial movements and expressions.",
                    "Audio-video synchronization is perfect.",
                ],
                "manipulated": [
                    "Facial movements appear unnatural or jerky.",
                    "Audio-video sync issues detected.",
                    "Temporal artifacts suggesting video synthesis.",
                ],
                "benign_edited": [
                    "Standard video compression applied.",
                    "Legal editing for privacy or clarity.",
                    "Watermark or logo overlay present.",
                ],
            },
            "audio": {
                "authentic": [
                    "Natural voice characteristics with consistent timbre.",
                    "Ambient background noise is realistic.",
                    "No temporal discontinuities.",
                ],
                "manipulated": [
                    "Voice has synthetic properties or unnatural vocals.",
                    "Background noise appears artificially generated.",
                    "Temporal glitches or unnatural transitions.",
                ],
                "benign_edited": [
                    "Standard audio compression applied.",
                    "Noise reduction for clarity.",
                    "Volume normalization performed.",
                ],
            },
            "text": {
                "authentic": [
                    "Consistent writing style throughout.",
                    "Metadata aligns with author history.",
                    "No signs of content manipulation.",
                ],
                "manipulated": [
                    "Abrupt changes in writing style or tone.",
                    "Metadata conflicts with publishing history.",
                    "Evidence of copy-paste or splicing.",
                ],
                "benign_edited": [
                    "Minor grammatical corrections applied.",
                    "Standard formatting updates.",
                    "Attribution clearly marked.",
                ],
            },
        }
        
        media_descriptions = descriptions.get(media_type, descriptions["image"])
        label_descriptions = media_descriptions.get(true_label, media_descriptions["authentic"])
        
        return random.choice(label_descriptions)
    
    def _evaluate_action(self, action: Action, case: MediaCase) -> Tuple[float, bool, Dict[str, Any]]:
        """Evaluate the agent's action and compute reward."""
        true_label = case.true_label
        clues = case.clues
        difficulty = case.task_difficulty
        
        reward = 0.0
        decision_correct = False
        info = {"true_label": true_label}
        
        if action == Action.AUTHENTICATE:
            if true_label == TrueLabel.AUTHENTIC.value:
                reward = 1.0
                decision_correct = True
                info["result"] = "Correct: Media is authentic"
            elif true_label == TrueLabel.BENIGN_EDITED.value:
                reward = 0.7  # Partial credit - not manipulated, just edited
                decision_correct = True
                info["result"] = "Partial: Media was benignly edited, authenticating acceptable"
            else:
                reward = -0.5  # Wrong decision
                decision_correct = False
                info["result"] = "Failed: Media is actually manipulated"
        
        elif action == Action.FLAG_MANIPULATED:
            if true_label == TrueLabel.MANIPULATED.value:
                reward = 1.0
                decision_correct = True
                info["result"] = "Correct: Media is manipulated"
            elif true_label == TrueLabel.BENIGN_EDITED.value:
                reward = -0.3  # False positive
                decision_correct = False
                info["result"] = "False alarm: Media was only benignly edited"
            else:
                reward = -0.5  # Wrong decision
                decision_correct = False
                info["result"] = "Failed: Media is actually authentic"
        
        elif action == Action.ESCALATE:
            # Escalation is good for high-confidence uncertain cases
            uncertainty = sum(clues.values()) / len(clues)
            if 0.3 < uncertainty < 0.7:  # Genuinely uncertain
                reward = 0.8
                decision_correct = True
                info["result"] = "Correct: Escalated uncertain case with high confidence"
            else:
                reward = -0.2  # Unnecessary escalation
                decision_correct = False
                info["result"] = "Suboptimal: Case did not warrant escalation"
        
        elif action == Action.REQUEST_EVIDENCE:
            # Requesting evidence is reasonable on hard difficulty
            if difficulty == "hard":
                reward = 0.4
                info["result"] = "Acceptable: Requested more evidence on hard case"
            else:
                reward = -0.1
                info["result"] = "Suboptimal: Evidence already clear"
        
        return reward, decision_correct, info
    
    def get_grader(self, task_difficulty: str) -> Dict[str, Any]:
        """Grader for a specific task difficulty."""
        return {
            "difficulty": task_difficulty,
            "episode_reward": self.episode_reward,
            "steps_taken": self.current_step,
            "task_completed": self.task_completed,
            "success": self.task_completed and self.episode_reward > 0.5,
        }


# Grader functions per OpenEnv spec
def grade_easy_task(env: MediaShieldEnvironment, num_episodes: int = 5) -> float:
    """Evaluate agent on easy tasks."""
    total_score = 0.0
    for _ in range(num_episodes):
        env.reset()
        while True:
            state = env.state()
            if state.task_completed:
                break
            # Dummy agent: pick random action
            action = random.choice([a.value for a in Action])
            response = env.step(action)
            if response.done:
                break
        total_score += max(0.0, env.episode_reward)
    return min(1.0, total_score / num_episodes)


def grade_medium_task(env: MediaShieldEnvironment, num_episodes: int = 5) -> float:
    """Evaluate agent on medium tasks."""
    total_score = 0.0
    for _ in range(num_episodes):
        env.reset()
        while True:
            state = env.state()
            if state.task_completed:
                break
            action = random.choice([a.value for a in Action])
            response = env.step(action)
            if response.done:
                break
        total_score += max(0.0, env.episode_reward)
    return min(1.0, total_score / num_episodes)


def grade_hard_task(env: MediaShieldEnvironment, num_episodes: int = 5) -> float:
    """Evaluate agent on hard tasks."""
    total_score = 0.0
    for _ in range(num_episodes):
        env.reset()
        while True:
            state = env.state()
            if state.task_completed:
                break
            action = random.choice([a.value for a in Action])
            response = env.step(action)
            if response.done:
                break
        total_score += max(0.0, env.episode_reward)
    return min(1.0, total_score / num_episodes)
