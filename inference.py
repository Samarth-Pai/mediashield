"""
MediaShield Baseline Inference Script
Demonstrates agent evaluation on MediaShield environment with proper logging format.
"""

import os
import json
from datetime import date
from environment import MediaShieldEnvironment
from models import Action, State

try:
    from openai import OpenAI
except ImportError:
    # Keep stdout strictly structured for evaluator parsing.
    OpenAI = None


# Required runtime configuration variables.
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b:fastest")
HF_TOKEN = os.getenv("HF_TOKEN")
# Optional if using from_docker_image() style workflows.
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")


_SCORE_EPSILON = 1e-3

TASK_GRADER_CONFIG = {
    "easy": {
        "grader": "grade_easy_task",
        "start_step": "start_easy_task",
        "end_func": "end_easy_task",
    },
    "medium": {
        "grader": "grade_medium_task",
        "start_step": "start_medium_task",
        "end_func": "end_medium_task",
    },
    "hard": {
        "grader": "grade_hard_task",
        "start_step": "start_hard_task",
        "end_func": "end_hard_task",
    },
}


def _to_exclusive_unit_interval(score: float) -> float:
    """Clamp score to be strictly inside (0, 1)."""
    return max(_SCORE_EPSILON, min(1.0 - _SCORE_EPSILON, score))


class MediaShieldInferenceAgent:
    """Baseline agent for MediaShield environment using LLM."""
    
    def __init__(self):
        """Initialize the inference agent."""
        self.api_base_url = API_BASE_URL
        self.model_name = MODEL_NAME
        self.hf_token = HF_TOKEN
        
        # Hugging Face token is used as the OpenAI API key for the router.
        if OpenAI and self.hf_token:
            self.client = OpenAI(
                api_key=self.hf_token,
                base_url=self.api_base_url,
            )
        else:
            self.client = None
    
    def decide_action(self, case_info: dict) -> str:
        """
        Decide an action based on media case information.
        Returns: authenticate, flag_manipulated, escalate, or request_evidence
        """
        if self.client is None:
            return self._fallback_decision(case_info)
        
        try:
            # Prepare prompt for LLM
            prompt = self._prepare_prompt(case_info)
            
            # Call LLM
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a media authenticity expert. Analyze the provided metadata and clues "
                                 "to decide if media is authentic, manipulated, needs escalation, or requires more evidence. "
                                 "Respond with exactly one action: authenticate, flag_manipulated, escalate, or request_evidence."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.0,
                max_tokens=16,
            )
            
            # Parse response
            decision_text = response.choices[0].message.content.strip().lower()
            action = self._parse_decision(decision_text)
            return action
        
        except Exception as e:
            return self._fallback_decision(case_info)
    
    def _prepare_prompt(self, case_info: dict) -> str:
        """Prepare a prompt for the LLM."""
        clues = case_info.get("clues", {})
        description = case_info.get("description", "")
        media_type = case_info.get("media_type", "unknown")
        
        prompt = f"""
Analyze this media case:

Media Type: {media_type}
Description: {description}

Metadata Clues (0.0=none/normal, 1.0=strong indicator):
- Source Reliability: {clues.get('source_reliability', 0.5):.2f}
- Upload Pattern Anomaly: {clues.get('upload_pattern_anomaly', 0.5):.2f}
- Metadata Inconsistency: {clues.get('metadata_inconsistency', 0.5):.2f}
- Artifact Indicators: {clues.get('artifact_indicators', 0.5):.2f}

Based on these clues, is the media:
1. authentic - Likely genuine
2. flag_manipulated - Likely deepfake/manipulated
3. escalate - High uncertainty, needs human review
4. request_evidence - Need more data to decide

Respond with ONLY the action name.
"""
        return prompt
    
    def _parse_decision(self, decision_text: str) -> str:
        """Parse LLM response into valid action."""
        decision_text = decision_text.lower()
        
        if "flag_manipulated" in decision_text or "flag" in decision_text or "manipulated" in decision_text:
            return Action.FLAG_MANIPULATED.value
        elif "request_evidence" in decision_text or "request" in decision_text or "evidence" in decision_text:
            return Action.REQUEST_EVIDENCE.value
        elif "escalate" in decision_text:
            return Action.ESCALATE.value
        elif "authenticate" in decision_text or "authentic" in decision_text:
            return Action.AUTHENTICATE.value
        else:
            return Action.ESCALATE.value
    
    def _fallback_decision(self, case_info: dict) -> str:
        """Fallback decision using heuristics when LLM unavailable."""
        clues = case_info.get("clues", {})
        
        if not clues:
            return Action.REQUEST_EVIDENCE.value
        
        anomaly_score = (
            clues.get("upload_pattern_anomaly", 0.0) +
            clues.get("metadata_inconsistency", 0.0) +
            clues.get("artifact_indicators", 0.0)
        ) / 3.0
        
        source_score = clues.get("source_reliability", 0.5)
        
        # Decision logic
        if anomaly_score > 0.6:
            return Action.FLAG_MANIPULATED.value
        elif anomaly_score > 0.3 and source_score < 0.5:
            return Action.ESCALATE.value
        elif anomaly_score > 0.2:
            return Action.REQUEST_EVIDENCE.value
        else:
            return Action.AUTHENTICATE.value


def run_task_evaluation(task_difficulty: str, num_episodes: int = 3) -> dict:
    """
    Run evaluation on a specific task difficulty.
    Returns scores and metrics for the task.
    """
    env = MediaShieldEnvironment()
    agent = MediaShieldInferenceAgent()
    
    episode_scores = []
    total_reward = 0.0
    total_correct_decisions = 0
    total_decisions = 0
    
    for episode_idx in range(num_episodes):
        # Reset environment
        state = env.reset()
        episode_reward = 0.0
        correct_decisions = 0
        decisions = 0
        
        # Each episode is a single triage decision for the current case.
        case_info = state.current_case
            
        # Get agent decision
        action = agent.decide_action(case_info)
        
        # Execute action
        response = env.step(action)
        step_reward = response.reward
        episode_reward += step_reward
        
        # Track correctness
        if response.info.get("decision_correct"):
            correct_decisions += 1
        decisions += 1
        
        episode_scores.append(max(0.0, episode_reward))
        total_reward += episode_reward
        total_correct_decisions += correct_decisions
        total_decisions += decisions
    
    # Compute final score and keep it strictly inside (0, 1) for graders.
    avg_reward = total_reward / max(num_episodes, 1)
    avg_reward_norm = max(0.0, min(1.0, avg_reward))
    accuracy = total_correct_decisions / max(total_decisions, 1)
    final_score = _to_exclusive_unit_interval((avg_reward_norm + accuracy) / 2.0)
    grader_meta = TASK_GRADER_CONFIG[task_difficulty]
    grader_name = grader_meta["grader"]
    
    return {
        "task": task_difficulty,
        "name": task_difficulty,
        "grader": grader_name,
        "start_step": grader_meta["start_step"],
        "end_func": grader_meta["end_func"],
        "episodes": num_episodes,
        "avg_reward": round(avg_reward_norm, 3),
        "accuracy": round(accuracy, 3),
        "score": round(final_score, 6),
        "final_score": round(final_score, 6),
        "episode_scores": [round(s, 3) for s in episode_scores],
    }


def main():
    """Main evaluation loop with proper logging format."""
    print("[START]")
    print(json.dumps({
        "task": "MediaShield Deepfake Triage Evaluation",
        "mode": "hf_router",
        "api_base_url": API_BASE_URL,
        "model_name": MODEL_NAME,
        "local_image_name": LOCAL_IMAGE_NAME,
        "task_graders": [
            {
                "task": task_name,
                "name": task_name,
                "grader": meta["grader"],
                "start_step": meta["start_step"],
                "end_func": meta["end_func"],
            }
            for task_name, meta in TASK_GRADER_CONFIG.items()
        ],
    }))
    
    # Evaluate on all three difficulty levels
    results = {}
    
    for difficulty in ["easy", "medium", "hard"]:
        grader_meta = TASK_GRADER_CONFIG[difficulty]
        print("[STEP]")
        print(json.dumps({
            "action": "task_start",
            "difficulty": difficulty,
            "task": difficulty,
            "grader": grader_meta["grader"],
            "start_step": grader_meta["start_step"],
        }))
        
        try:
            task_result = run_task_evaluation(difficulty, num_episodes=2)
            results[difficulty] = task_result
            
            print("[STEP]")
            print(json.dumps({
                "action": "task_end",
                "difficulty": difficulty,
                "task": difficulty,
                "grader": task_result["grader"],
                "end_func": task_result["end_func"],
                "score": task_result["score"],
                "result": task_result,
            }))
        
        except Exception as e:
            print("[STEP]")
            print(json.dumps({
                "action": "task_error",
                "error": str(e),
                "difficulty": difficulty,
                "task": difficulty,
                "grader": grader_meta["grader"],
                "start_step": grader_meta["start_step"],
                "end_func": grader_meta["end_func"],
            }))
            results[difficulty] = {"error": str(e)}
    
    # Build explicit graded task list for phase-2 validators.
    graded_tasks = []
    for difficulty in ["easy", "medium", "hard"]:
        result = results.get(difficulty, {})
        if "final_score" in result:
            graded_tasks.append(
                {
                    "task": difficulty,
                    "name": difficulty,
                    "grader": result.get("grader", TASK_GRADER_CONFIG[difficulty]["grader"]),
                    "start_step": result.get("start_step", TASK_GRADER_CONFIG[difficulty]["start_step"]),
                    "end_func": result.get("end_func", TASK_GRADER_CONFIG[difficulty]["end_func"]),
                    "score": _to_exclusive_unit_interval(float(result.get("score", result["final_score"]))),
                }
            )

    # Compute overall score
    valid_scores = [
        float(r.get("score", r.get("final_score", 0.0)))
        for r in results.values()
        if ("final_score" in r or "score" in r)
    ]
    overall_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
    task_scores = {t["task"]: t["score"] for t in graded_tasks}
    task_graders = {t["task"]: t["grader"] for t in graded_tasks}
    
    print("[END]")
    print(json.dumps({
        "status": "completed",
        "overall_score": round(_to_exclusive_unit_interval(overall_score), 6),
        "tasks": graded_tasks,
        "task_scores": task_scores,
        "task_graders": task_graders,
        "task_results": results,
        "timestamp": date.today().isoformat()
    }))


if __name__ == "__main__":
    main()
