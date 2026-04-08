---
title: MediaShield Environment Server
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# MediaShield: Deepfake Triage Environment

A realistic, simulated RL environment for training agents in media authenticity triage and deepfake detection.

## Overview

MediaShield is an OpenEnv-compliant environment where AI agents learn to evaluate media (images, videos, audio, text) for authenticity by analyzing metadata clues and content artifacts. The agent makes triaging decisions to classify media as:

- **Authentic**: Media appears genuine
- **Manipulated**: Media shows signs of deepfake or manipulation
- **Escalate**: Uncertain case requiring human review
- **Request Evidence**: Need more data for decision

## 🚀 Quick Start (Hackathon)

### 1. Local Testing

```bash
# Install dependencies
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# Test the environment
python -c "from server.mediashield_environment import MediaShieldEnvironment; env = MediaShieldEnvironment(); print(env.reset().done)"

# Run baseline inference
python inference.py
```

### 2. Run Server Locally

```bash
# Start FastAPI server
.venv/bin/uvicorn server.app:app --host 127.0.0.1 --port 8000

# In another terminal, test it
curl http://localhost:8000/health
```

### 3. Deploy to Hugging Face Spaces

```bash
# Option A: GitHub auto-sync (recommended)
1. Push to GitHub
2. Create HF Space → Docker runtime
3. Connect GitHub repo → auto-deploys on push

# Option B: Manual upload
1. Create HF Space → Docker runtime
2. Upload repo files through Space UI
```

### 4. Submit

- Point to your HF Space URL: `https://huggingface.co/spaces/username/mediashield`
- Ensure `/reset`, `/step`, and `/health` endpoints work
- Ensure `inference.py` runs and completes within time limit

## Why MediaShield?

- ✅ **Real-world relevance**: Reflects actual content moderation workflows
- ✅ **Realistic complexity**: Simulates metadata-based analysis without requiring actual video/audio processing
- ✅ **Safe training**: No generation of harmful content
- ✅ **Clear metrics**: Reward signals for accuracy and appropriate escalation
- ✅ **Scalable**: Works on resource-constrained systems

## Environment Details

### State Space

Each media case includes:

```
{
  "case_id": "case_abc123",
  "media_type": "image|video|audio|text",
  "description": "Narrative description of potential artifacts",
  "clues": {
    "source_reliability": 0.0-1.0,       // Source credibility
    "upload_pattern_anomaly": 0.0-1.0,  // Unusual upload behavior
    "metadata_inconsistency": 0.0-1.0,  // Conflicting metadata
    "artifact_indicators": 0.0-1.0       // Visual/audio manipulation hints
  },
  "task_difficulty": "easy|medium|hard"
}
```

### Action Space

The agent chooses one of four actions:

- `authenticate` - Mark media as authentic
- `flag_manipulated` - Flag as deepfake/manipulated
- `escalate` - Escalate to human review
- `request_evidence` - Request additional analysis

### Reward Function

- **Correct classification**: +1.0
- **Partially correct** (e.g., benign edit vs authentic): +0.5-0.7
- **Appropriate escalation** on uncertain cases: +0.8
- **Requesting evidence** on hard tasks: +0.4
- **Incorrect decision**: -0.5
- **False alarms**: -0.2 to -0.3

Rewards range from -0.5 to +1.0, normalized to [0.0, 1.0] for final scoring.

### Task Difficulties

#### Easy
- Clear clues indicating authentic or manipulated
- High signal-to-noise ratio
- Direct decision should be obvious

#### Medium
- Moderately ambiguous cases
- Some conflicting signals
- May benefit from escalation

#### Hard
- Highly ambiguous cases with overlapping signals
- Genuine vs. benign edits difficult to distinguish
- Often benefits from escalation

## Setup

### Prerequisites

- Python 3.10+
- pip or uv package manager
- Docker (for deployment)
- Hugging Face account (for HF Spaces deployment)

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run inference script (baseline agent)
python inference.py

# Run environment tests
python -c "from environment import MediaShieldEnvironment; env = MediaShieldEnvironment(); state = env.reset(); print(state.to_dict())"
```

### Environment Variables

For LLM-enabled inference through the Hugging Face router:

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="openai/gpt-oss-120b:fastest"
export HF_TOKEN="hf_your_token_here"
```

## API Specification (OpenEnv)

### `/state` (GET)

Returns current environment state.

```json
{
  "current_case": { /* MediaCase */ },
  "current_step": 0,
  "max_steps": 3,
  "episode_reward": 0.0,
  "task_completed": false
}
```

### `/reset` (POST)

Resets environment and generates new case.

```json
{
  "state": { /* State */ }
}
```

### `/step` (POST)

Executes an action.

**Request:**
```json
{
  "action": "authenticate|flag_manipulated|escalate|request_evidence"
}
```

**Response:**
```json
{
  "state": { /* Updated State */ },
  "reward": 0.75,
  "done": false,
  "info": {
    "true_label": "authentic",
    "result": "Correct: Media is authentic"
  }
}
```

## Baseline Agent

The `inference.py` script demonstrates:

1. **LLM-based decision making**: Uses OpenAI API to analyze cases
2. **Fallback heuristics**: When LLM unavailable, uses rule-based logic
3. **Multi-task evaluation**: Evaluates agent on easy, medium, and hard tasks
4. **Structured logging**: Outputs [START], [STEP], [END] format for hackathon evaluation

Run baseline:

```bash
python inference.py
```

Expected output:
```
[START]
{"task": "MediaShield Deepfake Triage Evaluation"}
[STEP]
{"action": "Evaluating easy task", "difficulty": "easy"}
...
[END]
{"status": "completed", "overall_score": 0.75, "task_results": {...}}
```

## File Structure

```
.
├── openenv.yaml           # OpenEnv configuration
├── models.py              # Type definitions for the environment
├── environment.py         # Main environment class
├── inference.py           # Baseline inference script
├── requirements.txt       # Python dependencies
├── Dockerfile             # Container definition
├── README.md             # This file
└── pre_validation.py     # Pre-submission validation (optional)
```

## Evaluation Criteria

### Pre-Submission Checks (Must Pass)

- ✅ HF Space deployment returns 200 status
- ✅ OpenEnv spec compliance (openenv.yaml, typed models, endpoints)
- ✅ Dockerfile builds successfully
- ✅ Baseline inference runs without errors and completes within 20 minutes

### Scoring

- **Runtime Correctness**: 25% - Code runs without errors
- **Interface Compliance**: 25% - Follows OpenEnv standard
- **Task Design**: 25% - Clear, realistic, testable tasks
- **Grading Logic**: 25% - Reward system is sensible and properly calibrated

## Deployment to Hugging Face Spaces

1. Create Hugging Face Space: https://huggingface.co/spaces/new
2. Select "Docker" runtime
3. Connect your GitHub repo
4. Space deploys automatically from Dockerfile
5. Submit Space URL to hackathon platform

## Troubleshooting

### RuntimeError: Environment not initialized

```python
# Always call reset() before step()
env = MediaShieldEnvironment()
state = env.reset()  # <-- Required
response = env.step("authenticate")
```

### Docker build fails

- Ensure Python 3.11-slim base image is available
- Check ports (8000) aren't already in use
- Verify all .py files are in build context

### Inference script times out

- Reduce number of evaluation episodes in `run_task_evaluation()`
- Use faster model: `gpt-3.5-turbo` instead of `gpt-4`
- Ensure system has adequate CPU/memory (minimum 2 vCPU, 8GB RAM)

## References

- [OpenEnv Framework](https://github.com/raun/openenv)
- [Meta PyTorch Hackathon](https://www.scaler.com/school-of-technology/meta-pytorch-hackathon/)
- [Hugging Face Spaces](https://huggingface.co/spaces/)

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues:
- Hackathon Discord: [Scaler OpenEnv Community](https://discord.gg/Dedhy5pkWD)
- Email: help_openenvhackathon@scaler.com

---

**Built for Meta PyTorch Hackathon 2026**
