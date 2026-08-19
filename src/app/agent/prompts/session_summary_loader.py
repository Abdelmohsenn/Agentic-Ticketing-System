from pathlib import Path

import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "session_summary.yaml"


def load_session_summary_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(f"Session summary prompt file not found: {PROMPT_YAML_PATH}")

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("session_summary_prompt")

    if not prompt:
        raise ValueError("session_summary.yaml must contain a 'session_summary_prompt' field.")

    return prompt


SESSION_SUMMARY_PROMPT = load_session_summary_prompt()
