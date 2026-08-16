from pathlib import Path

import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "track_extract_prompt.yaml"


def load_track_extract_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(f"Track extract prompt file not found: {PROMPT_YAML_PATH}")

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("track_extract_prompt")

    if not prompt:
        raise ValueError("track_extract_prompt.yaml must contain a 'track_extract_prompt' field.")

    return prompt


TRACK_EXTRACT_PROMPT = load_track_extract_prompt()
