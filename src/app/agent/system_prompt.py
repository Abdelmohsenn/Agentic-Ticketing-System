from pathlib import Path
import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "system_prompt.yaml"
if not PROMPT_YAML_PATH.exists():
    PROMPT_YAML_PATH = Path(__file__).parent / "prompts.yaml"


def load_system_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(
            f"System prompt file not found: {PROMPT_YAML_PATH}"
        )

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("system_prompt")

    if not prompt:
        raise ValueError(
            "system_prompt.yaml must contain a 'system_prompt' field."
        )

    return prompt


SYSTEM_PROMPT = load_system_prompt()