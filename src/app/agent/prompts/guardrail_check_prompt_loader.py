from pathlib import Path

import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "guardrail_check_prompt.yaml"


def load_guardrail_check_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(f"Guardrail check prompt file not found: {PROMPT_YAML_PATH}")

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("guardrail_check_prompt")

    if not prompt:
        raise ValueError("guardrail_check_prompt.yaml must contain a 'guardrail_check_prompt' field.")

    return prompt


GUARDRAIL_CHECK_PROMPT = load_guardrail_check_prompt()
