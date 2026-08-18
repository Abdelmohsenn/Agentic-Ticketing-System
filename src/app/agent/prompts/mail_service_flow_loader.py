from pathlib import Path

import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "mail_service_flow.yaml"


def load_mail_service_flow_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(
            f"Mail service flow prompt file not found: {PROMPT_YAML_PATH}"
        )

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("mail_service_flow_prompt")

    if not prompt:
        raise ValueError("mail_service_flow.yaml must contain a 'mail_service_flow_prompt' field.")

    return prompt


MAIL_SERVICE_FLOW_PROMPT = load_mail_service_flow_prompt()
