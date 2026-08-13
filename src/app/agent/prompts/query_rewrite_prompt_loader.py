from pathlib import Path
import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "query_rewrite_prompt.yaml"


def load_query_rewrite_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(
            f"Query rewrite prompt file not found: {PROMPT_YAML_PATH}"
        )

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("query_rewrite_prompt")

    if not prompt:
        raise ValueError(
            "query_rewrite_prompt.yaml must contain a 'query_rewrite_prompt' field."
        )

    return prompt


QUERY_REWRITE_PROMPT = load_query_rewrite_prompt()
