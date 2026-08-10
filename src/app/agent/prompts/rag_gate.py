from pathlib import Path
import yaml

PROMPT_YAML_PATH = Path(__file__).parent / "rag_gate_prompt.yaml"


def load_rag_gate_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(
            f"RAG gate prompt file not found: {PROMPT_YAML_PATH}"
        )

    with open(PROMPT_YAML_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("rag_gate_prompt")

    if not prompt:
        raise ValueError(
            "rag_gate_prompt.yaml must contain a 'rag_gate_prompt' field."
        )

    return prompt


RAG_GATE_PROMPT = load_rag_gate_prompt()
