import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PROMPT_YAML_PATH = Path(__file__).parent / "system_prompt.yaml"

# The info block is inserted immediately before this banner. Section 1 is the
# tool-routing section and is marked highest priority, so nothing may come
# between it and the rules it introduces.
#
# No leading indentation: the prompt body is indented inside the YAML block
# scalar, but yaml.safe_load strips that before we ever see it.
_SECTION_1_MARKER = "=" * 66 + "\nSECTION 1"

def _insert_info(prompt: str, block: str) -> str:
    """
    Places the info block after the preamble, before SECTION 1.
    """
    if not block.strip():
        return prompt

    marker_at = prompt.find(_SECTION_1_MARKER)
    if marker_at == -1:
        return f"{prompt.rstrip()}\n\n{block}\n"

    return f"{prompt[:marker_at]}{block}\n\n{prompt[marker_at:]}"


def load_system_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(f"System prompt file not found: {PROMPT_YAML_PATH}")

    with open(PROMPT_YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("system_prompt")

    if not prompt:
        raise ValueError("system_prompt.yaml must contain a 'system_prompt' field.")

    # Optional: the prompt stays valid with the key absent or empty. Imported
    # here rather than at module scope because the schema module imports the
    # app's base model, and this module is loaded very early.
    from app.admin_panel.schemas import ITIInfo, render_info

    raw = config.get("iti_info") or {}
    if not isinstance(raw, dict):
        raise ValueError("system_prompt.yaml 'iti_info' must be a mapping of fields.")

    try:
        info = ITIInfo.model_validate(raw)
    except Exception:
        logger.exception("Ignoring invalid 'iti_info' in system_prompt.yaml")
        return prompt

    return _insert_info(prompt, render_info(info))

SYSTEM_PROMPT = load_system_prompt()
