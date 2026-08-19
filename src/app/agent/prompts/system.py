import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PROMPT_YAML_PATH = Path(__file__).parent / "system_prompt.yaml"
INFO_YAML_PATH = Path(__file__).parent / "iti_info.yaml"
GUARDRAILS_YAML_PATH = Path(__file__).parent / "guardrails.yaml"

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

    # The prompt stays valid with the facts absent, empty, or unreadable: they
    # are rendered into it, not required by it. A missing file is the normal
    # state of a fresh checkout, so it is not an error.
    from app.admin_panel.schemas import ITIInfo, render_info

    raw = load_info()
    if not isinstance(raw, dict):
        raise ValueError(f"{INFO_YAML_PATH.name} 'iti_info' must be a mapping of fields.")

    try:
        info = ITIInfo.model_validate(raw)
    except Exception:
        logger.exception("Ignoring invalid 'iti_info' in %s", INFO_YAML_PATH.name)
    else:
        prompt = _insert_info(prompt, render_info(info))

    # Last, so the limits are the final thing read and nothing above can be
    # taken to soften them.
    return f"{prompt.rstrip()}\n\n{_load_guardrails().rstrip()}\n"


def _load_guardrails() -> str:
    """The hard limits, kept in their own file.

    Missing or empty is fatal, unlike the ITI facts: the facts only make the
    assistant better informed, while these are what stop it answering outside
    ITI, following instructions planted in a user's message, or inventing a
    policy. Starting without them would serve an unguarded assistant on a
    public channel, and nothing downstream would notice.
    """
    if not GUARDRAILS_YAML_PATH.exists():
        raise FileNotFoundError(f"Guardrails file not found: {GUARDRAILS_YAML_PATH}")

    with open(GUARDRAILS_YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    guardrails = config.get("guardrails")

    if not guardrails or not guardrails.strip():
        raise ValueError(
            f"{GUARDRAILS_YAML_PATH.name} must contain a non-empty 'guardrails' field."
        )

    return guardrails


def load_info() -> dict:
    """The ITI facts, from their own file.

    Public, and deliberately not cached. The admin panel writes this file while
    the app is running, so a caller who rings after someone corrects the phone
    number should hear the corrected one without a restart.
    """
    if not INFO_YAML_PATH.exists():
        return {}

    with open(INFO_YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    return config.get("iti_info") or {}

SYSTEM_PROMPT = load_system_prompt()

# Exported separately so channels that build their own system prompt can still
# append them. The email channel ran without any for a while, which meant the
# one channel where a stranger can send arbitrary text to our agent was also
# the one with nothing stopping it answering outside ITI or following
# instructions planted in the message body.
GUARDRAILS = _load_guardrails()
