"""Loads the voice agent's system instruction from app/agent/prompts/.

Language is steered from that YAML and nowhere else. Native audio models ignore
`speech_config.language_code` completely: they detect the caller's language and
reply in it. So the language rule has to be a prompt rule. Setting language_code
and expecting it to change what you hear is the trap here.
"""

from pathlib import Path

import yaml

from app.agent import prompts as _prompts_package

# Anchored on the prompts package rather than counting ".." hops, so moving
# this file does not silently break the lookup.
PROMPT_YAML_PATH = Path(_prompts_package.__file__).parent / "voice_system_prompt.yaml"


def load_voice_system_prompt() -> str:
    if not PROMPT_YAML_PATH.exists():
        raise FileNotFoundError(f"Voice system prompt file not found: {PROMPT_YAML_PATH}")

    with open(PROMPT_YAML_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompt = config.get("voice_system_prompt")

    if not prompt:
        raise ValueError("voice_system_prompt.yaml must contain a 'voice_system_prompt' field.")

    return prompt


VOICE_SYSTEM_PROMPT = load_voice_system_prompt()
