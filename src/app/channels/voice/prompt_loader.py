"""Builds the voice agent's system instruction.

Three parts, in this order:

    the voice prompt   what this channel does, from the YAML
    the caller block   who is on the line, decided per call
    the guardrails     the hard limits, last so nothing can soften them

Language is steered from the YAML and nowhere else. Native audio models ignore
`speech_config.language_code` completely: they detect the caller's language and
reply in it. So the language rule has to be a prompt rule. Setting language_code
and expecting it to change what you hear is the trap here.
"""

from pathlib import Path

import yaml

import logging

from app.agent import prompts as _prompts_package
from app.agent.prompts.system import GUARDRAILS, load_info
from app.channels.voice.caller import Caller

logger = logging.getLogger(__name__)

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


# Facts, not rules. What to DO about each case is in the YAML, once, and every
# call gets the same copy of it. Repeating the rules here taught the model that
# the same instruction appears twice in different words, which is how a prompt
# starts contradicting itself as it grows.
_KNOWN_CALLER = (
    "Caller: {name}, on ITI's records. You MAY open a ticket. "
    "Greet them by first name in your opening line, then rarely after that."
)

_UNKNOWN_CALLER = "Caller: not identified. You may NOT open a ticket on this call."


def caller_block(caller: Caller) -> str:
    """The one line of the instruction that differs per call.

    Stated as fact by Python rather than left for the model to work out, the
    same way the mail channel states whether a thread is a first contact. "Am I
    allowed to open a ticket for this person?" is exactly the question a model
    talks itself into the wrong answer on when a caller is insistent.
    """
    if not caller.is_known:
        return _UNKNOWN_CALLER

    return _KNOWN_CALLER.format(name=caller.full_name or "a caller")


# Substituted, not formatted. `.format()` would choke on any literal brace
# someone later puts in the prompt, and a prompt that fails to load takes the
# whole channel down for a typo in an example.
_CONTACT_PHONE_PLACEHOLDER = "{contact_phone}"

# Said aloud when iti_info.yaml has no contact_phone. Awkward on purpose: it
# stays true, where a leftover hardcoded number would confidently send callers
# to a line ITI may no longer answer.
_NO_CONTACT_PHONE = "the number on our website"


def _contact_phone() -> str:
    """ITI's public number, read from iti_info.yaml on every call.

    Not baked into the prompt file, and not cached, because the admin panel
    edits `iti_info.yaml` while the app runs. A number is the one fact here
    that is both likely to change and useless when stale: a caller sent to a
    dead line is worse off than one told nothing.
    """
    # str() before strip(): PyYAML is YAML 1.1, where a leading zero means
    # octal, so a number made only of digits 0-7 loads as an int. 01112297982
    # survives because of the 9 and the 8; 01112234567 would arrive as 73 and
    # crash this on .strip().
    raw = load_info().get("contact_phone")
    phone = str(raw).strip() if raw is not None else ""
    if not phone:
        logger.warning("iti_info.yaml has no contact_phone; the voice prompt has no number")
        return _NO_CONTACT_PHONE
    return phone


def build_system_instruction(caller: Caller) -> str:
    """The whole instruction for one call.

    Guardrails go last, after the caller block, because they are written to
    override everything above them and that only holds if nothing follows.
    """
    prompt = VOICE_SYSTEM_PROMPT.replace(_CONTACT_PHONE_PLACEHOLDER, _contact_phone())

    return "\n\n".join(
        [
            prompt.rstrip(),
            caller_block(caller),
            GUARDRAILS.rstrip(),
        ]
    )
