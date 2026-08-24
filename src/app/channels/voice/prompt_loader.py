"""Builds the voice agent's system instruction.

Four parts, in this order:

    the voice prompt   what this channel does, from the YAML
    the caller block   who is on the line, decided per call
    the profile        what we already know about them, fenced. Often absent
    the guardrails     the hard limits, last so nothing can soften them

Language is steered from the YAML and nowhere else. Native audio models ignore
`speech_config.language_code` completely: they detect the caller's language and
reply in it. So the language rule has to be a prompt rule. Setting language_code
and expecting it to change what you hear is the trap here.
"""

import logging
from pathlib import Path

import yaml

from app.agent import prompts as _prompts_package
from app.agent.prompts.system import GUARDRAILS, load_info
from app.auth.caller import Caller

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
#
# Both permissions are named, because they are now two different things. Opening
# a ticket and reading one back were the same answer while reading was simply
# absent from this channel; they are not the same answer any more, and leaving
# the line saying only "you MAY open a ticket" would have left the model to
# reason its way to the other half.
_KNOWN_CALLER = (
    "Caller: {name}, on ITI's records. You MAY open a ticket for them, and you "
    "MAY read their own tickets back to them. "
    "Greet them by first name in your opening line, then rarely after that."
)

_UNKNOWN_CALLER = (
    "Caller: not identified. You may NOT open a ticket on this call, and you "
    "may NOT read anyone's tickets."
)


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


# Every fact the voice prompt pulls out of iti_info.yaml, and what to say when
# the field is blank. Substituted, never `.format()`ed: format would choke on
# any literal brace someone later puts in the prompt, and a prompt that fails to
# load takes the whole channel down over a typo in an example.
#
# Each fallback is deliberately vague rather than a hardcoded value. Vague stays
# true. A leftover address or number confidently sends callers somewhere ITI may
# no longer be, and the caller has no way to tell the difference.
_INFO_PLACEHOLDERS = {
    "{contact_phone}": ("contact_phone", "the number on our website"),
    "{official_website}": ("official_website", "our website"),
    "{maharatech_website}": ("maharatech_website", "our free learning platform"),
    "{ticket_portal}": ("ticket_portal", "the ticket page on our website"),
}


def _info_text(key: str, fallback: str) -> str:
    """One field out of iti_info.yaml, as something safe to say out loud.

    Read on every call and never cached, because the admin panel edits that file
    while the app is running. These are the facts most likely to change and the
    most useless when stale.
    """
    # str() before strip(): PyYAML is YAML 1.1, where a leading zero means octal,
    # so a value made only of digits 0-7 loads as an int. 01112297982 survives
    # because of the 9 and the 8; 01112234567 would arrive as 73 and crash this
    # on .strip().
    raw = load_info().get(key)
    value = str(raw).strip() if raw is not None else ""
    if not value:
        logger.warning(
            "iti_info.yaml has no %s; the voice prompt falls back to a vague phrase", key
        )
        return fallback
    return value


_ITI_INFO_PLACEHOLDER = "{iti_info}"


def _iti_info_block() -> str:
    """Every ITI fact staff maintain, rendered the way the chat prompt gets it.

    This is not in the knowledge base and never was. Tracks, branches, which
    tracks run at which branch, dates, fees, eligibility and the links all live
    in `iti_info.yaml`, and the text channels have them inline.

    Voice did not, and the difference was invisible until someone asked whether
    the AI track runs in Smart Village. Chat answered from this block. Voice
    searched the knowledge base, correctly found nothing, and said it did not
    have the information -- because it did not. No amount of fixing retrieval
    could have helped: the fact was never in there to retrieve.

    Rendered per call rather than cached, for the same reason the phone number
    is: the admin panel writes that file while the app runs, and a caller who
    rings after someone corrects an intake date should hear the corrected one.

    Returns "" if the file is missing or will not validate. The prompt stays
    valid without it, exactly as the chat prompt does; she simply falls back to
    searching for everything.
    """
    from app.admin_panel.schemas import ITIInfo, render_info

    raw = load_info()
    if not isinstance(raw, dict) or not raw:
        return ""

    try:
        return render_info(ITIInfo.model_validate(raw))
    except Exception:
        logger.exception("Ignoring invalid 'iti_info'; the voice prompt goes without it")
        return ""


def _fill_info(prompt: str) -> str:
    for placeholder, (key, fallback) in _INFO_PLACEHOLDERS.items():
        prompt = prompt.replace(placeholder, _info_text(key, fallback))

    return prompt.replace(_ITI_INFO_PLACEHOLDER, _iti_info_block())


def build_system_instruction(caller: Caller, profile: str = "") -> str:
    """The whole instruction for one call.

    Guardrails go last, after the caller block and the profile, because they are
    written to override everything above them and that only holds if nothing
    follows.

    The profile sits between them on purpose. It is data about a person, and the
    fence it arrives in says so; putting it after the guardrails would place a
    block of model-written text, assembled out of things a user typed, in the
    one position this prompt reserves for rules that cannot be argued with.
    """
    parts = [
        _fill_info(VOICE_SYSTEM_PROMPT).rstrip(),
        caller_block(caller),
    ]

    # Absent for most calls: an unknown number, or a known one with no history
    # yet. `profile_block` already returns "" for both, so there is nothing to
    # decide here beyond not leaving a stray blank section in the instruction.
    if profile.strip():
        parts.append(profile.rstrip())

    parts.append(GUARDRAILS.rstrip())

    return "\n\n".join(parts)
