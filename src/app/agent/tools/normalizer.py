"""
tools/normalizer.py

Normalizes free-text ticket field values into the exact enum members the
tool schema requires.

Providers such as Groq validate tool arguments server-side against the
schema and reject the whole request with a 400 when a value doesn't match
an enum verbatim — "Intensive code camp" fails where "Intensive Code Camp"
succeeds. The agent LLM produces the former often enough to matter, and an
Arabic-speaking user describing an exam problem will not produce
"Exam Issues" at all.

Resolution runs cheapest-first: exact match, then case/whitespace-folded
match, then alias lookup (including Arabic), and only then a small-model
call for genuinely semantic cases. The LLM's answer is still constrained to
the enum — anything it returns that isn't a valid member is discarded, so
this can normalize but never invent.
"""

from __future__ import annotations

import logging
import re
from typing import Optional, Type, TypeVar

from app.core.config import get_settings

logger = logging.getLogger(__name__)

E = TypeVar("E")


# ----------------------------------------------------------------------
# Alias tables — deterministic, no model call needed.
# Keys are folded (lowercase, collapsed whitespace/punctuation) before lookup.
# ----------------------------------------------------------------------

_PROGRAM_ALIASES = {
    "icc": "Intensive Code Camp",
    "intensive code camp": "Intensive Code Camp",
    "code camp": "Intensive Code Camp",
    "camp": "Intensive Code Camp",
    "معسكر البرمجة المكثف": "Intensive Code Camp",
    "المعسكر": "Intensive Code Camp",

    "9 month": "9-month",
    "9 months": "9-month",
    "9month": "9-month",
    "nine month": "9-month",
    "nine months": "9-month",
    "9 month program": "9-month",
    "التسعة شهور": "9-month",
    "برنامج ال 9 شهور": "9-month",
    "9 شهور": "9-month",

    "eme": "Egypt Makes Electronics",
    "egypt makes electronics": "Egypt Makes Electronics",
    "مصر تصنع الإلكترونيات": "Egypt Makes Electronics",

    "eme undergraduates": "Egypt Makes Electronics (Undergraduates)",
    "eme undergrad": "Egypt Makes Electronics (Undergraduates)",
    "egypt makes electronics undergraduates": "Egypt Makes Electronics (Undergraduates)",
    "egypt makes electronics undergrad": "Egypt Makes Electronics (Undergraduates)",

    "mahara": "Mahara Tech",
    "mahara tech": "Mahara Tech",
    "مهارة تك": "Mahara Tech",
    "مهارة": "Mahara Tech",

    "summer": "Summer Training",
    "summer training": "Summer Training",
    "التدريب الصيفي": "Summer Training",

    "hackathon": "Hackathon",
    "هاكاثون": "Hackathon",

    "business": "Business Department",
    "business department": "Business Department",
    "قسم الأعمال": "Business Department",
}

_CLASSIFICATION_ALIASES = {
    "login issue": "Login Issues",
    "cannot login": "Login Issues",
    "cant login": "Login Issues",
    "login problem": "Login Issues",
    "مشكلة في تسجيل الدخول": "Login Issues",
    "مشكلة الدخول": "Login Issues",

    "forgot password": "Forget Password",
    "forget password": "Forget Password",
    "password reset": "Forget Password",
    "reset password": "Forget Password",
    "نسيت كلمة السر": "Forget Password",
    "نسيت الباسورد": "Forget Password",
    "استعادة كلمة المرور": "Forget Password",

    "exam issue": "Exam Issues",
    "missed exam": "Exam Issues",
    "missed my exam": "Exam Issues",
    "exam problem": "Exam Issues",
    "مشكلة في الامتحان": "Exam Issues",
    "مشكلة الامتحان": "Exam Issues",

    "exam postponement": "Exam Postponement",
    "postpone exam": "Exam Postponement",
    "تأجيل الامتحان": "Exam Postponement",

    "interview postponement": "Interview Postponement",
    "postpone interview": "Interview Postponement",
    "تأجيل المقابلة": "Interview Postponement",

    "certificate": "Certificate Request",
    "certificate request": "Certificate Request",
    "طلب شهادة": "Certificate Request",
    "شهادة": "Certificate Request",

    "duplicate id": "Duplicate ID",
    "رقم قومي مكرر": "Duplicate ID",

    "grievance": "تظلمات",
    "grievances": "تظلمات",
    "appeal": "تظلمات",
    "تظلم": "تظلمات",
    "تظلمات": "تظلمات",

    "change track": "Change Track",
    "تغيير التراك": "Change Track",
    "delete track": "Deleting Track",
    "deleting track": "Deleting Track",
    "حذف التراك": "Deleting Track",
    "track availability": "Track Availability",
    "change specialization": "Change Specialization",
    "تغيير التخصص": "Change Specialization",

    "verification problem": "Verification Problem",
    "verification issue": "Verification Problem",
    "مشكلة في التحقق": "Verification Problem",

    "update data": "Update Data",
    "تعديل البيانات": "Update Data",
    "waiting education data": "Waiting Education Data",
    "submit issue": "Submit Issues",
    "submission issue": "Submit Issues",
    "result issue": "Result Issues",
    "مشكلة في النتيجة": "Result Issues",
    "waiting for interview result": "Waiting For Interview Result",
    "interview result": "Waiting For Interview Result",
    "military status": "Unknown Military Status",
    "unknown military status": "Unknown Military Status",
    "الموقف من التجنيد": "Unknown Military Status",
    "hackathon issue": "Hackathon Issues",
}


def _fold(value: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for matching."""
    v = value.strip().lower()
    v = re.sub(r"[()\[\]{}.,;:!?_/\\-]+", " ", v)
    v = re.sub(r"\s+", " ", v)
    return v.strip()


def _match_enum(value: str, enum_cls: Type[E]) -> Optional[E]:
    """Exact, then folded, match against the enum's members."""
    for member in enum_cls:
        if member.value == value:
            return member

    folded = _fold(value)
    for member in enum_cls:
        if _fold(member.value) == folded:
            return member

    return None


def _match_alias(value: str, aliases: dict[str, str], enum_cls: Type[E]) -> Optional[E]:
    """Alias-table lookup, falling back to substring containment."""
    folded = _fold(value)

    target = aliases.get(folded)
    if target:
        return _match_enum(target, enum_cls)

    # "i'm in the intensive code camp program" contains a known alias. Prefer
    # the longest alias so "eme undergraduates" wins over "eme".
    for alias in sorted(aliases, key=len, reverse=True):
        if alias in folded:
            return _match_enum(aliases[alias], enum_cls)

    return None


# ----------------------------------------------------------------------
# LLM fallback — only reached when deterministic matching fails.
# ----------------------------------------------------------------------

_SELECT_PROMPT = """You map a user's words onto one fixed category.

Allowed categories (copy one EXACTLY, character for character):
{options}

User's words: "{value}"

Reply with the single best-matching category from the list above and nothing
else. No explanation, no quotes, no punctuation. If none genuinely fit, reply
exactly: NONE"""


def _get_extractor_llm():
    """The extractor model, falling back to the RAG-gate model, then the main one."""
    from app.agent.llm import get_llm

    settings = get_settings()
    model = (
        settings.extractor_model_name
        or settings.rag_gate_model_name
        or settings.llm_model
    )
    return get_llm(model)


def _llm_select(value: str, enum_cls: Type[E]) -> Optional[E]:
    """Ask the small model to pick a member. Never returns a non-member."""
    options = "\n".join(f"- {m.value}" for m in enum_cls)
    prompt = _SELECT_PROMPT.format(options=options, value=value)

    try:
        response = _get_extractor_llm().invoke([("user", prompt)])
    except Exception:
        logger.exception("Extractor LLM call failed for value %r", value)
        return None

    answer = (response.content or "").strip().strip('"\'').rstrip(".")
    if not answer or answer.upper() == "NONE":
        return None

    # Constrained: the reply is only honored if it IS an enum member.
    return _match_enum(answer, enum_cls)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def normalize_enum(
    value: str,
    enum_cls: Type[E],
    aliases: Optional[dict[str, str]] = None,
    use_llm: bool = True,
) -> Optional[E]:
    """
    Resolves free text to an enum member, or None if nothing fits.

    Cheapest-first: exact match, folded match, alias table, then a small-model
    call. The model's answer is validated against the enum, so this normalizes
    existing intent but never fabricates a category.
    """
    if not value or not value.strip():
        return None

    matched = _match_enum(value, enum_cls)
    if matched is not None:
        return matched

    if aliases:
        matched = _match_alias(value, aliases, enum_cls)
        if matched is not None:
            logger.debug("Normalized %r via alias table", value)
            return matched

    if use_llm:
        matched = _llm_select(value, enum_cls)
        if matched is not None:
            logger.info("Normalized %r -> %r via extractor LLM", value, matched.value)
            return matched

    logger.warning("Could not normalize %r to %s", value, enum_cls.__name__)
    return None


def normalize_program_name(value: str, enum_cls: Type[E], use_llm: bool = True) -> Optional[E]:
    return normalize_enum(value, enum_cls, _PROGRAM_ALIASES, use_llm=use_llm)


def normalize_classification(value: str, enum_cls: Type[E], use_llm: bool = True) -> Optional[E]:
    return normalize_enum(value, enum_cls, _CLASSIFICATION_ALIASES, use_llm=use_llm)


# ----------------------------------------------------------------------
# Scalar field cleanup — deterministic, no model involved.
# ----------------------------------------------------------------------

_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_digits(value: str) -> str:
    """Converts Arabic-Indic digits to ASCII and strips separators."""
    if not value:
        return value
    v = value.translate(_ARABIC_INDIC_DIGITS)
    return re.sub(r"[\s\-().]+", "", v).strip()


def normalize_national_id(value: str) -> str:
    """National IDs are 14 ASCII digits; users paste them with spaces and dashes."""
    return normalize_digits(value)


def normalize_phone(value: str) -> str:
    """Keeps a leading + for international format, strips other formatting."""
    if not value:
        return value
    cleaned = normalize_digits(value)
    if value.strip().startswith("+") and not cleaned.startswith("+"):
        return "+" + cleaned
    return cleaned


def normalize_email(value: str) -> str:
    """Emails are case-insensitive and frequently arrive with stray whitespace."""
    if not value:
        return value
    return value.strip().strip("<>").lower()
