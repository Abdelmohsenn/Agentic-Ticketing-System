"""Application configuration.

The single place that reads environment variables. Everything else takes a
`Settings` instance or calls `get_settings()`.

`.env` is the only source of truth, and the file below has two halves.

REQUIRED has no defaults at all. Miss one and the app stops and names it,
instead of quietly running on a number nobody chose. A hidden default is a
value you cannot find when it turns out to be wrong.

OPTIONAL is everything that sits inside a commented-out block in `.env`: the
LLM providers you are not using, the embedding providers you are not using,
Zoho, Messenger, the mail credentials, the ragas eval. Requiring a Cohere key
from someone running OpenAI would be nonsense, so these tolerate absence.
None of them fails silently - whatever needs one checks it and says so
(`get_llm()` and `get_embedding_provider()` raise on a blank key for the
selected provider, the mailer raises MailNotConfiguredError, and so on).

LLM_PROVIDER selects the chat model (openai, groq, openrouter, local,
anthropic, gemini, cohere, ollama). EMBEDDING_PROVIDER selects the embedding
model independently (huggingface, openai, groq, openrouter, local, gemini,
cohere, ollama) — the two are not linked, you can run e.g. Anthropic for chat
and OpenAI for embeddings, since Anthropic has no embeddings API of its own.

    cp .env.example .env
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class MissingConfigError(RuntimeError):
    """One or more variables are absent from .env, or cannot be parsed."""


# The repo root, four levels up from src/app/core/config.py.
#
# Anchored to this file rather than left as the relative ".env", because a
# relative path is resolved against the working directory: running uvicorn from
# `src/` -- which is what the admin panel's own docstring tells you to do --
# found no .env at all and reported every required variable as missing, which
# reads like a broken .env rather than a wrong directory.
_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Both paths, in that order: the repo's own .env always loads, and a .env in
    # whatever directory you launched from still wins over it, so per-run
    # overrides keep working.
    model_config = SettingsConfigDict(
        env_file=(_REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # =====================================================================
    # REQUIRED. No defaults. Always uncommented in .env.
    # =====================================================================

    # --- Database ---
    database_url: str = Field(alias="DATABASE_URL")
    db_echo: bool = Field(alias="DB_ECHO")
    db_pool_size: int = Field(alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(alias="DB_MAX_OVERFLOW")

    # --- Embeddings ---
    # embedding_dim must match the chosen model's output width AND the vector
    # column in migrations; changing either means a migration plus a full
    # re-ingest. There is no built-in table of model -> dimension: whichever
    # embedding model you point EMBEDDING_MODEL at, set EMBEDDING_DIM to that
    # model's actual output width yourself. get_embedding_provider() checks
    # the two agree against what the provider actually returns and raises
    # EmbeddingDimensionMismatchError if they don't, rather than letting a
    # mismatch reach pgvector.
    embedding_model: str = Field(alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(alias="EMBEDDING_DIM")

    # --- Retrieval ---
    top_k: int = Field(alias="TOP_K")

    # --- LLM, from whichever provider block is uncommented ---
    llm_provider: Literal[
        "openai", "groq", "openrouter", "local", "anthropic", "gemini", "cohere", "ollama"
    ] = Field(alias="LLM_PROVIDER")
    llm_model: str = Field(alias="LLM_MODEL")
    llm_temperature: float = Field(alias="LLM_TEMPERATURE")

    # --- OTP rules ---
    otp_ttl_minutes: int = Field(alias="OTP_TTL_MINUTES")
    otp_length: int = Field(alias="OTP_LENGTH")
    # Codes are stored in plain text, so this cap is the real defence against
    # guessing. Keep it small.
    otp_max_attempts: int = Field(alias="OTP_MAX_ATTEMPTS")
    # We never ask for the email, so anyone who knows an id can make us mail its
    # owner. These two stop us being a way to flood a stranger's inbox.
    otp_resend_cooldown_seconds: int = Field(alias="OTP_RESEND_COOLDOWN_SECONDS")
    otp_max_per_day: int = Field(alias="OTP_MAX_PER_DAY")
    otp_verified_ttl_minutes: int = Field(alias="OTP_VERIFIED_TTL_MINUTES")

    # --- Ticket policy ---
    # The turnaround quoted to a user when their ticket is opened. It lives
    # here because it is a promise the support team has to keep: changing it
    # must not mean editing a prompt, and it must be written down in exactly
    # one place rather than in each channel's YAML.
    ticket_sla_hours: int = Field(alias="TICKET_SLA_HOURS")

    # =====================================================================
    # OPTIONAL. These sit inside blocks you comment out in .env, so they
    # have to survive being absent. Nothing fails silently: the code that
    # needs each one checks it and says so.
    # =====================================================================

    # --- Embedding provider selection ---
    # Independent of LLM_PROVIDER. Defaults to "huggingface", which is the
    # self-hosted E5 model this repo has always used, so an .env file written
    # before this variable existed keeps behaving exactly as before.
    embedding_provider: Literal[
        "huggingface", "openai", "groq", "openrouter", "local", "gemini", "cohere", "ollama"
    ] = "huggingface"

    # --- Chat LLM provider credentials ---
    # Credentials for the providers you are NOT running. get_llm() raises if
    # the one matching llm_provider is blank.
    openai_api_key: str | None = None
    groq_api_key: str | None = None
    groq_base_url: str | None = "https://api.groq.com/openai/v1"
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    anthropic_api_key: str | None = None
    cohere_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # Gemini key for the chat LLM path only. Deliberately separate from
    # gemini_api_key below, which belongs to the Voice channel (Gemini Live) —
    # rotating one must never silently break the other. Also used for Gemini
    # embeddings, since one Google AI Studio key covers both APIs.
    gemini_llm_api_key: str | None = None

    # Generic self-hosted OpenAI-compatible server (vLLM, LM Studio,
    # text-generation-webui, llama.cpp server, ...), distinct from Ollama's
    # own client/protocol above. The model name comes from LLM_MODEL /
    # EMBEDDING_MODEL like every other provider — there is nothing local-
    # specific about the model name, only the endpoint. local_api_key
    # defaults to a placeholder because the OpenAI client requires a
    # non-empty key even when the local server ignores it.
    local_base_url: str | None = None
    local_api_key: str = "not-needed"

    # Per-job models. Each falls back to llm_model when unset.
    rag_gate_model_name: str | None = None  # yes/no: does this message need retrieval
    query_rewrite_model_name: str | None = None  # follow-up -> standalone search query
    extractor_model_name: str | None = None  # ticket field text -> enum member
    track_extract_model_name: str | None = None  # uploaded doc -> track sections
    summary_model_name: str | None = None  # ended conversation -> rolling user summary

    # Session summaries. The worker in app.summarizer.runner reads these; the
    # end_chat_session tool reads the two that shape the text.
    #
    # A conversation is over either because the user said they were satisfied,
    # or because they stopped replying. This is the second case: how long a
    # thread has to sit silent before the sweeper treats it as ended.
    session_idle_minutes: int = 2
    session_sweep_seconds: int = 60
    # How far back a sweep looks. Threads quieter than this are considered
    # settled and never revisited, which is what stops every sweep re-reading
    # the entire history of the inquiries table. A worker down for longer than
    # this misses whatever went idle meanwhile, so keep it comfortably longer
    # than any outage you expect to notice.
    session_sweep_lookback_hours: int = 24
    # Below this many unsummarised exchanges, a thread is left alone. Two,
    # because end_chat_session writes the summary mid-turn and the closing
    # "thanks, goodbye" exchange is logged *after* it, so every satisfied
    # session leaves exactly one new row behind. Summarising again five minutes
    # later for a goodbye is a wasted model call.
    session_summary_min_new: int = 2
    # How many exchanges of a thread reach the prompt, newest first.
    session_summary_max_turns: int = 50
    # Ceiling on the stored summary, in characters. A profile is rewritten
    # every time its user finishes a conversation, so without a ceiling it
    # grows for as long as they keep talking to us and eventually costs more to
    # read than the transcript it replaced. The prompt is handed this number
    # and told to compress older entries to stay under it rather than to start
    # dropping them.
    session_summary_max_chars: int = 1200

    # Mail. send_otp_email() raises MailNotConfiguredError without credentials.
    # sender_password must be a Gmail App Password, not the account password.
    sender_email: str | None = None
    sender_password: str | None = None
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    imap_server: str = "imap.gmail.com"
    imap_port: int = 993
    check_interval_seconds: int = 15

    # Zoho Desk. The adapter reports what is missing when a ticket tool runs.
    zoho_client_id: str | None = None
    zoho_client_secret: str | None = None
    zoho_refresh_token: str | None = None
    zoho_org_id: str | None = None
    zoho_department_id: str | None = None
    zoho_dc: str = "com"

    # Messenger channel.
    fb_page_access_token: str | None = None
    fb_verify_token: str | None = None
    fb_app_secret: str | None = None

    # Voice channel (Gemini Live). The websocket route refuses with a named
    # error when the key is absent, so the rest of the app runs without it.
    # Separate from gemini_llm_api_key above by design.
    gemini_api_key: str | None = None

    # Everything below is a tuning knob for the voice channel. They live here
    # rather than in the voice module so that .env stays the one place you
    # change behaviour, and none of them carries a default for the same reason
    # the REQUIRED half does not: a number nobody chose, that you cannot find
    # when it turns out to be wrong, is worse than a startup error naming it.
    # What each one is for is explained in .env.example.
    voice_model: str
    voice_name: str
    voice_temperature: float
    # minimal | low | medium | high, or blank to send no field and leave the
    # model on its own default of `minimal`. That one is tuned for latency and
    # is the wrong choice here: under it the model narrates tool calls it never
    # makes. See the note in .env.example.
    voice_thinking_level: str
    # How eager the model is to decide you started and stopped speaking.
    voice_vad_start_sensitivity: str
    voice_vad_end_sensitivity: str
    # Audio kept from before speech was detected. Too low clips your first
    # syllable, which is brutal in Arabic where it is often a whole word.
    voice_vad_prefix_padding_ms: int
    # The single most important number here. Below ~500 the bot talks over
    # people who pause mid-sentence, which Egyptian speakers do constantly.
    voice_vad_silence_duration_ms: int
    # Deliberately below TOP_K. Ten chunks is a lot of text for a model that
    # has to start speaking within a second, and the tool call is synchronous.
    voice_top_k: int

    # Hang up on a call nobody is speaking on. A browser tab left open holds a
    # Live session, billed per minute, until Google's own limit. Measured from
    # the last thing either side actually said, not from the last audio frame:
    # a microphone streams a silent room just as busily as a conversation.
    # 0 disables it.
    voice_idle_timeout_seconds: int

    # How long after a ticket lands a second create_ticket is refused without
    # ever reaching Zoho. This catches the model firing twice at itself after a
    # barge-in, not a caller who genuinely wants a second ticket: before she may
    # file, they have to describe the new problem and agree to her summary of it
    # out loud, which takes far longer than this.
    voice_ticket_duplicate_window_seconds: int
    # The safety valve on the mic hold, and it should never fire. While a ticket
    # is being filed the caller's audio is not forwarded to Gemini, so nothing
    # they say can cancel the turn. If Zoho hangs and the turn never completes,
    # this is what gives them their voice back rather than leaving them talking
    # into a line that cannot hear them. Set above Zoho's own 30s request
    # timeout and you mute someone for half a minute; below it, this can release
    # while the tool is still working, which is survivable because the in-flight
    # flag still blocks a second ticket.
    voice_ticket_lock_timeout_seconds: int
    # How many tickets she reads ALOUD unprompted when asked for "my tickets".
    # Five is about what a person can hold in their head off a phone call. The
    # model is handed the whole fetched list either way, so any ticket can be
    # asked about; this only paces what gets spoken.
    voice_ticket_list_limit: int
    # How many tickets one call can see at all. The by-number lookup and the
    # list handed to the model are the same fetch, this deep, and anything
    # older is invisible to the call. Zoho's search API returns at most 100
    # per request, so 100 is a caller's whole history in practice.
    voice_ticket_lookup_limit: int
    # Signs the admin panel's session cookies. Optional here so the chat app,
    # main.py and the tests keep starting without it; the panel itself refuses
    # to serve a page until it is set, and says so. A default would be worse
    # than none: every copy of this repo would know the signing key, and anyone
    # could mint a session cookie for any admin.
    #
    # Generate one with:  python -c "import secrets; print(secrets.token_urlsafe(32))"
    admin_session_secret: str | None = None

    # Where the panel finds each channel server. One port each, so every channel
    # can run at once without a collision; the admin panel sits above them on
    # 8050. Localhost defaults because that is where they run in development.
    # The restart helper health-checks these after respawning a server.
    whatsapp_url: str = "http://127.0.0.1:8000"
    messenger_url: str = "http://127.0.0.1:8001"
    voice_url: str = "http://127.0.0.1:8002"

    # Ragas evaluation, used by scripts/evaluate_rag.py and nothing else. The
    # judge model is kept apart from llm_provider so a score always comes from
    # the same model, whatever the app is pointed at. Ollama Cloud is hosted
    # Ollama: same client, base url https://ollama.com, bearer token.
    # build_judge_llm() names whichever of the three is missing.
    ragas_llm_model: str | None = None
    ollama_cloud_base_url: str | None = None
    ollama_cloud_api_key: str | None = None


def _describe(error: ValidationError) -> str:
    """Turn pydantic's report into something you can act on.

    Missing and malformed are listed apart because the fix differs: one means
    add a line, the other means correct a line you already have. The common
    malformed case here is leaving explanatory text after the value, since
    everything after `=` counts as the value.
    """
    missing: list[str] = []
    invalid: list[str] = []

    for item in error.errors():
        name = str(item["loc"][0]) if item["loc"] else "?"
        if item["type"] == "missing":
            missing.append(name)
        else:
            invalid.append(f"{name}  ({item['msg']}, got {item.get('input')!r})")

    lines = ["", "Configuration is incomplete, so the app cannot start.", ""]

    if missing:
        lines.append(f"Add these {len(missing)} line(s) to your .env file, with a value:")
        lines += [f"    {name}=" for name in sorted(missing)]
        lines.append("")
        lines.append("Only variables the app always needs are listed here. Anything")
        lines.append("tied to one provider or channel you are not running (a Groq key,")
        lines.append("Zoho, Messenger) can stay commented out and will never appear.")
        lines.append("")
        lines.append("If an LLM_ variable is listed, you have commented out every")
        lines.append("provider block. Uncomment exactly one.")
        lines.append("")

    if invalid:
        lines.append(f"Fix these {len(invalid)} value(s) in your .env file:")
        lines += [f"    {text}" for text in sorted(invalid)]
        lines.append("")
        lines.append("Note: everything after '=' is part of the value, so put a")
        lines.append("comment on its own line rather than after the value.")
        lines.append("")

    lines.append("Every variable is listed in .env.example. To start clean:")
    lines.append("    cp .env.example .env")
    lines.append("")
    return "\n".join(lines)


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        # `from None` because pydantic's own traceback buries the useful part.
        raise MissingConfigError(_describe(exc)) from None