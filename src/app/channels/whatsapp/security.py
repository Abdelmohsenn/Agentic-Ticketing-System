"""
security.py (whatsapp channel)

Verifies that incoming webhook requests genuinely came from Meta by
checking the X-Hub-Signature-256 header against WHATSAPP_APP_SECRET.
"""

import hashlib
import hmac


def is_valid_signature(
    payload: bytes, signature_header: str | None, app_secret: str | None
) -> bool:
    if not app_secret:
        # No app secret configured: skip verification (dev-only fallback).
        return True

    if not signature_header or not signature_header.startswith("sha256="):
        return False

    expected = hmac.new(app_secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    received = signature_header.removeprefix("sha256=")
    return hmac.compare_digest(expected, received)
