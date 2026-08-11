"""
auth.py

Manages Zoho OAuth access tokens for the Self Client (Authorization Code grant flow).

We store a long-lived refresh_token (obtained once, manually, via the Zoho API
Console) and use it to silently mint new short-lived access tokens (~1hr) as
needed. The access token is cached in memory and only refreshed when it's
actually expired (or missing), so we don't hit Zoho's token endpoint on every
single API call.

This module has no knowledge of tickets/contacts — it only knows how to produce
a valid access token. adapter.py depends on this, not the other way around.
"""

from __future__ import annotations

import time
import threading

import requests

from config import settings


class ZohoAuthError(Exception):
    """Raised when Zoho token issuance/refresh fails."""


class ZohoAuthManager:
    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        refresh_token: str | None = None,
        dc: str | None = None,
    ):
        self.client_id = client_id or settings.zoho_client_id
        self.client_secret = client_secret or settings.zoho_client_secret
        self.refresh_token = refresh_token or settings.zoho_refresh_token
        self.dc = dc or settings.zoho_dc

        if not all([self.client_id, self.client_secret, self.refresh_token]):
            raise ZohoAuthError(
                "Missing Zoho credentials. ZOHO_CLIENT_ID, ZOHO_CLIENT_SECRET, "
                "and ZOHO_REFRESH_TOKEN must all be set in .env."
            )

        self._access_token: str | None = None
        self._expires_at: float = 0.0  # unix timestamp
        self._lock = threading.Lock()

    @property
    def accounts_base_url(self) -> str:
        # Token endpoint lives on accounts.zoho.<dc>, not desk.zoho.<dc>
        return f"https://accounts.zoho.{self.dc}/oauth/v2/token"

    def get_access_token(self) -> str:
        """
        Returns a valid access token, refreshing it first if it's missing or
        about to expire. Thread-safe — multiple concurrent requests won't each
        trigger their own refresh call.
        """
        with self._lock:
            # 60s buffer so we never hand out a token that expires mid-request
            if self._access_token is None or time.time() >= self._expires_at - 60:
                self._refresh_access_token()
            return self._access_token

    def _refresh_access_token(self) -> None:
        response = requests.post(
            self.accounts_base_url,
            params={
                "refresh_token": self.refresh_token,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "refresh_token",
            },
            timeout=30,
        )

        if response.status_code != 200:
            raise ZohoAuthError(
                f"Failed to refresh Zoho access token "
                f"(status {response.status_code}): {response.text}"
            )

        data = response.json()

        if "access_token" not in data:
            raise ZohoAuthError(f"Zoho token response missing access_token: {data}")

        self._access_token = data["access_token"]
        # Zoho returns expires_in in seconds (typically 3600)
        self._expires_at = time.time() + data.get("expires_in", 3600)

    def auth_header(self) -> dict:
        """Convenience helper — returns the ready-to-use Authorization header."""
        return {"Authorization": f"Zoho-oauthtoken {self.get_access_token()}"}

    def force_refresh(self) -> str:
        """
        Bypasses the cache and refreshes immediately, even if the cached token
        looks unexpired. Used when Zoho rejects a token with 401 mid-session
        (e.g. it was revoked externally) — our expiry math says it should still
        be valid, but Zoho disagrees, so we trust Zoho and refresh anyway.
        """
        with self._lock:
            self._refresh_access_token()
            return self._access_token


# Module-level singleton — one shared token manager for the whole app,
# so the access token cache is actually shared across callers.
zoho_auth = ZohoAuthManager()