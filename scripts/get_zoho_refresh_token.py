"""
scripts/get_zoho_refresh_token.py

One-time bootstrap script — NOT part of the running application.

Exchanges a short-lived Zoho grant/authorization code (from the API Console's
Self Client "Generate Code" tab) for an access_token + refresh_token.

Usage:
    python scripts/get_zoho_refresh_token.py

You'll be prompted for:
    - Client ID       (from API Console -> Self Client -> Client Secret tab)
    - Client Secret    (same place)
    - Grant code       (from API Console -> Self Client -> Generate Code tab —
                         starts with "1000.", expires within minutes of creation)
    - Data center      (e.g. "com", "eu", "in" — matches your Zoho account's region)

Run this IMMEDIATELY after generating the grant code, since it expires fast.
The refresh_token this prints is the one long-lived value you need — copy it
into your .env as ZOHO_REFRESH_TOKEN. The access_token is discarded after
this script runs; auth.py generates its own going forward using the refresh
token, so you never need to touch this script again unless the refresh token
itself gets revoked.
"""

import sys
import requests


def main():
    print("=== Zoho OAuth: grant code -> refresh token ===\n")

    client_id = input("Client ID: ").strip()
    client_secret = input("Client Secret: ").strip()
    grant_code = input("Grant code (starts with '1000.'): ").strip()
    dc = input("Data center suffix [default: com]: ").strip() or "com"

    if not all([client_id, client_secret, grant_code]):
        print("\nERROR: Client ID, Client Secret, and grant code are all required.")
        sys.exit(1)

    token_url = f"https://accounts.zoho.{dc}/oauth/v2/token"

    print(f"\nExchanging grant code at {token_url} ...")

    response = requests.post(
        token_url,
        params={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "client_secret": client_secret,
            "code": grant_code,
        },
        timeout=30,
    )

    data = response.json()

    if response.status_code != 200 or "refresh_token" not in data:
        print(f"\nFAILED (status {response.status_code}):")
        print(data)
        print(
            "\nCommon causes: grant code expired (they're only valid a few "
            "minutes — generate a new one and re-run immediately), wrong "
            "data center, or wrong client_id/secret."
        )
        sys.exit(1)

    print("\n=== SUCCESS ===")
    print(f"\naccess_token (short-lived, ~1hr — discard, auth.py handles refresh going forward):")
    print(f"  {data['access_token']}")
    print(f"\nrefresh_token (LONG-LIVED — copy this into your .env):")
    print(f"  ZOHO_REFRESH_TOKEN={data['refresh_token']}")
    print(f"\nAlso add these to .env if not already set:")
    print(f"  ZOHO_CLIENT_ID={client_id}")
    print(f"  ZOHO_CLIENT_SECRET={client_secret}")
    print(f"  ZOHO_DC={dc}")
    print(
        "\nDon't commit these values to git — they belong in your local .env "
        "(already gitignored), not in this script or version control."
    )


if __name__ == "__main__":
    main()