#!/usr/bin/env python3
"""
One-time SIMKL AUTH V2 Device Flow helper.
Run this in Google Colab (https://colab.research.google.com) or locally with Python 3.
It prints your SIMKL_REFRESH_TOKEN privately so you can paste it into GitHub Secrets.
"""

import time
import requests

SIMKL_API = "https://api.simkl.com"
HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded",
    "User-Agent": "nuvio-ai-catalogs/2.0",
}


def main():
    print("=== SIMKL AUTH V2 Device Login ===")
    print("Make sure your SIMKL app is registered as AUTH V2 (TV, devices & command line).")
    client_id = input("Enter your SIMKL Client ID: ").strip()
    if not client_id:
        raise SystemExit("Client ID is required.")

    resp = requests.post(
        f"{SIMKL_API}/oauth2/device",
        headers=HEADERS,
        data={
            "client_id": client_id,
            "scope": "media:read",
        },
        timeout=20,
    )
    if not resp.ok:
        raise SystemExit(f"Failed to start device flow ({resp.status_code}): {resp.text}")

    data = resp.json()
    device_code = data["device_code"]
    user_code = data["user_code"]
    verify_url = data.get("verification_uri_complete") or data.get("verification_uri") or "https://simkl.com/pin"
    interval = int(data.get("interval", 5))
    expires_in = int(data.get("expires_in", 900))

    print("\n1. Open this URL in your browser:")
    print(f"   {verify_url}")
    print(f"2. Enter this code if prompted:  {user_code}")
    print(f"3. Approve access. Waiting up to {expires_in // 60} minutes...\n")

    deadline = time.time() + expires_in
    while time.time() < deadline:
        time.sleep(interval)
        token_resp = requests.post(
            f"{SIMKL_API}/oauth2/token",
            headers=HEADERS,
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "client_id": client_id,
                "device_code": device_code,
            },
            timeout=20,
        )
        payload = token_resp.json()

        if token_resp.status_code == 200 and "access_token" in payload:
            print("\n=== SUCCESS! ===")
            print("Copy this value into your GitHub repo Secret named SIMKL_REFRESH_TOKEN:\n")
            print(payload.get("refresh_token", "<no refresh_token returned>"))
            print("\n(Do NOT commit this token to git or share it publicly.)")
            return

        err = payload.get("error")
        if err == "authorization_pending":
            print(".", end="", flush=True)
            continue
        elif err == "slow_down":
            interval += 5
            continue
        elif err == "expired_token":
            raise SystemExit("\nCode expired. Please run the script again.")
        else:
            raise SystemExit(f"\nUnexpected error ({token_resp.status_code}): {payload}")

    raise SystemExit("\nTimed out waiting for approval.")


if __name__ == "__main__":
    main()
