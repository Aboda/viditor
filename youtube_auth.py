#!/usr/bin/env python3
"""youtube_auth.py -- one-time OAuth consent for the viditor YouTube uploader.

Google blocks gcloud's shared client ID from requesting YouTube scopes, so the
uploader needs its own OAuth client, created once in your Cloud project:

  1. OAuth consent screen -> add your account (as a "Test user" if External,
     or rely on Internal):  https://console.cloud.google.com/apis/credentials/consent
  2. Credentials -> Create credentials -> OAuth client ID -> Desktop app,
     then "Download JSON":  https://console.cloud.google.com/apis/credentials

Pass --project to print those links pre-filled with your project id.

Then:

    python youtube_auth.py --client-secret path\\to\\client_secret.json

This opens a browser, and on success writes ``youtube_token.json`` next to this
script (a refresh token used by upload_youtube.py). Keep that file private --
it is git-ignored.

Note: while the consent screen is External + Testing, refresh tokens expire
after ~7 days; just re-run this script to mint a fresh one. Internal apps are
not affected.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import secrets
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOKEN_PATH = os.path.join(BASE_DIR, "youtube_token.json")

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


def load_client(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    block = data.get("installed") or data.get("web") or data
    client_id = block.get("client_id")
    client_secret = block.get("client_secret")
    if not client_id or not client_secret:
        sys.exit("error: %s does not look like an OAuth client JSON (need client_id/client_secret)" % path)
    return client_id, client_secret


class _Handler(http.server.BaseHTTPRequestHandler):
    result = {}

    def do_GET(self):
        params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if "code" in params or "error" in params:
            _Handler.result = {k: v[0] for k, v in params.items()}
            body = b"<html><body><h2>viditor: authorization received.</h2>" \
                   b"<p>You can close this tab and return to the terminal.</p></body></html>"
        else:
            body = b"<html><body>waiting...</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def free_port():
    sock = socket.socket()
    sock.bind(("localhost", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def run_flow(client_id, client_secret):
    port = free_port()
    redirect_uri = "http://localhost:%d/" % port
    state = secrets.token_urlsafe(24)

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "select_account consent",
        "include_granted_scopes": "true",
        "state": state,
    }
    url = AUTH_URL + "?" + urllib.parse.urlencode(params)

    server = http.server.HTTPServer(("localhost", port), _Handler)
    server.timeout = 1
    print("Opening your browser for Google consent...\n")
    print("If it does not open, paste this URL into it:\n\n%s\n" % url)
    try:
        webbrowser.open(url)
    except Exception:
        pass

    print("Waiting for you to approve access (Ctrl+C to abort)...")
    deadline = time.time() + 600
    while not _Handler.result and time.time() < deadline:
        server.handle_request()
    server.server_close()

    result = _Handler.result
    if not result:
        sys.exit("error: timed out waiting for the browser callback")
    if "error" in result:
        sys.exit("error: Google returned '%s' (%s)" % (result.get("error"), result.get("error_description", "")))
    if result.get("state") != state:
        sys.exit("error: state mismatch in the OAuth callback (possible tampering)")
    return result["code"], redirect_uri


def exchange_code(code, client_id, client_secret, redirect_uri):
    data = urllib.parse.urlencode({
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }).encode()
    req = urllib.request.Request(TOKEN_URL, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(req) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as ex:
        sys.exit("error: token exchange failed (HTTP %s):\n%s" % (ex.code, ex.read().decode("utf-8", "replace")))


def fetch_email(access_token):
    req = urllib.request.Request(USERINFO_URL)
    req.add_header("Authorization", "Bearer " + access_token)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.load(resp).get("email")
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--client-secret", required=True,
                        help="path to the downloaded OAuth 'Desktop app' client JSON")
    parser.add_argument("--project", default=None,
                        help="Cloud project id, used only to print console links")
    parser.add_argument("--out", default=TOKEN_PATH, help="where to write the token file")
    args = parser.parse_args(argv)

    suffix = ("?project=" + args.project) if args.project else ""
    print("If the OAuth client does not exist yet, create it here:")
    print("  consent screen: https://console.cloud.google.com/apis/credentials/consent%s" % suffix)
    print("  credentials   : https://console.cloud.google.com/apis/credentials%s\n" % suffix)

    if not os.path.exists(args.client_secret):
        sys.exit("error: client secret not found: %s" % args.client_secret)

    client_id, client_secret = load_client(args.client_secret)
    code, redirect_uri = run_flow(client_id, client_secret)
    token = exchange_code(code, client_id, client_secret, redirect_uri)

    if "refresh_token" not in token:
        sys.exit("error: no refresh_token returned (try removing prior access for this app, then retry)")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": token["refresh_token"],
            "account": fetch_email(token.get("access_token", "")),
            "scopes": token.get("scope", " ".join(SCOPES)).split(),
        }, fh, indent=2)
    try:
        os.chmod(args.out, 0o600)
    except OSError:
        pass

    print("\nSuccess. Wrote %s" % args.out)
    print("Account: %s" % (fetch_email(token.get("access_token", "")) or "(unknown)"))
    print("You can now run:  python upload_youtube.py --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
