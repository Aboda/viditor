#!/usr/bin/env python3
"""upload_youtube.py -- upload the rendered edit to YouTube via the Data API v3.

Uses an OAuth client you create in your own Cloud project (see youtube_auth.py
for the one-time setup), so no extra Python packages are needed. The refresh
token is read from ``youtube_token.json`` (or, as a fallback, gcloud's
Application Default Credentials).

Metadata lives in ``youtube.json``. Chapter timestamps are generated from
``edition.json`` (edited-timeline positions); the ``{chapters}`` placeholder in
the description is replaced with them.

Usage:
    python upload_youtube.py                  # upload <stem>.edition.mp4
    python upload_youtube.py --dry-run        # show metadata, do not upload
    python upload_youtube.py --privacy unlisted
    python upload_youtube.py --check          # just verify auth + show channel
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import NoReturn

import build_openshot as bo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EDITION = os.path.join(BASE_DIR, "edition.json")
DEFAULT_META = os.path.join(BASE_DIR, "youtube.json")
TOKEN_PATH = os.path.join(BASE_DIR, "youtube_token.json")

API_ROOT = "https://www.googleapis.com/youtube/v3"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
TOKEN_URL = "https://oauth2.googleapis.com/token"

# Google wants resumable-upload chunks to be a multiple of 256 KiB.
CHUNK_SIZE = 8 * 1024 * 1024

SCOPE_HINT = (
    "The stored credential is not scoped for YouTube uploads.\n"
    "  Create your own OAuth client and mint a token once (youtube_token.json):\n\n"
    "  python youtube_auth.py --client-secret path\\to\\client_secret.json"
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not auto-follow redirects, so resumable-upload 308s surface as errors."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


# ---------------------------------------------------------------------------
# Auth (reuse gcloud's Application Default Credentials)
# ---------------------------------------------------------------------------
def adc_path():
    env = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env and os.path.exists(env):
        return env
    candidates = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(os.path.join(appdata, "gcloud", "application_default_credentials.json"))
    candidates.append(os.path.expanduser("~/.config/gcloud/application_default_credentials.json"))
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "no Application Default Credentials found; run the 'gcloud auth application-default login "
        "--scopes=...' command described in the module docstring")


def credential_source(token_file):
    """Return (client_id, client_secret, refresh_token, label).

    Prefers the dedicated token file written by youtube_auth.py, and falls back
    to gcloud's Application Default Credentials.
    """
    if token_file and os.path.exists(token_file):
        with open(token_file, "r", encoding="utf-8") as fh:
            tok = json.load(fh)
        return tok["client_id"], tok["client_secret"], tok["refresh_token"], token_file
    path = adc_path()
    with open(path, "r", encoding="utf-8") as fh:
        adc = json.load(fh)
    return adc["client_id"], adc["client_secret"], adc["refresh_token"], path


def access_token(token_file):
    """Exchange a stored refresh token for a fresh access token."""
    client_id, client_secret, refresh_token, label = credential_source(token_file)
    data = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }).encode()
    req = urllib.request.Request(TOKEN_URL, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with OPENER.open(req) as resp:
            return json.load(resp)["access_token"], label
    except urllib.error.HTTPError as ex:
        body = ex.read().decode("utf-8", "replace")
        sys.exit("error: could not refresh the access token (HTTP %s):\n%s\n\n%s" % (ex.code, body, SCOPE_HINT))


def api_get(token, path, params):
    url = "%s/%s?%s" % (API_ROOT, path, urllib.parse.urlencode(params))
    req = urllib.request.Request(url)
    req.add_header("Authorization", "Bearer " + token)
    try:
        with OPENER.open(req) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as ex:
        _fail(ex)


def _fail(ex) -> NoReturn:
    body = ex.read().decode("utf-8", "replace")
    reason = message = ""
    try:
        err = json.loads(body)["error"]
        message = err.get("message", "")
        errors = err.get("errors") or [{}]
        reason = errors[0].get("reason", "")
    except Exception:
        pass
    if ex.code == 403 and reason in ("insufficientPermissions", "ACCESS_TOKEN_SCOPE_INSUFFICIENT"):
        sys.exit("error: HTTP 403 %s\n\n%s" % (reason, SCOPE_HINT))
    sys.exit("error: HTTP %s %s\n%s\n%s" % (ex.code, reason, message, body))


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def youtube_chapters(segments, min_len=10.0):
    """Build YouTube chapter lines at edited-timeline positions.

    YouTube needs every chapter to be >= 10s, so shorter sections are folded
    into the preceding chapter.
    """
    lines = []
    position = 0.0
    for seg in segments:
        if not seg.keep:
            continue
        if seg.length < min_len and lines:
            position += seg.length
            continue
        total = int(round(position))
        lines.append("%d:%02d %s" % (total // 60, total % 60, seg.chapter))
        position += seg.length
    return lines


def build_metadata(meta, segments, privacy=None):
    title = meta["title"]
    description = meta.get("description", "")
    chapters = youtube_chapters(segments)
    chapter_block = "\n".join(chapters)
    if "{chapters}" in description:
        description = description.replace("{chapters}", chapter_block)
    elif chapter_block:
        description = description.rstrip() + "\n\nChapters:\n" + chapter_block

    snippet = {"title": title[:100], "description": description[:5000], "categoryId": str(meta.get("category_id", "28"))}
    if meta.get("tags"):
        snippet["tags"] = meta["tags"]
    if meta.get("default_language"):
        snippet["defaultLanguage"] = meta["default_language"]

    status = {
        "privacyStatus": privacy or meta.get("privacy", "private"),
        "selfDeclaredMadeForKids": bool(meta.get("made_for_kids", False)),
    }
    return {"snippet": snippet, "status": status}, chapters, description


# ---------------------------------------------------------------------------
# Resumable upload
# ---------------------------------------------------------------------------
def start_resumable(token, metadata, size, content_type="video/mp4") -> str:
    params = urllib.parse.urlencode({
        "uploadType": "resumable",
        "part": "snippet,status",
        "notifySubscribers": "false",
    })
    req = urllib.request.Request(UPLOAD_URL + "?" + params,
                                 data=json.dumps(metadata).encode("utf-8"), method="POST")
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Content-Type", "application/json; charset=UTF-8")
    req.add_header("X-Upload-Content-Type", content_type)
    req.add_header("X-Upload-Content-Length", str(size))
    try:
        with OPENER.open(req) as resp:
            location = resp.headers.get("Location")
    except urllib.error.HTTPError as ex:
        _fail(ex)
    if not location:
        sys.exit("error: upload session started but no Location header was returned")
    return location


def upload_file(location, token, path, size) -> dict:
    sent = 0
    with open(path, "rb") as fh:
        while sent < size:
            chunk = fh.read(min(CHUNK_SIZE, size - sent))
            end = sent + len(chunk) - 1
            req = urllib.request.Request(location, data=chunk, method="PUT")
            req.add_header("Authorization", "Bearer " + token)
            req.add_header("Content-Type", "video/mp4")
            req.add_header("Content-Length", str(len(chunk)))
            req.add_header("Content-Range", "bytes %d-%d/%d" % (sent, end, size))
            try:
                with OPENER.open(req) as resp:
                    print()
                    return json.load(resp)
            except urllib.error.HTTPError as ex:
                if ex.code == 308:  # Resume Incomplete -> send the next chunk
                    sent += len(chunk)
                    pct = 100.0 * sent / size
                    sys.stdout.write("\r  uploading... %5.1f%%" % pct)
                    sys.stdout.flush()
                    continue
                if ex.code in (500, 502, 503, 504):
                    print("\n  server said %s, retrying this chunk..." % ex.code)
                    time.sleep(3)
                    continue
                _fail(ex)
    sys.exit("error: upload did not complete (session ended early)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edition", default=DEFAULT_EDITION)
    parser.add_argument("--meta", default=DEFAULT_META, help="metadata JSON (default youtube.json)")
    parser.add_argument("--token-file", default=TOKEN_PATH,
                        help="OAuth token file from youtube_auth.py (default youtube_token.json)")
    parser.add_argument("--video", default=None, help="mp4 to upload (default <stem>.edition.mp4)")
    parser.add_argument("--privacy", default=None, choices=["private", "unlisted", "public"])
    parser.add_argument("--check", action="store_true", help="only verify auth and show the channel")
    parser.add_argument("--dry-run", action="store_true", help="show metadata but do not upload")
    args = parser.parse_args(argv)

    try:
        edition, meta, segments, _, _ = bo.load_plan(args.edition)
    except (OSError, ValueError) as ex:
        print("error: %s" % ex, file=sys.stderr)
        return 2
    del meta  # source metadata not needed here

    stem = os.path.splitext(os.path.basename(edition["source"]))[0]
    osp = edition.get("output") or ("%s.edition.osp" % stem)
    osp = osp if os.path.isabs(osp) else os.path.join(BASE_DIR, osp)
    video = args.video or (os.path.splitext(osp)[0] + ".mp4")
    if not os.path.isabs(video):
        video = os.path.join(BASE_DIR, video)

    if not os.path.exists(args.meta):
        print("error: metadata not found: %s" % args.meta, file=sys.stderr)
        if os.path.exists(os.path.join(BASE_DIR, "youtube.example.json")):
            print("       copy youtube.example.json to youtube.json, then edit it.",
                  file=sys.stderr)
        return 2

    with open(args.meta, "r", encoding="utf-8") as fh:
        yt = json.load(fh)

    metadata, chapters, description = build_metadata(yt, segments, args.privacy)

    if not args.dry_run or args.check:
        if not os.path.exists(video):
            print("error: video not found: %s" % video, file=sys.stderr)
            print("       run render.py first.", file=sys.stderr)
            return 2

    print("Video   : %s" % video)
    if os.path.exists(video):
        print("Size    : %.1f MB" % (os.path.getsize(video) / 1e6))
    print("Title   : %s" % metadata["snippet"]["title"])
    print("Privacy : %s" % metadata["status"]["privacyStatus"])
    print("Chapters:")
    for line in chapters:
        print("  " + line)

    if args.dry_run and not args.check:
        print("\n--- description ---\n" + description)
        print("\n[dry-run] not uploading.")
        return 0

    token, token_label = access_token(args.token_file)
    print("Auth    : %s" % token_label)

    # Preflight: which channel would receive this?
    resp = api_get(token, "channels", {"part": "snippet", "mine": "true"})
    items = resp.get("items") or []
    if not items:
        sys.exit("error: this Google account has no YouTube channel "
                 "(or the account needs to create one).")
    channel = items[0]
    print("Channel : %s (%s)" % (channel["snippet"]["title"], channel["id"]))

    if args.check:
        print("\nAuth OK. Ready to upload.")
        return 0

    size = os.path.getsize(video)
    print("\nStarting resumable upload (%.1f MB)..." % (size / 1e6))
    location = start_resumable(token, metadata, size)
    result = upload_file(location, token, video, size)

    vid = result.get("id")
    print("Uploaded. Video ID: %s" % vid)
    print("Watch   : https://youtu.be/%s" % vid)
    print("Studio  : https://studio.youtube.com/video/%s/edit" % vid)

    record = os.path.join(BASE_DIR, "youtube_uploaded.json")
    with open(record, "w", encoding="utf-8") as fh:
        json.dump({"video_id": vid, "title": metadata["snippet"]["title"],
                   "privacy": metadata["status"]["privacyStatus"], "channel": channel["id"]},
                  fh, indent=2)
    print("Saved   : %s" % record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
