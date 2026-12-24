#!/usr/bin/env python3
"""treat.py -- render a coreback.treatment/v1 recipe into a working master.

This is the technical "prepare" step, not an edit: it binds a camera video and
a dedicated microphone track with a measured sync offset, applies a versioned
look (a pre-baked 3D LUT + optional unsharp), keeps the full camera timeline,
and writes:

  working-1080p.mp4   high-quality intermediate (H.264 High, CRF 15, AAC 320k)
  review-720p.mp4     review proxy (H.264 High, CRF 19, AAC 160k)
  poster.jpg          one frame at the recipe's poster time
  result.json         coreback.treatment-result/v1 (status ready or failed)
  command.txt         the exact ffmpeg commands and tool versions

The camera's own audio is never mapped: only the dedicated mic track is used,
placed at +offset_s seconds.  No `-shortest`: the full camera timeline is kept
and the mic track is padded/trimmed to it.

Standard-library Python only.  Rendering needs ffmpeg/ffprobe; a pre-baked
.cube needs no numpy.  The recipe, media ids and the look registry are the
inputs; R2 credentials and chats never enter this script.

Usage:
  python treat.py --treatment recipe.json --sources video=video.mp4,audio=mic.mp3 \
      --sync sync.json --looks-dir looks --out-dir out/
  python treat.py ... --dry-run        # validate + print the command only
  python treat.py ... --verify-only    # verify existing outputs, write result.json
  python treat.py ... --force          # re-render over existing outputs
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_CONFIG = os.path.join(BASE_DIR, "viditor.local.json")
TOOL = "viditor-treat/1"

LOOK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CUBE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.cube$")
MEDIA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
POST_FILTER_RE = re.compile(r"^unsharp=[0-9.:]+$")

# Sync evidence thresholds. A single window is never enough; the exercise's
# 23 valid 15 s windows agreed within 11.5 ms with -20.7 ppm drift.
MIN_SYNC_WINDOWS = 3
SYNC_MIN_CORR = 0.25
SYNC_MAX_SPREAD_MS = 50.0
SYNC_MEDIAN_MATCH_MS = 10.0
SYNC_MAX_DRIFT_PPM = 100.0
SYNC_MIN_CONFIDENCE = 0.25

DURATION_TOLERANCE_S = 0.10
AUDIO_MIN_CORR = 0.80
AUDIO_MAX_ABS_LAG_MS = 50.0

AUDIO_SR = 8000
AUDIO_RATE = 2000  # decimated rate used for cross-correlation (0.5 ms grid)
AUDIO_DECIMATE = AUDIO_SR // AUDIO_RATE
AUDIO_PAD_S = 0.15  # search +/-150 ms around the expected lag


class TreatError(Exception):
    """A validation or render error with a human-readable message."""


# --------------------------------------------------------------------------
# small helpers


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except OSError as exc:
        raise TreatError("cannot read %s: %s" % (path, exc))
    except ValueError as exc:
        raise TreatError("%s is not valid JSON: %s" % (path, exc))


def sha256_file(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    except OSError as exc:
        raise TreatError("cannot read %s: %s" % (path, exc))
    return h.hexdigest()


def fmt_num(value):
    """Write integral numbers as integers and others in shortest round-trip."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return repr(value)
    raise TreatError("expected a number, got %r" % (value,))


def normalize_numbers(value):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: normalize_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_numbers(v) for v in value]
    return value


def canonical_json(value):
    """Canonical form shared with Martha's Go implementation."""
    return json.dumps(normalize_numbers(value), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)


def treatment_determinant(recipe):
    look = recipe.get("look") or {}
    timeline = recipe.get("timeline") or {}
    sync = recipe.get("sync") or {}
    audio = recipe.get("audio") or {}
    return {
        "set_id": recipe.get("set_id"),
        "look": {
            "id": look.get("id"),
            "version": look.get("version"),
            "lut_sha256": look.get("lut_sha256"),
        },
        "timeline": {
            "kind": timeline.get("kind"),
            "start_s": timeline.get("start_s"),
            "end_s": timeline.get("end_s"),
            "time_base": timeline.get("time_base"),
        },
        "sync": {"offset_s": sync.get("offset_s")},
        "audio": {
            "source": audio.get("source"),
            "camera_audio": audio.get("camera_audio"),
        },
        "encode": recipe.get("encode"),
        "review_encode": recipe.get("review_encode"),
        "poster": recipe.get("poster"),
    }


def compute_treatment_id(recipe):
    payload = canonical_json(treatment_determinant(recipe)).encode("utf-8")
    return "t-" + hashlib.sha256(payload).hexdigest()[:16]


def _require(condition, message):
    if not condition:
        raise TreatError(message)


def _number(value, name):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s: must be a number" % name)
    _require(math.isfinite(float(value)), "%s: must be finite" % name)
    return float(value)


# --------------------------------------------------------------------------
# ffmpeg / ffprobe discovery


def load_local_config():
    if os.path.exists(LOCAL_CONFIG):
        try:
            with open(LOCAL_CONFIG, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}
    return {}


def find_ffmpeg(explicit=None):
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for var in ("VIDITOR_FFMPEG", "FFMPEG"):
        value = os.environ.get(var)
        if value and os.path.exists(value):
            return value
    found = shutil.which("ffmpeg")
    if found:
        return found
    configured = load_local_config().get("ffmpeg")
    if configured and os.path.exists(configured):
        return configured
    return None


def find_ffprobe(ffmpeg=None, explicit=None):
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for var in ("VIDITOR_FFPROBE", "FFPROBE"):
        value = os.environ.get(var)
        if value and os.path.exists(value):
            return value
    if ffmpeg:
        name = "ffprobe.exe" if ffmpeg.lower().endswith(".exe") else "ffprobe"
        sibling = os.path.join(os.path.dirname(os.path.abspath(ffmpeg)), name)
        if os.path.isfile(sibling):
            return sibling
    return shutil.which("ffprobe")


def ffmpeg_version(ffmpeg):
    try:
        out = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    except OSError as exc:
        raise TreatError("cannot run ffmpeg %s: %s" % (ffmpeg, exc))
    first = (out.stdout or "").splitlines()[0] if out.stdout else ""
    match = re.match(r"ffmpeg version (\S+)", first)
    return match.group(1) if match else (first.strip() or "unknown")


def probe(ffprobe, path):
    cmd = [ffprobe, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
    except OSError as exc:
        raise TreatError("cannot run ffprobe %s: %s" % (ffprobe, exc))
    if out.returncode != 0:
        raise TreatError("ffprobe failed for %s: %s" % (path, (out.stderr or "").strip()))
    try:
        return json.loads(out.stdout)
    except ValueError as exc:
        raise TreatError("ffprobe returned invalid JSON for %s: %s" % (path, exc))


def _stream(probe_doc, codec_type):
    for stream in probe_doc.get("streams") or []:
        if stream.get("codec_type") == codec_type:
            return stream
    return None


def _media_duration(probe_doc, stream):
    for value in ((probe_doc.get("format") or {}).get("duration"),
                  (stream or {}).get("duration")):
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration) and duration > 0:
            return duration
    return 0.0


def _stream_duration(stream):
    """The stream's own duration only (never the container's)."""
    try:
        duration = float((stream or {}).get("duration"))
    except (TypeError, ValueError):
        return 0.0
    return duration if math.isfinite(duration) and duration > 0 else 0.0


def _fraction(text):
    try:
        num, den = str(text).split("/", 1)
        den = float(den)
        return float(num) / den if den else 0.0
    except (TypeError, ValueError):
        try:
            return float(text)
        except (TypeError, ValueError):
            return 0.0


# --------------------------------------------------------------------------
# recipe validation


def _validate_encode(enc, name):
    _require(isinstance(enc, dict), "%s: must be an object" % name)
    for key in ("width", "height"):
        value = enc.get(key)
        _require(isinstance(value, int) and not isinstance(value, bool) and value > 0
                 and value % 2 == 0, "%s.%s: must be a positive even integer" % (name, key))
    fps = _number(enc.get("fps"), name + ".fps")
    _require(fps > 0, "%s.fps: must be positive" % name)
    _require(enc.get("vcodec") == "libx264", "%s.vcodec: first slice supports libx264 only" % name)
    _require(isinstance(enc.get("preset"), str) and enc["preset"], "%s.preset: required" % name)
    crf = enc.get("crf")
    _require(isinstance(crf, int) and not isinstance(crf, bool) and 0 <= crf <= 51,
             "%s.crf: must be an integer 0-51" % name)
    _require(enc.get("pix_fmt") == "yuv420p", "%s.pix_fmt: must be yuv420p" % name)
    _require(enc.get("profile") in ("high", "main"),
             "%s.profile: must be high or main" % name)
    _require(enc.get("color") == "bt709/tv", "%s.color: must be bt709/tv" % name)
    _require(enc.get("acodec") == "aac", "%s.acodec: must be aac" % name)
    _require(isinstance(enc.get("audio_bitrate"), str) and enc["audio_bitrate"],
             "%s.audio_bitrate: required" % name)
    _require(enc.get("audio_rate") == 48000, "%s.audio_rate: must be 48000" % name)
    _require(enc.get("channels") == 2, "%s.channels: must be 2" % name)
    for key, default in (("gop", 60), ("bframes", 2)):
        value = enc.get(key, default)
        _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                 "%s.%s: must be a non-negative integer" % (name, key))
        enc[key] = value
    enc["faststart"] = bool(enc.get("faststart", True))


def load_look(looks_dir, look, recipe_lut_sha):
    _require(isinstance(look, dict), "look: must be an object")
    look_id = look.get("id")
    _require(isinstance(look_id, str) and LOOK_ID_RE.match(look_id),
             "look.id: invalid look id")
    version = look.get("version")
    _require(isinstance(version, int) and not isinstance(version, bool) and version >= 1,
             "look.version: must be a positive integer")
    lut_sha = look.get("lut_sha256")
    _require(isinstance(lut_sha, str) and re.match(r"^[0-9a-f]{64}$", lut_sha),
             "look.lut_sha256: must be 64 lowercase hex characters")
    _require(lut_sha == recipe_lut_sha, "look.lut_sha256: recipe mismatch")

    look_dir = os.path.join(looks_dir, look_id, "v%d" % version)
    spec_path = os.path.join(look_dir, "spec.json")
    _require(os.path.exists(spec_path), "look registry: missing %s" % spec_path)
    spec = load_json(spec_path)
    _require(spec.get("schema") == "viditor.look/v1", "look spec: schema must be viditor.look/v1")
    _require(spec.get("id") == look_id and spec.get("version") == version,
             "look spec: id/version do not match the recipe")
    lut = spec.get("lut") or {}
    cube_file = lut.get("file")
    _require(isinstance(cube_file, str) and CUBE_FILE_RE.match(cube_file),
             "look spec: lut.file must be a plain .cube filename")
    _require(lut.get("sha256") == lut_sha, "look spec: lut.sha256 does not match the recipe")
    cube_path = os.path.join(look_dir, cube_file)
    _require(os.path.exists(cube_path), "look registry: missing LUT %s" % cube_path)
    actual = sha256_file(cube_path)
    _require(actual == lut_sha,
             "LUT SHA-256 mismatch: got %s, recipe pins %s" % (actual, lut_sha))
    post = spec.get("post") or []
    _require(isinstance(post, list), "look spec: post must be a list")
    for item in post:
        _require(isinstance(item, str) and POST_FILTER_RE.match(item),
                 "look spec: unsupported post filter %r (only unsharp=... is allowed)" % (item,))
    return spec, cube_path, look_dir


def parse_sources(raw_sources):
    sources = {}
    for item in raw_sources or []:
        for piece in str(item).split(","):
            piece = piece.strip()
            if not piece:
                continue
            _require("=" in piece, "--sources entry %r: expected key=path" % piece)
            key, path = piece.split("=", 1)
            key = key.strip().lower()
            path = path.strip()
            _require(key in ("video", "audio"), "sources: unknown key %r (use video, audio)" % key)
            _require(key not in sources, "sources: %s given twice" % key)
            sources[key] = os.path.abspath(path)
    _require(set(sources) == {"video", "audio"},
             "--sources must provide exactly video=<file> and audio=<file>")
    for key, path in sources.items():
        _require(os.path.isfile(path), "source %s: file not found: %s" % (key, path))
    return sources


def validate_sync_doc(doc, expected_offset, label):
    _require(isinstance(doc, dict), "%s: must be an object" % label)
    _require(doc.get("schema") == "coreback.sync/v1", "%s: schema must be coreback.sync/v1" % label)
    offset = _number(doc.get("offset_s"), label + ".offset_s")
    _require(abs(offset - expected_offset) <= 0.001,
             "%s: offset_s %s does not match the recipe's %s" % (label, offset, expected_offset))
    windows = doc.get("windows")
    if not isinstance(windows, list):
        windows = ((doc.get("verification") or {}).get("windows"))
    _require(isinstance(windows, list) and len(windows) >= MIN_SYNC_WINDOWS,
             "%s: multi-window evidence required (at least %d windows; one window is not enough)"
             % (label, MIN_SYNC_WINDOWS))
    valid = []
    for window in windows:
        if not isinstance(window, dict):
            continue
        try:
            corr = float(window.get("corr"))
            off = float(window.get("offset_s"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(corr) and math.isfinite(off) and corr >= SYNC_MIN_CORR:
            valid.append((off, corr))
    _require(len(valid) >= MIN_SYNC_WINDOWS,
             "%s: only %d window(s) with correlation >= %.2f; need at least %d"
             % (label, len(valid), SYNC_MIN_CORR, MIN_SYNC_WINDOWS))
    offs = [off for off, _ in valid]
    spread_ms = (max(offs) - min(offs)) * 1000.0
    _require(spread_ms <= SYNC_MAX_SPREAD_MS,
             "%s: valid windows disagree (spread %.1f ms > %.0f ms)"
             % (label, spread_ms, SYNC_MAX_SPREAD_MS))
    median = statistics.median(offs)
    _require(abs(median - offset) * 1000.0 <= SYNC_MEDIAN_MATCH_MS,
             "%s: window median %s s differs from chosen offset %s s by more than %.0f ms"
             % (label, median, offset, SYNC_MEDIAN_MATCH_MS))
    drift = doc.get("drift_ppm")
    if drift is None:
        drift = (doc.get("summary") or {}).get("drift_ppm")
    if drift is not None:
        drift = _number(drift, label + ".drift_ppm")
        _require(abs(drift) <= SYNC_MAX_DRIFT_PPM,
                 "%s: drift %.1f ppm exceeds %.0f ppm" % (label, drift, SYNC_MAX_DRIFT_PPM))
    return {"windows_total": len(windows), "windows_valid": len(valid),
            "spread_ms": round(spread_ms, 1), "median_offset_s": round(median, 4),
            "drift_ppm": drift}


def validate_recipe(recipe, sources, looks_dir, sync_path, ffprobe):
    _require(isinstance(recipe, dict), "treatment: must be a JSON object")
    _require(recipe.get("schema") == "coreback.treatment/v1",
             "treatment.schema: must be coreback.treatment/v1")
    set_id = recipe.get("set_id")
    _require(isinstance(set_id, str) and re.match(r"^set-[0-9a-f]{16}$", set_id),
             "treatment.set_id: must look like set-<16 hex>")
    treatment_id = recipe.get("treatment_id")
    _require(isinstance(treatment_id, str) and re.match(r"^t-[0-9a-f]{16}$", treatment_id),
             "treatment.treatment_id: must look like t-<16 hex>")
    _require(recipe.get("status") == "requested",
             "treatment.status: treat.py renders a 'requested' recipe")
    _require(recipe.get("outputs") in (None, {}),
             "treatment.outputs: the requested recipe must not already carry outputs")

    # Recipe determinant -> id.  A changed look hash/encode/timeline is a new
    # treatment, never a silent overwrite of an old one.
    expected_id = compute_treatment_id(recipe)
    _require(expected_id == treatment_id,
             "treatment_id %s does not match the recipe determinant (%s); "
             "a changed recipe needs a new treatment id" % (treatment_id, expected_id))

    look = recipe.get("look") or {}
    look_spec, cube_path, look_dir = load_look(looks_dir, look, look.get("lut_sha256"))

    timeline = recipe.get("timeline") or {}
    _require(timeline.get("kind") == "full",
             "timeline.kind: only the full camera timeline is supported (no editorial cuts)")
    _require(timeline.get("time_base") == "camera", "timeline.time_base: must be camera")
    start_s = _number(timeline.get("start_s"), "timeline.start_s")
    end_s = _number(timeline.get("end_s"), "timeline.end_s")
    _require(abs(start_s) <= 1e-9, "timeline.start_s: must be 0 (full camera timeline)")
    _require(end_s > 0, "timeline.end_s: must be positive")

    sync = recipe.get("sync") or {}
    offset = _number(sync.get("offset_s"), "sync.offset_s")
    _require(offset >= 0, "sync.offset_s: must not be negative")
    _require(offset < end_s - 2.0, "sync.offset_s: leaves too little audio overlap")
    method = sync.get("method")
    _require(isinstance(method, str) and method.strip(), "sync.method: required")
    confidence = _number(sync.get("confidence"), "sync.confidence")
    _require(confidence >= SYNC_MIN_CONFIDENCE,
             "sync.confidence %.3f is below %.2f; the sync was not trusted" %
             (confidence, SYNC_MIN_CONFIDENCE))
    _number(sync.get("drift_ppm"), "sync.drift_ppm")

    audio_policy = recipe.get("audio") or {}
    _require(audio_policy.get("source") == "voice",
             "audio.source: must be voice (dedicated mic)")
    _require(audio_policy.get("camera_audio") == "excluded",
             "audio.camera_audio: must be excluded")

    encode = dict(recipe.get("encode") or {})
    review_encode = dict(recipe.get("review_encode") or {})
    _validate_encode(encode, "encode")
    _validate_encode(review_encode, "review_encode")
    poster = recipe.get("poster") or {}
    poster_at = _number(poster.get("at_s"), "poster.at_s")
    _require(0 <= poster_at < end_s, "poster.at_s: must be inside the timeline")

    # Multi-window sync evidence: either --sync <set sync.json> or sync.windows.
    if sync_path:
        sync_doc = load_json(sync_path)
        sync_evidence = validate_sync_doc(sync_doc, offset, os.path.basename(sync_path))
    elif isinstance(sync.get("windows"), list):
        sync_evidence = validate_sync_doc(
            {"schema": "coreback.sync/v1", "offset_s": offset,
             "windows": sync.get("windows"), "drift_ppm": sync.get("drift_ppm"),
             "summary": sync.get("summary")}, offset, "recipe.sync")
    else:
        raise TreatError("sync evidence required: pass --sync <set sync.json> with "
                         "the multi-window table, or include sync.windows in the recipe")

    # Originals: first slice is exactly one video camera original + one voice
    # original.  Media ids are content SHA-256s, so the files must hash to them.
    originals = recipe.get("originals")
    _require(isinstance(originals, list) and len(originals) == 2,
             "originals: the first slice needs exactly two members (video + voice)")
    by_bucket = {}
    for original in originals:
        _require(isinstance(original, dict), "originals: each member must be an object")
        bucket = original.get("bucket")
        media_id = original.get("media_id")
        _require(bucket in ("video", "voice"), "originals: bucket must be video or voice")
        _require(bucket not in by_bucket, "originals: duplicate bucket %s" % bucket)
        _require(isinstance(media_id, str) and MEDIA_ID_RE.match(media_id),
                 "originals.%s.media_id: invalid" % bucket)
        by_bucket[bucket] = media_id
    _require(set(by_bucket) == {"video", "voice"}, "originals: need video + voice")
    input_hashes = {"video": sha256_file(sources["video"]),
                    "audio": sha256_file(sources["audio"])}
    _require(input_hashes["video"] == by_bucket["video"],
             "video source SHA-256 %s does not match the video original %s"
             % (input_hashes["video"], by_bucket["video"]))
    _require(input_hashes["audio"] == by_bucket["voice"],
             "audio source SHA-256 %s does not match the voice original %s"
             % (input_hashes["audio"], by_bucket["voice"]))

    video_probe = probe(ffprobe, sources["video"])
    vstream = _stream(video_probe, "video")
    _require(vstream is not None, "video source has no video stream")
    video_duration = _media_duration(video_probe, vstream)
    video_stream_duration = _stream_duration(vstream)
    _require(abs(video_duration - end_s) <= 0.25,
             "video duration %.3f s does not match timeline.end_s %.3f s"
             % (video_duration, end_s))
    audio_probe = probe(ffprobe, sources["audio"])
    astream = _stream(audio_probe, "audio")
    _require(astream is not None, "dedicated audio source has no audio stream")
    audio_duration = _media_duration(audio_probe, astream)
    _require(audio_duration > 0, "dedicated audio duration is unknown")
    overlap = min(end_s, offset + audio_duration) - offset
    _require(overlap >= 2.0,
             "audio overlap with the camera timeline is only %.2f s; cannot verify sync"
             % overlap)

    return {
        "set_id": set_id,
        "treatment_id": treatment_id,
        "look_spec": look_spec,
        "cube_path": cube_path,
        "look_dir": look_dir,
        "encode": encode,
        "review_encode": review_encode,
        "poster_at": poster_at,
        "offset": offset,
        "start_s": start_s,
        "end_s": end_s,
        "video_duration": video_duration,
        "video_stream_duration": video_stream_duration,
        "audio_duration": audio_duration,
        "overlap": overlap,
        "sync_evidence": sync_evidence,
        "input_hashes": input_hashes,
        "input_sizes": {"video": os.path.getsize(sources["video"]),
                        "audio": os.path.getsize(sources["audio"])},
        "originals": by_bucket,
        "video_stream": vstream,
        "audio_stream": astream,
    }


# --------------------------------------------------------------------------
# command construction


def build_video_filter(ctx, enc):
    parts = [
        "[0:v:0]fps=%s" % fmt_num(float(enc["fps"])),
        "scale=%d:%d:flags=lanczos:in_color_matrix=bt601:in_range=full:"
        "out_color_matrix=bt709:out_range=tv" % (enc["width"], enc["height"]),
        "setsar=1",
        "lut3d=file=%s:interp=tetrahedral" % os.path.basename(ctx["cube_path"]),
        "format=yuv420p",
    ]
    parts.extend(ctx["look_spec"].get("post") or [])
    # The phone source is tagged full-range BT.601/smpte170m. The scale filter
    # converts pixels to BT.709 limited, but the frames keep the source's
    # primaries/transfer metadata through the graph; ffmpeg 9's libx264 then
    # writes smpte170m into the SPS even when x264-params ask for bt709.
    # setparams makes the frame carry the BT.709 tags so the encoder SPS and
    # container agree with the actual pixels.
    parts.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    return ",".join(parts) + "[v]"


def build_audio_filter(ctx):
    offset_ms = int(round(ctx["offset"] * 1000.0))
    return (
        "[1:a:0]aresample=48000:async=1:first_pts=0,"
        "adelay=%d:all=1,apad=whole_dur=%.3f,atrim=start=0:end=%.3f,"
        "asetpts=PTS-STARTPTS[aud]"
        % (offset_ms, ctx["end_s"], ctx["end_s"])
    )


def build_command(ffmpeg, sources, out_path, encode, ctx, title, comment):
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "warning",
        "-i", sources["video"],
        "-i", sources["audio"],
        "-filter_complex", build_video_filter(ctx, encode) + ";" + build_audio_filter(ctx),
        "-map", "[v]", "-map", "[aud]",
        "-t", "%.3f" % ctx["end_s"],
        "-c:v", encode["vcodec"],
        "-preset", encode["preset"],
        "-crf", str(encode["crf"]),
        "-profile:v", encode["profile"],
        "-pix_fmt", encode["pix_fmt"],
        "-g", str(encode["gop"]),
        "-bf", str(encode["bframes"]),
        # FFmpeg 9's mp4 muxer/encoder does not copy colour_primaries and
        # colour_transfer from the output options into the H.264 stream, so
        # tag them through libx264 as well as through the output options.
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
    ]
    if encode.get("faststart", True):
        cmd += ["-movflags", "+faststart"]
    cmd += [
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", encode["acodec"],
        "-b:a", encode["audio_bitrate"],
        "-ar", str(encode["audio_rate"]),
        "-ac", str(encode["channels"]),
        "-map_metadata", "-1",
        "-metadata", "title=" + title,
        "-metadata", "comment=" + comment,
        out_path,
    ]
    return cmd


def build_poster_command(ffmpeg, working_path, poster_path, ctx):
    return [ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "warning",
            "-ss", "%.3f" % ctx["poster_at"], "-i", working_path,
            "-frames:v", "1", "-q:v", "1", "-update", "1", poster_path]


def quote_cmd(cmd):
    return " ".join('"%s"' % part if (" " in part or part == "") else part for part in cmd)


def run_command(cmd, cwd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("cwd: %s\n%s\n\n" % (cwd, quote_cmd(cmd)))
        log.flush()
        try:
            proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            return 127, time.time() - started
    return proc.returncode, time.time() - started


# --------------------------------------------------------------------------
# audio verification (stdlib only)


def _decode_pcm(ffmpeg, path, sr=AUDIO_SR):
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", path, "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True)
    except OSError as exc:
        raise TreatError("cannot run ffmpeg to decode audio: %s" % exc)
    if out.returncode != 0:
        raise TreatError("ffmpeg could not decode %s: %s"
                         % (path, out.stderr.decode("utf-8", "replace").strip()[-400:]))
    samples = array.array("h")
    samples.frombytes(out.stdout[:len(out.stdout) - (len(out.stdout) % 2)])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _rms(samples):
    if not samples:
        return 0.0
    total = 0.0
    for value in samples:
        total += float(value) * float(value)
    return math.sqrt(total / len(samples)) / 32768.0


def _decimate(samples, factor=AUDIO_DECIMATE):
    count = len(samples) // factor
    out = [0.0] * count
    for i in range(count):
        base = i * factor
        total = 0.0
        for j in range(factor):
            total += samples[base + j]
        out[i] = total / (factor * 32768.0)
    return out


def _first_diff(values):
    return [values[i + 1] - values[i] for i in range(len(values) - 1)]


def _measure_window(out_dec, mic_dec, rate, t0, window_s, offset):
    pad_s = AUDIO_PAD_S
    m = int(round(pad_s * rate))
    n = int(round(window_s * rate))
    e_start = int(round((t0 - pad_s) * rate))
    r_start = int(round((t0 - offset - pad_s) * rate))
    if e_start < 0 or r_start < 0:
        return None
    enc = out_dec[e_start:e_start + 2 * m + n + 1]
    ref = mic_dec[r_start:r_start + 2 * m + n + 1]
    length = min(len(enc), len(ref))
    if length < 2 * m + n + 1:
        return None
    enc = enc[:length]
    ref = ref[:length]
    ed = _first_diff(enc)
    rd = _first_diff(ref)
    nn = length - 1 - 2 * m
    if nn <= 0:
        return None
    b = rd[m:m + nn]
    nb = 0.0
    for value in b:
        nb += value * value
    if nb <= 1e-18:
        return None
    prefix = [0.0] * (len(ed) + 1)
    running = 0.0
    for i, value in enumerate(ed):
        running += value * value
        prefix[i + 1] = running
    best_lag = 0
    best_coef = -2.0
    for lag in range(-m, m + 1):
        start = m + lag
        if start < 0 or start + nn > len(ed):
            continue
        a = ed[start:start + nn]
        dot = 0.0
        for x, y in zip(a, b):
            dot += x * y
        na = prefix[start + nn] - prefix[start]
        if na <= 1e-18:
            continue
        coef = dot / math.sqrt(na * nb)
        if coef > best_coef:
            best_coef = coef
            best_lag = lag
    return {"residual_lag_ms": round(best_lag / rate * 1000.0, 1),
            "correlation": round(best_coef, 3)}


def _pick_windows(mic_dec, rate, ctx):
    """Pick one high-energy window near each end of the usable overlap."""
    offset = ctx["offset"]
    overlap_start = offset
    overlap_end = min(ctx["end_s"], offset + ctx["audio_duration"])
    overlap = overlap_end - overlap_start
    pad_s = min(AUDIO_PAD_S, overlap / 20.0)
    lo = overlap_start + pad_s
    hi = overlap_end - 2 * pad_s
    if hi - lo < 1.0:
        return []
    window_s = min(8.0, max(1.0, overlap / 4.0))
    if hi - lo <= window_s * 1.05:
        starts = [lo]
    else:
        third = (hi - lo) / 3.0
        starts = []
        for region_start, region_end in ((lo, lo + third), (hi - third, hi)):
            latest = max(region_start, region_end - window_s)
            candidates = []
            step = max(0.5, window_s / 4.0)
            t = region_start
            while t <= latest + 1e-9:
                candidates.append(t)
                t += step
            if latest > candidates[-1] + 1e-6:
                candidates.append(latest)
            best = None
            for candidate in candidates:
                # The candidate is an output-timeline time; the mic signal
                # lives at output time minus offset.
                a = int(round((candidate - offset) * rate))
                b = int(round((candidate + window_s - offset) * rate))
                seg = mic_dec[a:b]
                if len(seg) < int(window_s * rate * 0.8):
                    continue
                energy = 0.0
                for value in seg:
                    energy += value * value
                if best is None or energy > best[0]:
                    best = (energy, candidate)
            if best is not None:
                starts.append(best[1])
    return [(round(t, 3), round(window_s, 3)) for t in starts]


def verify_audio(ffmpeg, output_path, mic_dec, ctx):
    out_raw = _decode_pcm(ffmpeg, output_path)
    out_dec = _decimate(out_raw)
    rate = AUDIO_RATE
    windows = []
    for t0, window_s in _pick_windows(mic_dec, rate, ctx):
        measured = _measure_window(out_dec, mic_dec, rate, t0, window_s, ctx["offset"])
        if measured is None:
            continue
        measured["window_start_s"] = t0
        measured["window_s"] = window_s
        windows.append(measured)

    checks = {}
    checks["audio_windows_measured"] = len(windows) >= 1
    for window in windows:
        checks["audio_residual_lt_50ms"] = (
            checks.get("audio_residual_lt_50ms", True)
            and abs(window["residual_lag_ms"]) <= AUDIO_MAX_ABS_LAG_MS)
        checks["audio_corr_gt_0_80"] = (
            checks.get("audio_corr_gt_0_80", True)
            and window["correlation"] >= AUDIO_MIN_CORR)
    if not windows:
        checks["audio_residual_lt_50ms"] = False
        checks["audio_corr_gt_0_80"] = False

    # Both ends: before the mic starts and after the mic ends the output must be
    # padded silence, not camera audio and not a looped tail.
    overall = _rms(out_dec)
    offset = ctx["offset"]
    mic_end = offset + ctx["audio_duration"]
    checks["audio_pre_offset_silent"] = True
    checks["audio_tail_padded_silent"] = True
    pre_rms = None
    tail_rms = None
    if offset >= 1.0:
        pre_end = int((offset - 0.30) * AUDIO_SR)
        if pre_end >= AUDIO_SR // 2:
            pre = out_raw[:pre_end]
            pre_rms = round(_rms(pre), 5)
            limit = max(0.01, 0.10 * overall)
            checks["audio_pre_offset_silent"] = pre_rms <= limit
    if ctx["end_s"] - (mic_end + 0.30) >= 0.30:
        tail_start = int((mic_end + 0.30) * AUDIO_SR)
        if tail_start < len(out_raw) - int(0.30 * AUDIO_SR):
            tail = out_raw[tail_start:]
            tail_rms = round(_rms(tail), 5)
            limit = max(0.01, 0.10 * overall)
            checks["audio_tail_padded_silent"] = tail_rms <= limit

    residual = max((abs(w["residual_lag_ms"]) for w in windows), default=None)
    correlation = min((w["correlation"] for w in windows), default=None)
    return {
        "windows": windows,
        "audio_residual_lag_ms": residual,
        "audio_correlation": correlation,
        "leading_silence_rms": pre_rms,
        "trailing_silence_rms": tail_rms,
        "checks": checks,
    }


# --------------------------------------------------------------------------
# output verification


def _count_frames(ffprobe, path):
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
        return int((out.stdout or "").strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return 0


def verify_video(ffprobe, path, encode, ctx):
    pr = probe(ffprobe, path)
    vstream = _stream(pr, "video")
    astream = _stream(pr, "audio")
    checks = {}
    if vstream is None:
        checks["video_stream"] = False
        return {"checks": checks, "probe": pr, "video": None, "audio": None,
                "duration_s": 0.0, "frame_count": 0}
    duration = _media_duration(pr, vstream)
    fps = float(encode["fps"])
    frame_count = int(vstream.get("nb_frames") or 0)
    if frame_count <= 0:
        frame_count = _count_frames(ffprobe, path)
    # The container may outlast the picture when its audio (or another stream)
    # is longer: e.g. a phone clip whose container is 613.717 s while its video
    # stream ends at 613.671 s.  `fps=<fps>` can only emit frames for the
    # picture span, so the expectation follows min(end_s, video stream
    # duration); the +/-1 tolerance below stays unchanged.  Without a usable
    # stream duration (e.g. Matroska without a DURATION tag) this is end_s.
    picture_end = ctx["end_s"]
    if ctx.get("video_stream_duration"):
        picture_end = min(picture_end, ctx["video_stream_duration"])
    expected_frames = int(round(picture_end * fps))
    checks.update({
        "video_stream": True,
        "resolution": vstream.get("width") == encode["width"]
        and vstream.get("height") == encode["height"],
        "fps": abs(_fraction(vstream.get("avg_frame_rate")) - fps) < 0.01,
        "codec_h264": vstream.get("codec_name") == "h264",
        "pix_fmt_yuv420p": vstream.get("pix_fmt") == "yuv420p",
        "profile": str(vstream.get("profile", "")).lower() == encode["profile"].lower(),
        "color_bt709_tv": (vstream.get("color_range") == "tv"
                           and vstream.get("color_space") == "bt709"
                           and vstream.get("color_primaries") == "bt709"
                           and vstream.get("color_transfer") == "bt709"),
        "audio_stream": astream is not None,
        "audio_aac_48k_stereo": (astream is not None
                                 and astream.get("codec_name") == "aac"
                                 and str(astream.get("sample_rate")) == "48000"
                                 and int(astream.get("channels") or 0) == 2),
        "duration_within_tolerance": abs(duration - ctx["end_s"]) <= DURATION_TOLERANCE_S,
        "frame_count_matches": abs(frame_count - expected_frames) <= 1,
    })
    return {
        "checks": checks,
        "duration_s": round(duration, 3),
        "frame_count": frame_count,
        "expected_frames": expected_frames,
        "video": {k: vstream.get(k) for k in (
            "codec_name", "profile", "width", "height", "avg_frame_rate",
            "r_frame_rate", "nb_frames", "pix_fmt", "color_range", "color_space",
            "color_primaries", "color_transfer")},
        "audio": ({k: astream.get(k) for k in (
            "codec_name", "sample_rate", "channels", "bit_rate")} if astream else None),
    }


def verify_poster(ffprobe, path, encode):
    pr = probe(ffprobe, path)
    stream = _stream(pr, "video")
    checks = {"poster_exists": os.path.getsize(path) > 0, "poster_stream": stream is not None}
    if stream is not None:
        checks["poster_dimensions"] = (stream.get("width") == encode["width"]
                                       and stream.get("height") == encode["height"])
    return {"checks": checks, "width": (stream or {}).get("width"),
            "height": (stream or {}).get("height")}


# --------------------------------------------------------------------------
# result assembly


def r2_key(recipe, name):
    return "derived/sets/%s/%s/%s" % (recipe["set_id"], recipe["treatment_id"], name)


def output_entry(path, key, duration=None):
    entry = {"key": key, "sha256": sha256_file(path), "size_bytes": os.path.getsize(path)}
    if duration is not None:
        entry["duration_s"] = round(duration, 3)
    return entry


def write_result(out_dir, doc):
    path = os.path.join(out_dir, "result.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def render(ffmpeg, ffprobe, sources, out_dir, recipe, ctx, rendered_by):
    working = os.path.join(out_dir, "working-1080p.mp4")
    review = os.path.join(out_dir, "review-720p.mp4")
    poster = os.path.join(out_dir, "poster.jpg")
    logs = os.path.join(out_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    started_at = utcnow()
    t_start = time.time()
    command_log = []
    version = ffmpeg_version(ffmpeg)

    def failed(error, extra=None):
        doc = {
            "schema": "coreback.treatment-result/v1",
            "set_id": recipe["set_id"],
            "treatment_id": recipe["treatment_id"],
            "status": "failed",
            "outputs": None,
            "error": error,
            "verification": {"all_ok": False, "tool": TOOL},
            "render": {"ffmpeg": version, "tool": TOOL,
                       "started_at": started_at, "finished_at": utcnow(),
                       "elapsed_s": round(time.time() - t_start, 1)},
            "rendered_by": rendered_by,
            "finished_at": utcnow(),
        }
        if extra:
            doc.update(extra)
        write_result(out_dir, doc)
        return doc

    titles = {
        "working": "Working master %s - Crisp Cool v1" % recipe["treatment_id"],
        "review": "Review proxy %s - Crisp Cool v1" % recipe["treatment_id"],
    }
    comment = ("coreback treatment %s; set %s; look %s@%s; lut %s; full camera "
               "timeline; dedicated mic; offset %+.3fs"
               % (recipe["treatment_id"], recipe["set_id"],
                  recipe["look"]["id"], recipe["look"]["version"],
                  recipe["look"]["lut_sha256"], ctx["offset"]))

    actual_working_cmd = None
    for label, final_path, enc, encode_key in (
            ("working", working, ctx["encode"], "working"),
            ("review", review, ctx["review_encode"], "review")):
        # Keep the .mp4 extension so ffmpeg can choose the muxer; the suffix
        # still marks an incomplete render that must never be treated as final.
        partial = final_path[:-len(".mp4")] + ".partial.mp4"
        cmd = build_command(ffmpeg, sources, partial, enc, ctx,
                            titles[encode_key], comment)
        if label == "working":
            actual_working_cmd = cmd
        command_log.append("## %s\ncwd: %s\n%s\n" % (label, ctx["look_dir"], quote_cmd(cmd)))
        print("rendering %s (%dx%d, %s, crf %d)..."
              % (label, enc["width"], enc["height"], enc["preset"], enc["crf"]), flush=True)
        rc, elapsed = run_command(cmd, ctx["look_dir"], os.path.join(logs, label + ".log"))
        print("  %s rc=%d %.1fs" % (label, rc, elapsed), flush=True)
        if rc != 0:
            try:
                os.remove(partial)
            except OSError:
                pass
            return failed("ffmpeg %s encode failed with exit code %d (see logs/%s.log)"
                          % (label, rc, label))
        os.replace(partial, final_path)

    poster_partial = poster + ".partial.jpg"
    cmd = build_poster_command(ffmpeg, working, poster_partial, ctx)
    command_log.append("## poster\n%s\n" % quote_cmd(cmd))
    rc, elapsed = run_command(cmd, ctx["look_dir"], os.path.join(logs, "poster.log"))
    if rc != 0 or not os.path.exists(poster_partial):
        return failed("ffmpeg poster extraction failed with exit code %d" % rc)
    os.replace(poster_partial, poster)

    return verify_and_record(ffmpeg, ffprobe, out_dir, recipe, ctx, rendered_by,
                             started_at, t_start, version, command_log, reused=False,
                             actual_working_cmd=actual_working_cmd)


def verify_and_record(ffmpeg, ffprobe, out_dir, recipe, ctx, rendered_by,
                      started_at, t_start, version, command_log, reused,
                      actual_working_cmd=None):
    working = os.path.join(out_dir, "working-1080p.mp4")
    review = os.path.join(out_dir, "review-720p.mp4")
    poster = os.path.join(out_dir, "poster.jpg")
    for path, label in ((working, "working-1080p.mp4"), (review, "review-720p.mp4"),
                        (poster, "poster.jpg")):
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            doc = {
                "schema": "coreback.treatment-result/v1",
                "set_id": recipe["set_id"], "treatment_id": recipe["treatment_id"],
                "status": "failed", "outputs": None,
                "error": "missing output %s" % label,
                "verification": {"all_ok": False, "tool": TOOL},
                "render": {"ffmpeg": version, "tool": TOOL, "started_at": started_at,
                           "finished_at": utcnow(),
                           "elapsed_s": round(time.time() - t_start, 1)},
                "rendered_by": rendered_by, "finished_at": utcnow(),
            }
            write_result(out_dir, doc)
            return doc

    mic_raw = _decode_pcm(ffmpeg, os.path.abspath(ctx["sources"]["audio"]))
    mic_dec = _decimate(mic_raw)
    verification = {"all_ok": False, "tool": TOOL, "ffmpeg": version,
                    "checks": {}, "audio_windows": {}}
    checks = verification["checks"]
    outputs = {}
    probed = {}
    for key, path, enc, name in (
            ("working", working, ctx["encode"], "working-1080p.mp4"),
            ("review", review, ctx["review_encode"], "review-720p.mp4")):
        v = verify_video(ffprobe, path, enc, ctx)
        a = verify_audio(ffmpeg, path, mic_dec, ctx)
        for check, value in v["checks"].items():
            checks["%s_%s" % (key, check)] = bool(value)
        for check, value in a["checks"].items():
            checks["%s_%s" % (key, check)] = bool(value)
        verification["audio_windows"][key] = a["windows"]
        probed[key] = {k: v[k] for k in ("duration_s", "frame_count", "expected_frames",
                                         "video", "audio")}
        probed[key]["audio_residual_lag_ms"] = a["audio_residual_lag_ms"]
        probed[key]["audio_correlation"] = a["audio_correlation"]
        outputs[key] = output_entry(path, r2_key(recipe, name), v["duration_s"])
        verification["%s_frame_count" % key] = v["frame_count"]
        verification["%s_audio_residual_lag_ms" % key] = a["audio_residual_lag_ms"]
        verification["%s_audio_correlation" % key] = a["audio_correlation"]
        print("  verified %s: %s duration=%.3fs frames=%d audio_lag=%sms corr=%s"
              % (key, "ok" if all(v["checks"].values()) and all(a["checks"].values()) else "FAIL",
                 v["duration_s"], v["frame_count"], a["audio_residual_lag_ms"],
                 a["audio_correlation"]), flush=True)

    poster_check = verify_poster(ffprobe, poster, ctx["encode"])
    for check, value in poster_check["checks"].items():
        checks[check] = bool(value)
    probed["poster"] = {"width": poster_check["width"], "height": poster_check["height"]}
    outputs["poster"] = output_entry(poster, r2_key(recipe, "poster.jpg"))

    lags = [w["residual_lag_ms"] for ws in verification["audio_windows"].values() for w in ws]
    corrs = [w["correlation"] for ws in verification["audio_windows"].values() for w in ws]
    verification["audio_residual_lag_ms"] = (max((abs(v) for v in lags), default=None))
    verification["audio_correlation"] = (min(corrs) if corrs else None)
    verification["frame_count"] = verification.get("working_frame_count")
    verification["all_ok"] = bool(checks) and all(checks.values())
    verification["probed"] = probed

    if command_log is None:
        command_log = []
    command_txt = os.path.join(out_dir, "command.txt")
    if command_log:
        with open(command_txt, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("viditor-treat/1  ffmpeg %s\n" % version)
            fh.write("set %s  treatment %s\n" % (recipe["set_id"], recipe["treatment_id"]))
            fh.write("look %s@%s  lut_sha256 %s\n\n"
                     % (recipe["look"]["id"], recipe["look"]["version"],
                        recipe["look"]["lut_sha256"]))
            for chunk in command_log:
                fh.write(chunk + "\n")

    finished_at = utcnow()
    elapsed = round(time.time() - t_start, 1)
    doc = {
        "schema": "coreback.treatment-result/v1",
        "set_id": recipe["set_id"],
        "treatment_id": recipe["treatment_id"],
        "status": "ready" if verification["all_ok"] else "failed",
        "outputs": outputs if verification["all_ok"] else outputs,
        "verification": verification,
        "render": {
            "tool": TOOL,
            "ffmpeg": version,
            "ffmpeg_path": ffmpeg,
            "look": {"id": recipe["look"]["id"], "version": recipe["look"]["version"],
                     "lut_sha256": recipe["look"]["lut_sha256"]},
            "inputs": {
                "video": {"path": ctx["sources"]["video"],
                          "sha256": ctx["input_hashes"]["video"],
                          "size_bytes": ctx["input_sizes"]["video"],
                          "duration_s": round(ctx["video_duration"], 3)},
                "audio": {"path": ctx["sources"]["audio"],
                          "sha256": ctx["input_hashes"]["audio"],
                          "size_bytes": ctx["input_sizes"]["audio"],
                          "duration_s": round(ctx["audio_duration"], 3)},
            },
            "sync": {"offset_s": ctx["offset"], "evidence": ctx["sync_evidence"]},
            "command": (actual_working_cmd if actual_working_cmd is not None
                        else _render_command_for_record(recipe, ctx)),
            "command_log": "command.txt",
            "cwd": ctx["look_dir"],
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_s": elapsed,
            "reused_existing_outputs": reused,
        },
        "rendered_by": rendered_by,
        "finished_at": finished_at,
    }
    if not verification["all_ok"]:
        bad = sorted(k for k, v in checks.items() if not v)
        doc["error"] = "verification failed: " + ", ".join(bad)
    write_result(out_dir, doc)
    return doc


def _render_command_for_record(recipe, ctx):
    """The exact ffmpeg argv used for the working encode (relative LUT path)."""
    enc = ctx["encode"]
    cmd = build_command("ffmpeg", ctx["sources"],
                        "working-1080p.mp4", enc, ctx,
                        "Working master %s - Crisp Cool v1" % recipe["treatment_id"],
                        "coreback treatment %s" % recipe["treatment_id"])
    return cmd


# --------------------------------------------------------------------------
# main


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render a coreback.treatment/v1 recipe (sync + look + dedicated audio).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--treatment", required=True, help="treatment recipe JSON")
    parser.add_argument("--sources", action="append", default=[],
                        help="video=<file>,audio=<file> (may be repeated)")
    parser.add_argument("--sync", default=None,
                        help="set sync.json (coreback.sync/v1 with the multi-window table)")
    parser.add_argument("--looks-dir", default=os.path.join(BASE_DIR, "looks"),
                        help="versioned look registry (default: ./looks)")
    parser.add_argument("--out-dir", required=True, help="directory for outputs/result")
    parser.add_argument("--ffmpeg", default=None, help="path to ffmpeg")
    parser.add_argument("--ffprobe", default=None, help="path to ffprobe")
    parser.add_argument("--rendered-by", default=None,
                        help="who ran the render (recorded in result.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print the ffmpeg command; render nothing")
    parser.add_argument("--verify-only", action="store_true",
                        help="skip ffmpeg encoding; verify existing outputs and write result.json")
    parser.add_argument("--force", action="store_true",
                        help="re-render over existing outputs/result")
    args = parser.parse_args(argv)

    try:
        sources = parse_sources(args.sources)
        ffmpeg = find_ffmpeg(args.ffmpeg)
        if not ffmpeg:
            raise TreatError("ffmpeg not found; pass --ffmpeg or set VIDITOR_FFMPEG")
        ffprobe = find_ffprobe(ffmpeg, args.ffprobe)
        if not ffprobe:
            raise TreatError("ffprobe not found next to ffmpeg; pass --ffprobe")
        recipe = load_json(args.treatment)
        looks_dir = os.path.abspath(args.looks_dir)
        ctx = validate_recipe(recipe, sources, looks_dir, args.sync, ffprobe)
        ctx["sources"] = sources
        out_dir = os.path.abspath(args.out_dir)
        rendered_by = (args.rendered_by or recipe.get("created_by")
                       or os.environ.get("USERNAME") or "local")
        result_path = os.path.join(out_dir, "result.json")

        if args.dry_run:
            cmd = build_command(ffmpeg, sources, os.path.join(out_dir, "working-1080p.mp4"),
                                ctx["encode"], ctx,
                                "Working master %s - Crisp Cool v1" % recipe["treatment_id"],
                                "coreback treatment %s" % recipe["treatment_id"])
            print("validated treatment %s (set %s)" % (recipe["treatment_id"], recipe["set_id"]))
            print("inputs: video sha256 %s; audio sha256 %s"
                  % (ctx["input_hashes"]["video"], ctx["input_hashes"]["audio"]))
            print("sync: offset %.3f s; %d/%d windows agree (spread %.1f ms)"
                  % (ctx["offset"], ctx["sync_evidence"]["windows_valid"],
                     ctx["sync_evidence"]["windows_total"],
                     ctx["sync_evidence"]["spread_ms"]))
            print("look: %s@%d lut %s"
                  % (recipe["look"]["id"], recipe["look"]["version"],
                     recipe["look"]["lut_sha256"]))
            print("timeline: full 0-%.3f s; dedicated audio at +%.3f s; camera audio excluded"
                  % (ctx["end_s"], ctx["offset"]))
            print(quote_cmd(cmd))
            return 0

        if args.verify_only:
            os.makedirs(out_dir, exist_ok=True)
            version = ffmpeg_version(ffmpeg)
            doc = verify_and_record(ffmpeg, ffprobe, out_dir, recipe, ctx, rendered_by,
                                    utcnow(), time.time(), version, [], reused=True)
            if doc["status"] != "ready":
                print("error: %s" % doc.get("error", "verification failed"), file=sys.stderr)
                return 1
            print("verified existing outputs: %s" % result_path)
            return 0

        # Idempotent: the same recipe + already-verified outputs is a no-op.
        if os.path.isdir(out_dir) and os.path.exists(result_path) and not args.force:
            old = load_json(result_path)
            if old.get("treatment_id") != recipe["treatment_id"]:
                raise TreatError(
                    "out-dir already holds a result for %s, not %s; use a new out-dir "
                    "or --force" % (old.get("treatment_id"), recipe["treatment_id"]))
            if old.get("status") == "ready":
                recorded = old.get("outputs") or {}
                intact = True
                for key, name in (("working", "working-1080p.mp4"),
                                  ("review", "review-720p.mp4"),
                                  ("poster", "poster.jpg")):
                    path = os.path.join(out_dir, name)
                    entry = recorded.get(key) or {}
                    if (not os.path.exists(path) or os.path.getsize(path) == 0
                            or sha256_file(path) != entry.get("sha256")):
                        intact = False
                        break
                if intact:
                    print("treatment %s already rendered and verified in %s; nothing to do"
                          % (recipe["treatment_id"], out_dir))
                    return 0
                raise TreatError(
                    "result.json says ready but outputs in %s are missing or changed; "
                    "pass --force to re-render" % out_dir)
        if os.path.isdir(out_dir) and not args.force:
            leftovers = [name for name in ("working-1080p.mp4", "review-720p.mp4",
                                           "poster.jpg")
                         if os.path.exists(os.path.join(out_dir, name))]
            if os.path.exists(result_path) and leftovers:
                raise TreatError(
                    "existing %s has status %r; pass --force to replace it"
                    % (result_path, load_json(result_path).get("status")))

        os.makedirs(out_dir, exist_ok=True)
        doc = render(ffmpeg, ffprobe, sources, out_dir, recipe, ctx, rendered_by)
        if doc["status"] != "ready":
            print("error: %s" % doc.get("error", "treatment failed"), file=sys.stderr)
            return 1
        print("ready: %s" % result_path)
        w = doc["outputs"]["working"]
        r = doc["outputs"]["review"]
        print("working: %s  %d bytes  sha256 %s" % (w["key"], w["size_bytes"], w["sha256"]))
        print("review : %s  %d bytes  sha256 %s" % (r["key"], r["size_bytes"], r["sha256"]))
        return 0
    except TreatError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
