#!/usr/bin/env python3
"""derive.py -- render a coreback.derivative/v1 recipe from a working master.

The derivative is an immutable edit/output recipe: ordered ranges cut from the
ready treatment working master, an optional hard-coded encode, and optional
captions (SRT/VTT sidecars, an ASS burn, or both).  The working master and the
ASR transcript are verified by SHA-256 before anything is written; captions are
built by subtitles.py; cuts are done with one ffmpeg filter graph over one
input (trim/atrim, setpts/asetpts, concat).  An optional
``captions.highlight`` adds word highlighting to the ASS burn only
(``karaoke`` recolours spoken-word fill; ``marker`` paints a highlighter
background behind spoken words while the lettering stays white;
``marker_current`` paints that background behind only the current word);
SRT/VTT stay plain.  An optional top-level ``audio`` object
(``{"gain_db": number}``) applies linear gain to the output audio before AAC;
absent/null means unity gain.  No LUT is applied and no raw or review media is
read.

An optional top-level ``letterbox`` object (``{"top_pct": number,
"bottom_pct": number}``) removes that percentage of the encoded frame's height
from the top and bottom and fills those rows with opaque black bars: the
remaining middle band keeps the full output width and its pixel positions (no
scaling), and burned captions are drawn on the full frame afterwards.  Absent
or null means the plain full frame and is omitted from the determinant.

Outputs (in --out-dir):
  video.mp4                    only when render_video is true (H.264 High, AAC)
  captions.<language>.srt/.vtt when captions mode is sidecar or burn+sidecar
  captions.ass                 local ASS used for a burn (not an output)
  result.json                  coreback.derivative-result/v1 (ready or failed)
  command.txt                  the exact ffmpeg command and tool versions
  logs/ffmpeg.log              ffmpeg output for the video encode

Standard-library Python only.  stdlib + the sibling treat.py helpers + the
sibling subtitles.py caption builder.  Nothing here talks to R2 or the network.

Usage:
  python derive.py --recipe derivative.json --source working-1080p.mp4 \
      --transcript transcript.json --out-dir out/ \
      [--ffmpeg PATH] [--ffprobe PATH] [--rendered-by NAME] \
      [--dry-run] [--verify-only] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = os.path.join(BASE_DIR, "fonts")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import subtitles  # noqa: E402
import treat  # noqa: E402

TOOL = "viditor-derive/1"
RECIPE_SCHEMA = "coreback.derivative/v1"
RESULT_SCHEMA = "coreback.derivative-result/v1"

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DERIVATIVE_ID_RE = re.compile(r"^d-[0-9a-f]{16}$")
SET_ID_RE = re.compile(r"^set-[0-9a-f]{16}$")
TREATMENT_ID_RE = re.compile(r"^t-[0-9a-f]{16}$")
MEDIA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# Intersection of the operator records helper's language token and
# subtitles.LANGUAGE_RE ("es", "es-MX", ...).
LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
BITRATE_RE = re.compile(r"^[0-9]+[kKmM]?$")
AUDIO_CODEC_NAME = "aac"

CAPTION_MODES = ("sidecar", "burn", "burn+sidecar")
HIGHLIGHT_MODES = ("karaoke", "marker", "marker_current")
AUDIO_MIN_GAIN_DB = -24.0
AUDIO_MAX_GAIN_DB = 48.0
LETTERBOX_KEYS = ("top_pct", "bottom_pct")
X264_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast",
                "medium", "slow", "slower", "veryslow", "placebo")
ENCODE_KEYS = ("width", "height", "fps", "vcodec", "preset", "crf", "gop",
               "bframes", "pix_fmt", "profile", "acodec", "audio_bitrate",
               "audio_rate", "channels", "faststart")
STYLE_KEYS = ("name", "font", "font_size", "bold", "primary_color",
              "outline_color", "outline", "shadow", "margin_l", "margin_r",
              "margin_v", "alignment", "max_line_chars", "max_lines",
              "max_cue_chars", "max_cue_duration_s", "min_cue_duration_s",
              "max_word_gap_s")
STYLE_INT_KEYS = ("font_size", "margin_l", "margin_r", "margin_v", "alignment",
                  "max_line_chars", "max_lines", "max_cue_chars")

# The source duration recorded in the recipe is a rounded ffprobe value.  The
# same tolerance treat.py uses for its outputs is enough for the container
# duration of the working master (video + AAC priming).
SOURCE_DURATION_TOLERANCE_S = 0.10
DURATION_TOLERANCE_S = 0.10
CUE_BOUNDS_TOLERANCE_S = 0.002
CUE_TIME_TOLERANCE_MS = 1

VIDEO_CHECK_KEYS = (
    "video_exists", "video_stream", "video_codec_h264", "video_profile_high",
    "video_pix_fmt_yuv420p", "video_dimensions", "video_fps",
    "video_color_bt709_tv", "video_duration", "video_frame_count",
    "video_faststart", "video_metadata_title", "video_metadata_comment",
    "audio_stream", "audio_aac_48k_stereo",
)

SIDECAR_TIME_RE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})"
    r"\s*-->\s*"
    r"(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})")


class DeriveError(Exception):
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
        raise DeriveError("cannot read %s: %s" % (path, exc))
    except ValueError as exc:
        raise DeriveError("%s is not valid JSON: %s" % (path, exc))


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
        raise DeriveError("cannot read %s: %s" % (path, exc))
    return h.hexdigest()


def _require(condition, message):
    if not condition:
        raise DeriveError(message)


def _number(value, name):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             "%s: must be a number" % name)
    _require(math.isfinite(float(value)), "%s: must be finite" % name)
    return float(value)


def _integer(value, name, minimum=None, maximum=None):
    _require(isinstance(value, int) and not isinstance(value, bool),
             "%s: must be an integer" % name)
    if minimum is not None:
        _require(value >= minimum, "%s: must be >= %d" % (name, minimum))
    if maximum is not None:
        _require(value <= maximum, "%s: must be <= %d" % (name, maximum))
    return value


def _string(value, name, allow_empty=False):
    _require(isinstance(value, str), "%s: must be a string" % name)
    if not allow_empty:
        _require(value.strip() != "", "%s: must not be empty" % name)
    return value


def _clean_num(value):
    """Integral numbers as ints, other floats rounded to milliseconds."""
    number = float(value)
    if number.is_integer():
        return int(number)
    return round(number, 3)


def _sec(value):
    """A compact, exact-enough seconds token for the ffmpeg filter graph."""
    text = ("%.6f" % float(value)).rstrip("0").rstrip(".")
    return text or "0"


def _num(value):
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return repr(number)


def canonical_json(value):
    """Canonical JSON shared with the treatment id / Martha Go code."""
    return treat.canonical_json(value)


# --------------------------------------------------------------------------
# derivative identity


def derivative_determinant(recipe):
    """The exact determinant hashed into derivative_id (doc section 4).

    title, status, outputs, notes, created_by, created_at, schema and
    derivative_id are excluded.  Ranges keep their given order; the full
    encode and captions objects (including the resolved style) are included.
    """
    if not isinstance(recipe, dict):
        recipe = {}
    source = recipe.get("source")
    if not isinstance(source, dict):
        source = {}
    edit = recipe.get("edit")
    if not isinstance(edit, dict):
        edit = {}
    raw_ranges = edit.get("ranges")
    ranges = []
    if isinstance(raw_ranges, list):
        for item in raw_ranges:
            if isinstance(item, dict):
                ranges.append({"in_s": item.get("in_s"), "out_s": item.get("out_s")})
    captions = recipe.get("captions")
    if isinstance(captions, dict) and "highlight" in captions:
        # Absent and null both mean plain captions.  The optional highlight is
        # part of the determinant only when it is actually present, and only
        # its two contract fields enter the canonical JSON (matching the Go
        # struct and the operator helper).  Old v1/v2 canonical JSON and ids
        # stay byte-for-byte identical.
        raw_highlight = captions.get("highlight")
        captions = dict(captions)
        if raw_highlight is None:
            captions.pop("highlight", None)
        elif isinstance(raw_highlight, dict):
            captions["highlight"] = {"mode": raw_highlight.get("mode"),
                                     "color": raw_highlight.get("color")}
    audio = recipe.get("audio")
    if audio is not None:
        if isinstance(audio, dict):
            # Project only the contract field (extra keys are ignored, matching
            # the Go struct and operator helper).  Null/absent audio is omitted
            # entirely so v1/v2/v3 canonical JSON and ids stay unchanged.
            audio = {"gain_db": audio.get("gain_db")}
    letterbox = recipe.get("letterbox")
    if letterbox is not None:
        if isinstance(letterbox, dict):
            # Only the two contract fields enter the determinant; absent/null
            # means the plain full frame and is omitted entirely, so existing
            # recipes keep their canonical JSON and ids.
            letterbox = {"top_pct": letterbox.get("top_pct"),
                         "bottom_pct": letterbox.get("bottom_pct")}
    determinant = {
        "set_id": recipe.get("set_id"),
        "treatment_id": recipe.get("treatment_id"),
        "source": {
            "kind": source.get("kind"),
            "key": source.get("key"),
            "sha256": source.get("sha256"),
            "size_bytes": source.get("size_bytes"),
            "duration_s": source.get("duration_s"),
        },
        "edit": {"ranges": ranges},
        "render_video": recipe.get("render_video"),
        "encode": recipe.get("encode"),
        "captions": captions,
    }
    if audio is not None:
        determinant["audio"] = audio
    if letterbox is not None:
        determinant["letterbox"] = letterbox
    return determinant


def compute_derivative_id(recipe):
    """d-<first 16 hex> of SHA-256 over the canonical determinant."""
    payload = canonical_json(derivative_determinant(recipe)).encode("utf-8")
    return "d-" + hashlib.sha256(payload).hexdigest()[:16]


# --------------------------------------------------------------------------
# recipe validation


def _validate_encode(encode):
    _require(isinstance(encode, dict),
             "encode: must be an object when render_video is true")
    for key in ENCODE_KEYS:
        _require(key in encode, "encode.%s: required" % key)
    for key in ("width", "height"):
        value = encode[key]
        _require(isinstance(value, int) and not isinstance(value, bool)
                 and value > 0 and value % 2 == 0,
                 "encode.%s: must be a positive even integer" % key)
    fps = _number(encode["fps"], "encode.fps")
    _require(fps > 0, "encode.fps: must be positive")
    _require(encode["vcodec"] == "libx264",
             "encode.vcodec: this build supports libx264 only")
    _require(encode["preset"] in X264_PRESETS,
             "encode.preset: unknown x264 preset %r" % (encode["preset"],))
    _integer(encode["crf"], "encode.crf", 0, 51)
    _integer(encode["gop"], "encode.gop", 1)
    _integer(encode["bframes"], "encode.bframes", 0)
    _require(encode["pix_fmt"] == "yuv420p", "encode.pix_fmt: must be yuv420p")
    _require(encode["profile"] == "high",
             "encode.profile: must be high (the derivative contract)")
    _require(encode["acodec"] == AUDIO_CODEC_NAME,
             "encode.acodec: must be aac")
    _require(isinstance(encode["audio_bitrate"], str)
             and BITRATE_RE.match(encode["audio_bitrate"]),
             "encode.audio_bitrate: expected e.g. '256k'")
    _require(encode["audio_rate"] == 48000, "encode.audio_rate: must be 48000")
    _require(encode["channels"] == 2, "encode.channels: must be 2")
    _require(encode["faststart"] is True, "encode.faststart: must be true")


def _validate_style(style):
    _require(isinstance(style, dict), "captions.style: must be an object")
    for key in STYLE_KEYS:
        _require(key in style, "captions.style.%s: required" % key)
    _string(style["name"], "captions.style.name")
    _string(style["font"], "captions.style.font")
    _require(isinstance(style["bold"], bool), "captions.style.bold: must be a boolean")
    for key in ("primary_color", "outline_color"):
        _require(isinstance(style[key], str) and COLOR_RE.match(style[key]),
                 "captions.style.%s: must be #RRGGBB" % key)
    for key in STYLE_INT_KEYS:
        _integer(style[key], "captions.style." + key, 1)
    _require(1 <= style["alignment"] <= 9,
             "captions.style.alignment: must be 1-9")
    for key in ("outline", "shadow"):
        _require(_number(style[key], "captions.style." + key) >= 0,
                 "captions.style.%s: must not be negative" % key)
    _require(_number(style["max_cue_duration_s"],
                     "captions.style.max_cue_duration_s") > 0,
             "captions.style.max_cue_duration_s: must be positive")
    _require(_number(style["min_cue_duration_s"],
                     "captions.style.min_cue_duration_s") >= 0,
             "captions.style.min_cue_duration_s: must not be negative")
    _require(_number(style["max_word_gap_s"],
                     "captions.style.max_word_gap_s") >= 0,
             "captions.style.max_word_gap_s: must not be negative")
    _require(float(style["min_cue_duration_s"]) <= float(style["max_cue_duration_s"]),
             "captions.style: min_cue_duration_s must not exceed max_cue_duration_s")


def _validate_captions(captions, render_video):
    if captions is None:
        _require(render_video,
                 "captions: render_video:false requires captions.mode 'sidecar'")
        return None
    _require(isinstance(captions, dict), "captions: must be an object or null")
    for key in ("mode", "language", "source", "style"):
        _require(key in captions, "captions.%s: required" % key)
    mode = captions["mode"]
    _require(mode in CAPTION_MODES,
             "captions.mode: must be one of %s" % ", ".join(CAPTION_MODES))
    if not render_video:
        _require(mode == "sidecar",
                 "render_video:false only allows captions.mode 'sidecar' (got %r)" % mode)
    language = captions["language"]
    _require(isinstance(language, str) and LANGUAGE_RE.match(language),
             "captions.language: must be a safe language token such as 'es'")
    source = captions["source"]
    _require(isinstance(source, dict), "captions.source: must be an object")
    for key in ("bucket", "media_id", "key", "sha256", "offset_s"):
        _require(key in source, "captions.source.%s: required" % key)
    _require(source["bucket"] == "voice",
             "captions.source.bucket: must be 'voice' (the dedicated mic transcript)")
    media_id = source["media_id"]
    _require(isinstance(media_id, str) and MEDIA_ID_RE.match(media_id),
             "captions.source.media_id: invalid media id")
    expected_key = "derived/%s/transcript.json" % media_id
    _require(source["key"] == expected_key,
             "captions.source.key: must be %s (got %r)" % (expected_key, source.get("key")))
    _require(isinstance(source["sha256"], str) and HEX64.match(source["sha256"]),
             "captions.source.sha256: must be 64 lowercase hex characters")
    offset = _number(source["offset_s"], "captions.source.offset_s")
    _validate_style(captions["style"])
    highlight = None
    if "highlight" in captions and captions["highlight"] is not None:
        raw_highlight = captions["highlight"]
        _require(mode in ("burn", "burn+sidecar"),
                 "captions.highlight: only valid with captions.mode burn or burn+sidecar")
        _require(isinstance(raw_highlight, dict),
                 "captions.highlight: must be an object or null")
        _require(raw_highlight.get("mode") in HIGHLIGHT_MODES,
                 "captions.highlight.mode: must be one of %s" % ", ".join(HIGHLIGHT_MODES))
        color = raw_highlight.get("color")
        _require(isinstance(color, str) and COLOR_RE.match(color),
                 "captions.highlight.color: must be #RRGGBB")
        highlight = {"mode": raw_highlight["mode"], "color": color}
    normalized = {"mode": mode, "language": language, "source": source,
                  "style": captions["style"], "offset_s": offset}
    if highlight is not None:
        normalized["highlight"] = highlight
    return normalized


def _validate_audio(audio, render_video):
    """Validate the optional top-level audio gain object.

    ``{"gain_db": number}`` applies linear gain to the output audio.  Absent or
    null means unity gain and is omitted from the determinant.  Extra keys are
    ignored and only gain_db enters the determinant, matching the Go struct and
    operator helper.  Audio only exists on a rendered video, so a non-null
    object on a caption-only recipe is refused.
    """
    if audio is None:
        return None
    _require(render_video,
             "audio: render_video:false has no audio output, so audio.gain_db is invalid")
    _require(isinstance(audio, dict), "audio: must be an object or null")
    _require("gain_db" in audio, "audio.gain_db: required")
    gain = _number(audio["gain_db"], "audio.gain_db")
    _require(AUDIO_MIN_GAIN_DB <= gain <= AUDIO_MAX_GAIN_DB,
             "audio.gain_db: must be between %g and %g dB"
             % (AUDIO_MIN_GAIN_DB, AUDIO_MAX_GAIN_DB))
    return {"gain_db": gain}


def _letterbox_pixels(letterbox, height):
    """(top_px, bottom_px) for a validated letterbox object at *height*.

    Rounds half up (floor(v + 0.5)), the rule every implementation uses, so the
    same recipe gives the same rows here, in coreback and in Martha.
    """
    top = int(math.floor(height * float(letterbox["top_pct"]) / 100.0 + 0.5 + 1e-9))
    bottom = int(math.floor(height * float(letterbox["bottom_pct"]) / 100.0 + 0.5 + 1e-9))
    return top, bottom


def _validate_letterbox(letterbox, render_video, encode):
    """Validate the optional top-level letterbox object.

    ``{"top_pct": number, "bottom_pct": number}`` removes that percentage of
    the encoded frame height from the top and bottom and fills those rows with
    opaque black: the middle band keeps the full width and its pixel positions
    (no scaling).  Absent or null means the full frame and is omitted from the
    determinant.  Extra keys are ignored and only the two contract fields enter
    the canonical JSON, matching the Go struct and the operator helper.  A
    letterboxed frame only exists for a rendered video, so a non-null object on
    a caption-only recipe is refused.  The bars must round to an even number of
    rows (yuv420p chroma alignment) and must leave a positive content band.
    """
    if letterbox is None:
        return None
    _require(render_video,
             "letterbox: render_video:false has no rendered video frame, so letterbox is invalid")
    _require(isinstance(letterbox, dict), "letterbox: must be an object or null")
    values = {}
    for key in LETTERBOX_KEYS:
        _require(key in letterbox, "letterbox.%s: required" % key)
        value = _number(letterbox[key], "letterbox.%s" % key)
        _require(0 <= value < 100, "letterbox.%s: must be >= 0 and < 100" % key)
        values[key] = value
    total = values["top_pct"] + values["bottom_pct"]
    _require(total < 100, "letterbox: top_pct + bottom_pct must be below 100")
    _require(total > 0, "letterbox: top_pct + bottom_pct must be positive")
    height = encode["height"]
    top_px, bottom_px = _letterbox_pixels(values, height)
    _require(top_px + bottom_px > 0,
             "letterbox: top_pct/bottom_pct cover 0 rows at encode.height %d" % height)
    _require(top_px % 2 == 0 and bottom_px % 2 == 0,
             "letterbox: top/bottom bars must be an even number of rows for yuv420p "
             "(got %d and %d at encode.height %d)" % (top_px, bottom_px, height))
    return dict(values)


def validate_recipe(recipe):
    """Validate a requested coreback.derivative/v1 recipe.

    Returns a context dict for rendering.  Raises DeriveError on any schema,
    determinant, range or caption/encode contract violation.  Note that the
    recipe's derivative_id is recomputed from the determinant: a changed
    recipe without a new id is refused, never silently rendered.
    """
    _require(isinstance(recipe, dict), "recipe: must be a JSON object")
    for key in ("schema", "set_id", "treatment_id", "derivative_id", "title",
                "source", "edit", "render_video", "encode", "captions",
                "status", "outputs"):
        _require(key in recipe, "recipe.%s: required" % key)
    _require(recipe["schema"] == RECIPE_SCHEMA,
             "recipe.schema: must be %s" % RECIPE_SCHEMA)
    set_id = recipe["set_id"]
    _require(isinstance(set_id, str) and SET_ID_RE.match(set_id),
             "recipe.set_id: must look like set-<16 hex>")
    treatment_id = recipe["treatment_id"]
    _require(isinstance(treatment_id, str) and TREATMENT_ID_RE.match(treatment_id),
             "recipe.treatment_id: must look like t-<16 hex>")
    title = _string(recipe["title"], "recipe.title")
    for key in ("notes", "created_by", "created_at"):
        if key in recipe and recipe[key] is not None:
            _string(recipe[key], "recipe." + key, allow_empty=(key == "notes"))
    _require(recipe["status"] == "requested",
             "recipe.status: derive.py renders a 'requested' recipe")
    _require(recipe["outputs"] is None,
             "recipe.outputs: the requested recipe must not already carry outputs")

    derivative_id = recipe["derivative_id"]
    _require(isinstance(derivative_id, str) and DERIVATIVE_ID_RE.match(derivative_id),
             "recipe.derivative_id: must look like d-<16 hex>")
    expected_id = compute_derivative_id(recipe)
    _require(expected_id == derivative_id,
             "derivative_id %s does not match the recipe determinant (%s); "
             "a changed recipe needs a new derivative id"
             % (derivative_id, expected_id))

    source = recipe["source"]
    _require(isinstance(source, dict), "source: must be an object")
    for key in ("kind", "key", "sha256", "size_bytes", "duration_s"):
        _require(key in source, "source.%s: required" % key)
    _require(source["kind"] == "working_master",
             "source.kind: must be 'working_master'")
    expected_source_key = "derived/sets/%s/%s/working-1080p.mp4" % (set_id, treatment_id)
    _require(source["key"] == expected_source_key,
             "source.key: must be the working master key %s (got %r)"
             % (expected_source_key, source.get("key")))
    _require(isinstance(source["sha256"], str) and HEX64.match(source["sha256"]),
             "source.sha256: must be 64 lowercase hex characters")
    _integer(source["size_bytes"], "source.size_bytes", 1)
    source_duration = _number(source["duration_s"], "source.duration_s")
    _require(source_duration > 0, "source.duration_s: must be positive")

    edit = recipe["edit"]
    _require(isinstance(edit, dict), "edit: must be an object")
    raw_ranges = edit.get("ranges")
    _require(isinstance(raw_ranges, list) and len(raw_ranges) > 0,
             "edit.ranges: must be a non-empty list")
    ranges = []
    previous_out = None
    for index, item in enumerate(raw_ranges):
        label = "edit.ranges[%d]" % index
        _require(isinstance(item, dict), "%s: must be an object" % label)
        for key in ("in_s", "out_s"):
            _require(key in item, "%s.%s: required" % (label, key))
        in_s = _number(item["in_s"], label + ".in_s")
        out_s = _number(item["out_s"], label + ".out_s")
        _require(in_s >= 0, "%s.in_s: must be >= 0" % label)
        _require(out_s > in_s, "%s: out_s must be greater than in_s" % label)
        _require(out_s <= source_duration + 1e-9,
                 "%s.out_s %.3f exceeds source.duration_s %.3f"
                 % (label, out_s, source_duration))
        if previous_out is not None:
            _require(in_s >= previous_out - 1e-9,
                     "%s: overlaps the previous range (in_s %.3f < previous out_s %.3f)"
                     % (label, in_s, previous_out))
        ranges.append({"in_s": in_s, "out_s": out_s})
        previous_out = out_s

    render_video = recipe["render_video"]
    _require(isinstance(render_video, bool),
             "recipe.render_video: must be a boolean")
    encode = recipe["encode"]
    if render_video:
        _validate_encode(encode)
    else:
        _require(encode is None,
                 "encode: must be null when render_video is false")
    captions = _validate_captions(recipe["captions"], render_video)
    audio = _validate_audio(recipe.get("audio"), render_video)
    letterbox = _validate_letterbox(recipe.get("letterbox"), render_video, encode)

    target = round(sum(item["out_s"] - item["in_s"] for item in ranges), 6)
    _require(target > 0, "edit.ranges: total duration must be positive")

    ctx = {
        "recipe": recipe,
        "set_id": set_id,
        "treatment_id": treatment_id,
        "derivative_id": derivative_id,
        "title": title,
        "source_key": expected_source_key,
        "source_sha256": source["sha256"],
        "source_size_bytes": source["size_bytes"],
        "source_duration_s": source_duration,
        "ranges": ranges,
        "render_video": render_video,
        "encode": encode,
        "captions": captions,
        "mode": captions["mode"] if captions else None,
        "language": captions["language"] if captions else None,
        "style": captions["style"] if captions else None,
        "highlight": captions.get("highlight") if captions else None,
        "audio": audio,
        "letterbox": letterbox,
        "letterbox_px": (_letterbox_pixels(letterbox, encode["height"])
                         if letterbox is not None else None),
        "offset_s": captions["offset_s"] if captions else 0.0,
        "sidecar": bool(captions and captions["mode"] in ("sidecar", "burn+sidecar")),
        "burn": bool(captions and captions["mode"] in ("burn", "burn+sidecar")),
        "target_duration_s": target,
        "expected_frames": int(round(target * float(encode["fps"]))) if render_video else None,
        "comment": "",
    }
    base_key = "derived/sets/%s/%s/derivatives/%s/" % (set_id, treatment_id, derivative_id)
    ctx["key_prefix"] = base_key
    ctx["video_key"] = base_key + "video.mp4"
    if captions is not None:
        ctx["srt_name"] = "captions.%s.srt" % captions["language"]
        ctx["vtt_name"] = "captions.%s.vtt" % captions["language"]
        ctx["srt_key"] = base_key + ctx["srt_name"]
        ctx["vtt_key"] = base_key + ctx["vtt_name"]
    ctx["comment"] = build_comment(ctx)
    return ctx


def build_comment(ctx):
    ranges = ",".join("%.3f-%.3f" % (item["in_s"], item["out_s"])
                      for item in ctx["ranges"])
    comment = ("coreback derivative %s; set %s; treatment %s; working master sha256 %s; "
               "ranges %s; captions %s"
               % (ctx["derivative_id"], ctx["set_id"], ctx["treatment_id"],
                  ctx["source_sha256"], ranges, ctx["mode"] or "off"))
    if ctx.get("audio"):
        comment += "; audio gain %+.2f dB" % ctx["audio"]["gain_db"]
    if ctx.get("letterbox"):
        comment += "; letterbox top %s%% bottom %s%%" % (
            _num(ctx["letterbox"]["top_pct"]), _num(ctx["letterbox"]["bottom_pct"]))
    return comment


# --------------------------------------------------------------------------
# ffmpeg / ffprobe discovery and probing


def _ffmpeg_version(ffmpeg):
    try:
        return treat.ffmpeg_version(ffmpeg)
    except treat.TreatError as exc:
        raise DeriveError(str(exc))


def _probe(ffprobe, path):
    try:
        return treat.probe(ffprobe, path)
    except treat.TreatError as exc:
        raise DeriveError(str(exc))


def _stream(probe_doc, codec_type):
    return treat._stream(probe_doc, codec_type)


def _media_duration(probe_doc, stream):
    return treat._media_duration(probe_doc, stream)


def _fraction(value):
    return treat._fraction(value)


def _count_frames(ffprobe, path):
    return treat._count_frames(ffprobe, path)


# --------------------------------------------------------------------------
# input verification and caption building


def prepare_inputs(recipe, ctx, source_path, transcript_path, ffprobe):
    """Verify the local working master and transcript, then build the cues.

    Any failure here is a pre-flight refusal: DeriveError is raised and no
    result.json is written.  Returns the checks that feed the result's
    verification together with the render inputs and the built cues.
    """
    checks = {
        "recipe_schema": True,
        "derivative_id": True,
        "ranges_valid": True,
    }
    inputs = {}

    _require(source_path, "--source is required")
    source_abs = os.path.abspath(source_path)
    _require(os.path.isfile(source_abs), "source file not found: %s" % source_abs)
    checks["source_exists"] = True
    source_size = os.path.getsize(source_abs)
    _require(source_size == ctx["source_size_bytes"],
             "source size %d bytes does not match recipe.source.size_bytes %d"
             % (source_size, ctx["source_size_bytes"]))
    checks["source_size_bytes"] = True
    source_sha = sha256_file(source_abs)
    _require(source_sha == ctx["source_sha256"],
             "source SHA-256 %s does not match recipe.source.sha256 %s"
             % (source_sha, ctx["source_sha256"]))
    checks["source_sha256"] = True

    source_probe = _probe(ffprobe, source_abs)
    vstream = _stream(source_probe, "video")
    astream = _stream(source_probe, "audio")
    _require(vstream is not None, "source has no video stream")
    _require(astream is not None, "source has no audio stream (dedicated audio must be muxed)")
    checks["source_video_stream"] = True
    checks["source_audio_stream"] = True
    source_duration = _media_duration(source_probe, vstream)
    _require(source_duration > 0, "source duration is unknown")
    _require(abs(source_duration - ctx["source_duration_s"]) <= SOURCE_DURATION_TOLERANCE_S,
             "source duration %.3f s does not match recipe.source.duration_s %.3f s"
             % (source_duration, ctx["source_duration_s"]))
    checks["source_duration_s"] = True
    fmt = source_probe.get("format") or {}
    inputs["source"] = {
        "path": source_abs,
        "sha256": source_sha,
        "size_bytes": source_size,
        "duration_s": round(source_duration, 3),
        "format": fmt.get("format_name"),
    }

    cues = []
    if ctx["captions"] is not None:
        _require(transcript_path,
                 "captions are present: --transcript <transcript.json> is required")
        transcript_abs = os.path.abspath(transcript_path)
        _require(os.path.isfile(transcript_abs),
                 "transcript file not found: %s" % transcript_abs)
        checks["transcript_exists"] = True
        transcript_sha = sha256_file(transcript_abs)
        _require(transcript_sha == ctx["captions"]["source"]["sha256"],
                 "transcript SHA-256 %s does not match captions.source.sha256 %s"
                 % (transcript_sha, ctx["captions"]["source"]["sha256"]))
        checks["transcript_sha256"] = True
        try:
            transcript = subtitles.load_transcript(transcript_abs)
        except Exception as exc:
            raise DeriveError("cannot load transcript %s: %s" % (transcript_abs, exc))
        checks["transcript_loaded"] = True
        try:
            builder = (subtitles.build_cue_tracks if ctx["highlight"] is not None
                       else subtitles.build_cues)
            cues = list(builder(
                transcript,
                offset_s=ctx["offset_s"],
                ranges=[dict(item) for item in ctx["ranges"]],
                duration_s=ctx["target_duration_s"],
                style=ctx["style"],
            ))
        except Exception as exc:
            raise DeriveError("cannot build caption cues: %s" % exc)
        for cue in cues:
            _require(isinstance(cue, dict)
                     and all(key in cue for key in ("start", "end", "text")),
                     "subtitles.build_cues returned an unexpected cue: %r" % (cue,))
            _number(cue["start"], "cue.start")
            _number(cue["end"], "cue.end")
            _require(isinstance(cue["text"], str), "cue.text: must be a string")
        checks["cues_built"] = True
        checks["cue_count"] = True
        checks["cue_bounds"] = _cues_bounds_ok(cues, ctx["target_duration_s"])
        if ctx["highlight"] is not None:
            checks["cue_words"] = _cue_words_ok(cues)
        inputs["transcript"] = {
            "path": transcript_abs,
            "sha256": transcript_sha,
            "size_bytes": os.path.getsize(transcript_abs),
        }

    return {"checks": checks, "inputs": inputs, "cues": cues,
            "source_duration_s": source_duration}


def _cues_bounds_ok(cues, target_duration):
    previous_end = None
    for cue in cues:
        try:
            start = float(cue["start"])
            end = float(cue["end"])
        except (TypeError, ValueError, KeyError):
            return False
        if not (math.isfinite(start) and math.isfinite(end)):
            return False
        if not (0 <= start < end <= target_duration + CUE_BOUNDS_TOLERANCE_S):
            return False
        if previous_end is not None and start < previous_end - 1e-9:
            return False
        previous_end = end
    return True


def _cue_words_ok(cues):
    """Every karaoke cue keeps its exact word order and spans inside the cue."""
    for cue in cues:
        words = cue.get("words")
        if not isinstance(words, list) or not words:
            return False
        texts = []
        cue_start = float(cue["start"])
        cue_end = float(cue["end"])
        for word in words:
            if not isinstance(word, dict):
                return False
            text = word.get("text")
            if not isinstance(text, str) or not text.strip():
                return False
            try:
                start = float(word["start"])
                end = float(word["end"])
            except (TypeError, ValueError, KeyError):
                return False
            if not (math.isfinite(start) and math.isfinite(end)):
                return False
            if start < cue_start - 1e-9 or end > cue_end + 1e-9 or end < start - 1e-9:
                return False
            texts.append(text)
        if " ".join(texts) != " ".join(str(cue.get("text", "")).split()):
            return False
    return True


# --------------------------------------------------------------------------
# command construction


def build_filter(ctx):
    """One-input filter graph: trim/atrim each range, concat, then deliver."""
    n = len(ctx["ranges"])
    parts = []
    for index, item in enumerate(ctx["ranges"]):
        parts.append("[0:v:0]trim=start=%s:end=%s,setpts=PTS-STARTPTS[v%d]"
                     % (_sec(item["in_s"]), _sec(item["out_s"]), index))
    for index, item in enumerate(ctx["ranges"]):
        parts.append("[0:a:0]atrim=start=%s:end=%s,asetpts=PTS-STARTPTS[a%d]"
                     % (_sec(item["in_s"]), _sec(item["out_s"]), index))
    pairs = "".join("[v%d][a%d]" % (index, index) for index in range(n))
    parts.append("%sconcat=n=%d:v=1:a=1[vcat][acat]" % (pairs, n))
    enc = ctx["encode"]
    video_chain = [
        "fps=%s" % _num(enc["fps"]),
        "scale=%d:%d:flags=lanczos" % (enc["width"], enc["height"]),
        "setsar=1",
    ]
    if ctx.get("letterbox"):
        # Remove the top/bottom rows and fill them with opaque black bars: the
        # middle band keeps the full output width and its pixel positions (no
        # scaling).  Captions are burned afterwards on the full final frame.
        top_px, bottom_px = ctx["letterbox_px"]
        content_h = enc["height"] - top_px - bottom_px
        video_chain.append("crop=%d:%d:0:%d" % (enc["width"], content_h, top_px))
        video_chain.append("pad=%d:%d:0:%d:black" % (enc["width"], enc["height"], top_px))
    if ctx["burn"]:
        # fonts/ beside this script are copied into out_dir/fonts so the
        # render never depends on a system-installed Roboto Medium.  The filter
        # runs with cwd=out_dir, so the bare relative path needs no escaping.
        video_chain.append("ass=captions.ass:fontsdir=fonts")
    video_chain.extend([
        "format=yuv420p",
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
    ])
    parts.append("[vcat]%s[v]" % ",".join(video_chain))
    audio_chain = []
    if ctx.get("audio"):
        # Linear peak-safe gain chosen in the immutable recipe, applied before
        # the AAC encode.  Omitted entirely for old recipes (unity gain).
        audio_chain.append("volume=%sdB" % _num(ctx["audio"]["gain_db"]))
    audio_chain.extend([
        "aresample=48000:async=1:first_pts=0",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
    ])
    parts.append("[acat]%s[aud]" % ",".join(audio_chain))
    return ";".join(parts)


def build_command(ffmpeg, source_path, out_path, ctx):
    enc = ctx["encode"]
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "warning",
        "-i", source_path,
        "-filter_complex", build_filter(ctx),
        "-map", "[v]", "-map", "[aud]",
        "-t", _sec(ctx["target_duration_s"]),
        "-c:v", enc["vcodec"],
        "-preset", enc["preset"],
        "-crf", str(enc["crf"]),
        "-profile:v", enc["profile"],
        "-pix_fmt", enc["pix_fmt"],
        "-g", str(enc["gop"]),
        "-bf", str(enc["bframes"]),
        # FFmpeg 9's mp4 muxer/encoder does not copy colour_primaries and
        # colour_transfer from the output options into the H.264 stream, so
        # tag them through libx264 as well as through the output options.
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
    ]
    if enc.get("faststart", True):
        cmd += ["-movflags", "+faststart"]
    cmd += [
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", enc["acodec"],
        "-b:a", enc["audio_bitrate"],
        "-ar", str(enc["audio_rate"]),
        "-ac", str(enc["channels"]),
        "-map_metadata", "-1",
        "-metadata", "title=" + ctx["title"],
        "-metadata", "comment=" + ctx["comment"],
        out_path,
    ]
    return cmd


def quote_cmd(cmd):
    return treat.quote_cmd(cmd)


def run_command(cmd, cwd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("cwd: %s\n%s\n\n" % (cwd, quote_cmd(cmd)))
        log.flush()
        try:
            proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            log.write("\nERROR: cannot run ffmpeg: %s\n" % exc)
            return 127, time.time() - started
    return proc.returncode, time.time() - started


# --------------------------------------------------------------------------
# output verification


def _mp4_box_order(path):
    order = []
    total = os.path.getsize(path)
    try:
        with open(path, "rb") as fh:
            pos = 0
            for _ in range(32):
                if pos + 8 > total:
                    break
                fh.seek(pos)
                head = fh.read(16)
                if len(head) < 8:
                    break
                size = int.from_bytes(head[:4], "big")
                box_type = head[4:8].decode("latin-1")
                if size == 1:
                    if len(head) < 16:
                        break
                    size = int.from_bytes(head[8:16], "big")
                elif size == 0:
                    size = total - pos
                if size < 8:
                    break
                order.append(box_type)
                if box_type in ("moov", "mdat"):
                    break
                pos += size
    except OSError:
        return []
    return order


def _is_faststart(path):
    order = _mp4_box_order(path)
    if "moov" not in order:
        return False
    return "mdat" not in order or order.index("moov") < order.index("mdat")


def verify_video(ffprobe, path, ctx):
    """Probe video.mp4; returns (checks, outputs entry or None, info)."""
    checks = {key: False for key in VIDEO_CHECK_KEYS}
    info = {}
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return checks, None, info
    checks["video_exists"] = True
    try:
        pr = _probe(ffprobe, path)
    except DeriveError as exc:
        info["error"] = str(exc)
        return checks, None, info
    enc = ctx["encode"]
    target = ctx["target_duration_s"]
    vstream = _stream(pr, "video")
    astream = _stream(pr, "audio")
    checks["video_stream"] = vstream is not None
    checks["audio_stream"] = astream is not None
    if vstream is None:
        return checks, None, info
    duration = _media_duration(pr, vstream)
    fps_avg = _fraction(vstream.get("avg_frame_rate"))
    fps_r = _fraction(vstream.get("r_frame_rate"))
    frame_count = int(vstream.get("nb_frames") or 0)
    if frame_count <= 0:
        frame_count = int(_count_frames(ffprobe, path) or 0)
    expected_frames = ctx["expected_frames"]
    frame_tolerance = max(1, len(ctx["ranges"]))
    tags = {}
    for key, value in (((pr.get("format") or {}).get("tags")) or {}).items():
        tags[str(key).lower()] = value
    checks.update({
        "video_codec_h264": vstream.get("codec_name") == "h264",
        "video_profile_high": str(vstream.get("profile") or "").lower() == "high",
        "video_pix_fmt_yuv420p": vstream.get("pix_fmt") == "yuv420p",
        "video_dimensions": (vstream.get("width") == enc["width"]
                             and vstream.get("height") == enc["height"]),
        "video_fps": (abs(fps_avg - float(enc["fps"])) <= 0.01
                      and abs(fps_r - float(enc["fps"])) <= 0.01),
        "video_color_bt709_tv": (vstream.get("color_range") == "tv"
                                 and vstream.get("color_space") == "bt709"
                                 and vstream.get("color_primaries") == "bt709"
                                 and vstream.get("color_transfer") == "bt709"),
        "video_duration": abs(duration - target) <= DURATION_TOLERANCE_S,
        "video_frame_count": abs(frame_count - expected_frames) <= frame_tolerance,
        "video_faststart": _is_faststart(path),
        "video_metadata_title": tags.get("title") == ctx["title"],
        "video_metadata_comment": tags.get("comment") == ctx["comment"],
    })
    checks["audio_aac_48k_stereo"] = bool(
        astream is not None
        and astream.get("codec_name") == AUDIO_CODEC_NAME
        and str(astream.get("sample_rate")) == "48000"
        and int(astream.get("channels") or 0) == 2)
    entry = {
        "key": ctx["video_key"],
        "sha256": sha256_file(path),
        "size_bytes": os.path.getsize(path),
        "duration_s": round(duration, 3),
        "width": int(vstream.get("width")),
        "height": int(vstream.get("height")),
        "fps": _clean_num(fps_avg),
        "frame_count": frame_count,
    }
    info = {
        "duration_s": round(duration, 3),
        "frame_count": frame_count,
        "expected_frame_count": expected_frames,
        "frame_tolerance": frame_tolerance,
        "width": int(vstream.get("width")),
        "height": int(vstream.get("height")),
        "fps": _clean_num(fps_avg),
        "video": {key: vstream.get(key) for key in (
            "codec_name", "profile", "width", "height", "avg_frame_rate",
            "r_frame_rate", "nb_frames", "pix_fmt", "color_range",
            "color_space", "color_primaries", "color_transfer")},
        "audio": ({key: astream.get(key) for key in (
            "codec_name", "sample_rate", "channels", "bit_rate")}
                  if astream is not None else None),
    }
    return checks, entry, info


def _normalize_sidecar_text(text):
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _ts_ms(raw):
    parts = raw.strip().replace(",", ".").split(":")
    try:
        values = [float(part) for part in parts]
    except ValueError:
        return None
    if len(values) == 3:
        seconds = values[0] * 3600 + values[1] * 60 + values[2]
    elif len(values) == 2:
        seconds = values[0] * 60 + values[1]
    else:
        return None
    return int(round(seconds * 1000))


def parse_sidecar_times(text):
    """[(start_ms, end_ms), ...] for every '-->' timing line in an SRT/VTT."""
    result = []
    for line in text.splitlines():
        match = SIDECAR_TIME_RE.search(line)
        if not match:
            continue
        result.append((_ts_ms(match.group(1)), _ts_ms(match.group(2))))
    return result


def _parsed_bounds_ok(parsed, target_ms):
    previous_end = None
    for start, end in parsed:
        if start is None or end is None:
            return False
        if not (0 <= start < end <= target_ms + 2):
            return False
        if previous_end is not None and start < previous_end:
            return False
        previous_end = end
    return True


def verify_sidecars(out_dir, ctx, cues):
    """Check existing captions.<lang>.srt/.vtt against the built cues."""
    target_ms = int(round(ctx["target_duration_s"] * 1000))
    expected = [(int(round(float(cue["start"]) * 1000)),
                 int(round(float(cue["end"]) * 1000))) for cue in cues]
    checks = {}
    entries = {}
    for kind, formatter in (("srt", subtitles.format_srt), ("vtt", subtitles.format_vtt)):
        path = os.path.join(out_dir, ctx[kind + "_name"])
        exists = os.path.isfile(path)
        checks["captions_%s_exists" % kind] = exists
        checks["captions_%s_cue_count" % kind] = False
        checks["captions_%s_bounds" % kind] = False
        checks["captions_%s_times" % kind] = False
        checks["captions_%s_content" % kind] = False
        if not exists:
            continue
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            continue
        parsed = parse_sidecar_times(text)
        checks["captions_%s_cue_count" % kind] = len(parsed) == len(cues)
        checks["captions_%s_bounds" % kind] = (len(parsed) == len(cues)
                                               and _parsed_bounds_ok(parsed, target_ms))
        checks["captions_%s_times" % kind] = (
            len(parsed) == len(expected)
            and all(item[0] is not None and item[1] is not None
                    and abs(item[0] - want[0]) <= CUE_TIME_TOLERANCE_MS
                    and abs(item[1] - want[1]) <= CUE_TIME_TOLERANCE_MS
                    for item, want in zip(parsed, expected)))
        try:
            expected_text = formatter(cues, style=ctx["style"])
        except Exception:
            expected_text = None
        if isinstance(expected_text, bytes):
            expected_text = expected_text.decode("utf-8", "replace")
        checks["captions_%s_content" % kind] = (
            expected_text is not None
            and _normalize_sidecar_text(text) == _normalize_sidecar_text(expected_text))
        entries[kind] = {
            "key": ctx[kind + "_key"],
            "sha256": sha256_file(path),
            "size_bytes": len(raw),
        }
    if "srt" in entries and "vtt" in entries:
        result = {
            "language": ctx["language"],
            "cue_count": len(cues),
            "srt": entries["srt"],
            "vtt": entries["vtt"],
        }
        return checks, result
    return checks, None


def _outputs_match_entries(outputs, out_dir, ctx):
    """Every expected output entry must exist and match the local file hash."""
    if not isinstance(outputs, dict) or not outputs:
        return False
    wanted = []
    if ctx["render_video"]:
        wanted.append((("video",), os.path.join(out_dir, "video.mp4"), ctx["video_key"]))
    if ctx["sidecar"]:
        wanted.append((("captions", "srt"), os.path.join(out_dir, ctx["srt_name"]), ctx["srt_key"]))
        wanted.append((("captions", "vtt"), os.path.join(out_dir, ctx["vtt_name"]), ctx["vtt_key"]))
    for path_keys, path, key in wanted:
        entry = outputs
        for part in path_keys:
            entry = entry.get(part) if isinstance(entry, dict) else None
        if not isinstance(entry, dict):
            return False
        if entry.get("key") != key:
            return False
        if not os.path.isfile(path):
            return False
        if entry.get("size_bytes") != os.path.getsize(path):
            return False
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not HEX64.match(digest):
            return False
        if digest != sha256_file(path):
            return False
    return True


def _recorded_outputs_intact(old, out_dir, ctx):
    """True only for a ready result whose recorded outputs still match disk."""
    if not isinstance(old, dict):
        return False
    if old.get("status") != "ready":
        return False
    if not isinstance(old.get("verification"), dict) or old["verification"].get("all_ok") is not True:
        return False
    return _outputs_match_entries(old.get("outputs"), out_dir, ctx)


EBUR128_I_RE = re.compile(r"^\s*I:\s+(-?\d+(?:\.\d+)?)\s+LUFS\s*$", re.M)
EBUR128_PEAK_RE = re.compile(r"^\s*Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS\s*$", re.M)


def _measure_audio_levels(ffmpeg, path):
    """Measure decoded output integrated loudness and true peak via ebur128."""
    if not ffmpeg or not os.path.isfile(path):
        return None
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-i", path, "-vn",
           "-af", "ebur128=peak=true", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=180)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ints = EBUR128_I_RE.findall(output)
    peaks = EBUR128_PEAK_RE.findall(output)
    if not ints or not peaks:
        return None
    try:
        return {
            "output_integrated_lufs": round(float(ints[-1]), 2),
            "output_true_peak_dbfs": round(float(peaks[-1]), 2),
        }
    except ValueError:
        return None


def _measure_letterbox_bars(ffmpeg, path, ctx):
    """Decode one mid-video frame as greyscale and measure the letterbox bars.

    Returns ``{"at_s", "top_bar_max", "top_bar_mean", "top_bar_bright",
    "bottom_bar_max", "bottom_bar_mean", "bottom_bar_bright",
    "content_max"}`` or None.  ``*_bright`` counts pixels above 40 (0-255):
    the bars are opaque black, so only codec ringing at the content boundary
    can produce a handful of them.  ``content_max`` proves the middle band is
    not black (the picture is still there).
    """
    if not ffmpeg or not os.path.isfile(path):
        return None
    width = ctx["encode"]["width"]
    height = ctx["encode"]["height"]
    top_px, bottom_px = ctx["letterbox_px"]
    at_s = round(ctx["target_duration_s"] / 2.0, 3)
    cmd = [ffmpeg, "-v", "error", "-ss", "%.3f" % at_s, "-i", path,
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or len(proc.stdout) != width * height:
        return None
    raw = proc.stdout

    def band_stats(start_row, end_row):
        data = raw[start_row * width:end_row * width]
        if not data:
            return {"max": 0, "mean": 0.0, "bright": 0}
        return {"max": max(data),
                "mean": round(sum(data) / float(len(data)), 2),
                "bright": sum(1 for value in data if value > 40)}

    top = band_stats(0, top_px)
    bottom = band_stats(height - bottom_px, height)
    content = raw[top_px * width:(height - bottom_px) * width]
    return {
        "at_s": at_s,
        "top_bar_max": top["max"], "top_bar_mean": top["mean"],
        "top_bar_bright": top["bright"],
        "bottom_bar_max": bottom["max"], "bottom_bar_mean": bottom["mean"],
        "bottom_bar_bright": bottom["bright"],
        "content_max": max(content) if content else 0,
    }


def _letterbox_bars_black(bars, top_px, bottom_px):
    """True when both letterbox bands decode as opaque black."""
    top_ok = top_px == 0 or (bars["top_bar_mean"] <= 8.0
                             and bars["top_bar_bright"] <= 40)
    bottom_ok = bottom_px == 0 or (bars["bottom_bar_mean"] <= 8.0
                                   and bars["bottom_bar_bright"] <= 40)
    return bool(top_ok and bottom_ok)


def collect_verification(ctx, prep, out_dir, ffprobe, version, old_result=None,
                         verify_only=False, ffmpeg=None):
    """Verify all expected outputs; returns (verification, outputs, all_ok)."""
    checks = dict(prep["checks"])
    outputs = {}
    verification = {"all_ok": False, "tool": TOOL, "ffmpeg": version, "checks": checks}
    if ctx["render_video"]:
        video_checks, video_entry, video_info = verify_video(
            ffprobe, os.path.join(out_dir, "video.mp4"), ctx)
        checks.update(video_checks)
        if video_entry is not None:
            outputs["video"] = video_entry
        verification.update(video_info)
        if ctx.get("audio"):
            levels = _measure_audio_levels(
                ffmpeg, os.path.join(out_dir, "video.mp4"))
            audio_info = {"gain_db": ctx["audio"]["gain_db"]}
            if levels is not None:
                audio_info.update(levels)
                checks["audio_gain_measured"] = True
                checks["audio_no_clipping"] = levels["output_true_peak_dbfs"] < 0.0
            else:
                checks["audio_gain_measured"] = False
                checks["audio_no_clipping"] = False
            verification["audio"] = audio_info
        if ctx.get("letterbox"):
            top_px, bottom_px = ctx["letterbox_px"]
            bars = _measure_letterbox_bars(
                ffmpeg, os.path.join(out_dir, "video.mp4"), ctx)
            letterbox_info = {
                "top_pct": ctx["letterbox"]["top_pct"],
                "bottom_pct": ctx["letterbox"]["bottom_pct"],
                "top_px": top_px,
                "bottom_px": bottom_px,
                "content_rows": [top_px, ctx["encode"]["height"] - bottom_px - 1],
            }
            if bars is not None:
                letterbox_info.update(bars)
                checks["letterbox_bars_black"] = _letterbox_bars_black(
                    bars, top_px, bottom_px)
                checks["letterbox_content_visible"] = bars["content_max"] >= 64
            else:
                checks["letterbox_bars_black"] = False
                checks["letterbox_content_visible"] = False
            verification["letterbox"] = letterbox_info
    if ctx["captions"] is not None:
        verification["cue_count"] = len(prep["cues"])
    if ctx["sidecar"]:
        sidecar_checks, caption_entry = verify_sidecars(out_dir, ctx, prep["cues"])
        checks.update(sidecar_checks)
        if caption_entry is not None:
            outputs["captions"] = caption_entry
        checks["cue_count"] = bool(
            checks.get("cue_count", True)
            and sidecar_checks.get("captions_srt_cue_count") is True
            and sidecar_checks.get("captions_vtt_cue_count") is True)
        checks["cue_bounds"] = bool(
            checks.get("cue_bounds", True)
            and sidecar_checks.get("captions_srt_bounds") is True
            and sidecar_checks.get("captions_vtt_bounds") is True)
    if (verify_only and isinstance(old_result, dict)
            and old_result.get("status") == "ready"
            and isinstance(old_result.get("outputs"), dict)):
        checks["recorded_outputs_intact"] = _recorded_outputs_intact(
            old_result, out_dir, ctx)
    checks["output_hashes"] = _outputs_match_entries(outputs, out_dir, ctx)
    checks = {key: bool(value) for key, value in checks.items()}
    all_ok = bool(checks) and all(checks.values())
    verification["checks"] = checks
    verification["all_ok"] = all_ok
    return verification, outputs, all_ok


# --------------------------------------------------------------------------
# result assembly and writers


def write_result(out_dir, doc):
    path = os.path.join(out_dir, "result.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def _failed_message(checks):
    bad = sorted(key for key, value in (checks or {}).items() if not value)
    return "verification failed: " + ", ".join(bad) if bad else "verification failed"


def _result_doc(ctx, rendered_by, version, ffmpeg, started_at, t0, command,
                inputs, verification, outputs, all_ok, reused=False, error=None,
                out_dir=None):
    finished_at = utcnow()
    doc = {
        "schema": RESULT_SCHEMA,
        "set_id": ctx["set_id"],
        "treatment_id": ctx["treatment_id"],
        "derivative_id": ctx["derivative_id"],
        "status": "ready" if all_ok else "failed",
        "outputs": outputs if all_ok else None,
        "verification": verification,
        "render": {
            "tool": TOOL,
            "ffmpeg": version,
            "ffmpeg_path": ffmpeg,
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_s": round(time.time() - t0, 1),
            "command": command or [],
            "cwd": out_dir,
            "inputs": inputs,
            "reused_existing_outputs": bool(reused),
        },
        "rendered_by": rendered_by,
        "finished_at": finished_at,
    }
    if not all_ok:
        doc["error"] = error or _failed_message(verification.get("checks"))
    return doc


def _command_log_text(ctx, version, command, out_dir, source_input,
                      video_rendered):
    lines = []
    lines.append("viditor-derive/1  ffmpeg %s" % (version or "unknown"))
    lines.append("set %s  treatment %s  derivative %s"
                 % (ctx["set_id"], ctx["treatment_id"], ctx["derivative_id"]))
    lines.append("source %s  sha256 %s  size_bytes %d  duration_s %.3f"
                 % (source_input.get("path"), source_input.get("sha256"),
                    source_input.get("size_bytes", 0), source_input.get("duration_s", 0.0)))
    lines.append("ranges " + ",".join("%s-%s" % (_sec(item["in_s"]), _sec(item["out_s"]))
                                      for item in ctx["ranges"]))
    lines.append("captions %s%s" % (ctx["mode"] or "off",
                                    (" language %s" % ctx["language"]) if ctx["language"] else ""))
    if ctx.get("highlight"):
        lines.append("highlight %s %s (burned ASS word highlight)"
                     % (ctx["highlight"]["mode"], ctx["highlight"]["color"]))
    if ctx.get("audio"):
        lines.append("audio gain %+.2f dB (linear volume before AAC)"
                     % ctx["audio"]["gain_db"])
    if ctx.get("letterbox"):
        top_px, bottom_px = ctx["letterbox_px"]
        lines.append("letterbox top %s%% bottom %s%% (%d + %d black rows; content rows %d-%d of %d)"
                     % (_num(ctx["letterbox"]["top_pct"]),
                        _num(ctx["letterbox"]["bottom_pct"]), top_px, bottom_px,
                        top_px, ctx["encode"]["height"] - bottom_px - 1,
                        ctx["encode"]["height"]))
    lines.append("cwd: %s" % out_dir)
    lines.append("")
    lines.append("## video")
    if video_rendered:
        lines.append(quote_cmd(command))
    else:
        lines.append("not rendered: render_video is false (captions sidecar only)")
    if ctx["burn"]:
        lines.append("burn: captions.ass (ASS overlay in the filter graph)")
    return "\n".join(lines) + "\n"


def _write_command_txt(out_dir, text):
    path = os.path.join(out_dir, "command.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def _write_text(path, text):
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    with open(path, "wb") as fh:
        fh.write(data)


# --------------------------------------------------------------------------
# rendering


def _write_ass(ctx, out_dir, cues):
    ass_text = subtitles.format_ass(
        cues, style=ctx["style"], width=ctx["encode"]["width"],
        height=ctx["encode"]["height"], duration_s=ctx["target_duration_s"],
        highlight=ctx.get("highlight"))
    _write_text(os.path.join(out_dir, "captions.ass"), ass_text)


def _write_sidecars(ctx, out_dir, cues):
    return subtitles.write_sidecars(
        cues, out_dir, language=ctx["language"], style=ctx["style"],
        duration_s=ctx["target_duration_s"])


def _copy_fonts(out_dir):
    """Copy the bundled caption fonts beside the ASS so libass resolves them.

    Only .ttf/.otf files are copied: libass scans the whole fontsdir and logs
    errors for non-font files such as the licence text.  An empty directory is
    still created; system fonts remain a fallback for non-bundled style names.
    """
    target = os.path.join(out_dir, "fonts")
    os.makedirs(target, exist_ok=True)
    copied = []
    if not os.path.isdir(FONTS_DIR):
        return copied
    for name in sorted(os.listdir(FONTS_DIR)):
        if not name.lower().endswith((".ttf", ".otf")):
            continue
        source = os.path.join(FONTS_DIR, name)
        if os.path.isfile(source):
            shutil.copyfile(source, os.path.join(target, name))
            copied.append(name)
    return copied


def render(ctx, prep, out_dir, ffmpeg, ffprobe, version, rendered_by):
    """Render the derivative into out_dir and write result.json."""
    os.makedirs(out_dir, exist_ok=True)
    logs_dir = os.path.join(out_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    started_at = utcnow()
    t0 = time.time()
    cues = prep["cues"]
    inputs = prep["inputs"]
    command = []

    def failed(error, checks=None):
        verification = {
            "all_ok": False,
            "tool": TOOL,
            "ffmpeg": version,
            "checks": {key: bool(value) for key, value in (checks or dict(prep["checks"])).items()},
        }
        if ctx["captions"] is not None:
            verification["cue_count"] = len(cues)
        doc = _result_doc(ctx, rendered_by, version, ffmpeg, started_at, t0,
                          command, inputs, verification, None, False, error=error,
                          out_dir=out_dir)
        write_result(out_dir, doc)
        return doc

    # Caption artifacts first: the ASS is needed by the filter graph, the
    # sidecars are independent outputs.  Any error here is after validation.
    if ctx["burn"]:
        try:
            _write_ass(ctx, out_dir, cues)
            _copy_fonts(out_dir)
        except Exception as exc:
            checks = dict(prep["checks"])
            checks["captions_ass_built"] = False
            return failed("cannot write captions.ass or its fonts: %s" % exc, checks)
    if ctx["sidecar"]:
        try:
            _write_sidecars(ctx, out_dir, cues)
        except Exception as exc:
            checks = dict(prep["checks"])
            checks["captions_written"] = False
            return failed("cannot write caption sidecars: %s" % exc, checks)

    if ctx["render_video"]:
        final_video = os.path.join(out_dir, "video.mp4")
        partial = os.path.join(out_dir, "video.partial.mp4")
        command = build_command(ffmpeg, inputs["source"]["path"], partial, ctx)
        _write_command_txt(out_dir, _command_log_text(
            ctx, version, command, out_dir, inputs["source"], True))
        print("rendering derivative %s (%dx%d, %s, crf %d, %d range(s), %.3fs)..."
              % (ctx["derivative_id"], ctx["encode"]["width"],
                 ctx["encode"]["height"], ctx["encode"]["preset"],
                 ctx["encode"]["crf"], len(ctx["ranges"]),
                 ctx["target_duration_s"]), flush=True)
        rc, elapsed = run_command(command, out_dir, os.path.join(logs_dir, "ffmpeg.log"))
        print("  ffmpeg rc=%d %.1fs" % (rc, elapsed), flush=True)
        if rc != 0 or not os.path.isfile(partial) or os.path.getsize(partial) == 0:
            try:
                if os.path.exists(partial):
                    os.remove(partial)
            except OSError:
                pass
            checks = dict(prep["checks"])
            checks["ffmpeg_encode"] = False
            return failed("ffmpeg encode failed with exit code %d (see logs/ffmpeg.log)" % rc,
                          checks)
        os.replace(partial, final_video)
    else:
        _write_command_txt(out_dir, _command_log_text(
            ctx, version, [], out_dir, inputs["source"], False))
        with open(os.path.join(logs_dir, "ffmpeg.log"), "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write("no ffmpeg encode: render_video is false (captions sidecar only)\n")

    verification, outputs, all_ok = collect_verification(
        ctx, prep, out_dir, ffprobe, version, old_result=None, verify_only=False,
        ffmpeg=ffmpeg)
    doc = _result_doc(ctx, rendered_by, version, ffmpeg, started_at, t0,
                      command, inputs, verification, outputs, all_ok,
                      out_dir=out_dir)
    write_result(out_dir, doc)
    return doc


def verify_only(ctx, prep, out_dir, ffmpeg, ffprobe, version, rendered_by,
                old_result):
    """Recheck existing outputs and rewrite result.json (no encoding)."""
    os.makedirs(out_dir, exist_ok=True)
    started_at = utcnow()
    t0 = time.time()
    old_command = []
    if isinstance(old_result, dict):
        old_render = old_result.get("render")
        if isinstance(old_render, dict) and isinstance(old_render.get("command"), list):
            old_command = list(old_render["command"])
    verification, outputs, all_ok = collect_verification(
        ctx, prep, out_dir, ffprobe, version, old_result=old_result, verify_only=True,
        ffmpeg=ffmpeg)
    doc = _result_doc(ctx, rendered_by, version, ffmpeg, started_at, t0,
                      old_command, prep["inputs"], verification, outputs, all_ok,
                      reused=True, out_dir=out_dir)
    write_result(out_dir, doc)
    return doc


# --------------------------------------------------------------------------
# dry run


def print_dry_run(ctx, prep, ffmpeg, out_dir):
    recipe = ctx["recipe"]
    source = prep["inputs"]["source"]
    print("validated derivative %s (set %s, treatment %s)"
          % (ctx["derivative_id"], ctx["set_id"], ctx["treatment_id"]))
    print("title: %s" % ctx["title"])
    print("source: %s" % source["path"])
    print("  sha256 %s; %d bytes; duration %.3f s; format %s"
          % (source["sha256"], source["size_bytes"], source["duration_s"],
             source.get("format")))
    print("edit: %d range(s), target %.3f s%s"
          % (len(ctx["ranges"]), ctx["target_duration_s"],
             ("; %d frames @ %s fps" % (ctx["expected_frames"], _num(ctx["encode"]["fps"])))
             if ctx["render_video"] else ""))
    for index, item in enumerate(ctx["ranges"]):
        print("  range %d: %.3f -> %.3f (%.3f s)"
              % (index, item["in_s"], item["out_s"], item["out_s"] - item["in_s"]))
    if ctx["captions"] is not None:
        transcript = prep["inputs"]["transcript"]
        print("captions: mode %s, language %s, source offset %+.3f s"
              % (ctx["mode"], ctx["language"], ctx["offset_s"]))
        print("  transcript: %s sha256 %s" % (transcript["path"], transcript["sha256"]))
        print("  %d cue(s); bounds ok; max end %.3f s"
              % (len(prep["cues"]),
                 max((float(cue["end"]) for cue in prep["cues"]), default=0.0)))
        if ctx.get("highlight"):
            highlight_mode = ctx["highlight"]["mode"]
            wording = ("current-word background"
                       if highlight_mode == "marker_current" else "progressive")
            print("  highlight: %s %s (%s, burned into the video)"
                  % (highlight_mode, ctx["highlight"]["color"], wording))
    else:
        print("captions: off")
    if ctx.get("audio"):
        print("audio gain: %+.2f dB (linear gain before AAC)" % ctx["audio"]["gain_db"])
    if ctx.get("letterbox"):
        top_px, bottom_px = ctx["letterbox_px"]
        print("letterbox: top %s%% bottom %s%% (%d + %d black rows of %d; content rows %d-%d)"
              % (_num(ctx["letterbox"]["top_pct"]),
                 _num(ctx["letterbox"]["bottom_pct"]), top_px, bottom_px,
                 ctx["encode"]["height"], top_px,
                 ctx["encode"]["height"] - bottom_px - 1))
    if ctx["render_video"]:
        command = build_command(ffmpeg, source["path"],
                                os.path.join(out_dir, "video.mp4"), ctx)
        print("encode: %dx%d, fps %s, %s %s crf %d, %s %s, AAC %s %s Hz %s ch, faststart"
              % (ctx["encode"]["width"], ctx["encode"]["height"],
                 _num(ctx["encode"]["fps"]), ctx["encode"]["vcodec"],
                 ctx["encode"]["preset"], ctx["encode"]["crf"],
                 ctx["encode"]["profile"], ctx["encode"]["pix_fmt"],
                 ctx["encode"]["audio_bitrate"], ctx["encode"]["audio_rate"],
                 ctx["encode"]["channels"]))
        print("cwd: %s" % out_dir)
        print(quote_cmd(command))
    else:
        print("encode: none (render_video is false; captions sidecar only)")
        print("would write: %s, %s" % (ctx["srt_key"], ctx["vtt_key"]))
    print("would write: %s" % (ctx["video_key"] if ctx["render_video"] else ctx["srt_key"]))
    print("dry run: nothing written")


# --------------------------------------------------------------------------
# main


def _load_old_result(result_path):
    if not os.path.isfile(result_path):
        return None
    try:
        return load_json(result_path)
    except DeriveError:
        return None


def run(args):
    if args.dry_run and args.verify_only:
        raise DeriveError("--dry-run and --verify-only cannot be combined")
    recipe = load_json(args.recipe)
    ctx = validate_recipe(recipe)
    out_dir = os.path.abspath(args.out_dir)

    ffmpeg = treat.find_ffmpeg(args.ffmpeg)
    if args.ffmpeg and not ffmpeg:
        raise DeriveError("ffmpeg not found: %s" % args.ffmpeg)
    ffprobe = treat.find_ffprobe(ffmpeg, args.ffprobe)
    if args.ffprobe and not ffprobe:
        raise DeriveError("ffprobe not found: %s" % args.ffprobe)
    if ctx["render_video"]:
        if not ffmpeg:
            raise DeriveError("ffmpeg not found; pass --ffmpeg or set VIDITOR_FFMPEG")
        if not ffprobe:
            raise DeriveError("ffprobe not found; pass --ffprobe or set VIDITOR_FFPROBE")
    elif not ffprobe:
        raise DeriveError("ffprobe not found; pass --ffprobe or set VIDITOR_FFPROBE")
    if ffmpeg:
        ffmpeg = os.path.abspath(ffmpeg)
    if ffprobe:
        ffprobe = os.path.abspath(ffprobe)
    version = _ffmpeg_version(ffmpeg) if ffmpeg else None

    prep = prepare_inputs(recipe, ctx, args.source, args.transcript, ffprobe)
    result_path = os.path.join(out_dir, "result.json")
    old_result = _load_old_result(result_path)
    rendered_by = (args.rendered_by or recipe.get("created_by")
                   or os.environ.get("USERNAME") or os.environ.get("USER") or "local")

    if args.dry_run:
        print_dry_run(ctx, prep, ffmpeg, out_dir)
        return 0

    if old_result is not None:
        old_id = old_result.get("derivative_id") if isinstance(old_result, dict) else None
        if old_id != ctx["derivative_id"]:
            raise DeriveError(
                "out-dir already holds a result for %r, not %s; use a new out-dir"
                % (old_id, ctx["derivative_id"]))

    if args.verify_only:
        doc = verify_only(ctx, prep, out_dir, ffmpeg, ffprobe, version,
                          rendered_by, old_result)
        if doc["status"] != "ready":
            print("error: %s" % doc.get("error", "verification failed"), file=sys.stderr)
            return 1
        print("verified existing outputs: %s" % result_path)
        _print_outputs(doc)
        return 0

    # Pre-flight quality checks (caption cue invariants) that were computed
    # after the verified inputs.  A failure here is a failed result, not a
    # silent render of bad cues.
    if not all(prep["checks"].values()):
        os.makedirs(out_dir, exist_ok=True)
        checks = {key: bool(value) for key, value in prep["checks"].items()}
        verification = {
            "all_ok": False, "tool": TOOL, "ffmpeg": version, "checks": checks,
            "cue_count": len(prep["cues"]),
        }
        doc = _result_doc(ctx, rendered_by, version, ffmpeg, utcnow(), time.time(),
                          [], prep["inputs"], verification, None, False,
                          error=_failed_message(checks), out_dir=out_dir)
        write_result(out_dir, doc)
        print("error: %s" % doc["error"], file=sys.stderr)
        return 1

    # Idempotent: same recipe + ready result whose outputs still match disk.
    if old_result is not None and not args.force:
        if old_result.get("status") == "ready":
            if _recorded_outputs_intact(old_result, out_dir, ctx):
                print("derivative %s already rendered and verified in %s; nothing to do"
                      % (ctx["derivative_id"], out_dir))
                return 0
            raise DeriveError(
                "result.json says ready but outputs in %s are missing or changed; "
                "pass --force to re-render" % out_dir)

    doc = render(ctx, prep, out_dir, ffmpeg, ffprobe, version, rendered_by)
    if doc["status"] != "ready":
        print("error: %s" % doc.get("error", "derivative failed"), file=sys.stderr)
        return 1
    print("ready: %s" % result_path)
    _print_outputs(doc)
    return 0


def _print_outputs(doc):
    outputs = doc.get("outputs") or {}
    video = outputs.get("video")
    if video:
        print("video: %s  %d bytes  sha256 %s  %.3fs  %sx%s @ %s fps  %d frames"
              % (video["key"], video["size_bytes"], video["sha256"],
                 video.get("duration_s", 0.0), video.get("width"), video.get("height"),
                 video.get("fps"), video.get("frame_count", 0)))
    captions = outputs.get("captions")
    if captions:
        print("captions: %s  %d cue(s)" % (captions.get("language"),
                                            captions.get("cue_count", 0)))
        for kind in ("srt", "vtt"):
            entry = captions.get(kind)
            if entry:
                print("  %s: %s  %d bytes  sha256 %s"
                      % (kind, entry["key"], entry["size_bytes"], entry["sha256"]))


def main(argv=None):
    # Keep titles/notes with non-ASCII text intact when stdout is redirected
    # (Windows otherwise picks the legacy locale code page).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    parser = argparse.ArgumentParser(
        description="Render a coreback.derivative/v1 recipe from a working master.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True, help="derivative recipe JSON")
    parser.add_argument("--source", required=True,
                        help="local working-master file (hash/size verified against the recipe)")
    parser.add_argument("--transcript", default=None,
                        help="local coreback.transcript/v1 JSON (required when captions are present)")
    parser.add_argument("--out-dir", required=True, help="directory for outputs/result")
    parser.add_argument("--ffmpeg", default=None, help="path to ffmpeg")
    parser.add_argument("--ffprobe", default=None, help="path to ffprobe")
    parser.add_argument("--rendered-by", default=None,
                        help="who ran the render (recorded in result.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate, build cues and print the ffmpeg command; write nothing")
    parser.add_argument("--verify-only", action="store_true",
                        help="recheck existing outputs and rewrite result.json; do not encode")
    parser.add_argument("--force", action="store_true",
                        help="re-render over an existing ready result")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except DeriveError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
