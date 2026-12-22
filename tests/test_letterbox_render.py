#!/usr/bin/env python3
r"""Renderer-level tests for the optional top-level ``letterbox`` recipe field.

Run from the repo root with:

    C:\Python311\python.exe -X utf8 tests\test_letterbox_render.py

Contract under test (derive.py)
-------------------------------
``letterbox: {"top_pct": number, "bottom_pct": number}`` is an optional
top-level recipe field (rendered video only).  It removes that percentage of
the encoded frame height from the top and bottom and fills those rows with
opaque black: the middle band keeps the full output width and its pixel
positions (no scaling), and burned captions are drawn on the full frame
afterwards.  The filter is added after setsar and before ass::

    crop=W:contentH:0:top_px,pad=W:H:0:top_px:black

Bar rows are rounded half-up at encode.height (``floor(h * pct / 100 + 0.5)``)
and must be even (yuv420p).  Absent/null means the plain full frame and keeps
the old determinant, ids, checks, and filter graph.  Verification adds
``letterbox_bars_black`` and ``letterbox_content_visible`` checks plus
``verification["letterbox"]`` with the measured bar/content geometry and
greyscale stats from one decoded mid-video frame.

Fixtures
--------
* Band source (the real CLI render fixture): 3.4 s, 540x960, 30 fps,
  H.264 yuv420p BT.709 tv with a 440 Hz stereo tone, built from three
  horizontal solid-colour bands: rows 0..191 red #FF0000, rows 192..767 green
  #00FF00, rows 768..959 blue #0000FF.  The compact caption style is
  tests/test_karaoke_render.caption_style(): Roboto Medium 44 px, bottom-centre
  alignment 2, margin_v 420, white fill #FFFFFF, purple #D24DFF contour; the
  transcript is one cue ``sol luz mar`` at 0.60-2.10 s (offset_s = +0.5 s),
  visible at rows ~500-544, i.e. inside the 20/20 content band 192..767.
* Dark source (the marker_current fixture): the existing karaoke render test's
  dark #161616 540x960 clip with the same caption fixture; used only for the
  marker_current + letterbox render.

Renders through the real derive.py CLI (``run_cli``; Python 3.11.4, ffmpeg
9.0.2)::

    boxed          band source + letterbox 20/20          (crop=540:576:0:192,pad=540:960:0:192:black)
    control        band source, no letterbox             (the plain pre-existing graph)
    asym           band source + letterbox 12.5/20       (120 + 192 rows; content rows 120..767)
    marker-boxed   dark source + marker_current + 20/20  (highlight {mode: marker_current, #39FF14})
    marker-plain   dark source + marker_current, no letterbox (lettering reference)

Expected geometry at 540x960
----------------------------
20/20: top_px = bottom_px = 192, content rows 192..767 (576 rows).  Source rows
192..767 are exactly the green band, so the letterboxed frame is black rows
0..191, the green band with captions in rows 192..767, black rows 768..959;
red (rows 0..191) and blue (rows 768..959) rows were removed, not squeezed.
12.5/20: top_px = 120, bottom_px = 192, content rows 120..767; source rows
120..191 (72 rows of red) survive directly below the top bar, then green
192..767, and the bottom blue band is gone.
At 1080x1920, 20/20 gives 384 + 384 rows and content rows 384..1535
(1152 rows) -> crop=1080:1152:0:384,pad=1080:1920:0:384:black; checked through
validate_recipe/build_filter without rendering.

Measured decoded values behind the thresholds (rgb24 full frames)
----------------------------------------------------------------
* Source/control: red rows decode (251, 0, 0), green (0, 253, 0), blue
  (0, 0, 251); control red/blue band pixel counts are 192*540 = 103680 each.
* Boxed: every bar pixel decodes (0, 0, 0); the first/last non-black rows are
  exactly 192/767; every content row is green-dominant (worst row: green mean
  207.8, min(g-r, g-b) 133.8 at the caption rows); red and blue px counts are
  both 0 in every frame.  Boxed content rows are byte-identical to the
  control's rows 192..767 in the measured frames (mean abs delta <= 0.0001);
  captions at frame 45: 1082 white + 3407 purple px, white bbox rows 506..530,
  purple bbox rows 502..535, exactly the control's counts and bboxes.
* Asym: rows 0..119 black, rows 120..191 red (38880 px = 72*540), rows
  192..767 green, rows 768..959 black; blue count 0; boundary exact 120/767.
  The top 120-row bar shows codec ringing at the content boundary on a P-frame
  (frame 15, row 119: worst bar row mean 6.21, mean channel up to 9.76, worst
  channel byte 13, still 0 bright pixels); the 192-row bars measure 0.0.
* Marker_current + 20/20 (dark source): top/bottom bars pure black, content
  rows 192..767 equal the no-letterbox marker render's content (mean abs delta
  0.0000 at frames 22/40, 0.53 at frame 58 from P-frame rate-control noise);
  green rectangle bbox within 1 px of the independently expected rect and
  inside rows 500..543; at frame 45 (gap) marker green is 0 with 1081 white +
  3624 purple px still visible.  Marker green px 996/901/1288, white fill
  1079/1081/1076, purple contour 3575/3580/3566; white/purple masks have IoU
  1.0000 vs marker-plain.  Mean hues: green ~ (48-50, 208-213, 21-25), purple
  ~ (211, 110, 240), white ~ (252, 243, 252).
* Check counts (burn+sidecar, no highlight): plain 41; letterboxed 43 (the two
  letterbox checks added); marker_current plain 42; marker_current boxed 44.
  verification.letterbox: top_bar_max 0 (top_bar_max 5 at the 120-row asym top
  bar), mean 0.0, bright 0, content_max 255, at_s 1.7, measured through the
  derive's own mid-video greyscale decode.

All pixel thresholds are loose hue/dominance ranges like the other renderer
tests, never exact RGB; only the bar blackness and the crop boundaries
(measured exact at 192/767, 120/767) are tight, with explicit ringing
tolerances.  No
third-party Python packages are used; media helpers are borrowed from
tests/test_karaoke_render.py ("tests" is on sys.path first) so this file is
runnable standalone from the repo root.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import derive  # noqa: E402
import subtitles  # noqa: E402
from test_karaoke_render import (  # noqa: E402
    BG, FFMPEG, FFPROBE, FPS, GREEN, OFFSET_S, PURPLE, SOURCE_SECONDS,
    VIDEO_H, VIDEO_W, WHITE, caption_style as karaoke_caption_style,
    class_bbox, class_counts, class_overlap, classify_pixels, decode_frames,
    encode_profile, ffmpeg_run, ffprobe_json, make_source, make_transcript,
    mean_colours, media_duration, read_bytes, read_text, run_cli, sha256,
)

# --------------------------------------------------------------------------
# fixture constants

# Band source: three full-width horizontal solid-colour bands, 20% / 60% / 20%.
BAND_ROWS = {"red": (0, 191), "green": (192, 767), "blue": (768, 959)}
BAND_COLOURS = {"red": "FF0000", "green": "00FF00", "blue": "0000FF"}
BAND_FULL_ROWS = 192          # 20% of 960; red and blue bands
BAND_GREEN_ROWS = 576         # 60% of 960; the content band at 20/20

LETTERBOX_20 = {"top_pct": 20, "bottom_pct": 20}
BOX_TOP_PX, BOX_BOTTOM_PX = 192, 192
BOX_CONTENT_ROWS = (192, 767)
BOX_CONTENT_H = 576

LETTERBOX_ASYM = {"top_pct": 12.5, "bottom_pct": 20}
ASYM_TOP_PX, ASYM_BOTTOM_PX = 120, 192
ASYM_CONTENT_ROWS = (120, 767)
ASYM_CONTENT_H = 648
ASYM_RED_ROWS = (120, 191)

HIGHLIGHT = {"mode": "marker_current", "color": "#39FF14"}

# Frames decoded for the band/bar geometry: 0.5 s (before the cue), 1.5 s
# (cue on screen, all three words white), 2.5 s (after the cue).  Frame n is at
# n/30 s; the cue spans 0.60-2.10 s.
BAND_FRAMES = (15, 45, 75)
CAPTION_FRAME = 45
# Marker_current frames: 22 = sol (0.60-0.90), 40 = luz (1.20-1.50),
# 58 = mar (1.80-2.10); 45 = the 1.50 s gap (luz's end boundary is already gap).
MARKER_FRAMES = (22, 40, 58)
MARKER_GAP_FRAME = 45

# Independently expected marker_current rectangles for the single-line
# ``sol luz mar`` cue (identical fixture geometry to the marker_current render
# test's cue 1).  With the bundled Roboto Medium (font_size 44, margin_v 420,
# alignment 2, centred at x = 270) the expected ASS rects are:
#   sol  start 0.60  (181.40, 500.16, 57.93, 44.00)
#   luz  start 1.20  (234.44, 500.16, 57.04, 44.00)
#   mar  start 1.80  (286.59, 500.16, 72.01, 44.00)
# (x, y, width, height) in 540x960 frame pixels.  marker_current pads each word
# advance by +/-0.15*44 px and draws from baseline-0.70*44 to baseline+0.30*44.
EXPECTED_MARKER_RECTS = (
    ("sol", 0.60, 0.90, (181.40, 500.16, 57.93, 44.00)),
    ("luz", 1.20, 1.50, (234.44, 500.16, 57.04, 44.00)),
    ("mar", 1.80, 2.10, (286.59, 500.16, 72.01, 44.00)),
)

# Check names/counts added by the feature.  For this burn+sidecar, no-audio,
# no-highlight recipe the pre-existing verification has 41 checks (3 schema +
# 12 input/cue prep checks + 15 video + 10 sidecar + output_hashes).
LETTERBOX_CHECKS = {"letterbox_bars_black", "letterbox_content_visible"}
LETTERBOX_INFO_KEYS = {
    "top_pct", "bottom_pct", "top_px", "bottom_px", "content_rows", "at_s",
    "top_bar_max", "top_bar_mean", "top_bar_bright",
    "bottom_bar_max", "bottom_bar_mean", "bottom_bar_bright", "content_max",
}
PLAIN_BURN_SIDECAR_CHECKS = 41
BOXED_BURN_SIDECAR_CHECKS = 43
PLAIN_MARKER_CHECKS = 42
BOXED_MARKER_CHECKS = 44

# Thresholds, all measured on this fixture (ranges in the module docstring).
BAR_ROW_MEAN_MAX = 8.0        # mean channel of any bar row (measured worst 6.21)
BAR_MAX_CHANNEL = 32          # worst single channel byte in a bar (measured 13)
BAR_BRIGHT_LEVEL = 40         # a "bright" bar pixel has a channel above this
BAR_BRIGHT_MAX = 0            # bright pixels allowed in a bar (measured 0)
BOUNDARY_TOLERANCE = 2        # px: bar/content boundary drift allowed (measured 0)
CONTENT_GREEN_MIN = 150       # green-row mean of g (measured >= 207.8)
CONTENT_GREEN_MARGIN = 60     # green-row mean min(g-r, g-b) (measured >= 133.8)
BAND_RED_MIN = 200            # red-row mean of r (measured 251)
BAND_RED_MARGIN = 150         # red-row mean min(r-g, r-b) (measured 251)
BAND_BLUE_MIN = 200           # blue-row mean of b (measured 251)
BAND_BLUE_MARGIN = 150        # blue-row mean min(b-r, b-g) (measured 251)
HUE_MIN = 150                 # loose full-frame red/blue/green pixel test
HUE_MARGIN = 100              # dominant channel minus each other channel
CONTENT_MEAN_ABS_DELTA_MAX = 2.0   # boxed/marker content vs control (measured <= 0.53)
CONTENT_CHANGED_MAX = 6000    # bytes differing by > 24 in content rows (measured 0-3716)
CAPTION_COUNT_TOLERANCE = 0.02     # relative delta of white/purple px vs control
CAPTION_MIN_DELTA = 8              # absolute floor for that comparison
MAX_CAPTION_BBOX_DRIFT = 2    # px: caption mask bbox boxed vs control (measured 0)
MIN_WHITE = 700               # white fill px at frame 45 (measured 1076-1082)
MIN_PURPLE = 2500             # purple contour px (measured 3407-3580)
MIN_VERIFIED_CONTENT_MAX = 200     # verification content_max (measured 255; contract >= 64)

# marker_current thresholds (same loose values as test_marker_current_render.py).
MARKER_RECT_DRIFT = 3         # px: green mask bbox vs expected pixel box (measured <= 1)
MIN_MARKER_GREEN = 400        # green px per active frame (measured 901-1288)
MIN_WORD_WHITE = 200          # white fill px per active frame (measured 1076-1081)
MIN_OUTLINE_PIXELS = 1500     # purple contour px per active frame (measured 3566-3580)
MIN_PURE_GREEN_ROWS = 5       # solid full-width green rows inside the block (measured 6-8)
MIN_LETTER_IOU = 0.99         # lettering IoU vs no-letterbox marker render (measured 1.0)
MARKER_BG_INSIDE_MAX = 0      # background-class px in the strict block interior (measured 0)


# --------------------------------------------------------------------------
# fixture builders


def make_band_source(path):
    """A 3.4 s 540x960 / 30 fps clip: red / green / blue bands + 440 Hz tone."""
    args = []
    for colour in ("red", "green", "blue"):
        y0, y1 = BAND_ROWS[colour]
        args += ["-f", "lavfi", "-i",
                 "color=c=0x%s:s=%dx%d:r=%d:d=%.3f"
                 % (BAND_COLOURS[colour], VIDEO_W, y1 - y0 + 1, FPS,
                    SOURCE_SECONDS)]
    args += ["-f", "lavfi", "-i",
             "sine=frequency=440:sample_rate=48000:duration=%.3f" % SOURCE_SECONDS]
    args += [
        "-filter_complex", "[0:v][1:v][2:v]vstack=inputs=3[v]",
        "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", "30", "-bf", "0",
        "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
        "-t", "%.3f" % SOURCE_SECONDS,
        "-map_metadata", "-1",
        "-metadata", "title=letterbox renderer test working master",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", path,
    ]
    ffmpeg_run(args)


def caption_style():
    """The compact karaoke/marker test style; one line, rows ~500-544."""
    style = dict(karaoke_caption_style())
    style["name"] = "letterbox_render_test_v1"
    return style


# --------------------------------------------------------------------------
# decoded-frame helpers (full 540x960 rgb24 frames)


def row_mean_rgb(raw, y):
    """(mean_r, mean_g, mean_b) of one full-width row."""
    row = raw[y * VIDEO_W * 3:(y + 1) * VIDEO_W * 3]
    return (sum(row[0::3]) / float(VIDEO_W),
            sum(row[1::3]) / float(VIDEO_W),
            sum(row[2::3]) / float(VIDEO_W))


def bar_report(raw, y0, y1):
    """Blackness stats for bar rows y0..y1 inclusive.

    ``max_channel`` is the worst single channel byte in the band, ``bright``
    counts pixels with any channel above BAR_BRIGHT_LEVEL, ``worst_row_mean``
    is the largest per-row mean channel value.  Measured all zero.
    """
    max_channel = 0
    bright = 0
    worst_row_mean = 0.0
    for y in range(y0, y1 + 1):
        row = raw[y * VIDEO_W * 3:(y + 1) * VIDEO_W * 3]
        row_max = max(row)
        if row_max > max_channel:
            max_channel = row_max
        row_mean = sum(row) / float(len(row))
        if row_mean > worst_row_mean:
            worst_row_mean = row_mean
        if row_max > BAR_BRIGHT_LEVEL:
            bright += sum(1 for i in range(0, len(row), 3)
                          if max(row[i], row[i + 1], row[i + 2]) > BAR_BRIGHT_LEVEL)
    return {"max_channel": max_channel, "bright": bright,
            "worst_row_mean": worst_row_mean}


def content_extent(raw, threshold=BAR_MAX_CHANNEL):
    """(first_row, last_row) whose maximum channel exceeds *threshold*."""
    first = last = None
    for y in range(VIDEO_H):
        if max(raw[y * VIDEO_W * 3:(y + 1) * VIDEO_W * 3]) > threshold:
            if first is None:
                first = y
            last = y
    return first, last


def hue_counts(raw):
    """Whole-frame counts of loose red-, blue- and green-dominant pixels.

    Source/control pixels decode to red (251, 0, 0), green (0, 253, 0), blue
    (0, 0, 251); this is a loose hue test, not exact RGB equality.  White and
    purple caption pixels are not counted as any band colour.
    """
    red = blue = green = 0
    for index in range(0, len(raw), 3):
        r = raw[index]
        g = raw[index + 1]
        b = raw[index + 2]
        if r >= HUE_MIN and r - g >= HUE_MARGIN and r - b >= HUE_MARGIN:
            red += 1
        elif b >= HUE_MIN and b - r >= HUE_MARGIN and b - g >= HUE_MARGIN:
            blue += 1
        elif g >= HUE_MIN and g - r >= HUE_MARGIN and g - b >= HUE_MARGIN:
            green += 1
    return {"red": red, "blue": blue, "green": green}


def dominance_report(raw, y0, y1, colour):
    """Worst row in y0..y1 for one band colour's mean dominance.

    ``min_channel`` is the smallest row mean of the primary channel;
    ``min_margin`` is the smallest row mean of (primary - max(other two)).
    """
    index = {"red": 0, "green": 1, "blue": 2}[colour]
    min_channel = 255.0
    min_margin = 255.0
    worst_row = y0
    for y in range(y0, y1 + 1):
        means = row_mean_rgb(raw, y)
        value = means[index]
        margin = value - max(means[i] for i in range(3) if i != index)
        if margin < min_margin:
            min_margin = margin
            worst_row = y
        if value < min_channel:
            min_channel = value
    return {"min_channel": min_channel, "min_margin": min_margin,
            "worst_row": worst_row}


def content_delta(first_raw, second_raw):
    """(mean_abs_byte_delta, changed_bytes) over rows 192..767 of two frames."""
    start = BOX_CONTENT_ROWS[0] * VIDEO_W * 3
    end = (BOX_CONTENT_ROWS[1] + 1) * VIDEO_W * 3
    first = first_raw[start:end]
    second = second_raw[start:end]
    if first == second:
        return 0.0, 0
    diffs = [abs(a - b) for a, b in zip(first, second)]
    return sum(diffs) / float(len(diffs)), sum(1 for d in diffs if d > 24)


def rect_pixel_box(rect):
    """Inclusive (x0, x1, y0, y1) frame pixels touched by a float ASS rect."""
    x, y, width, height = rect
    return (int(math.floor(x)),
            int(math.ceil(x + width)) - 1,
            int(math.floor(y)),
            int(math.ceil(y + height)) - 1)


def active_marker_word(t):
    """(word, start, end, rect) whose interval contains *t*, or None."""
    for word, start, end, rect in EXPECTED_MARKER_RECTS:
        if start - 1e-9 <= t < end - 1e-9:
            return word, start, end, rect
    return None


def green_outside_box(pixels, box):
    """Green-classified pixels in the frame but outside the inclusive *box*."""
    x0, x1, y0, y1 = box
    total = pixels.count(GREEN)
    inside = sum(pixels[y * VIDEO_W + x0:y * VIDEO_W + x1 + 1].count(GREEN)
                 for y in range(y0, y1 + 1))
    return total - inside


def background_inside_box(pixels, box):
    """Background-class pixels in the strict interior of the expected block."""
    x0, x1, y0, y1 = box
    return sum(pixels[y * VIDEO_W + x0 + 1:y * VIDEO_W + x1].count(BG)
               for y in range(y0 + 1, y1))


def longest_pure_green_run(pixels, box):
    """Longest run of consecutive rows all GREEN across the block interior.

    The outer two columns/rows are the anti-aliased block edge and excluded;
    the same rule as test_marker_current_render.py (measured runs 6-8 rows).
    """
    x0, x1, y0, y1 = box
    best = run = 0
    for y in range(y0, y1 + 1):
        row = pixels[y * VIDEO_W:(y + 1) * VIDEO_W]
        if all(row[x] == GREEN for x in range(x0 + 2, x1 - 1)):
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return best


def class_row_extent(pixels, codes):
    """(min_row, max_row) of pixels of the given classes, or None."""
    rows = [index // VIDEO_W for index, value in enumerate(pixels)
            if value in codes]
    if not rows:
        return None
    return min(rows), max(rows)


# --------------------------------------------------------------------------
# end-to-end derive renders


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available")
class LetterboxRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="viditor-letterbox-render-")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls._decode_cache = {}

        # Band source + transcript (the main render fixture).
        cls.source = os.path.join(cls.tmp, "working-1080p.mp4")
        make_band_source(cls.source)
        cls.source_duration = round(media_duration(ffprobe_json(cls.source)), 3)
        cls.source_sha = sha256(cls.source)
        cls.source_size = os.path.getsize(cls.source)
        cls.transcript = os.path.join(cls.tmp, "transcript.json")
        make_transcript(cls.transcript)
        cls.transcript_sha = sha256(cls.transcript)

        # Dark source + transcript (the existing marker_current fixture).
        cls.dark_source = os.path.join(cls.tmp, "dark-working-1080p.mp4")
        make_source(cls.dark_source)
        cls.dark_duration = round(
            media_duration(ffprobe_json(cls.dark_source)), 3)
        cls.dark_sha = sha256(cls.dark_source)
        cls.dark_size = os.path.getsize(cls.dark_source)
        cls.dark_transcript = os.path.join(cls.tmp, "dark-transcript.json")
        make_transcript(cls.dark_transcript)
        cls.dark_transcript_sha = sha256(cls.dark_transcript)

        cls.style = caption_style()
        cls.encode = encode_profile()
        cls.media_id = hashlib.sha256(
            b"letterbox-render-test-voice-original").hexdigest()
        # Both sources were probed at 540x960 / 30 fps for 3.4 s; make sure the
        # fixtures really are the geometry the assertions assume.
        for source in (cls.source, cls.dark_source):
            vstream = next(s for s in ffprobe_json(source)["streams"]
                           if s["codec_type"] == "video")
            if (vstream["width"], vstream["height"]) != (VIDEO_W, VIDEO_H):
                raise AssertionError("fixture source is not %dx%d: %r"
                                     % (VIDEO_W, VIDEO_H, vstream))
            if vstream["avg_frame_rate"] != "30/1":
                raise AssertionError("fixture source is not 30 fps: %r"
                                     % (vstream["avg_frame_rate"],))

        cls.recipes = {}
        cls.outs = {}
        cls.procs = {}
        for label, letterbox, highlight, source_kind in (
                ("boxed", LETTERBOX_20, None, "band"),
                ("control", None, None, "band"),
                ("asym", LETTERBOX_ASYM, None, "band"),
                ("marker-boxed", LETTERBOX_20, HIGHLIGHT, "dark"),
                ("marker-plain", None, HIGHLIGHT, "dark")):
            recipe = cls._make_recipe(label, letterbox, highlight, source_kind)
            out_dir = os.path.join(cls.tmp, "out-" + label)
            proc = cls._run(recipe, label, source_kind, out_dir)
            if proc.returncode != 0:
                raise AssertionError(
                    "derive %s render failed rc=%d\nstdout: %s\nstderr: %s"
                    % (label, proc.returncode, proc.stdout[-2000:],
                       proc.stderr[-2000:]))
            cls.recipes[label] = recipe
            cls.outs[label] = out_dir
            cls.procs[label] = proc

    @classmethod
    def _make_recipe(cls, label, letterbox, highlight=None, source_kind="band"):
        if source_kind == "band":
            source_sha, source_size = cls.source_sha, cls.source_size
            duration = cls.source_duration
            transcript_sha = cls.transcript_sha
        else:
            source_sha, source_size = cls.dark_sha, cls.dark_size
            duration = cls.dark_duration
            transcript_sha = cls.dark_transcript_sha
        set_id = "set-" + hashlib.sha256(
            ("set|" + source_sha).encode()).hexdigest()[:16]
        treatment_id = "t-" + hashlib.sha256(
            ("treat|" + source_sha).encode()).hexdigest()[:16]
        recipe = {
            "schema": "coreback.derivative/v1",
            "set_id": set_id,
            "treatment_id": treatment_id,
            "title": "Letterbox renderer test - %s" % label,
            "source": {
                "kind": "working_master",
                "key": "derived/sets/%s/%s/working-1080p.mp4"
                       % (set_id, treatment_id),
                "sha256": source_sha,
                "size_bytes": source_size,
                "duration_s": duration,
            },
            "edit": {"ranges": [{"in_s": 0.0, "out_s": duration}]},
            "render_video": True,
            "encode": dict(cls.encode),
            "captions": {
                "mode": "burn+sidecar",
                "language": "es",
                "source": {
                    "bucket": "voice",
                    "media_id": cls.media_id,
                    "key": "derived/%s/transcript.json" % cls.media_id,
                    "sha256": transcript_sha,
                    "offset_s": OFFSET_S,
                },
                "style": dict(cls.style),
            },
            "status": "requested",
            "outputs": None,
            "notes": "letterbox renderer test: %s captions, cue sol/luz/mar"
                     % label,
            "created_by": "letterbox-render-test",
            "created_at": "2026-12-21T00:00:00Z",
        }
        if highlight is not None:
            recipe["captions"]["highlight"] = dict(highlight)
        if letterbox is not None:
            recipe["letterbox"] = dict(letterbox)
        recipe["derivative_id"] = derive.compute_derivative_id(recipe)
        return recipe

    @classmethod
    def _run(cls, recipe, label, source_kind, out_dir):
        recipe_path = os.path.join(cls.tmp, label + ".json")
        with open(recipe_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(recipe, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        if source_kind == "band":
            source, transcript = cls.source, cls.transcript
        else:
            source, transcript = cls.dark_source, cls.dark_transcript
        return run_cli([
            "--recipe", recipe_path, "--source", source,
            "--transcript", transcript, "--out-dir", out_dir,
            "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE,
            "--rendered-by", "letterbox-render-test",
        ])

    # ---- shared helpers ----------------------------------------------------

    def load_result(self, label):
        with open(os.path.join(self.outs[label], "result.json"), "r",
                  encoding="utf-8") as fh:
            return json.load(fh)

    def failed_checks(self, doc):
        return sorted(key for key, value in doc["verification"]["checks"].items()
                      if not value)

    def decoded(self, label, frames):
        """Decode full rgb24 frames once: {frame_number: raw bytes}."""
        numbers = tuple(frames)
        key = (label, numbers)
        cached = type(self)._decode_cache.get(key)
        if cached is None:
            raws = decode_frames(
                os.path.join(self.outs[label], "video.mp4"), list(numbers),
                band=None)
            cached = dict(zip(numbers, raws))
            type(self)._decode_cache[key] = cached
        return cached

    def filter_graph(self, doc):
        command = doc["render"]["command"]
        self.assertIsInstance(command, list)
        self.assertIn("-filter_complex", command)
        return command[command.index("-filter_complex") + 1]

    def assertBarBlack(self, raw, y0, y1, where):
        report = bar_report(raw, y0, y1)
        self.assertLessEqual(
            report["worst_row_mean"], BAR_ROW_MEAN_MAX,
            "%s rows %d..%d: bar row mean too bright (%.3f > %g); report=%r"
            % (where, y0, y1, report["worst_row_mean"], BAR_ROW_MEAN_MAX,
               report))
        self.assertLessEqual(
            report["max_channel"], BAR_MAX_CHANNEL,
            "%s rows %d..%d: non-black sparkle in bar (max channel %d > %d); "
            "report=%r" % (where, y0, y1, report["max_channel"],
                           BAR_MAX_CHANNEL, report))
        self.assertLessEqual(
            report["bright"], BAR_BRIGHT_MAX,
            "%s rows %d..%d: %d bright pixels in the black bar; report=%r"
            % (where, y0, y1, report["bright"], report))

    def assertBarGeometry(self, raw, top_px, bottom_px, content_rows, where,
                          extent_threshold=BAR_MAX_CHANNEL):
        """Bars at top_px/bottom_px are black and content spans content_rows."""
        self.assertBarBlack(raw, 0, top_px - 1, where + " top bar")
        self.assertBarBlack(raw, VIDEO_H - bottom_px, VIDEO_H - 1,
                            where + " bottom bar")
        first, last = content_extent(raw, threshold=extent_threshold)
        self.assertIsNotNone(first, "%s: no non-black content row at all" % where)
        self.assertLessEqual(
            abs(first - content_rows[0]), BOUNDARY_TOLERANCE,
            "%s: content starts at row %r, expected %d (+/-%d)"
            % (where, first, content_rows[0], BOUNDARY_TOLERANCE))
        self.assertLessEqual(
            abs(last - content_rows[1]), BOUNDARY_TOLERANCE,
            "%s: content ends at row %r, expected %d (+/-%d)"
            % (where, last, content_rows[1], BOUNDARY_TOLERANCE))
        self.assertEqual(
            content_rows[1] - content_rows[0] + 1,
            VIDEO_H - top_px - bottom_px,
            "%s: content_rows %r do not match %d - %d - %d"
            % (where, content_rows, VIDEO_H, top_px, bottom_px))

    def assertRowsDominant(self, raw, y0, y1, colour, min_channel, min_margin,
                           where):
        report = dominance_report(raw, y0, y1, colour)
        self.assertGreaterEqual(
            report["min_channel"], min_channel,
            "%s rows %d..%d are not %s-dominant: worst row %d mean channel "
            "%.1f < %g; report=%r"
            % (where, y0, y1, colour, report["worst_row"], report["min_channel"],
               min_channel, report))
        self.assertGreaterEqual(
            report["min_margin"], min_margin,
            "%s rows %d..%d are not %s-dominant: worst row %d margin %.1f < %g; "
            "report=%r"
            % (where, y0, y1, colour, report["worst_row"], report["min_margin"],
               min_margin, report))

    def assertLetterboxInfo(self, info, top_pct, bottom_pct, top_px, bottom_px,
                            content_rows):
        self.assertEqual(set(info), LETTERBOX_INFO_KEYS)
        self.assertEqual(info["top_pct"], top_pct)
        self.assertEqual(info["bottom_pct"], bottom_pct)
        self.assertEqual(info["top_px"], top_px)
        self.assertEqual(info["bottom_px"], bottom_px)
        self.assertEqual(info["content_rows"], list(content_rows))
        self.assertEqual(info["at_s"], 1.7)  # half of the 3.4 s target duration
        for side in ("top", "bottom"):
            self.assertLessEqual(
                info[side + "_bar_mean"], BAR_ROW_MEAN_MAX,
                "verification %s bar mean %r is not black"
                % (side, info[side + "_bar_mean"]))
            self.assertLessEqual(
                info[side + "_bar_max"], BAR_MAX_CHANNEL,
                "verification %s bar max %r is not black"
                % (side, info[side + "_bar_max"]))
            self.assertEqual(
                info[side + "_bar_bright"], 0,
                "verification %s bar has %r bright pixels"
                % (side, info[side + "_bar_bright"]))
        self.assertGreaterEqual(
            info["content_max"], MIN_VERIFIED_CONTENT_MAX,
            "verification content_max %r: the mid-video greyscale frame does "
            "not show the picture (contract requires >= 64)" % info["content_max"])

    def assertCaptionVisible(self, pixels, where):
        """White fill + purple contour are present and inside the content band."""
        counts = class_counts(pixels)
        self.assertGreaterEqual(counts["white"], MIN_WHITE,
                                "%s: too little white caption fill (%r); counts=%r"
                                % (where, counts["white"], counts))
        self.assertGreaterEqual(counts["purple"], MIN_PURPLE,
                                "%s: too little purple caption contour (%r); counts=%r"
                                % (where, counts["purple"], counts))
        for name, code in (("white", WHITE), ("purple", PURPLE)):
            bbox = class_bbox(pixels, VIDEO_W, VIDEO_H, (code,))
            self.assertIsNotNone(bbox, "%s: no %s caption pixels" % (where, name))
            self.assertGreaterEqual(
                bbox[2], BOX_CONTENT_ROWS[0],
                "%s: %s caption ink starts at row %d, above the content band"
                % (where, name, bbox[2]))
            self.assertLessEqual(
                bbox[3], BOX_CONTENT_ROWS[1],
                "%s: %s caption ink ends at row %d, below the content band"
                % (where, name, bbox[3]))
        return counts

    def assertCountsClose(self, first, second, where):
        for name, code in (("white", WHITE), ("purple", PURPLE), ("green", GREEN)):
            first_count = first.count(code)
            second_count = second.count(code)
            allowed = max(CAPTION_MIN_DELTA,
                          int(CAPTION_COUNT_TOLERANCE * second_count))
            self.assertLessEqual(
                abs(first_count - second_count), allowed,
                "%s: %s pixel count changed (%d vs %d, allowed %d)"
                % (where, name, first_count, second_count, allowed))

    def assertLetteringStable(self, pixels, plain_pixels, where):
        """White fill / purple contour masks match the no-letterbox marker render."""
        self.assertCountsClose(pixels, plain_pixels, where)
        for name, code in (("white", WHITE), ("purple", PURPLE)):
            overlap = class_overlap(pixels, plain_pixels, (code,), (code,))
            self.assertGreaterEqual(
                overlap["iou"], MIN_LETTER_IOU,
                "%s: %s lettering shape changed with letterbox (IoU %.4f, "
                "both=%d, union=%d)" % (where, name, overlap["iou"],
                                        overlap["both"], overlap["union"]))

    def assertMarkerHues(self, raw, pixels, where):
        means = mean_colours(raw, pixels)
        text = ("%s: mean RGB by class %r" % (where, {
            name: (round(r, 1), round(g, 1), round(b, 1), count)
            for name, (r, g, b, count) in means.items()}))
        green = means.get("green")
        self.assertTrue(green is not None and green[3] >= MIN_MARKER_GREEN,
                        "expected the green #39FF14 marker block; " + text)
        r, g, b, _n = green
        self.assertGreater(g, 180, "marker fill is not green-dominant; " + text)
        self.assertGreater(g - r, 90, "marker fill is not green-dominant; " + text)
        self.assertGreater(g - b, 100, "marker fill is not green-dominant; " + text)
        purple = means.get("purple")
        self.assertTrue(purple is not None and purple[3] >= MIN_OUTLINE_PIXELS,
                        "expected the purple #D24DFF contour; " + text)
        r, g, b, _n = purple
        self.assertGreater(b, 200, "contour is not purple-blue; " + text)
        self.assertGreater(r, 170, "contour is not magenta/purple; " + text)
        self.assertGreater(r - g, 70, "contour has too little red-vs-green; " + text)
        self.assertGreater(b - g, 90, "contour has too little blue-vs-green; " + text)
        white = means.get("white")
        self.assertTrue(white is not None and white[3] >= MIN_WORD_WHITE,
                        "expected the white #FFFFFF letter fill; " + text)
        r, g, b, _n = white
        self.assertGreater(min(r, g, b), 220, "white fill is not near-white; " + text)
        self.assertLess(max(r, g, b) - min(r, g, b), 40,
                        "white fill is tinted; " + text)

    # ---- tests -------------------------------------------------------------

    def test_01_results_verification_and_filter_contract(self):
        for label in ("boxed", "control"):
            proc = self.procs[label]
            doc = self.load_result(label)
            with self.subTest(label=label):
                self.assertEqual(proc.returncode, 0,
                                 "derive %s failed:\nstdout: %s\nstderr: %s"
                                 % (label, proc.stdout[-2000:],
                                    proc.stderr[-2000:]))
                self.assertEqual(doc["status"], "ready",
                                 "%s result not ready: %r"
                                 % (label, doc.get("error")))
                self.assertTrue(doc["verification"]["all_ok"],
                                "%s failed checks: %r"
                                % (label, self.failed_checks(doc)))
                self.assertEqual(self.failed_checks(doc), [])
                self.assertEqual(doc["derivative_id"],
                                 self.recipes[label]["derivative_id"])
                self.assertEqual(doc["verification"]["cue_count"], 1)
                self.assertTrue(doc["verification"]["checks"]["cues_built"])
                self.assertTrue(doc["verification"]["checks"]["cue_bounds"])
                video = os.path.join(self.outs[label], "video.mp4")
                self.assertTrue(os.path.isfile(video), "%s: video.mp4 missing" % label)
                self.assertEqual(doc["outputs"]["video"]["sha256"], sha256(video))
                self.assertTrue(
                    os.path.isfile(os.path.join(self.outs[label], "captions.ass")),
                    "%s: captions.ass missing" % label)
                self.assertTrue(
                    os.path.isfile(os.path.join(
                        self.outs[label], "fonts", "Roboto-Medium.ttf")),
                    "%s: bundled font was not copied beside captions.ass" % label)
                probe = ffprobe_json(video)
                vstream = next(s for s in probe["streams"]
                               if s["codec_type"] == "video")
                astream = next((s for s in probe["streams"]
                                if s["codec_type"] == "audio"), None)
                self.assertEqual((vstream["width"], vstream["height"]),
                                 (VIDEO_W, VIDEO_H))
                self.assertEqual(vstream["avg_frame_rate"], "30/1")
                self.assertEqual(vstream["codec_name"], "h264")
                self.assertLessEqual(
                    abs(int(vstream["nb_frames"]) - 102), 2,
                    "expected ~102 frames for %.2f s at 30 fps"
                    % self.source_duration)
                self.assertIsNotNone(astream, "rendered clip has no audio stream")
                self.assertEqual(astream["codec_name"], "aac")

        boxed_doc = self.load_result("boxed")
        control_doc = self.load_result("control")
        boxed_checks = boxed_doc["verification"]["checks"]
        control_checks = control_doc["verification"]["checks"]

        # Absent letterbox keeps the pre-existing verification exactly: the
        # same 41 checks, no letterbox keys, no letterbox section.
        self.assertEqual(len(control_checks), PLAIN_BURN_SIDECAR_CHECKS)
        self.assertFalse(LETTERBOX_CHECKS & set(control_checks),
                         "letterbox checks leaked into the no-letterbox render")
        self.assertNotIn("letterbox", control_doc["verification"])
        # Present letterbox adds exactly the two checks and nothing else.
        self.assertEqual(len(boxed_checks), BOXED_BURN_SIDECAR_CHECKS)
        self.assertEqual(set(boxed_checks) - set(control_checks),
                         LETTERBOX_CHECKS)
        self.assertEqual(set(control_checks) - set(boxed_checks), set())
        for key in sorted(LETTERBOX_CHECKS):
            self.assertIs(boxed_checks[key], True,
                          "verification check %s is not True" % key)

        # verification.letterbox: geometry from the contract, bar/content
        # stats from derive's own decoded mid-video greyscale frame.
        info = boxed_doc["verification"]["letterbox"]
        self.assertLetterboxInfo(info, 20, 20, BOX_TOP_PX, BOX_BOTTOM_PX,
                                 BOX_CONTENT_ROWS)

        # The exact filter is setsar=1,crop=...,pad=...,ass=... in that order.
        boxed_ctx = derive.validate_recipe(
            json.loads(json.dumps(self.recipes["boxed"])))
        self.assertEqual(boxed_ctx["letterbox"],
                         {"top_pct": 20.0, "bottom_pct": 20.0})
        self.assertEqual(boxed_ctx["letterbox_px"], (192, 192))
        self.assertIn("letterbox top 20% bottom 20%", boxed_ctx["comment"])
        boxed_filter = self.filter_graph(boxed_doc)
        self.assertEqual(boxed_filter, derive.build_filter(boxed_ctx))
        self.assertIn(
            "setsar=1,crop=540:576:0:192,pad=540:960:0:192:black,"
            "ass=captions.ass:fontsdir=fonts", boxed_filter)
        self.assertLess(boxed_filter.index("setsar=1"),
                        boxed_filter.index("crop=540:576:0:192"))
        self.assertLess(boxed_filter.index("crop=540:576:0:192"),
                        boxed_filter.index("pad=540:960:0:192:black"))
        self.assertLess(boxed_filter.index("pad=540:960:0:192:black"),
                        boxed_filter.index("ass=captions.ass:fontsdir=fonts"))
        boxed_txt = read_text(os.path.join(self.outs["boxed"], "command.txt"))
        self.assertIn("crop=540:576:0:192", boxed_txt)
        self.assertIn("pad=540:960:0:192:black", boxed_txt)
        self.assertIn(
            "letterbox top 20% bottom 20% (192 + 192 black rows; content rows "
            "192-767 of 960)", boxed_txt)

        # No letterbox: the pre-existing graph has no crop/pad and no letterbox
        # metadata; the context carries no letterbox values.
        control_ctx = derive.validate_recipe(
            json.loads(json.dumps(self.recipes["control"])))
        self.assertIsNone(control_ctx["letterbox"])
        self.assertIsNone(control_ctx["letterbox_px"])
        self.assertNotIn("letterbox", control_ctx["comment"])
        control_filter = self.filter_graph(control_doc)
        self.assertEqual(control_filter, derive.build_filter(control_ctx))
        for token in ("crop=", "pad=", "letterbox"):
            self.assertNotIn(token, control_filter,
                             "no-letterbox filter graph contains %r" % token)
        self.assertIn("setsar=1,ass=captions.ass:fontsdir=fonts", control_filter)
        control_txt = read_text(os.path.join(self.outs["control"], "command.txt"))
        for token in ("crop=", "pad=", "letterbox top", "letterbox:"):
            self.assertNotIn(token, control_txt,
                             "no-letterbox command.txt contains %r" % token)

    def test_02_sidecars_ass_and_determinant_are_letterbox_independent(self):
        # The letterbox happens in the encoded picture only: the caption plan
        # (ASS) and the SRT/VTT sidecars are byte-for-byte the plain render's.
        for name in ("captions.ass", "captions.es.srt", "captions.es.vtt"):
            boxed_bytes = read_bytes(os.path.join(self.outs["boxed"], name))
            control_bytes = read_bytes(os.path.join(self.outs["control"], name))
            self.assertEqual(boxed_bytes, control_bytes,
                             "%s changed when letterbox was enabled" % name)

        # Truth for the sidecars and ASS comes from the plain (non-highlight)
        # caption builder: one cue, same text and times, unaffected by bars.
        transcript = subtitles.load_transcript(self.transcript)
        ranges = [dict(item)
                  for item in self.recipes["boxed"]["edit"]["ranges"]]
        target = round(sum(item["out_s"] - item["in_s"] for item in ranges), 6)
        cues = subtitles.build_cues(
            transcript, offset_s=OFFSET_S, ranges=ranges, duration_s=target,
            style=self.style)
        self.assertEqual(
            [(cue["start"], cue["end"], cue["text"]) for cue in cues],
            [(0.60, 2.10, "sol luz mar")])
        for kind, formatter in (("srt", subtitles.format_srt),
                                ("vtt", subtitles.format_vtt)):
            boxed_text = read_text(
                os.path.join(self.outs["boxed"], "captions.es." + kind))
            control_text = read_text(
                os.path.join(self.outs["control"], "captions.es." + kind))
            expected = formatter(cues, style=self.style)
            self.assertEqual(boxed_text, expected,
                             "%s is not the plain builder's output" % kind)
            self.assertEqual(control_text, expected,
                             "%s is not the plain builder's output" % kind)
        srt_text = read_text(
            os.path.join(self.outs["boxed"], "captions.es.srt"))
        vtt_text = read_text(
            os.path.join(self.outs["boxed"], "captions.es.vtt"))
        self.assertIn("00:00:00,600 --> 00:00:02,100", srt_text)
        self.assertIn("00:00:00.600 --> 00:00:02.100", vtt_text)
        self.assertEqual(srt_text.count("-->"), 1)
        self.assertEqual(vtt_text.count("-->"), 1)
        self.assertIn("sol luz mar", srt_text)
        self.assertIn("sol luz mar", vtt_text)

        # The letterbox is part of the derivative determinant (both pct fields
        # only); the plain control has none; the ids therefore differ.
        boxed_det = derive.derivative_determinant(self.recipes["boxed"])
        control_det = derive.derivative_determinant(self.recipes["control"])
        self.assertEqual(boxed_det["letterbox"],
                         {"top_pct": 20, "bottom_pct": 20})
        self.assertNotIn("letterbox", control_det)
        self.assertNotEqual(self.recipes["boxed"]["derivative_id"],
                            self.recipes["control"]["derivative_id"])
        self.assertEqual(self.recipes["boxed"]["derivative_id"],
                         derive.compute_derivative_id(self.recipes["boxed"]))

    def test_03_control_frames_show_red_green_blue_bands(self):
        frames = self.decoded("control", BAND_FRAMES)
        for number in BAND_FRAMES:
            raw = frames[number]
            where = "control frame %d" % number
            hues = hue_counts(raw)
            # red rows 0..191 and blue rows 768..959 survive intact; the band
            # counts are exact full rows (540 px * 192 rows = 103680).
            self.assertEqual(hues["red"], BAND_FULL_ROWS * VIDEO_W,
                             "%s: red band px count %r" % (where, hues))
            self.assertEqual(hues["blue"], BAND_FULL_ROWS * VIDEO_W,
                             "%s: blue band px count %r" % (where, hues))
            if number == CAPTION_FRAME:
                self.assertGreaterEqual(
                    hues["green"], 300000,
                    "%s: green band should still cover most of rows 192..767; %r"
                    % (where, hues))
            else:
                self.assertEqual(hues["green"], BAND_GREEN_ROWS * VIDEO_W,
                                 "%s: green band px count %r" % (where, hues))
            # Row means: top red, middle green, bottom blue.
            self.assertRowsDominant(raw, 0, 191, "red", BAND_RED_MIN,
                                    BAND_RED_MARGIN, where)
            self.assertRowsDominant(raw, 192, 767, "green", CONTENT_GREEN_MIN,
                                    CONTENT_GREEN_MARGIN, where)
            self.assertRowsDominant(raw, 768, 959, "blue", BAND_BLUE_MIN,
                                    BAND_BLUE_MARGIN, where)
            # The plain frame has content in every row: no bars were added.
            first, last = content_extent(raw)
            self.assertEqual((first, last), (0, 959),
                             "%s: plain frame should not have black bars" % where)
            # The source band boundaries are exactly 192 and 768 (no scaling):
            self.assertGreaterEqual(row_mean_rgb(raw, 191)[0], BAND_RED_MIN)
            self.assertGreaterEqual(row_mean_rgb(raw, 192)[1], CONTENT_GREEN_MIN)
            self.assertGreaterEqual(row_mean_rgb(raw, 767)[1], CONTENT_GREEN_MIN)
            self.assertGreaterEqual(row_mean_rgb(raw, 768)[2], BAND_BLUE_MIN)

        # The caption is visible in the plain control too, inside the green band.
        pixels = classify_pixels(frames[CAPTION_FRAME])
        counts = self.assertCaptionVisible(pixels, "control frame %d"
                                           % CAPTION_FRAME)
        self.assertGreaterEqual(counts["white"], MIN_WHITE)
        white_bbox = class_bbox(pixels, VIDEO_W, VIDEO_H, (WHITE,))
        purple_bbox = class_bbox(pixels, VIDEO_W, VIDEO_H, (PURPLE,))
        self.assertGreaterEqual(white_bbox[2], 192)
        self.assertLessEqual(white_bbox[3], 767)
        self.assertGreaterEqual(purple_bbox[2], 192)
        self.assertLessEqual(purple_bbox[3], 767)

    def test_04_boxed_frames_bars_black_content_green_no_squeeze(self):
        boxed_frames = self.decoded("boxed", BAND_FRAMES)
        control_frames = self.decoded("control", BAND_FRAMES)
        for number in BAND_FRAMES:
            raw = boxed_frames[number]
            control = control_frames[number]
            where = "boxed frame %d" % number

            # 1) rows 0..191 and 768..959 are opaque black (ringing tolerated).
            self.assertBarGeometry(raw, BOX_TOP_PX, BOX_BOTTOM_PX,
                                   BOX_CONTENT_ROWS, where)

            # 2) no red or blue pixels anywhere: the source's top/bottom bands
            #    were removed, not squeezed or scaled into the content band.
            hues = hue_counts(raw)
            self.assertEqual(hues["red"], 0,
                             "%s: red band pixels survived the crop: %r"
                             % (where, hues))
            self.assertEqual(hues["blue"], 0,
                             "%s: blue band pixels survived the crop: %r"
                             % (where, hues))
            if number != CAPTION_FRAME:
                self.assertEqual(hues["green"], BAND_GREEN_ROWS * VIDEO_W,
                                 "%s: content band px count %r" % (where, hues))
            else:
                self.assertGreaterEqual(hues["green"], 300000,
                                        "%s: green band px count %r"
                                        % (where, hues))

            # 3) every content row 192..767 is the green band (even the caption
            #    rows remain green-dominant as a row average).
            self.assertRowsDominant(raw, 192, 767, "green", CONTENT_GREEN_MIN,
                                    CONTENT_GREEN_MARGIN, where)

            # 4) pixel positions are kept, not rescaled: content rows 192..767
            #    match the plain control's same rows (measured byte-identical
            #    except a single sub-LSB byte at frame 15).
            mean_abs, changed = content_delta(raw, control)
            self.assertLessEqual(
                mean_abs, CONTENT_MEAN_ABS_DELTA_MAX,
                "%s: content rows differ from the control (mean abs %.4f > %g); "
                "the content band may be scaled" % (where, mean_abs,
                                                    CONTENT_MEAN_ABS_DELTA_MAX))
            self.assertLessEqual(
                changed, CONTENT_CHANGED_MAX,
                "%s: %d content bytes changed by > 24 vs control (allowed %d)"
                % (where, changed, CONTENT_CHANGED_MAX))

        # 5) captions at frame 45 are white + purple, inside the 20/20 content
        #    band, with the same counts and bboxes as the plain control.
        raw = boxed_frames[CAPTION_FRAME]
        control = control_frames[CAPTION_FRAME]
        pixels = classify_pixels(raw)
        control_pixels = classify_pixels(control)
        counts = self.assertCaptionVisible(pixels, "boxed frame %d"
                                           % CAPTION_FRAME)
        self.assertCountsClose(pixels, control_pixels,
                               "boxed frame %d vs control" % CAPTION_FRAME)
        boxed_white = class_bbox(pixels, VIDEO_W, VIDEO_H, (WHITE,))
        boxed_purple = class_bbox(pixels, VIDEO_W, VIDEO_H, (PURPLE,))
        control_white = class_bbox(control_pixels, VIDEO_W, VIDEO_H, (WHITE,))
        control_purple = class_bbox(control_pixels, VIDEO_W, VIDEO_H, (PURPLE,))
        for name, boxed_bbox, control_bbox in (
                ("white", boxed_white, control_white),
                ("purple", boxed_purple, control_purple)):
            for edge, got, expected in zip(("left", "right", "top", "bottom"),
                                           boxed_bbox, control_bbox):
                self.assertLessEqual(
                    abs(got - expected), MAX_CAPTION_BBOX_DRIFT,
                    "%s caption %s edge drifted %d px under letterbox "
                    "(boxed=%r control=%r)"
                    % (name, edge, abs(got - expected), boxed_bbox,
                       control_bbox))
        # Every caption pixel (fill + contour, with anti-aliasing) is inside
        # rows 192..767, so the bars never cover caption ink and the text was
        # not clipped: the caption rows are strictly inside the content band.
        for name, codes in (("white", (WHITE,)), ("purple", (PURPLE,))):
            extent = class_row_extent(pixels, codes)
            self.assertIsNotNone(extent, "boxed frame 45 has no %s px" % name)
            self.assertGreater(extent[0], BOX_CONTENT_ROWS[0],
                               "%s ink touches the top content boundary" % name)
            self.assertLess(extent[1], BOX_CONTENT_ROWS[1],
                            "%s ink touches the bottom content boundary" % name)
        self.assertGreaterEqual(counts["white"], MIN_WHITE)

    def test_05_asymmetric_bars_and_half_up_rounding(self):
        # Rounding rule: floor(height * pct / 100 + 0.5), half-up.
        self.assertEqual(
            derive._letterbox_pixels({"top_pct": 12.5, "bottom_pct": 20}, 960),
            (120, 192))
        self.assertEqual(
            derive._letterbox_pixels({"top_pct": 20, "bottom_pct": 20}, 1920),
            (384, 384))
        # 400 * 12.625% = 50.5 -> 51 (half up); 400 * 12.375% = 49.5 -> 50.
        self.assertEqual(
            derive._letterbox_pixels({"top_pct": 12.625, "bottom_pct": 0}, 400),
            (51, 0))
        self.assertEqual(
            derive._letterbox_pixels({"top_pct": 12.375, "bottom_pct": 0}, 400),
            (50, 0))
        # 960 * 33% = 316.8 -> 317 (odd, refused by validation below).
        self.assertEqual(
            derive._letterbox_pixels({"top_pct": 33, "bottom_pct": 20}, 960),
            (317, 192))

        doc = self.load_result("asym")
        self.assertEqual(self.procs["asym"].returncode, 0)
        self.assertEqual(doc["status"], "ready", doc.get("error"))
        self.assertTrue(doc["verification"]["all_ok"],
                        "asym failed checks: %r" % self.failed_checks(doc))
        self.assertEqual(self.failed_checks(doc), [])
        control_checks = self.load_result("control")["verification"]["checks"]
        asym_checks = doc["verification"]["checks"]
        self.assertEqual(len(asym_checks), BOXED_BURN_SIDECAR_CHECKS)
        self.assertEqual(set(asym_checks) - set(control_checks),
                         LETTERBOX_CHECKS)
        self.assertEqual(set(control_checks) - set(asym_checks), set())
        for key in sorted(LETTERBOX_CHECKS):
            self.assertIs(asym_checks[key], True, key)

        self.assertLetterboxInfo(doc["verification"]["letterbox"],
                                 12.5, 20, ASYM_TOP_PX, ASYM_BOTTOM_PX,
                                 ASYM_CONTENT_ROWS)

        ctx = derive.validate_recipe(json.loads(json.dumps(self.recipes["asym"])))
        self.assertEqual(ctx["letterbox"],
                         {"top_pct": 12.5, "bottom_pct": 20.0})
        self.assertEqual(ctx["letterbox_px"], (120, 192))
        asym_filter = self.filter_graph(doc)
        self.assertEqual(asym_filter, derive.build_filter(ctx))
        self.assertIn(
            "setsar=1,crop=540:648:0:120,pad=540:960:0:120:black,"
            "ass=captions.ass:fontsdir=fonts", asym_filter)
        asym_txt = read_text(os.path.join(self.outs["asym"], "command.txt"))
        self.assertIn("crop=540:648:0:120", asym_txt)
        self.assertIn("pad=540:960:0:120:black", asym_txt)
        self.assertIn(
            "letterbox top 12.5% bottom 20% (120 + 192 black rows; content "
            "rows 120-767 of 960)", asym_txt)

        frames = self.decoded("asym", BAND_FRAMES)
        for number in BAND_FRAMES:
            raw = frames[number]
            where = "asym frame %d" % number
            self.assertBarGeometry(raw, ASYM_TOP_PX, ASYM_BOTTOM_PX,
                                   ASYM_CONTENT_ROWS, where)
            # 12.5% top keeps the bottom 72 rows of the red top band as content:
            # rows 120..191 are red, rows 192..767 green, and the blue band is
            # gone completely.  Not a squeeze: red px = 72 rows * 540 px.
            hues = hue_counts(raw)
            self.assertEqual(
                hues["red"], (ASYM_RED_ROWS[1] - ASYM_RED_ROWS[0] + 1) * VIDEO_W,
                "%s: surviving red band px count %r" % (where, hues))
            self.assertEqual(hues["blue"], 0,
                             "%s: blue band px count %r" % (where, hues))
            if number != CAPTION_FRAME:
                self.assertEqual(hues["green"], BAND_GREEN_ROWS * VIDEO_W,
                                 "%s: green band px count %r" % (where, hues))
            else:
                self.assertGreaterEqual(hues["green"], 300000,
                                        "%s: green band px count %r"
                                        % (where, hues))
            self.assertRowsDominant(raw, 120, 191, "red", BAND_RED_MIN,
                                    BAND_RED_MARGIN, where)
            self.assertRowsDominant(raw, 192, 767, "green", CONTENT_GREEN_MIN,
                                    CONTENT_GREEN_MARGIN, where)
            # boundary rows around top_px: 119 is near-black (codec ringing at
            # the boundary raises its mean channel to at most 9.76 at frame 15),
            # 120 is the first red content row.
            self.assertLessEqual(max(row_mean_rgb(raw, 119)), 20.0,
                                 "%s: row 119 (last top-bar row) is not near-black"
                                 % where)
            self.assertGreaterEqual(row_mean_rgb(raw, 120)[0], BAND_RED_MIN,
                                    "%s: row 120 (first content row) is not red"
                                    % where)
        # Captions at 1.5 s stay on screen and inside the 120..767 content band.
        pixels = classify_pixels(frames[CAPTION_FRAME])
        self.assertCaptionVisible(pixels, "asym frame %d" % CAPTION_FRAME)
        control_pixels = classify_pixels(
            self.decoded("control", (CAPTION_FRAME,))[CAPTION_FRAME])
        self.assertCountsClose(pixels, control_pixels,
                               "asym frame %d vs control" % CAPTION_FRAME)
        for name, code in (("white", WHITE), ("purple", PURPLE)):
            extent = class_row_extent(pixels, (code,))
            self.assertIsNotNone(extent)
            self.assertGreater(extent[0], ASYM_CONTENT_ROWS[0])
            self.assertLess(extent[1], ASYM_CONTENT_ROWS[1])

    def test_06_marker_current_rectangle_inside_content_band(self):
        boxed_doc = self.load_result("marker-boxed")
        plain_doc = self.load_result("marker-plain")
        for label, doc, expected_checks in (
                ("marker-boxed", boxed_doc, BOXED_MARKER_CHECKS),
                ("marker-plain", plain_doc, PLAIN_MARKER_CHECKS)):
            with self.subTest(label=label):
                self.assertEqual(self.procs[label].returncode, 0)
                self.assertEqual(doc["status"], "ready", doc.get("error"))
                self.assertTrue(doc["verification"]["all_ok"],
                                "%s failed checks: %r"
                                % (label, self.failed_checks(doc)))
                self.assertEqual(self.failed_checks(doc), [])
                self.assertEqual(len(doc["verification"]["checks"]),
                                 expected_checks)
                self.assertTrue(doc["verification"]["checks"]["cue_words"],
                                "%s: marker_current cue_words check missing" % label)

        boxed_checks = boxed_doc["verification"]["checks"]
        plain_checks = plain_doc["verification"]["checks"]
        self.assertEqual(set(boxed_checks) - set(plain_checks),
                         LETTERBOX_CHECKS)
        self.assertEqual(set(plain_checks) - set(boxed_checks), set())
        self.assertNotIn("letterbox", plain_doc["verification"])
        info = boxed_doc["verification"]["letterbox"]
        self.assertLetterboxInfo(info, 20, 20, BOX_TOP_PX, BOX_BOTTOM_PX,
                                 BOX_CONTENT_ROWS)
        self.assertIn(
            "setsar=1,crop=540:576:0:192,pad=540:960:0:192:black,"
            "ass=captions.ass:fontsdir=fonts",
            self.filter_graph(boxed_doc))
        self.assertNotIn("crop=", self.filter_graph(plain_doc))

        # decode_frames emits selected frames in stream order, so request them
        # in ascending frame-number order.
        frames = self.decoded(
            "marker-boxed",
            tuple(sorted(MARKER_FRAMES + (MARKER_GAP_FRAME,))))
        plain_frames = self.decoded("marker-plain", MARKER_FRAMES)
        for number in MARKER_FRAMES:
            raw = frames[number]
            plain_raw = plain_frames[number]
            where = "marker-boxed frame %d" % number
            t = number / float(FPS)
            entry = active_marker_word(t)
            self.assertIsNotNone(entry, "%s: no fixture word active at %.4f s"
                                 % (where, t))
            word, start, end, rect = entry
            box = rect_pixel_box(rect)
            pixels = classify_pixels(raw)
            plain_pixels = classify_pixels(plain_raw)

            # Bars are black, content starts at row 192; the marker rectangle
            # and all lettering sit well inside the content band.
            # The dark fixture's content is (18, 20, 20), so rows with a mean
            # channel above 9 are the content band; black bars measure 0.
            self.assertBarGeometry(raw, BOX_TOP_PX, BOX_BOTTOM_PX,
                                   BOX_CONTENT_ROWS, where,
                                   extent_threshold=9)

            green_total = pixels.count(GREEN)
            self.assertGreaterEqual(
                green_total, MIN_MARKER_GREEN,
                "%s (%s, %.4f s): too little marker green (%d)"
                % (where, word, t, green_total))
            bbox = class_bbox(pixels, VIDEO_W, VIDEO_H, (GREEN,))
            self.assertIsNotNone(bbox, "%s: no green marker pixels" % where)
            for side, measured, expected in zip(
                    ("left", "right", "top", "bottom"), bbox, box):
                self.assertLessEqual(
                    abs(measured - expected), MARKER_RECT_DRIFT,
                    "%s (%s): green mask %s edge %d is not the expected %d "
                    "(bbox=%r expected box=%r)"
                    % (where, word, side, measured, expected, bbox, box))
            self.assertEqual(
                green_outside_box(pixels, box), 0,
                "%s (%s): green marker pixels outside the expected word "
                "rectangle (expected pixel box %r, bbox=%r)"
                % (where, word, box, bbox))
            self.assertLessEqual(
                background_inside_box(pixels, box), MARKER_BG_INSIDE_MAX,
                "%s (%s): background shows inside the marker block; it is not "
                "solid (box=%r)" % (where, word, box))
            pure_run = longest_pure_green_run(pixels, box)
            self.assertGreaterEqual(
                pure_run, MIN_PURE_GREEN_ROWS,
                "%s (%s): no solid full-width green band inside the block "
                "(longest run %d rows, box=%r)" % (where, word, pure_run, box))
            # The rectangle is wholly inside the 20/20 content band: its rows
            # (500..543) are above the bottom bar and below the top bar, and
            # so are all white/purple letter pixels.
            self.assertGreaterEqual(bbox[2], BOX_CONTENT_ROWS[0],
                                    "%s: marker green above content band" % where)
            self.assertLessEqual(bbox[3], BOX_CONTENT_ROWS[1],
                                 "%s: marker green below content band" % where)
            for name, codes in (("green marker", (GREEN,)),
                                ("white fill", (WHITE,)),
                                ("purple contour", (PURPLE,))):
                extent = class_row_extent(pixels, codes)
                self.assertIsNotNone(extent, "%s: no %s px" % (where, name))
                self.assertGreaterEqual(extent[0], BOX_CONTENT_ROWS[0],
                                        "%s: %s starts above the content band"
                                        % (where, name))
                self.assertLessEqual(extent[1], BOX_CONTENT_ROWS[1],
                                     "%s: %s ends below the content band"
                                     % (where, name))
            # Captions stay visible and unchanged vs the no-letterbox marker
            # render: white fill + purple contour counts and shapes (IoU).
            self.assertCaptionVisible(pixels, where)
            self.assertLetteringStable(pixels, plain_pixels, where)
            self.assertMarkerHues(raw, pixels, where)

            # The letterboxed content rows (192..767) hold the same picture as
            # the no-letterbox marker render; the only difference is the black
            # bars, which lie outside the content rows.
            mean_abs, changed = content_delta(raw, plain_raw)
            self.assertLessEqual(
                mean_abs, CONTENT_MEAN_ABS_DELTA_MAX,
                "%s: content rows differ from the no-letterbox marker render "
                "(mean abs %.4f > %g)" % (where, mean_abs,
                                          CONTENT_MEAN_ABS_DELTA_MAX))
            self.assertLessEqual(
                changed, CONTENT_CHANGED_MAX,
                "%s: %d content bytes changed by > 24 vs plain (allowed %d)"
                % (where, changed, CONTENT_CHANGED_MAX))

        # The 1.50 s gap frame has captions but no current word: no marker
        # green, white/purple lettering still visible inside the content band.
        gap_raw = frames[MARKER_GAP_FRAME]
        gap_pixels = classify_pixels(gap_raw)
        self.assertIsNone(active_marker_word(MARKER_GAP_FRAME / float(FPS)))
        self.assertEqual(gap_pixels.count(GREEN), 0,
                         "gap frame %d has marker green where no word is active"
                         % MARKER_GAP_FRAME)
        self.assertCaptionVisible(gap_pixels,
                                  "marker-boxed gap frame %d" % MARKER_GAP_FRAME)
        self.assertBarGeometry(gap_raw, BOX_TOP_PX, BOX_BOTTOM_PX,
                               BOX_CONTENT_ROWS,
                               "marker-boxed gap frame %d" % MARKER_GAP_FRAME,
                               extent_threshold=9)

    def test_07_cli_refusals_leave_no_output(self):
        # 1) odd bar rows: 33% top of 960 = 316.8 -> 317 (odd) -> refused.
        odd = json.loads(json.dumps(self.recipes["control"]))
        odd["letterbox"] = {"top_pct": 33, "bottom_pct": 20}
        odd["derivative_id"] = derive.compute_derivative_id(odd)
        odd_out = os.path.join(self.tmp, "out-refuse-odd")
        odd_proc = self._run(odd, "refuse-odd", "band", odd_out)
        self.assertEqual(odd_proc.returncode, 2,
                         "odd-row letterbox should be refused with rc=2; "
                         "stdout=%r stderr=%r"
                         % (odd_proc.stdout[-800:], odd_proc.stderr[-800:]))
        self.assertIn("error: letterbox:", odd_proc.stderr)
        self.assertIn("even number of rows", odd_proc.stderr)
        self.assertIn("got 317 and 192 at encode.height 960", odd_proc.stderr)
        self.assertIn("yuv420p", odd_proc.stderr)
        self.assertFalse(os.path.exists(odd_out),
                         "a pre-flight letterbox refusal wrote its out-dir")
        with self.assertRaises(derive.DeriveError) as caught:
            derive.validate_recipe(json.loads(json.dumps(odd)))
        self.assertIn("even number of rows", str(caught.exception))

        # 2) letterbox on a caption-only (render_video:false) recipe: refused.
        side = json.loads(json.dumps(self.recipes["control"]))
        side["render_video"] = False
        side["encode"] = None
        side["captions"]["mode"] = "sidecar"
        side["letterbox"] = {"top_pct": 20, "bottom_pct": 20}
        side["derivative_id"] = derive.compute_derivative_id(side)
        side_out = os.path.join(self.tmp, "out-refuse-novideo")
        side_proc = self._run(side, "refuse-novideo", "band", side_out)
        self.assertEqual(side_proc.returncode, 2,
                         "render_video:false letterbox should be refused with "
                         "rc=2; stdout=%r stderr=%r"
                         % (side_proc.stdout[-800:], side_proc.stderr[-800:]))
        self.assertIn("error: letterbox:", side_proc.stderr)
        self.assertIn("render_video:false has no rendered video frame",
                      side_proc.stderr)
        self.assertIn("letterbox is invalid", side_proc.stderr)
        self.assertFalse(os.path.exists(side_out),
                         "the render_video:false refusal wrote its out-dir")
        with self.assertRaises(derive.DeriveError) as caught:
            derive.validate_recipe(json.loads(json.dumps(side)))
        self.assertIn("render_video:false", str(caught.exception))

        # 3) an odd row count alone is enough: 12.625% of 400 = 50.5 -> 51.
        self.assertEqual(
            derive._letterbox_pixels({"top_pct": 12.625, "bottom_pct": 0}, 400),
            (51, 0))

    def test_08_filter_geometry_at_1080x1920_and_determinant(self):
        # 20/20 at the contract's 1080x1920 encode height: 384 + 384 black
        # rows, content rows 384..1535 (1152 rows), no scaling of the width.
        big = json.loads(json.dumps(self.recipes["boxed"]))
        big["encode"]["width"] = 1080
        big["encode"]["height"] = 1920
        big["derivative_id"] = derive.compute_derivative_id(big)
        ctx = derive.validate_recipe(big)
        self.assertEqual(ctx["letterbox_px"], (384, 384))
        self.assertEqual(ctx["letterbox"],
                         {"top_pct": 20.0, "bottom_pct": 20.0})
        chain = derive.build_filter(ctx)
        self.assertIn(
            "setsar=1,crop=1080:1152:0:384,pad=1080:1920:0:384:black", chain)
        self.assertIn("letterbox top 20% bottom 20%", ctx["comment"])

        # 12.5/20 at 540x960: 120 + 192 rows, 648 content rows.
        asym_ctx = derive.validate_recipe(
            json.loads(json.dumps(self.recipes["asym"])))
        self.assertEqual(asym_ctx["letterbox_px"], (120, 192))
        self.assertEqual(
            VIDEO_H - ASYM_TOP_PX - ASYM_BOTTOM_PX, ASYM_CONTENT_H)
        self.assertIn(
            "setsar=1,crop=540:648:0:120,pad=540:960:0:120:black",
            derive.build_filter(asym_ctx))

        # Determinant: only top_pct/bottom_pct enter it; absent/null and extra
        # keys keep the id; changing a percentage changes it.
        boxed = self.recipes["boxed"]
        control = self.recipes["control"]
        self.assertEqual(derive.derivative_determinant(boxed)["letterbox"],
                         {"top_pct": 20, "bottom_pct": 20})
        self.assertNotIn("letterbox",
                         derive.derivative_determinant(control))
        extra = json.loads(json.dumps(boxed))
        extra["letterbox"]["ignored"] = "bars"
        self.assertEqual(derive.compute_derivative_id(extra),
                         boxed["derivative_id"])
        self.assertEqual(
            derive.validate_recipe(extra)["letterbox"],
            {"top_pct": 20.0, "bottom_pct": 20.0})
        null = json.loads(json.dumps(control))
        null["letterbox"] = None
        self.assertEqual(derive.compute_derivative_id(null),
                         control["derivative_id"])
        self.assertNotIn('"letterbox"', derive.canonical_json(
            derive.derivative_determinant(null)))
        changed = json.loads(json.dumps(boxed))
        changed["letterbox"]["top_pct"] = 10
        changed["derivative_id"] = derive.compute_derivative_id(changed)
        self.assertNotEqual(changed["derivative_id"], boxed["derivative_id"])
        self.assertNotEqual(boxed["derivative_id"], control["derivative_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
