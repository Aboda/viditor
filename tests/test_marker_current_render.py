#!/usr/bin/env python3
r"""Renderer-level tests for the current-word-only ``marker_current`` highlight.

Run from the repo root with:

    C:\Python311\python.exe -X utf8 tests\test_marker_current_render.py

``marker_current`` paints one solid #39FF14 rectangle behind the word that is
being spoken and leaves every other word as the unchanged plain white/purple
lettering.  These tests render a short synthetic 30 fps / 540x960 working
master through the real derive.py CLI twice (marker_current and plain) using
the bundled Roboto Medium font and a compact test style, then decode the actual
H.264 frames (caption-band crop) and classify pixels into white / green /
purple / background.

Fixture on the derivative timeline (transcript offset_s = +0.5 s)::

    cue 1  0.60-2.10 s   sol 0.60-0.90   (gap)   luz 1.20-1.50   (gap)   mar 1.80-2.10
    cue 2  2.20-3.40 s   sol 2.20-2.40   luz 2.40-2.60   mar 2.60-2.80
                         ves 2.80-3.00   pan 3.00-3.20   rio 3.20-3.40
    cue 2 wraps as "sol luz mar\Nves pan rio" (max_line_chars = 12)

Cue 1 has word gaps; cue 2 hands over at adjacent word boundaries and wraps
onto two lines (three words per line).  Frame n is at n/30 s, so every word
boundary lands on an exact frame time and frames just before, exactly at and
just after each boundary pin the rounded centisecond state: a word is active
iff rounded start <= t < rounded end, so the end boundary already belongs to
the gap or to the next word.  Frame 27 (0.90 s) is a gap, not sol; frame 36
(1.20 s) is luz only; frame 63 (2.10 s) is the cue end.

Expected rectangle geometry is derived independently from the fixture (it is
not read back from subtitles.py).  With the bundled Roboto Medium (winAscent
2146 + winDescent 555 = 2701 font units mapped to font_size 44) the glyph scale
is 44 / 2701 = 0.0162903 px/unit, a line box is 44 px tall and the single-line
baseline is 960 - 420 - 555 * 44 / 2701 = 530.9589 px.  At alignment 2 in a
540 px playfield with margin_l = margin_r = 30 the text block is centered at
x = 270.  Roboto advances at 44 px: sol 44.7331, luz 43.8371, mar 58.8078,
ves 51.6238, pan 55.3869, rio 39.2432, space 8.3080.  Line 1 ("sol luz mar",
163.9941 px wide) starts at x = 188.0030; line 2 ("ves pan rio", 162.8700 px)
at x = 188.5650.  marker_current pads each word's advance span by
0.15 * 44 = 6.6 px on both sides and draws from baseline - 0.70 * 44 = 30.8 px
to baseline + 0.30 * 44 = 13.2 px, i.e. a 44 px tall block.  The hard-coded
rectangles below hold those numbers rounded to the two decimals ASS carries;
parsed ASS events must match them within 0.02 px.

Expected states are checked against the decoded frames at three levels:

* per-word white fill / marker green in each word's plain-render fill columns,
* the green mask's bounding box, solid interior and full-width green band,
* the measured mean hues of the green block, white lettering and outline.

Measured decoded colour means (H.264, yuv420p, BT.709 tv range): green fill
~ (50, 212, 23), purple outline ~ (210, 110, 240), white fill ~ (252, 242,
252), background ~ (18, 20, 20).  Pixel classes are loose hue ranges, not
exact hex equality.

A third, supplementary burn (test_06) uses a hand-built rich cue that starts
at 0.20 s, 0.40 s before its first word, and lingers until 2.20 s, 0.10 s after
its last word ends.  build_cue_tracks() never emits leading padding - a
derived cue starts at its first token - so the hand-built cue goes through the
same real subtitles.format_ass(..., highlight=...) formatter and the same
ffmpeg/libass burn path (cwd + relative captions.ass + fontsdir=fonts,
540x960, yuv420p, BT.709 tv) that derive.py uses.

No third-party Python packages are used.  The media helpers are borrowed from
tests/test_karaoke_render.py ("tests" is put on sys.path first); this file is
runnable standalone from the repo root.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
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
    BG, FFMPEG, FFPROBE, FPS, GREEN, PURPLE, VIDEO_H, VIDEO_W, WHITE, ass_cs,
    caption_style as karaoke_caption_style, class_bbox, class_counts,
    class_overlap, classify_pixels, decode_frames, encode_profile, ffmpeg_run,
    ffprobe_json, make_source, mean_colours, media_duration, purple_near_box,
    read_bytes, read_text, run_cli, sha256, word_boxes,
)

SOURCE_SECONDS = 3.4
OFFSET_S = 0.5


def ass_bgr(hex_rgb):
    """'RRGGBB' -> the BGR hex body ASS stores in &HBBGGRR& colour tags."""
    return hex_rgb[4:6] + hex_rgb[2:4] + hex_rgb[0:2]


GREEN_HEX = "39FF14"
WHITE_HEX = "FFFFFF"
PURPLE_HEX = "D24DFF"
GREEN_BGR = ass_bgr(GREEN_HEX)  # "14FF39": #39FF14 in \1c&H14FF39&
HIGHLIGHT = {"mode": "marker_current", "color": "#" + GREEN_HEX}

# Caption-band crop used for every decoded frame: full width, absolute rows
# 440..559.  Every caption pixel of both cues - the single-line block at rows
# 500..544, the wrapped cue's two blocks at 456..500 and 500..544, plus the
# purple contour and anti-aliasing - lies inside absolute rows 456..544, so
# the crop loses no ink (assert_crop_clean checks the top/bottom row are pure
# background) while classifying 2.5x fewer pixels than the karaoke test's
# 300-row band.  All thresholds below are counts of the same ink pixels.
BAND = (0, 440, VIDEO_W, 120)
BAND_Y = BAND[1]
BAND_W, BAND_H = BAND[2], BAND[3]

# Expected geometry from the fixture (derivation in the module docstring).
# Entries are (word, start_s, end_s, line_index, (x, y, width, height)).
CUE1_WORDS = (
    ("sol", 0.60, 0.90, 0, (181.40, 500.16, 57.93, 44.00)),
    ("luz", 1.20, 1.50, 0, (234.44, 500.16, 57.04, 44.00)),
    ("mar", 1.80, 2.10, 0, (286.59, 500.16, 72.01, 44.00)),
)
CUE2_WORDS = (
    ("sol", 2.20, 2.40, 0, (181.40, 456.16, 57.93, 44.00)),
    ("luz", 2.40, 2.60, 0, (234.44, 456.16, 57.04, 44.00)),
    ("mar", 2.60, 2.80, 0, (286.59, 456.16, 72.01, 44.00)),
    ("ves", 2.80, 3.00, 1, (181.96, 500.16, 64.82, 44.00)),
    ("pan", 3.00, 3.20, 1, (241.90, 500.16, 68.59, 44.00)),
    ("rio", 3.20, 3.40, 1, (305.59, 500.16, 52.44, 44.00)),
)
CUE1_START_S, CUE1_END_S = 0.60, 2.10
CUE2_START_S, CUE2_END_S = 2.20, 3.40
CUE1_TEXT = "sol luz mar"
CUE2_LINES = ("sol luz mar", "ves pan rio")
CUE2_SPOKEN = " ".join(CUE2_LINES)
CUE2_ASS_TEXT = "\\N".join(CUE2_LINES)

# Supplementary hand-built cue (test_06): cue 1's three words in a cue that is
# already visible 0.40 s before the first word and lingers 0.10 s after the
# last word ends.
LEAD_CUE_START_S, LEAD_CUE_END_S = 0.20, 2.20

# Rows of the wrapped cue inside the caption-band crop.  The line-1 block spans
# absolute rows 456..500 (crop rows 16..60) and the line-2 block 500..544 (crop
# rows 60..104); every green pixel of line 1 lies in crop rows 0..59 and every
# green pixel of line 2 in crop rows 60..119, so row-restricted word boxes
# never see the other line.
CUE2_LINE_ROWS = ((0, 59), (60, BAND_H - 1))

# Thresholds, all measured on this fixture (comments give the measured range).
RECT_MATCH_DELTA = 0.02        # px: ASS carries two decimals
MAX_RECT_BBOX_DRIFT = 3        # px: green mask bbox vs expected rectangle bbox
MIN_MARKER_GREEN = 400         # green px per active frame (measured 893-1294)
MIN_WORD_GREEN = 250           # green px in the active word's fill columns (measured 504-896)
MIN_WORD_FILL = 200            # white fill px per word (measured 290-442)
MAX_WRONG_FILL = 12            # stray green px allowed in an inactive word box (measured 0)
MIN_OUTLINE_PIXELS = 1500      # purple contour px in the band (measured 3556-7103)
MIN_OUTLINE_NEAR_WORD = 300    # purple px within 10 px of each word box
# Solid full-width green rows inside the block (measured 6-8).  The padded
# block edge can overlap the neighbouring word's outline, so the pure-green run
# is looked for anywhere in the block: words with ascenders leave it at the
# bottom, words without ascenders at the top.
MIN_PURE_GREEN_ROWS = 5
MIN_WHITE_IOU = 0.85           # white fill mask vs plain render (measured 0.94-1.00)
MIN_PURPLE_IOU = 0.90          # purple contour mask vs plain render (measured 0.95-0.99)
MAX_WHITE_DELTA_RATIO = 0.15   # total white px vs plain render (measured <= 1.5%)
MAX_PURPLE_DELTA_RATIO = 0.15  # total purple px vs plain render (measured <= 3%)
MAX_IN_RECT_WHITE_DELTA = 30   # white px inside the active block vs plain (measured <= 11)


# --------------------------------------------------------------------------
# fixture builders


def make_transcript(path):
    """Two ASR segments; times are working-master times (offset -0.5 s)."""
    segments = []
    for words, text in ((CUE1_WORDS, CUE1_TEXT), (CUE2_WORDS, CUE2_SPOKEN)):
        segments.append({
            "start": round(words[0][1] - OFFSET_S, 3),
            "end": round(words[-1][2] - OFFSET_S, 3),
            "text": text,
            "words": [{"word": word, "start": round(start - OFFSET_S, 3),
                       "end": round(end - OFFSET_S, 3)}
                      for word, start, end, _line, _rect in words],
        })
    doc = {
        "schema": "coreback.transcript/v1",
        "language": "es",
        "language_probability": 0.99,
        "duration_s": SOURCE_SECONDS,
        "segments": segments,
    }
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return doc


def caption_style():
    """Compact test style; max_line_chars=12 wraps cue 2 into two lines."""
    style = dict(karaoke_caption_style())
    style["name"] = "marker_current_render_test_v1"
    style["max_line_chars"] = 12
    return style


# --------------------------------------------------------------------------
# independent expectation helpers


def active_word(t, words=None):
    """The fixture word whose interval contains frame time *t*, or None."""
    for entry in (CUE1_WORDS + CUE2_WORDS if words is None else words):
        if entry[1] - 1e-9 <= t < entry[2] - 1e-9:
            return entry
    return None


def cue_at(t):
    """'cue1', 'cue2' or None: which fixture cue is on screen at time *t*."""
    if CUE1_START_S - 1e-9 <= t < CUE1_END_S - 1e-9:
        return "cue1"
    if CUE2_START_S - 1e-9 <= t < CUE2_END_S - 1e-9:
        return "cue2"
    return None


def expected_rect_events():
    """(start_cs, end_cs, word, line, rect) for every fixture word interval."""
    events = []
    for words in (CUE1_WORDS, CUE2_WORDS):
        for word, start, end, line, rect in words:
            events.append((int(round(start * 100)), int(round(end * 100)),
                           word, line, rect))
    return events


def rect_pixel_box(rect):
    """Inclusive (x0, x1, y0, y1) band pixels touched by a float ASS rectangle."""
    x, y, width, height = rect
    return (int(math.floor(x)),
            int(math.ceil(x + width)) - 1,
            int(math.floor(y)) - BAND_Y,
            int(math.ceil(y + height)) - 1 - BAND_Y)


# --------------------------------------------------------------------------
# ASS parsing


EVENT_RE = re.compile(r"^Dialogue: (\d+),([^,]+),([^,]+),Default,,0,0,0,,(.*)$")
RECT_EVENT_RE = re.compile(
    r"^\{\\an7\\pos\(([-0-9.]+),([-0-9.]+)\)\\bord0\\shad0\\1a&H00&\\3a&HFF&"
    r"\\1c&H([0-9A-Fa-f]{6})&\\p1\}"
    r"m 0 0 l ([-0-9.]+) 0 l ([-0-9.]+) ([-0-9.]+) l 0 ([-0-9.]+)\{\\p0\}$")


def ass_rows(ass_text):
    """Decode Dialogue rows: layer, ASS times (cs) and text."""
    rows = []
    for line in ass_text.splitlines():
        match = EVENT_RE.match(line)
        if match:
            rows.append({
                "layer": int(match.group(1)),
                "start": match.group(2), "end": match.group(3),
                "start_cs": ass_cs(match.group(2)),
                "end_cs": ass_cs(match.group(3)),
                "text": match.group(4),
            })
    return rows


def decode_rect_rows(rows):
    """Validate marker_current layer-0 rows and return their rectangles.

    Each row must be exactly one solid axis-aligned rectangle path at an
    ``\\an7\\pos`` origin, filled with the highlight colour, with no border or
    shadow and no alpha on the fill (``\\1a&H00&``) but a transparent outline
    (``\\3a&HFF&``).  Anything else is a malformed marker_current event.
    """
    rects = []
    for row in rows:
        if row["layer"] != 0:
            continue
        match = RECT_EVENT_RE.match(row["text"])
        if match is None:
            raise AssertionError(
                "not a single solid marker_current rectangle: %r" % (row["text"],))
        x, y, colour, width, width_again, height, height_again = match.groups()
        if width != width_again or height != height_again:
            raise AssertionError(
                "rectangle path is not axis-aligned: %r" % (row["text"],))
        rects.append({
            "start_cs": row["start_cs"], "end_cs": row["end_cs"],
            "x": float(x), "y": float(y),
            "width": float(width), "height": float(height),
            "colour": colour.upper(), "text": row["text"],
        })
    return rects


# --------------------------------------------------------------------------
# decoded-frame measurement helpers


def region_counts(pixels, x0, x1, y0, y1):
    """green / white / purple counts inside an inclusive band-coordinate box."""
    counts = {"green": 0, "white": 0, "purple": 0}
    for y in range(y0, y1 + 1):
        row = pixels[y * BAND_W:(y + 1) * BAND_W]
        segment = row[x0:x1 + 1]
        counts["green"] += segment.count(GREEN)
        counts["white"] += segment.count(WHITE)
        counts["purple"] += segment.count(PURPLE)
    return counts


def green_outside_rect(pixels, box):
    """Green pixels in the caption band but outside the inclusive *box*."""
    x0, x1, y0, y1 = box
    total = pixels.count(GREEN)
    inside = sum(pixels[y * BAND_W + x0:y * BAND_W + x1 + 1].count(GREEN)
                 for y in range(y0, y1 + 1))
    return total - inside


def background_inside_rect(pixels, box):
    """Background-class pixels in the strict interior of the expected block."""
    x0, x1, y0, y1 = box
    return sum(pixels[y * BAND_W + x0 + 1:y * BAND_W + x1].count(BG)
               for y in range(y0 + 1, y1))


def longest_pure_green_run(pixels, box):
    """Longest run of consecutive rows fully green across the block interior.

    The interior columns x0+2..x1-2 must all be GREEN-classified for the whole
    row; the outer columns are the anti-aliased block edge and are excluded.
    Returns ``(best_run, (first_row, last_row))``; measured runs are 6-8 rows.
    """
    x0, x1, y0, y1 = box
    best = 0
    best_span = None
    run = 0
    for y in range(y0, y1 + 1):
        row = pixels[y * BAND_W:(y + 1) * BAND_W]
        if all(row[x] == GREEN for x in range(x0 + 2, x1 - 1)):
            run += 1
            if run > best:
                best = run
                best_span = (y - run + 1, y)
        else:
            run = 0
    return best, best_span


def word_fill_boxes(pixels, rows=(0, BAND_H - 1)):
    """Word-column boxes of the white fill mask inside band *rows*.

    Only called on plain (all-white) reference frames: no green is present, so
    the fill mask is exactly the white lettering.  Reuses the karaoke render
    test's column-gap splitter.
    """
    y0, y1 = rows
    sub = pixels[y0 * BAND_W:(y1 + 1) * BAND_W]
    boxes, runs = word_boxes(sub, BAND_W, y1 - y0 + 1)
    return boxes, runs


def white_rows(pixels, x0, x1, rows=(0, BAND_H - 1)):
    """(min_y, max_y) band rows with white fill in columns x0..x1 within *rows*."""
    min_y = None
    max_y = None
    for y in range(rows[0], rows[1] + 1):
        row = pixels[y * BAND_W:(y + 1) * BAND_W]
        if row[x0:x1 + 1].count(WHITE) >= 2:
            if min_y is None:
                min_y = y
            max_y = y
    return min_y, max_y


# --------------------------------------------------------------------------
# end-to-end derive renders and decoded-frame assertions


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available")
class MarkerCurrentRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="viditor-marker-current-render-")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.source = os.path.join(cls.tmp, "working-1080p.mp4")
        make_source(cls.source)
        cls.source_duration = round(media_duration(ffprobe_json(cls.source)), 3)
        cls.source_sha = sha256(cls.source)
        cls.source_size = os.path.getsize(cls.source)
        cls.transcript = os.path.join(cls.tmp, "transcript.json")
        make_transcript(cls.transcript)
        cls.transcript_sha = sha256(cls.transcript)
        cls.style = caption_style()
        cls.encode = encode_profile()
        cls.media_id = hashlib.sha256(
            b"marker-current-render-test-voice-original").hexdigest()
        cls.set_id = "set-" + hashlib.sha256(
            ("set|" + cls.source_sha).encode()).hexdigest()[:16]
        cls.treatment_id = "t-" + hashlib.sha256(
            ("treat|" + cls.source_sha).encode()).hexdigest()[:16]
        cls.current_recipe = cls._make_recipe("marker-current", HIGHLIGHT)
        cls.plain_recipe = cls._make_recipe("plain", None)
        cls.current_out = os.path.join(cls.tmp, "out-current")
        cls.plain_out = os.path.join(cls.tmp, "out-plain")
        cls.current_proc = cls._run(cls.current_recipe, "current", cls.current_out)
        cls.plain_proc = cls._run(cls.plain_recipe, "plain", cls.plain_out)
        for label, proc in (("marker_current", cls.current_proc),
                            ("plain", cls.plain_proc)):
            if proc.returncode != 0:
                raise AssertionError(
                    "derive %s render failed rc=%d\nstdout: %s\nstderr: %s"
                    % (label, proc.returncode, proc.stdout[-2000:],
                       proc.stderr[-2000:]))
        cls.current_video = os.path.join(cls.current_out, "video.mp4")
        cls.plain_video = os.path.join(cls.plain_out, "video.mp4")
        cls._decode_cache = {}

    @classmethod
    def _make_recipe(cls, label, highlight):
        recipe = {
            "schema": "coreback.derivative/v1",
            "set_id": cls.set_id,
            "treatment_id": cls.treatment_id,
            "title": "Marker-current renderer test - %s" % label,
            "source": {
                "kind": "working_master",
                "key": "derived/sets/%s/%s/working-1080p.mp4"
                       % (cls.set_id, cls.treatment_id),
                "sha256": cls.source_sha,
                "size_bytes": cls.source_size,
                "duration_s": cls.source_duration,
            },
            "edit": {"ranges": [{"in_s": 0.0, "out_s": cls.source_duration}]},
            "render_video": True,
            "encode": dict(cls.encode),
            "captions": {
                "mode": "burn+sidecar",
                "language": "es",
                "source": {
                    "bucket": "voice",
                    "media_id": cls.media_id,
                    "key": "derived/%s/transcript.json" % cls.media_id,
                    "sha256": cls.transcript_sha,
                    "offset_s": OFFSET_S,
                },
                "style": dict(cls.style),
            },
            "status": "requested",
            "outputs": None,
            "notes": "marker_current renderer test: %s captions, "
                     "sol/luz/mar and sol/luz/mar/ves/pan/rio" % label,
            "created_by": "marker-current-render-test",
            "created_at": "2026-12-21T00:00:00Z",
        }
        if highlight is not None:
            recipe["captions"]["highlight"] = dict(highlight)
        recipe["derivative_id"] = derive.compute_derivative_id(recipe)
        return recipe

    @classmethod
    def _run(cls, recipe, label, out_dir):
        recipe_path = os.path.join(cls.tmp, label + ".json")
        with open(recipe_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(recipe, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        return run_cli([
            "--recipe", recipe_path, "--source", cls.source,
            "--transcript", cls.transcript, "--out-dir", out_dir,
            "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE,
            "--rendered-by", "marker-current-render-test",
        ])

    # ---- shared helpers ----------------------------------------------------

    def load_result(self, out_dir):
        with open(os.path.join(out_dir, "result.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def failed_checks(self, doc):
        return sorted(key for key, value in doc["verification"]["checks"].items()
                      if not value)

    def decoded(self, video, numbers):
        """Decode frames once (cached per video + exact frame list): {n: (raw, px)}."""
        key = (video, tuple(numbers))
        cached = type(self)._decode_cache.get(key)
        if cached is None:
            raws = decode_frames(video, numbers, band=BAND)
            cached = [(raw, classify_pixels(raw)) for raw in raws]
            type(self)._decode_cache[key] = cached
        return dict(zip(numbers, cached))

    def assert_crop_clean(self, pixels, frame_number):
        """The crop's top and bottom rows are background: no caption ink is cut."""
        for row in (0, BAND_H - 1):
            row_pixels = pixels[row * BAND_W:(row + 1) * BAND_W]
            self.assertEqual(
                row_pixels.count(BG), BAND_W,
                "frame %d: caption ink touches crop edge row %d (%d non-background "
                "px); the crop no longer contains the whole caption"
                % (frame_number, row, BAND_W - row_pixels.count(BG)))

    def assert_block_matches(self, pixels, rect, frame_number):
        """The green mask is one solid axis-aligned block at expected *rect*.

        Checks the green bbox against the independently expected rectangle
        (within MAX_RECT_BBOX_DRIFT px for codec / anti-alias soft edges), that
        no green pixel exists outside it, that the rectangle interior is fully
        covered by ink (no background peeking through) and that at least
        MIN_PURE_GREEN_ROWS consecutive rows are pure green across the block.
        """
        box = rect_pixel_box(rect)
        where = ("frame %d (t=%.4f s): expected rectangle %r -> pixel box %r"
                 % (frame_number, frame_number / float(FPS), rect, box))
        green_total = pixels.count(GREEN)
        self.assertGreaterEqual(green_total, MIN_MARKER_GREEN,
                                "too little marker green; " + where)
        bbox = class_bbox(pixels, BAND_W, BAND_H, (GREEN,))
        self.assertIsNotNone(bbox, "no green marker pixels; " + where)
        for side, measured, expected in zip(
                ("left", "right", "top", "bottom"), bbox, box):
            self.assertLessEqual(
                abs(measured - expected), MAX_RECT_BBOX_DRIFT,
                "green mask %s edge %d is not the expected %d "
                "(bbox=%r, expected box=%r); %s"
                % (side, measured, expected, bbox, box, where))
        outside = green_outside_rect(pixels, box)
        self.assertEqual(outside, 0,
                         "green pixels outside the active rectangle: %d; %s"
                         % (outside, where))
        inner_bg = background_inside_rect(pixels, box)
        self.assertEqual(inner_bg, 0,
                         "background shows inside the marker block (%d px), so the "
                         "block is not solid; %s" % (inner_bg, where))
        best_run, span = longest_pure_green_run(pixels, box)
        self.assertGreaterEqual(
            best_run, MIN_PURE_GREEN_ROWS,
            "no solid full-width green band inside the block (longest pure "
            "green run %d rows %r); %s" % (best_run, span, where))
        return box

    def assert_hues(self, raw, pixels, frame_number, expect_green):
        """Decode the measured means: green block, purple contour, white fill."""
        means = mean_colours(raw, pixels)
        text = ("frame %d mean RGB (r, g, b, count) by class: %r"
                % (frame_number, {name: (round(r, 1), round(g, 1), round(b, 1), n)
                                  for name, (r, g, b, n) in means.items()}))
        if expect_green:
            green = means.get("green")
            self.assertTrue(green is not None and green[3] >= MIN_MARKER_GREEN,
                            "expected a green #39FF14 marker fill; " + text)
            r, g, b, _n = green
            self.assertGreater(g, 180, "marker fill is not green-dominant; " + text)
            self.assertGreater(g - r, 90, "marker fill is not green-dominant; " + text)
            self.assertGreater(g - b, 100, "marker fill is not green-dominant; " + text)
        else:
            self.assertNotIn("green", means,
                             "green marker present where none should be; " + text)
        purple = means.get("purple")
        self.assertTrue(purple is not None and purple[3] >= MIN_OUTLINE_PIXELS,
                        "expected a purple #D24DFF contour; " + text)
        r, g, b, _n = purple
        self.assertGreater(b, 200, "contour is not purple-blue; " + text)
        self.assertGreater(r, 170, "contour is not magenta/purple; " + text)
        self.assertGreater(r - g, 70, "contour has too little red-vs-green; " + text)
        self.assertGreater(b - g, 90, "contour has too little blue-vs-green; " + text)
        white = means.get("white")
        self.assertTrue(white is not None and white[3] >= 3 * MIN_WORD_FILL,
                        "expected a white #FFFFFF fill; " + text)
        r, g, b, _n = white
        self.assertGreater(min(r, g, b), 220, "white fill is not near-white; " + text)
        self.assertLess(max(r, g, b) - min(r, g, b), 40,
                        "white fill is tinted; " + text)

    def assert_lettering_stable(self, pixels, plain_pixels, frame_number):
        """White fill and purple contour keep their shape and size vs plain."""
        counts = class_counts(pixels)
        plain_counts = class_counts(plain_pixels)
        for name, ratio in (("white", MAX_WHITE_DELTA_RATIO),
                            ("purple", MAX_PURPLE_DELTA_RATIO)):
            current_count = counts[name]
            plain_count = plain_counts[name]
            self.assertLessEqual(
                abs(current_count - plain_count),
                max(20, int(ratio * plain_count)),
                "frame %d: %s pixel count changed under marker_current: "
                "current=%d plain=%d (counts=%r)"
                % (frame_number, name, current_count, plain_count, counts))
        white = class_overlap(pixels, plain_pixels, (WHITE,), (WHITE,))
        self.assertGreaterEqual(
            white["iou"], MIN_WHITE_IOU,
            "frame %d: white letter fill shape changed under marker_current "
            "(IoU %.3f, both=%d, union=%d)"
            % (frame_number, white["iou"], white["both"], white["union"]))
        purple = class_overlap(pixels, plain_pixels, (PURPLE,), (PURPLE,))
        self.assertGreaterEqual(
            purple["iou"], MIN_PURPLE_IOU,
            "frame %d: purple contour shape changed under marker_current "
            "(IoU %.3f, both=%d, union=%d)"
            % (frame_number, purple["iou"], purple["both"], purple["union"]))

    # ---- tests -------------------------------------------------------------

    def test_01_derive_results_and_sidecar_contract(self):
        for label, proc, out_dir, recipe, want_highlight in (
                ("marker_current", self.current_proc, self.current_out,
                 self.current_recipe, HIGHLIGHT),
                ("plain", self.plain_proc, self.plain_out,
                 self.plain_recipe, None)):
            with self.subTest(label=label):
                self.assertEqual(proc.returncode, 0,
                                 "derive %s failed:\nstdout: %s\nstderr: %s"
                                 % (label, proc.stdout[-2000:], proc.stderr[-2000:]))
                doc = self.load_result(out_dir)
                self.assertEqual(doc["status"], "ready",
                                 "%s result not ready: %r"
                                 % (label, doc.get("error")))
                self.assertTrue(doc["verification"]["all_ok"],
                                "%s failed checks: %r"
                                % (label, self.failed_checks(doc)))
                self.assertEqual(self.failed_checks(doc), [])
                self.assertEqual(doc["derivative_id"], recipe["derivative_id"])
                self.assertEqual(doc["verification"]["cue_count"], 2)
                self.assertEqual(doc["outputs"]["captions"]["cue_count"], 2)
                self.assertTrue(doc["verification"]["checks"]["cue_bounds"])
                self.assertTrue(doc["verification"]["checks"]["cues_built"])
                # validate_recipe hands the formatter the optional highlight object
                ctx = derive.validate_recipe(json.loads(json.dumps(recipe)))
                self.assertEqual(ctx["highlight"], want_highlight)
                self.assertEqual(ctx["style"]["primary_color"], "#FFFFFF")
                self.assertEqual(ctx["style"]["outline_color"], "#D24DFF")
                # output files, hashes and the derive-owned burn wiring
                video = os.path.join(out_dir, "video.mp4")
                self.assertTrue(os.path.isfile(video),
                                "%s: video.mp4 missing" % label)
                self.assertEqual(doc["outputs"]["video"]["sha256"], sha256(video))
                self.assertTrue(
                    os.path.isfile(os.path.join(out_dir, "captions.ass")),
                    "%s: captions.ass missing" % label)
                self.assertTrue(
                    os.path.isfile(os.path.join(out_dir, "fonts",
                                                "Roboto-Medium.ttf")),
                    "%s: bundled font was not copied beside captions.ass" % label)
                command = " ".join(doc["render"]["command"])
                self.assertIn("ass=captions.ass:fontsdir=fonts", command)
                command_txt = read_text(os.path.join(out_dir, "command.txt"))
                if want_highlight is not None:
                    self.assertIn(
                        "highlight marker_current #39FF14 (burned ASS word highlight)",
                        command_txt)
                else:
                    self.assertNotIn("highlight ", command_txt)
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
                self.assertEqual(astream["sample_rate"], "48000")
                self.assertEqual(astream["channels"], 2)

        current_doc = self.load_result(self.current_out)
        plain_doc = self.load_result(self.plain_out)
        # The word-timing verification check exists for the highlight render only.
        self.assertTrue(current_doc["verification"]["checks"]["cue_words"])
        self.assertNotIn("cue_words", plain_doc["verification"]["checks"])
        # The highlight is part of the derivative determinant.
        self.assertNotEqual(self.current_recipe["derivative_id"],
                            self.plain_recipe["derivative_id"])

        # Truth for the sidecars comes from the plain builder: the derived cues
        # and word spans are exactly the fixture, and SRT/VTT do not change.
        transcript = subtitles.load_transcript(self.transcript)
        ranges = [dict(item) for item in self.current_recipe["edit"]["ranges"]]
        target = round(sum(item["out_s"] - item["in_s"] for item in ranges), 6)
        tracks = subtitles.build_cue_tracks(
            transcript, offset_s=OFFSET_S, ranges=ranges, duration_s=target,
            style=self.style)
        cues = subtitles.build_cues(
            transcript, offset_s=OFFSET_S, ranges=ranges, duration_s=target,
            style=self.style)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(
            [{key: cue[key] for key in ("start", "end", "text")} for cue in tracks],
            cues)
        self.assertEqual(
            [(cue["start"], cue["end"], cue["text"]) for cue in tracks],
            [(CUE1_START_S, CUE1_END_S, CUE1_TEXT),
             (CUE2_START_S, CUE2_END_S, CUE2_SPOKEN)])
        self.assertEqual(
            [[(word["text"], word["start"], word["end"]) for word in cue["words"]]
             for cue in tracks],
            [[(word, start, end) for word, start, end, _line, _rect in words]
             for words in (CUE1_WORDS, CUE2_WORDS)])
        for kind, formatter in (("srt", subtitles.format_srt),
                                ("vtt", subtitles.format_vtt)):
            current_bytes = read_bytes(
                os.path.join(self.current_out, "captions.es." + kind))
            plain_bytes = read_bytes(
                os.path.join(self.plain_out, "captions.es." + kind))
            self.assertEqual(current_bytes, plain_bytes,
                             "%s sidecar bytes changed under highlight" % kind)
            self.assertEqual(current_bytes.decode("utf-8"),
                             formatter(cues, style=self.style),
                             "%s is not the plain builder's output" % kind)
        srt_text = read_text(os.path.join(self.current_out, "captions.es.srt"))
        vtt_text = read_text(os.path.join(self.current_out, "captions.es.vtt"))
        self.assertIn("00:00:00,600 --> 00:00:02,100", srt_text)
        self.assertIn("00:00:02,200 --> 00:00:03,400", srt_text)
        self.assertIn("00:00:00.600 --> 00:00:02.100", vtt_text)
        self.assertIn("00:00:02.200 --> 00:00:03.400", vtt_text)
        self.assertEqual(srt_text.count("-->"), 2)
        self.assertEqual(vtt_text.count("-->"), 2)
        self.assertIn("sol luz mar\nves pan rio", srt_text)
        self.assertIn("sol luz mar\nves pan rio", vtt_text)
        # ASS differs under highlight; the vector-rectangle drawing is new.
        current_ass = read_text(os.path.join(self.current_out, "captions.ass"))
        plain_ass = read_text(os.path.join(self.plain_out, "captions.ass"))
        self.assertNotEqual(current_ass, plain_ass)
        self.assertIn("\\p1", current_ass)
        self.assertNotIn("\\p1", plain_ass)
        self.assertNotIn("\\pos", plain_ass)
        self.assertNotIn("\\1c", plain_ass)

    def test_02_ass_plan_is_the_independent_fixture_geometry(self):
        current_ass = read_text(os.path.join(self.current_out, "captions.ass"))
        plain_ass = read_text(os.path.join(self.plain_out, "captions.ass"))
        # Only the Dialogue rows change; the style sheet and script header are
        # the same plain caption style that the plain render uses.
        self.assertEqual(
            [line for line in current_ass.splitlines()
             if not line.startswith("Dialogue: ")],
            [line for line in plain_ass.splitlines()
             if not line.startswith("Dialogue: ")])
        # Shared Style line: bundled Roboto Medium at 44 px, white body, purple
        # #D24DFF contour, 5 px outline, shadow 1, bottom-centre alignment.
        style_line = next(line for line in current_ass.splitlines()
                          if line.startswith("Style: "))
        fields = style_line[len("Style: "):].split(",")
        self.assertEqual(fields[1], "Roboto Medium")
        self.assertEqual(fields[2], "44")
        self.assertEqual(fields[3], "&H00" + ass_bgr(WHITE_HEX),
                         "body colour is not white")
        self.assertEqual(fields[5], "&H00" + ass_bgr(PURPLE_HEX),
                         "outline colour is not #D24DFF")
        self.assertEqual(fields[7], "0",
                         "marker_current needs bold:false Roboto Medium")
        self.assertEqual(fields[16], "5", "outline width")
        self.assertEqual(fields[17], "1", "shadow")
        self.assertEqual(fields[18], "2", "alignment must stay bottom-centre")

        plain_rows = ass_rows(plain_ass)
        self.assertEqual(
            [(row["layer"], row["start_cs"], row["end_cs"], row["text"])
             for row in plain_rows],
            [(0, 60, 210, CUE1_TEXT), (0, 220, 340, CUE2_ASS_TEXT)])

        current_rows = ass_rows(current_ass)
        text_rows = [row for row in current_rows if row["layer"] == 1]
        self.assertEqual(len(text_rows), 2)
        self.assertEqual(
            [(row["start_cs"], row["end_cs"], row["text"]) for row in text_rows],
            [(row["start_cs"], row["end_cs"], row["text"]) for row in plain_rows],
            "layer-1 lettering must be the unchanged plain text event for the whole cue")
        for row in text_rows:
            for tag in ("\\p1", "\\pos", "\\1c", "\\bord", "\\1a"):
                self.assertNotIn(tag, row["text"])

        rects = decode_rect_rows(current_rows)
        expected = expected_rect_events()
        self.assertEqual(len(rects), 9)
        self.assertEqual(len(expected), 9)
        for index, (rect, (start_cs, end_cs, word, line, geometry)) in enumerate(
                zip(rects, expected)):
            with self.subTest(index=index, word=word, line=line):
                self.assertEqual((rect["start_cs"], rect["end_cs"]),
                                 (start_cs, end_cs),
                                 "rectangle %d covers the wrong interval" % index)
                self.assertEqual(rect["colour"], GREEN_BGR,
                                 "rectangle %d is not the #39FF14 highlight colour"
                                 % index)
                for key, wanted in zip(("x", "y", "width", "height"), geometry):
                    self.assertAlmostEqual(
                        rect[key], wanted, delta=RECT_MATCH_DELTA,
                        msg="rectangle %d (%s, line %d) %s=%r, expected %r; payload=%r"
                            % (index, word, line, key, rect[key], wanted,
                               rect["text"]))
                self.assertEqual(rect["height"], 44.0,
                                 "every marker block is exactly one font size tall")
        # The expected rectangles are a geometry table, not an echo of the ASS:
        # cue 2's first line repeats cue 1's x/width geometry (same words, same
        # line width) but is one 44 px line box higher.
        cue1_x = [(rect["x"], rect["width"]) for rect in rects[:3]]
        self.assertEqual(
            cue1_x,
            [(rect["x"], rect["width"]) for rect in rects[3:6]],
            "the first line of the wrapped cue does not reuse cue 1's line layout")
        for top, bottom in zip(rects[:3], rects[3:6]):
            self.assertAlmostEqual(top["y"] - bottom["y"], 44.0, delta=RECT_MATCH_DELTA,
                                   msg="line 1 must sit exactly one font size above line 2")
        self.assertEqual(
            [rect["x"] for rect in rects[:3]],
            sorted(rect["x"] for rect in rects[:3]),
            "rectangles on one line must follow the word order left to right")

        # Layer-0 events exist ONLY for the nine word intervals: not in the
        # 0.90-1.20 gap, the 1.50-1.80 gap, or the 2.10-2.20 cue gap.
        active_cs = set()
        for rect in rects:
            self.assertGreater(rect["end_cs"], rect["start_cs"])
            active_cs.update(range(rect["start_cs"], rect["end_cs"]))
        self.assertEqual(
            active_cs,
            set(range(60, 90)) | set(range(120, 150)) | set(range(180, 210))
            | set(range(220, 240)) | set(range(240, 260)) | set(range(260, 280))
            | set(range(280, 300)) | set(range(300, 320)) | set(range(320, 340)))
        active_plan = {
            60: [0], 75: [0], 89: [0],
            90: [], 95: [], 105: [], 119: [],
            120: [1], 135: [1], 149: [1],
            150: [], 160: [], 170: [], 179: [],
            180: [2], 200: [2], 209: [2],
            210: [], 215: [], 219: [],
            220: [3], 230: [3], 239: [3],
            240: [4], 250: [4], 259: [4],
            260: [5], 270: [5], 279: [5],
            280: [6], 290: [6], 299: [6],
            300: [7], 310: [7], 319: [7],
            320: [8], 330: [8], 339: [8],
        }
        for at_cs, expected_active in active_plan.items():
            active = [index for index, rect in enumerate(rects)
                      if rect["start_cs"] <= at_cs < rect["end_cs"]]
            self.assertEqual(
                active, expected_active,
                "at %.2f s the active layer-0 rectangles are %r, expected %r"
                % (at_cs / 100.0, active, expected_active))
        self.assertEqual(rects[0]["start_cs"], 60)
        self.assertEqual(rects[2]["end_cs"], 210)
        self.assertEqual(rects[3]["start_cs"], 220)
        self.assertEqual(rects[-1]["end_cs"], 340)

    def test_03_gap_cue_states_and_boundary_handover(self):
        # Frame times on the derivative timeline.  Word boundaries land on
        # exact 30 fps frames: 0.60 = frame 18, 0.90 = frame 27, 1.20 = frame 36,
        # 1.50 = frame 45, 1.80 = frame 54, 2.10 = frame 63 (cue end).
        frame_plan = {
            10: (None, False), 17: (None, False),
            18: ("sol", True), 19: ("sol", True), 23: ("sol", True),
            26: ("sol", True),
            27: (None, True), 28: (None, True), 30: (None, True),
            35: (None, True),
            36: ("luz", True), 37: ("luz", True), 44: ("luz", True),
            45: (None, True), 46: (None, True), 50: (None, True),
            53: (None, True),
            54: ("mar", True), 55: ("mar", True), 62: ("mar", True),
            63: (None, False), 64: (None, False), 65: (None, False),
        }
        for number, (word, visible) in frame_plan.items():
            t = number / float(FPS)
            entry = active_word(t)
            self.assertEqual(entry[0] if entry else None, word,
                             "frame plan drifted: frame %d is at %.4f s" % (number, t))
            self.assertEqual(cue_at(t) is not None, visible,
                             "frame plan drifted: frame %d is at %.4f s" % (number, t))

        numbers = sorted(frame_plan)
        current = self.decoded(self.current_video, numbers)
        plain = self.decoded(self.plain_video, numbers)

        # Word fill columns come from the plain render (white fill only).  The
        # boxes measured on this fixture are x=190..229, 243..283 and 296..350;
        # the gaps are wider than WORD_BOX_GAP, so each box is one word.
        plain_ref = plain[19][1]
        boxes, runs = word_fill_boxes(plain_ref)
        self.assertEqual(
            len(boxes), 3,
            "expected one fill box per word in the plain render; runs=%r" % (runs,))
        named_boxes = [(CUE1_WORDS[index][0], boxes[index][0], boxes[index][1])
                       for index in range(3)]
        for index in range(2):
            self.assertGreaterEqual(
                boxes[index + 1][0] - boxes[index][1] - 1, 8,
                "word boxes %r are not separated; runs=%r" % (boxes, runs))
        for word, x0, x1 in named_boxes:
            self.assertGreaterEqual(
                region_counts(plain_ref, x0, x1, 0, BAND_H - 1)["white"],
                MIN_WORD_FILL,
                "plain word %r box x=%d..%d has no white fill" % (word, x0, x1))

        for number in numbers:
            t = number / float(FPS)
            _raw, pixels = current[number]
            self.assert_crop_clean(pixels, number)
            plain_pixels = plain[number][1]
            counts = class_counts(pixels)
            summary = ("frame %d (t=%.4f s): green=%d white=%d purple=%d; "
                       "word boxes=%r"
                       % (number, t, counts["green"], counts["white"],
                          counts["purple"], named_boxes))
            entry = active_word(t)
            if not frame_plan[number][1]:
                self.assertEqual(
                    (counts["green"], counts["white"], counts["purple"]),
                    (0, 0, 0), "expected no caption at all; " + summary)
                continue
            self.assert_lettering_stable(pixels, plain_pixels, number)
            if entry is None:
                # A gap: the cue is visible with the unchanged white lettering,
                # but no word is being spoken so there is no marker at all.
                self.assertEqual(counts["green"], 0,
                                 "gap frame shows green; " + summary)
                self.assertGreaterEqual(counts["white"], 3 * MIN_WORD_FILL,
                                        "gap frame lost its white lettering; " + summary)
                self.assertGreaterEqual(counts["purple"], MIN_OUTLINE_PIXELS,
                                        "gap frame lost its purple contour; " + summary)
                for word, x0, x1 in named_boxes:
                    in_word = region_counts(pixels, x0, x1, 0, BAND_H - 1)
                    self.assertGreaterEqual(
                        in_word["white"], MIN_WORD_FILL,
                        "gap frame: word %r is not white; %s" % (word, summary))
                    self.assertLessEqual(
                        in_word["green"], MAX_WRONG_FILL,
                        "gap frame: word %r has green; %s" % (word, summary))
                    self.assertGreater(
                        purple_near_box(pixels, BAND_W, BAND_H, x0, x1),
                        MIN_OUTLINE_NEAR_WORD,
                        "gap frame: purple contour missing around word %r; %s"
                        % (word, summary))
                continue

            word, _start, _end, _line, rect = entry
            box = self.assert_block_matches(pixels, rect, number)
            x0, x1, y0, y1 = box
            in_rect = region_counts(pixels, x0, x1, y0, y1)
            plain_in_rect = region_counts(plain_pixels, x0, x1, y0, y1)
            self.assertGreaterEqual(
                in_rect["white"], MIN_WORD_FILL,
                "frame %d: no white lettering inside the green block (the marker "
                "must sit behind the word); %s" % (number, summary))
            self.assertLessEqual(
                abs(in_rect["white"] - plain_in_rect["white"]),
                max(MAX_IN_RECT_WHITE_DELTA, int(0.15 * plain_in_rect["white"])),
                "frame %d: white fill inside the active block changed: current=%d "
                "plain=%d; %s" % (number, in_rect["white"],
                                  plain_in_rect["white"], summary))
            for box_word, bx0, bx1 in named_boxes:
                in_word = region_counts(pixels, bx0, bx1, 0, BAND_H - 1)
                if box_word == word:
                    self.assertGreaterEqual(
                        in_word["green"], MIN_WORD_GREEN,
                        "frame %d: active word %r has too little green marker; %s"
                        % (number, box_word, summary))
                else:
                    self.assertLessEqual(
                        in_word["green"], MAX_WRONG_FILL,
                        "frame %d: inactive word %r still has green; %s"
                        % (number, box_word, summary))
                self.assertGreaterEqual(
                    in_word["white"], MIN_WORD_FILL,
                    "frame %d: word %r lost its white fill; %s"
                    % (number, box_word, summary))
                self.assertGreater(
                    purple_near_box(pixels, BAND_W, BAND_H, bx0, bx1),
                    MIN_OUTLINE_NEAR_WORD,
                    "frame %d: purple contour missing around word %r; %s"
                    % (number, box_word, summary))

        # Boundary handover, stated explicitly: frame 26 is the last sol frame
        # and frame 27 (t = 0.90 s exactly) is already the gap; frame 35 is the
        # last gap frame before luz and frame 36 (t = 1.20 s) is luz only; frame
        # 62 is the last mar frame and frame 63 (t = 2.10 s) is the cue end.
        self.assertEqual(active_word(26 / float(FPS))[0], "sol")
        self.assertIsNone(active_word(27 / float(FPS)))
        self.assertIsNone(active_word(35 / float(FPS)))
        self.assertEqual(active_word(36 / float(FPS))[0], "luz")
        self.assertEqual(active_word(44 / float(FPS))[0], "luz")
        self.assertIsNone(active_word(45 / float(FPS)))
        self.assertIsNone(active_word(53 / float(FPS)))
        self.assertEqual(active_word(54 / float(FPS))[0], "mar")
        self.assertEqual(active_word(62 / float(FPS))[0], "mar")
        self.assertIsNone(active_word(63 / float(FPS)))
        for number in (27, 28, 30, 35, 45, 46, 50, 53):
            self.assertEqual(
                current[number][1].count(GREEN), 0,
                "frame %d (%.4f s) is a word gap but still shows green"
                % (number, number / float(FPS)))
        for number in (36, 54):
            self.assertGreater(current[number][1].count(GREEN), MIN_MARKER_GREEN)
        # Hues at each of the three active words and at a gap.
        for number in (19, 37, 55):
            raw, pixels = current[number]
            self.assert_hues(raw, pixels, number, expect_green=True)
        raw, pixels = current[30]
        self.assert_hues(raw, pixels, 30, expect_green=False)

    def test_04_active_marker_is_one_solid_block_behind_lettering(self):
        # One mid-word frame for each of the nine word intervals, covering both
        # cues and both lines of the wrapped cue.
        samples = [
            (19, CUE1_WORDS, 0), (37, CUE1_WORDS, 1), (55, CUE1_WORDS, 2),
            (70, CUE2_WORDS, 0), (73, CUE2_WORDS, 1), (79, CUE2_WORDS, 2),
            (85, CUE2_WORDS, 3), (91, CUE2_WORDS, 4), (97, CUE2_WORDS, 5),
        ]
        numbers = [number for number, _words, _index in samples]
        current = self.decoded(self.current_video, numbers)
        plain = self.decoded(self.plain_video, numbers)

        # Word fill columns of the plain render, per cue line.
        plain19 = plain[19][1]
        cue1_boxes, cue1_runs = word_fill_boxes(plain19)
        self.assertEqual(len(cue1_boxes), 3,
                         "plain cue 1 word boxes not found; runs=%r" % (cue1_runs,))
        plain70 = plain[70][1]
        cue2_boxes = []
        for rows in CUE2_LINE_ROWS:
            boxes, runs = word_fill_boxes(plain70, rows)
            self.assertEqual(
                len(boxes), 3,
                "plain wrapped cue line %r word boxes not found; runs=%r"
                % (rows, runs))
            cue2_boxes.append(boxes)

        for number, words, index in samples:
            t = number / float(FPS)
            word, _start, _end, line_index, rect = words[index]
            entry = active_word(t)
            self.assertEqual(entry, words[index],
                             "frame %d (t=%.4f s) is not inside word %r"
                             % (number, t, word))
            raw, pixels = current[number]
            self.assert_crop_clean(pixels, number)
            plain_pixels = plain[number][1]
            box = self.assert_block_matches(pixels, rect, number)
            x0, x1, y0, y1 = box
            rows = ((0, BAND_H - 1) if words is CUE1_WORDS
                    else CUE2_LINE_ROWS[line_index])
            own_boxes = cue1_boxes if words is CUE1_WORDS else cue2_boxes[line_index]
            row_words = [item[0] for item in words if item[3] == line_index]
            summary = ("frame %d (t=%.4f s) active word %r, line %d, rect %r, "
                       "pixel box %r; plain boxes=%r"
                       % (number, t, word, line_index, rect, box, own_boxes))

            # The marker sits behind the lettering: plenty of white fill stays
            # inside the green block, as in the plain render.
            in_rect = region_counts(pixels, x0, x1, y0, y1)
            plain_in_rect = region_counts(plain_pixels, x0, x1, y0, y1)
            self.assertGreaterEqual(
                in_rect["white"], MIN_WORD_FILL,
                "no white lettering inside the green block; " + summary)
            self.assertLessEqual(
                abs(in_rect["white"] - plain_in_rect["white"]),
                max(MAX_IN_RECT_WHITE_DELTA, int(0.15 * plain_in_rect["white"])),
                "white fill inside the active block changed: current=%d plain=%d; %s"
                % (in_rect["white"], plain_in_rect["white"], summary))

            # Active word has the marker; the other words on the same line are
            # plain white.  (The other line is covered by test_05.)
            for name, (bx0, bx1) in zip(row_words, own_boxes):
                in_word = region_counts(pixels, bx0, bx1, rows[0], rows[1])
                if name == word:
                    self.assertGreaterEqual(
                        in_word["green"], MIN_WORD_GREEN,
                        "active word %r has too little green in its fill columns; %s"
                        % (name, summary))
                else:
                    self.assertLessEqual(
                        in_word["green"], MAX_WRONG_FILL,
                        "inactive word %r on the active line has green; %s"
                        % (name, summary))
                self.assertGreaterEqual(
                    in_word["white"], MIN_WORD_FILL,
                    "word %r lost its white fill; %s" % (name, summary))

            # The expected block covers the active word's plain white fill, both
            # horizontally (fill columns inside the rectangle) and vertically
            # (fill rows inside the rectangle's baseline band).
            word_box = own_boxes[row_words.index(word)]
            min_y, max_y = white_rows(plain_pixels, word_box[0], word_box[1], rows)
            self.assertIsNotNone(min_y,
                                 "active word %r has no plain white fill rows; %s"
                                 % (word, summary))
            self.assertGreaterEqual(word_box[0], x0,
                                    "plain fill starts left of the marker block; " + summary)
            self.assertLessEqual(word_box[1], x1,
                                 "plain fill ends right of the marker block; " + summary)
            self.assertGreaterEqual(min_y, y0,
                                    "plain fill starts above the marker block; " + summary)
            self.assertLessEqual(max_y, y1,
                                 "plain fill ends below the marker block; " + summary)
            self.assertGreater(x1 - x0, word_box[1] - word_box[0],
                               "the block is not wider than the word fill; " + summary)

            self.assert_lettering_stable(pixels, plain_pixels, number)
            self.assert_hues(raw, pixels, number, expect_green=True)

    def test_05_multiline_cue_marks_only_the_active_word_on_the_active_line(self):
        # Frames: line 1 words sol (66-71), luz (72-77), mar (78-83); line 2
        # words ves (84-89), pan (90-95), rio (96-101).  Word boundaries land
        # exactly on frames 72, 78, 84, 90 and 96.
        samples = [(66, 0), (67, 0), (70, 0), (71, 0),
                   (72, 1), (77, 1), (78, 2), (83, 2),
                   (84, 3), (89, 3), (90, 4), (95, 4), (96, 5), (101, 5)]
        numbers = [number for number, _index in samples]
        for number, index in samples:
            t = number / float(FPS)
            self.assertEqual(
                active_word(t), CUE2_WORDS[index],
                "frame %d (t=%.4f s) should be inside word %r"
                % (number, t, CUE2_WORDS[index][0]))
            self.assertEqual(cue_at(t), "cue2",
                             "frame %d (t=%.4f s) should be in cue 2" % (number, t))

        current = self.decoded(self.current_video, numbers)
        plain = self.decoded(self.plain_video, numbers)

        # Plain reference frame 70: the cue wraps to two lines of three words.
        plain70 = plain[70][1]
        line_boxes = []
        for line_index, rows in enumerate(CUE2_LINE_ROWS):
            boxes, runs = word_fill_boxes(plain70, rows)
            self.assertEqual(
                len(boxes), 3,
                "expected three word fill boxes on wrapped line %d; runs=%r"
                % (line_index + 1, runs))
            for bx0, bx1 in boxes:
                min_y, max_y = white_rows(plain70, bx0, bx1, rows)
                self.assertIsNotNone(min_y)
                self.assertGreaterEqual(min_y, rows[0])
                self.assertLessEqual(max_y, rows[1])
                self.assertGreaterEqual(
                    region_counts(plain70, bx0, bx1, rows[0], rows[1])["white"],
                    MIN_WORD_FILL,
                    "plain wrapped line %d box x=%d..%d has no white fill"
                    % (line_index + 1, bx0, bx1))
            line_boxes.append(boxes)
        # The two lines have different word boxes (different words, different
        # widths); they must not collapse into one another.
        self.assertNotEqual(line_boxes[0], line_boxes[1])

        for number, index in samples:
            t = number / float(FPS)
            word, _start, _end, line_index, rect = CUE2_WORDS[index]
            raw, pixels = current[number]
            self.assert_crop_clean(pixels, number)
            plain_pixels = plain[number][1]
            box = self.assert_block_matches(pixels, rect, number)
            x0, x1, y0, y1 = box
            rows = CUE2_LINE_ROWS[line_index]
            other_rows = CUE2_LINE_ROWS[1 - line_index]
            other_line = 2 - line_index  # 1-based line number of the other line
            summary = ("frame %d (t=%.4f s) active word %r on line %d, rect %r, "
                       "pixel box %r"
                       % (number, t, word, line_index + 1, rect, box))

            # Green only on the active line: no pixel of the other line's rows
            # may be green.  Frames 66-83: lower line stays clean; frames 84-101:
            # upper line stays clean.
            other_green = sum(
                pixels[y * BAND_W:(y + 1) * BAND_W].count(GREEN)
                for y in range(other_rows[0], other_rows[1] + 1))
            self.assertEqual(
                other_green, 0,
                "frame %d: green leaked onto line %d (%d px); %s"
                % (number, other_line, other_green, summary))
            # Every green pixel is inside the active word's expected rectangle
            # (previous words on the same line and all words on the other line
            # are outside it); repeat the containment check for clarity.
            self.assertEqual(green_outside_rect(pixels, box), 0,
                             "frame %d: green outside the active rectangle; %s"
                             % (number, summary))

            for row_index, boxes in enumerate(line_boxes):
                row_words = [item[0] for item in CUE2_WORDS
                             if item[3] == row_index]
                row_range = CUE2_LINE_ROWS[row_index]
                for name, (bx0, bx1) in zip(row_words, boxes):
                    in_word = region_counts(pixels, bx0, bx1,
                                            row_range[0], row_range[1])
                    self.assertGreaterEqual(
                        in_word["white"], MIN_WORD_FILL,
                        "frame %d: word %r on line %d lost its white fill; %s"
                        % (number, name, row_index + 1, summary))
                    if row_index == line_index and name == word:
                        self.assertGreaterEqual(
                            in_word["green"], MIN_WORD_GREEN,
                            "frame %d: active word %r on line %d has too little "
                            "green; %s" % (number, name, row_index + 1, summary))
                    else:
                        self.assertLessEqual(
                            in_word["green"], MAX_WRONG_FILL,
                            "frame %d: inactive word %r on line %d has green; %s"
                            % (number, name, row_index + 1, summary))
                    self.assertGreater(
                        purple_near_box(pixels, BAND_W, BAND_H, bx0, bx1),
                        MIN_OUTLINE_NEAR_WORD,
                        "frame %d: purple contour missing around word %r; %s"
                        % (number, name, summary))

            # The active word's plain white fill is inside the expected block.
            own_words = [item[0] for item in CUE2_WORDS
                         if item[3] == line_index]
            word_box = line_boxes[line_index][own_words.index(word)]
            min_y, max_y = white_rows(plain_pixels, word_box[0], word_box[1], rows)
            self.assertIsNotNone(min_y,
                                 "active word %r has no plain white fill rows; %s"
                                 % (word, summary))
            self.assertGreaterEqual(word_box[0], x0, summary)
            self.assertLessEqual(word_box[1], x1, summary)
            self.assertGreaterEqual(min_y, y0, summary)
            self.assertLessEqual(max_y, y1, summary)

            self.assert_lettering_stable(pixels, plain_pixels, number)
            if number in (70, 85):
                self.assert_hues(raw, pixels, number, expect_green=True)

    def test_06_padding_cue_is_white_in_leading_gap_and_trailing_padding(self):
        # build_cue_tracks() gives a cue the start of its first token, so a
        # derive render can never show a visible pre-roll.  This hand-built
        # rich cue (0.20-2.20 s, first word 0.60 s) exercises the padding
        # states through the real formatter and derive.py's burn path.
        pad_dir = os.path.join(self.tmp, "pad")
        os.makedirs(os.path.join(pad_dir, "fonts"), exist_ok=True)
        for name in sorted(os.listdir(os.path.join(ROOT, "fonts"))):
            if name.lower().endswith((".ttf", ".otf")):
                shutil.copyfile(os.path.join(ROOT, "fonts", name),
                                os.path.join(pad_dir, "fonts", name))
        cue = {
            "start": LEAD_CUE_START_S, "end": LEAD_CUE_END_S,
            "text": CUE1_TEXT,
            "words": [{"text": word, "start": start, "end": end}
                      for word, start, end, _line, _rect in CUE1_WORDS],
        }
        ass_text = subtitles.format_ass(
            [cue], style=self.style, width=VIDEO_W, height=VIDEO_H,
            duration_s=self.source_duration, highlight=HIGHLIGHT)
        with open(os.path.join(pad_dir, "captions.ass"), "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write(ass_text)

        # The formatter emits one rectangle per word interval only, and the
        # unchanged plain text on layer 1 for the whole padded cue.
        rows = ass_rows(ass_text)
        rects = decode_rect_rows(rows)
        self.assertEqual(
            [(rect["start_cs"], rect["end_cs"]) for rect in rects],
            [(60, 90), (120, 150), (180, 210)])
        for index, (rect, expected) in enumerate(zip(rects, CUE1_WORDS)):
            with self.subTest(rect=index):
                self.assertEqual(rect["colour"], GREEN_BGR)
                for key, wanted in zip(("x", "y", "width", "height"), expected[4]):
                    self.assertAlmostEqual(rect[key], wanted, delta=RECT_MATCH_DELTA,
                                           msg="%s=%r expected %r"
                                               % (key, rect[key], wanted))
        text_rows = [row for row in rows if row["layer"] == 1]
        self.assertEqual(len(text_rows), 1)
        self.assertEqual(
            (text_rows[0]["start_cs"], text_rows[0]["end_cs"], text_rows[0]["text"]),
            (20, 220, CUE1_TEXT))
        # The layer-0 intervals cover only the three words: 0.20-0.60 leading
        # padding, 0.90-1.20 and 1.50-1.80 word gaps and 2.10-2.20 trailing
        # padding have no rectangle at all.
        active_cs = set()
        for rect in rects:
            active_cs.update(range(rect["start_cs"], rect["end_cs"]))
        self.assertEqual(
            active_cs,
            set(range(60, 90)) | set(range(120, 150)) | set(range(180, 210)))
        for at_cs in (20, 21, 59, 60, 90, 91, 119, 120, 150, 151, 179, 180,
                      210, 211, 219):
            active = [rect["start_cs"] for rect in rects
                      if rect["start_cs"] <= at_cs < rect["end_cs"]]
            expected_start = {60: [60], 120: [120], 180: [180]}.get(at_cs, [])
            self.assertEqual(active, expected_start,
                             "at %.2f s layer-0 rectangles start at %r, expected %r"
                             % (at_cs / 100.0, active, expected_start))

        # Burn with derive.py's exact video chain: fps/scale -> ass (relative,
        # cwd=pad_dir, fontsdir=fonts) -> yuv420p / BT.709 tv tags.
        pad_video = os.path.join(pad_dir, "pad.mp4")
        video_filter = (
            "fps=%d,scale=%d:%d:flags=lanczos,setsar=1,"
            "ass=captions.ass:fontsdir=fonts,format=yuv420p,"
            "setparams=color_primaries=bt709:color_trc=bt709:"
            "colorspace=bt709:range=tv"
            % (FPS, VIDEO_W, VIDEO_H))
        ffmpeg_run([
            "-i", self.source, "-vf", video_filter, "-an",
            "-t", "%.3f" % self.source_duration,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "30", "-bf", "0",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart", pad_video,
        ], cwd=pad_dir)

        frame_plan = {
            3: (None, False),   # 0.10 s: before the padded cue
            6: (None, True), 9: (None, True), 12: (None, True),
            17: (None, True),   # leading padding, cue visible, first word not started
            18: ("sol", True), 26: ("sol", True),
            27: (None, True), 30: (None, True), 35: (None, True),
            36: ("luz", True), 44: ("luz", True),
            45: (None, True), 50: (None, True), 53: (None, True),
            54: ("mar", True), 62: ("mar", True),
            63: (None, True), 65: (None, True),   # trailing padding, cue still visible
            66: (None, False), 67: (None, False),  # cue end at 2.20 s
        }
        for number, (word, visible) in frame_plan.items():
            t = number / float(FPS)
            entry = active_word(t, CUE1_WORDS)
            self.assertEqual(
                entry[0] if entry else None, word,
                "frame plan drifted: frame %d is at %.4f s" % (number, t))
            self.assertEqual(
                LEAD_CUE_START_S - 1e-9 <= t < LEAD_CUE_END_S - 1e-9, visible,
                "frame plan drifted: frame %d is at %.4f s" % (number, t))

        numbers = sorted(frame_plan)
        pad = self.decoded(pad_video, numbers)
        # Word fill columns come from this burn's own all-white leading frame.
        lead_pixels = pad[12][1]
        boxes, runs = word_fill_boxes(lead_pixels)
        self.assertEqual(len(boxes), 3,
                         "expected three word fill boxes in the padded cue; runs=%r"
                         % (runs,))
        named_boxes = [(CUE1_WORDS[index][0], boxes[index][0], boxes[index][1])
                       for index in range(3)]
        for word, x0, x1 in named_boxes:
            self.assertGreaterEqual(
                region_counts(lead_pixels, x0, x1, 0, BAND_H - 1)["white"],
                MIN_WORD_FILL,
                "leading-padding word %r box x=%d..%d has no white fill"
                % (word, x0, x1))
            self.assertGreater(
                purple_near_box(lead_pixels, BAND_W, BAND_H, x0, x1),
                MIN_OUTLINE_NEAR_WORD,
                "leading-padding word %r has no purple contour" % word)

        for number in numbers:
            t = number / float(FPS)
            _raw, pixels = pad[number]
            self.assert_crop_clean(pixels, number)
            counts = class_counts(pixels)
            entry = active_word(t, CUE1_WORDS)
            visible = LEAD_CUE_START_S - 1e-9 <= t < LEAD_CUE_END_S - 1e-9
            summary = ("frame %d (t=%.4f s): green=%d white=%d purple=%d; "
                       "word boxes=%r"
                       % (number, t, counts["green"], counts["white"],
                          counts["purple"], named_boxes))
            if not visible:
                self.assertEqual(
                    (counts["green"], counts["white"], counts["purple"]),
                    (0, 0, 0),
                    "padded cue was drawn outside its 0.20-2.20 s span; " + summary)
                continue
            if entry is None:
                # Leading padding (0.20-0.60), a word gap, or trailing padding
                # (2.10-2.20): the cue is visible and all white, with no green.
                self.assertEqual(
                    counts["green"], 0,
                    "green marker appeared outside a word interval; " + summary)
                self.assertGreaterEqual(
                    counts["white"], 3 * MIN_WORD_FILL,
                    "plain padding state is not visible white lettering; " + summary)
                self.assertGreaterEqual(
                    counts["purple"], MIN_OUTLINE_PIXELS,
                    "plain padding state lost its purple contour; " + summary)
                for word, x0, x1 in named_boxes:
                    in_word = region_counts(pixels, x0, x1, 0, BAND_H - 1)
                    self.assertGreaterEqual(
                        in_word["white"], MIN_WORD_FILL,
                        "padding state: word %r is not white; %s" % (word, summary))
                    self.assertLessEqual(
                        in_word["green"], MAX_WRONG_FILL,
                        "padding state: word %r has green; %s" % (word, summary))
                    self.assertGreater(
                        purple_near_box(pixels, BAND_W, BAND_H, x0, x1),
                        MIN_OUTLINE_NEAR_WORD,
                        "padding state: purple contour missing around word %r; %s"
                        % (word, summary))
                continue

            word, _start, _end, _line, rect = entry
            box = self.assert_block_matches(pixels, rect, number)
            x0, x1, y0, y1 = box
            in_rect = region_counts(pixels, x0, x1, y0, y1)
            self.assertGreaterEqual(
                in_rect["white"], MIN_WORD_FILL,
                "frame %d: no white lettering inside the green block; %s"
                % (number, summary))
            for box_word, bx0, bx1 in named_boxes:
                in_word = region_counts(pixels, bx0, bx1, 0, BAND_H - 1)
                if box_word == word:
                    self.assertGreaterEqual(
                        in_word["green"], MIN_WORD_GREEN,
                        "frame %d: active word %r has too little green marker; %s"
                        % (number, box_word, summary))
                else:
                    self.assertLessEqual(
                        in_word["green"], MAX_WRONG_FILL,
                        "frame %d: inactive word %r still has green; %s"
                        % (number, box_word, summary))
                self.assertGreaterEqual(
                    in_word["white"], MIN_WORD_FILL,
                    "frame %d: word %r lost its white fill; %s"
                    % (number, box_word, summary))

        # Hues in the padding/gap states (no green class at all) and in the
        # three active-word states.
        for number in (12, 30, 63):
            raw, pixels = pad[number]
            self.assert_hues(raw, pixels, number, expect_green=False)
        for number in (18, 36, 62):
            raw, pixels = pad[number]
            self.assert_hues(raw, pixels, number, expect_green=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
