#!/usr/bin/env python3
"""Renderer-level tests for the progressive karaoke caption highlight.

Run with:  C:\\Python311\\python.exe tests/test_karaoke_render.py

These tests render a short synthetic 30 fps / 540x960 working master (solid
dark background + 440 Hz AAC tone) through the real derive.py CLI, using a
one-cue, three-word transcript and the bundled Roboto Medium font:

    word    starts at   expected state on screen
    sol      0.60 s     green from 0.60 s
    luz      1.20 s     green from 1.20 s; sol must stay green
    mar      1.80 s     green from 1.80 s; sol and luz must stay green
    cue     0.60-2.10 s ends at 2.10 s

The karaoke render uses a compact test style: white body (#FFFFFF), purple
outline (#D24DFF) and highlight #39FF14.  Two derive runs are made from the
same source and transcript: one karaoke (captions.highlight) and one plain.
The tests then decode the actual rendered H.264 frames (a crop of the caption
band) and classify pixels into white / green / purple / background.  Frame
n is at n/30 s; the fixture word starts land on exact frame times and on ASS
centisecond boundaries, so each word boundary is read just before, exactly
at, and just after its 30 fps frame.

A second, supplementary burn in test_05 exercises the leading-padding state
(a visible cue whose first word has not started yet).  build_cue_tracks()
never emits leading padding - a derived cue always starts at its first token -
so a hand-built rich cue is rendered with the same real
subtitles.format_ass(..., highlight=...) formatter and the same ffmpeg/libass
burn path (cwd + relative ass + fontsdir) that derive.py uses.

Measured decoded colour means (H.264, yuv420p, BT.709 tv range): green fill
~ (60, 208, 35), purple outline ~ (206, 106, 236), white fill ~ (252, 243,
252), background ~ (18, 20, 20).  Pixel classes below are loose hue ranges,
not exact hex equality, and the tests also assert those measured means.

No third-party Python packages are used.  The media helpers are independent of
tests/test_derive.py (patterns borrowed, module not imported).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import derive  # noqa: E402
import subtitles  # noqa: E402

DERIVE = os.path.join(ROOT, "derive.py")

VIDEO_W, VIDEO_H = 540, 960
FPS = 30
SOURCE_SECONDS = 3.4

# Transcript timing is relative to the working master; derive shifts it by
# captions.source.offset_s = +0.5 s onto the derivative timeline.
OFFSET_S = 0.5
WORDS = (("sol", 0.60, 0.90), ("luz", 1.20, 1.50), ("mar", 1.80, 2.10))
CUE_START_S = WORDS[0][1]
CUE_END_S = WORDS[-1][2]

# test_05's hand-built cue: same words, but the cue is already visible at
# 0.20 s, 0.40 s before the first word turns green, and lingers until 2.20 s.
LEAD_CUE_START_S = 0.20
LEAD_CUE_END_S = 2.20

HIGHLIGHT = {"mode": "karaoke", "color": "#39FF14"}
GREEN_HEX = "39FF14"
WHITE_HEX = "FFFFFF"
PURPLE_HEX = "D24DFF"

# Caption band crop: (x, y, width, height) in the 540x960 output.  The burnt
# text sits at rows ~500-540 (bottom-centre, margin_v=420); the 300-row crop
# comfortably contains the fill, outline, shadow and compression ringing.
CAPTION_BAND = (0, 300, VIDEO_W, 300)

# Pixel classes from classify_pixels().
BG, GREEN, PURPLE, WHITE, EDGE = 0, 1, 2, 3, 4
COLOUR_NAMES = {
    BG: "background", GREEN: "green", PURPLE: "purple",
    WHITE: "white", EDGE: "edge",
}
FILL_CODES = (GREEN, WHITE)

# Text-geometry thresholds (pixels / counts).  Measured on this fixture:
# word fills are 288-424 px, outlines ~3200-3640 px, and word gaps ~12-14
# empty columns.  The limits leave margin for codec/version noise while still
# rejecting a wrong colour, a missing word, or a missing outline.
WORD_BOX_GAP = 8            # gaps smaller than this are intra-word letter gaps
MIN_WORD_FILL = 200         # a word's own fill must cover at least this many px
MAX_WRONG_FILL = 12         # the other colour may only be compression noise
MIN_OUTLINE_PIXELS = 1500   # purple outline pixels in the caption band
MIN_OUTLINE_NEAR_WORD = 300  # purple pixels within 10 px of each word box
MIN_FILL_IOU = 0.80         # karaoke fill mask vs plain white fill mask
MIN_PURPLE_IOU = 0.75       # karaoke outline mask vs plain outline mask
MAX_BBOX_DRIFT = 2          # px, karaoke vs plain fill/outline bounding box
MIN_FULL_DIFF = 1000        # plain vs karaoke all-green frame must differ

DIALOGUE_RE = re.compile(
    r"^Dialogue: 0,([^,]+),([^,]+),Default,,0,0,0,,(.*)$")
COLOUR_TAG_RE = re.compile(r"\{\\1c&H([0-9A-Fa-f]{6})&\}")
SINGLE_COLOUR_TAG_RE = re.compile(r"^\{\\1c&H[0-9A-Fa-f]{6}&\}$")


# --------------------------------------------------------------------------
# independent tool discovery and media helpers


def _find_tool(name, env_names):
    for var in env_names:
        value = os.environ.get(var)
        if value and os.path.isfile(value):
            return value
    config = os.path.join(ROOT, "viditor.local.json")
    if os.path.isfile(config):
        try:
            with open(config, "r", encoding="utf-8") as fh:
                value = json.load(fh).get(name)
            if value and os.path.isfile(value):
                return value
        except (OSError, ValueError):
            pass
    return shutil.which(name)


FFMPEG = _find_tool("ffmpeg", ("VIDITOR_FFMPEG", "FFMPEG"))
FFPROBE = _find_tool("ffprobe", ("VIDITOR_FFPROBE", "FFPROBE"))
if not FFPROBE and FFMPEG:
    for _name in ("ffprobe.exe", "ffprobe"):
        _candidate = os.path.join(os.path.dirname(FFMPEG), _name)
        if os.path.isfile(_candidate):
            FFPROBE = _candidate
            break


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def read_text(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def run_cli(args):
    return subprocess.run(
        [sys.executable, DERIVE] + list(args), capture_output=True, text=True,
        encoding="utf-8", errors="replace")


def ffmpeg_run(args, cwd=None):
    proc = subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error"] + list(args),
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise AssertionError("ffmpeg failed: %s" % proc.stderr[-1500:])
    return proc


def ffprobe_json(path):
    proc = subprocess.run(
        [FFPROBE, "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise AssertionError("ffprobe failed: %s" % proc.stderr[-800:])
    return json.loads(proc.stdout)


def media_duration(probe_doc):
    for value in ((probe_doc.get("format") or {}).get("duration"),
                  next((s.get("duration") for s in probe_doc.get("streams", [])
                        if s.get("codec_type") == "video"), None)):
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    raise AssertionError("no positive duration in probe")


def make_source(path):
    """A 3.4 s 540x960 / 30 fps dark clip with a 440 Hz stereo AAC tone."""
    ffmpeg_run([
        "-f", "lavfi", "-i",
        "color=c=0x161616:s=%dx%d:r=%d:d=%.3f"
        % (VIDEO_W, VIDEO_H, FPS, SOURCE_SECONDS),
        "-f", "lavfi", "-i",
        "sine=frequency=440:sample_rate=48000:duration=%.3f" % SOURCE_SECONDS,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", "30", "-bf", "0",
        "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
        "-t", "%.3f" % SOURCE_SECONDS,
        "-map_metadata", "-1",
        "-metadata", "title=derive karaoke test working master",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", path,
    ])


def make_transcript(path):
    """One cue, three known word starts; times are working-master times."""
    words = [{"word": text, "start": round(start - OFFSET_S, 3),
              "end": round(end - OFFSET_S, 3)}
             for text, start, end in WORDS]
    doc = {
        "schema": "coreback.transcript/v1",
        "language": "es",
        "language_probability": 0.99,
        "duration_s": SOURCE_SECONDS,
        "segments": [{
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": " ".join(text for text, _s, _e in WORDS),
            "words": words,
        }],
    }
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return doc


def caption_style():
    """Compact test style: white body, purple #D24DFF outline, one line."""
    style = dict(subtitles.DEFAULT_STYLE)
    style.update({
        "name": "karaoke_render_test_v1", "font": "Roboto Medium",
        "font_size": 44, "bold": False,
        "primary_color": "#FFFFFF", "outline_color": "#D24DFF",
        "outline": 5, "shadow": 1,
        "margin_l": 30, "margin_r": 30, "margin_v": 420, "alignment": 2,
        "max_line_chars": 24, "max_lines": 2, "max_cue_chars": 60,
        "max_cue_duration_s": 5.0, "min_cue_duration_s": 0.8,
        "max_word_gap_s": 1.5,
    })
    return style


def encode_profile():
    return {
        "width": VIDEO_W, "height": VIDEO_H, "fps": FPS, "vcodec": "libx264",
        "preset": "veryfast", "crf": 30, "gop": 30, "bframes": 0,
        "pix_fmt": "yuv420p", "profile": "high", "acodec": "aac",
        "audio_bitrate": "96k", "audio_rate": 48000, "channels": 2,
        "faststart": True,
    }


# --------------------------------------------------------------------------
# ASS parsing helpers


def parse_dialogues(ass_text):
    """[(start, end, text)] for the Default-style Dialogue rows."""
    rows = []
    for line in ass_text.splitlines():
        match = DIALOGUE_RE.match(line)
        if match:
            rows.append({"start": match.group(1), "end": match.group(2),
                         "text": match.group(3)})
    return rows


def strip_colour_tags(text):
    return COLOUR_TAG_RE.sub("", text)


def word_colours(text):
    """Decode inline \\1c tags -> [(word, 'RRGGBB')].  ASS stores BGR order."""
    result = []
    current = None
    position = 0
    for match in COLOUR_TAG_RE.finditer(text):
        for word in text[position:match.start()].split():
            result.append((word, current))
        bgr = match.group(1).upper()
        current = bgr[4:6] + bgr[2:4] + bgr[0:2]
        position = match.end()
    for word in text[position:].split():
        result.append((word, current))
    return result


def ass_cs(value):
    """'0:00:01.20' -> centiseconds (120), for numeric comparisons."""
    hours, minutes, rest = value.split(":")
    seconds, centis = rest.split(".")
    return int(hours) * 360000 + int(minutes) * 6000 + int(seconds) * 100 + int(centis)


# --------------------------------------------------------------------------
# decoded-frame pixel helpers


def decode_frames(path, frame_numbers, band=None):
    """Decode selected 0-based frames of *path* as rgb24 bytes.

    *band* is ``(x, y, width, height)`` or None for the full 540x960 frame.
    The select filter + fps_mode passthrough yields exactly one output frame
    per requested frame number, in the requested order.
    """
    numbers = list(frame_numbers)
    expression = "+".join("eq(n,%d)" % number for number in numbers)
    vf = "select='%s'" % expression
    if band is not None:
        vf += ",crop=%d:%d:%d:%d" % (band[2], band[3], band[0], band[1])
    proc = subprocess.run(
        [FFMPEG, "-v", "error", "-i", path, "-vf", vf,
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True)
    if proc.returncode != 0:
        raise AssertionError("frame decode failed for %s: %s"
                             % (path, proc.stderr.decode("utf-8", "replace")[-1200:]))
    if band is not None:
        width, height = band[2], band[3]
    else:
        width, height = VIDEO_W, VIDEO_H
    size = width * height * 3
    raw = proc.stdout
    if len(raw) != size * len(numbers):
        raise AssertionError(
            "decoded %d bytes for frames %r of %s; expected %d frames x %d bytes "
            "(%dx%d rgb24)" % (len(raw), numbers, path, len(numbers), size,
                               width, height))
    return [raw[index * size:(index + 1) * size] for index in range(len(numbers))]


def classify_pixels(raw):
    """Classify rgb24 bytes into BG/GREEN/PURPLE/WHITE/EDGE (bytearray).

    These are loose hue classes, not exact hex equality: H.264 yuv420p with
    BT.709 tv-range and chroma subsampling moves the rendered RGB (measured
    means are ~(60,208,35) for #39FF14, ~(206,106,236) for #D24DFF and
    ~(252,243,252) for #FFFFFF, background ~(18,20,20)).
    """
    count = len(raw) // 3
    out = bytearray(count)
    for index in range(count):
        i = index * 3
        r = raw[i]
        g = raw[i + 1]
        b = raw[i + 2]
        mx = r if r > g else g
        if b > mx:
            mx = b
        mn = r if r < g else g
        if b < mn:
            mn = b
        if g - r > 60 and g - b > 60 and g > 130:
            out[index] = GREEN
        elif b - g > 40 and r - g > 25 and b > 110:
            out[index] = PURPLE
        elif mn > 185 and mx - mn < 40:
            out[index] = WHITE
        elif mx < 70:
            out[index] = BG
        else:
            out[index] = EDGE
    return out


def class_counts(pixels):
    return {COLOUR_NAMES[code]: pixels.count(code) for code in COLOUR_NAMES}


def box_counts(pixels, width, height, x0, x1):
    """green / white / purple pixel counts inside columns x0..x1 (inclusive)."""
    counts = {"green": 0, "white": 0, "purple": 0}
    for name, code in (("green", GREEN), ("white", WHITE), ("purple", PURPLE)):
        total = 0
        for y in range(height):
            row = pixels[y * width + x0:y * width + x1 + 1]
            total += row.count(code)
        counts[name] = total
    return counts


def purple_near_box(pixels, width, height, x0, x1, pad=10):
    total = 0
    start_x = max(0, x0 - pad)
    end_x = min(width - 1, x1 + pad)
    for y in range(height):
        total += pixels[y * width + start_x:y * width + end_x + 1].count(PURPLE)
    return total


def word_boxes(pixels, width, height):
    """Split the fill mask (green or white) into word boxes by column gaps.

    Returns ``(boxes, column_runs)``.  A column is "ink" when at least two
    fill pixels fall in it.  Runs with fewer than WORD_BOX_GAP empty columns
    between them are letters of the same word; our fixture's inter-word gaps
    measured ~12-14 columns and its largest intra-word letter gap ~6.
    """
    columns = [0] * width
    for y in range(height):
        row = pixels[y * width:(y + 1) * width]
        for x in range(width):
            if row[x] == GREEN or row[x] == WHITE:
                columns[x] += 1
    runs = []
    start = None
    for x in range(width):
        if columns[x] >= 2:
            if start is None:
                start = x
        elif start is not None:
            runs.append((start, x - 1))
            start = None
    if start is not None:
        runs.append((start, width - 1))
    boxes = []
    for x0, x1 in runs:
        if boxes and x0 - boxes[-1][1] - 1 < WORD_BOX_GAP:
            boxes[-1] = (boxes[-1][0], x1)
        else:
            boxes.append((x0, x1))
    return boxes, runs


def class_bbox(pixels, width, height, codes):
    """(min_x, max_x, min_y, max_y) of the named pixel classes, or None."""
    min_x, max_x, min_y, max_y = width, -1, height, -1
    for y in range(height):
        row = pixels[y * width:(y + 1) * width]
        for x in range(width):
            if row[x] in codes:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < 0:
        return None
    return (min_x, max_x, min_y, max_y)


def class_overlap(first_pixels, second_pixels, first_codes, second_codes):
    """{'both', 'union', 'iou'} for two pixel-class masks of equal length."""
    both = 0
    union = 0
    for first, second in zip(first_pixels, second_pixels):
        in_first = first in first_codes
        in_second = second in second_codes
        if in_first or in_second:
            union += 1
            if in_first and in_second:
                both += 1
    return {"both": both, "union": union,
            "iou": (both / float(union)) if union else 0.0}


def mean_colours(raw, pixels):
    """Mean rendered RGB per colour class: {name: (r, g, b, count)}."""
    sums = {}
    for index, code in enumerate(pixels):
        if code not in (GREEN, PURPLE, WHITE):
            continue
        i = index * 3
        item = sums.setdefault(code, [0, 0, 0, 0])
        item[0] += raw[i]
        item[1] += raw[i + 1]
        item[2] += raw[i + 2]
        item[3] += 1
    return {COLOUR_NAMES[code]: (values[0] / float(values[3]),
                                 values[1] / float(values[3]),
                                 values[2] / float(values[3]), values[3])
            for code, values in sums.items() if values[3]}


def expected_spoken(t, cue_start, cue_end):
    """Words that should be green at time *t*; None when no cue is visible."""
    if t < cue_start - 1e-9 or t >= cue_end - 1e-9:
        return None
    return sum(1 for _word, start, _end in WORDS if start <= t + 1e-9)


# --------------------------------------------------------------------------
# end-to-end derive renders


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available")
class KaraokeRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="viditor-karaoke-render-")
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
        cls.media_id = hashlib.sha256(b"karaoke-render-test-voice-original").hexdigest()
        cls.set_id = "set-" + hashlib.sha256(("set|" + cls.source_sha).encode()).hexdigest()[:16]
        cls.treatment_id = "t-" + hashlib.sha256(("treat|" + cls.source_sha).encode()).hexdigest()[:16]
        cls.karaoke_recipe = cls._make_recipe("karaoke", HIGHLIGHT)
        cls.plain_recipe = cls._make_recipe("plain", None)
        cls.karaoke_out = os.path.join(cls.tmp, "out-karaoke")
        cls.plain_out = os.path.join(cls.tmp, "out-plain")
        cls.karaoke_proc = cls._run(cls.karaoke_recipe, "karaoke", cls.karaoke_out)
        cls.plain_proc = cls._run(cls.plain_recipe, "plain", cls.plain_out)
        for label, proc in (("karaoke", cls.karaoke_proc), ("plain", cls.plain_proc)):
            if proc.returncode != 0:
                raise AssertionError(
                    "derive %s render failed rc=%d\nstdout: %s\nstderr: %s"
                    % (label, proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:]))

    @classmethod
    def _make_recipe(cls, label, highlight):
        recipe = {
            "schema": "coreback.derivative/v1",
            "set_id": cls.set_id,
            "treatment_id": cls.treatment_id,
            "title": "Karaoke renderer test — %s" % label,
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
            "notes": "karaoke renderer test: %s captions, words sol/luz/mar" % label,
            "created_by": "karaoke-render-test",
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
            "--rendered-by", "karaoke-render-test",
        ])

    # ---- shared helpers ----------------------------------------------------

    def load_result(self, out_dir):
        with open(os.path.join(out_dir, "result.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def failed_checks(self, doc):
        return sorted(key for key, value in doc["verification"]["checks"].items()
                      if not value)

    def _assert_mean_colours(self, raw, pixels, frame_number, expect_white):
        """Assert the decoded fill/outline hues match white / green / purple."""
        means = mean_colours(raw, pixels)
        text = ("frame %d mean RGB (r, g, b, count) by class: %r"
                % (frame_number, {name: (round(r, 1), round(g, 1), round(b, 1), n)
                                  for name, (r, g, b, n) in means.items()}))
        green = means.get("green")
        self.assertTrue(green is not None and green[3] >= MIN_WORD_FILL,
                        "expected a green #39FF14 fill; " + text)
        r, g, b, _n = green
        self.assertGreater(g, 180, "green fill is not green-dominant; " + text)
        self.assertGreater(g - r, 90, "green fill is not green-dominant; " + text)
        self.assertGreater(g - b, 100, "green fill is not green-dominant; " + text)
        purple = means.get("purple")
        self.assertTrue(purple is not None and purple[3] >= MIN_OUTLINE_PIXELS,
                        "expected a purple #D24DFF outline; " + text)
        r, g, b, _n = purple
        self.assertGreater(b, 200, "outline is not purple-blue; " + text)
        self.assertGreater(r, 170, "outline is not magenta/purple; " + text)
        self.assertGreater(r - g, 70, "outline has too little red-vs-green; " + text)
        self.assertGreater(b - g, 90, "outline has too little blue-vs-green; " + text)
        white = means.get("white")
        if expect_white:
            self.assertTrue(white is not None and white[3] >= MIN_WORD_FILL,
                            "expected a white #FFFFFF fill; " + text)
            r, g, b, _n = white
            self.assertGreater(min(r, g, b), 220,
                               "white fill is not near-white; " + text)
            self.assertLess(max(r, g, b) - min(r, g, b), 40,
                            "white fill is tinted; " + text)
        else:
            self.assertTrue(white is None,
                            "all words should be green; white fill remains; " + text)

    def _check_frames(self, video, frame_numbers, cue_start, cue_end, boxes):
        """Decode frames and assert the per-word fill state and outline.

        *boxes* is ``[(word, x0, x1), ...]``.  Returns
        ``{frame_number: (raw, pixels)}``.  For a visible cue, word *i* is
        asserted green iff ``i < spoken_words`` (otherwise white); the purple
        outline is asserted both whole-band and around every word.
        """
        band_w, band_h = CAPTION_BAND[2], CAPTION_BAND[3]
        raw_frames = decode_frames(video, frame_numbers, band=CAPTION_BAND)
        decoded = {}
        for number, raw in zip(frame_numbers, raw_frames):
            pixels = classify_pixels(raw)
            decoded[number] = (raw, pixels)
            counts = class_counts(pixels)
            t = number / float(FPS)
            spoken = expected_spoken(t, cue_start, cue_end)
            summary = ("frame %d (t=%.4f s): green=%d purple=%d white=%d edge=%d; "
                       "word boxes=%r"
                       % (number, t, counts["green"], counts["purple"],
                          counts["white"], counts["edge"], boxes))
            if spoken is None:
                self.assertEqual(counts["green"], 0,
                                 "expected no caption but found green fill; " + summary)
                self.assertEqual(counts["white"], 0,
                                 "expected no caption but found white fill; " + summary)
                self.assertEqual(counts["purple"], 0,
                                 "expected no caption but found outline; " + summary)
                continue
            for index, (word, x0, x1) in enumerate(boxes):
                in_box = box_counts(pixels, band_w, band_h, x0, x1)
                wanted = "green" if index < spoken else "white"
                unwanted = "white" if wanted == "green" else "green"
                message = ("word %r box x=%d..%d should be %s (%d of %d words spoken); "
                           "measured in box: green=%d white=%d purple=%d; %s"
                           % (word, x0, x1, wanted, spoken, len(boxes),
                              in_box["green"], in_box["white"], in_box["purple"],
                              summary))
                self.assertGreaterEqual(in_box[wanted], MIN_WORD_FILL,
                                        "too few %s fill pixels; %s" % (wanted, message))
                self.assertLessEqual(in_box[unwanted], MAX_WRONG_FILL,
                                     "wrong %s fill pixels present; %s"
                                     % (unwanted, message))
            self.assertGreater(counts["purple"], MIN_OUTLINE_PIXELS,
                               "purple #D24DFF outline missing/reduced; " + summary)
            for word, x0, x1 in boxes:
                near = purple_near_box(pixels, band_w, band_h, x0, x1)
                self.assertGreater(
                    near, MIN_OUTLINE_NEAR_WORD,
                    "purple #D24DFF outline missing around word %r (box x=%d..%d): "
                    "%d purple px within 10 px; %s" % (word, x0, x1, near, summary))
        return decoded

    # ---- tests -------------------------------------------------------------

    def test_01_derive_results_and_highlight_contract(self):
        for label, proc, out_dir, recipe, want_highlight in (
                ("karaoke", self.karaoke_proc, self.karaoke_out,
                 self.karaoke_recipe, HIGHLIGHT),
                ("plain", self.plain_proc, self.plain_out,
                 self.plain_recipe, None)):
            self.assertEqual(proc.returncode, 0,
                             "derive %s failed:\nstdout: %s\nstderr: %s"
                             % (label, proc.stdout[-2000:], proc.stderr[-2000:]))
            doc = self.load_result(out_dir)
            self.assertEqual(doc["status"], "ready",
                             "%s result not ready: %r" % (label, doc.get("error")))
            self.assertTrue(doc["verification"]["all_ok"],
                            "%s failed checks: %r" % (label, self.failed_checks(doc)))
            self.assertEqual(self.failed_checks(doc), [])
            self.assertEqual(doc["derivative_id"], recipe["derivative_id"])
            self.assertEqual(doc["verification"]["cue_count"], 1)
            self.assertEqual(doc["outputs"]["captions"]["cue_count"], 1)
            self.assertTrue(doc["verification"]["checks"]["cue_bounds"])
            self.assertTrue(doc["verification"]["checks"]["cues_built"])
            # validate_recipe hands the formatter the optional highlight object
            ctx = derive.validate_recipe(json.loads(json.dumps(recipe)))
            self.assertEqual(ctx["highlight"], want_highlight)
            self.assertEqual(ctx["style"]["primary_color"], "#FFFFFF")
            self.assertEqual(ctx["style"]["outline_color"], "#D24DFF")
            # output files, hashes and the derive-owned burn wiring
            video = os.path.join(out_dir, "video.mp4")
            self.assertTrue(os.path.isfile(video), "%s: video.mp4 missing" % label)
            self.assertEqual(doc["outputs"]["video"]["sha256"], sha256(video))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "captions.ass")),
                            "%s: captions.ass missing" % label)
            self.assertTrue(os.path.isfile(
                os.path.join(out_dir, "fonts", "Roboto-Medium.ttf")),
                "%s: bundled font was not copied beside captions.ass" % label)
            command = " ".join(doc["render"]["command"])
            self.assertIn("ass=captions.ass:fontsdir=fonts", command)
            command_txt = read_text(os.path.join(out_dir, "command.txt"))
            if want_highlight is not None:
                self.assertIn("highlight karaoke #39FF14 (burned ASS word highlight)",
                              command_txt)
            else:
                self.assertNotIn("highlight ", command_txt)
            with self.subTest(label=label):
                probe = ffprobe_json(video)
                vstream = next(s for s in probe["streams"]
                               if s["codec_type"] == "video")
                astream = next((s for s in probe["streams"]
                                if s["codec_type"] == "audio"), None)
                self.assertEqual((vstream["width"], vstream["height"]),
                                 (VIDEO_W, VIDEO_H))
                self.assertEqual(vstream["avg_frame_rate"], "30/1")
                self.assertEqual(vstream["codec_name"], "h264")
                self.assertLessEqual(abs(int(vstream["nb_frames"]) - 102), 2,
                                     "expected ~102 frames for %.2f s at 30 fps"
                                     % self.source_duration)
                self.assertIsNotNone(astream, "rendered clip has no audio stream")
                self.assertEqual(astream["codec_name"], "aac")
                self.assertEqual(astream["sample_rate"], "48000")
                self.assertEqual(astream["channels"], 2)
        # The karaoke-only verification check exists, the plain render has none.
        karaoke_doc = self.load_result(self.karaoke_out)
        plain_doc = self.load_result(self.plain_out)
        self.assertTrue(karaoke_doc["verification"]["checks"]["cue_words"])
        self.assertNotIn("cue_words", plain_doc["verification"]["checks"])
        # The highlight is part of the derivative determinant.
        self.assertNotEqual(self.karaoke_recipe["derivative_id"],
                            self.plain_recipe["derivative_id"])

    def test_02_ass_layout_matches_plain_and_states_are_progressive(self):
        karaoke_ass = read_text(os.path.join(self.karaoke_out, "captions.ass"))
        plain_ass = read_text(os.path.join(self.plain_out, "captions.ass"))
        # Shared Style line: white body, purple #D24DFF contour, wide outline.
        # ASS colours are &HAABBGGRR: #D24DFF -> &H00FF4DD2, #FFFFFF -> &H00FFFFFF.
        karaoke_style = next(line for line in karaoke_ass.splitlines()
                             if line.startswith("Style: "))
        plain_style = next(line for line in plain_ass.splitlines()
                           if line.startswith("Style: "))
        self.assertEqual(karaoke_style, plain_style)
        fields = karaoke_style[len("Style: "):].split(",")
        self.assertEqual(fields[1], "Roboto Medium")
        self.assertEqual(fields[2], "44")
        self.assertEqual(fields[3], "&H00FFFFFF", "body colour is not white")
        self.assertEqual(fields[5], "&H00FF4DD2", "outline colour is not #D24DFF")
        self.assertEqual(fields[16], "5", "outline width")
        # Only inline colour state changed: every non-Dialogue line is equal.
        self.assertEqual(
            [line for line in karaoke_ass.splitlines()
             if not line.startswith("Dialogue: ")],
            [line for line in plain_ass.splitlines()
             if not line.startswith("Dialogue: ")])

        plain_rows = parse_dialogues(plain_ass)
        karaoke_rows = parse_dialogues(karaoke_ass)
        self.assertEqual(len(plain_rows), 1)
        self.assertEqual(len(karaoke_rows), 3)
        self.assertEqual(
            [(row["start"], row["end"]) for row in karaoke_rows],
            [("0:00:00.60", "0:00:01.20"),
             ("0:00:01.20", "0:00:01.80"),
             ("0:00:01.80", "0:00:02.10")])
        self.assertEqual(plain_rows[0]["start"], karaoke_rows[0]["start"])
        self.assertEqual(plain_rows[0]["end"], karaoke_rows[-1]["end"])
        for row in karaoke_rows:
            self.assertEqual(strip_colour_tags(row["text"]), plain_rows[0]["text"],
                             "ASS layout after stripping colour tags differs: %r"
                             % (row["text"],))
            self.assertNotIn("\\N", row["text"])
        self.assertEqual(
            karaoke_rows[0]["text"],
            "{\\1c&H14FF39&}sol {\\1c&HFFFFFF&}luz mar")
        self.assertEqual(
            karaoke_rows[1]["text"],
            "{\\1c&H14FF39&}sol luz {\\1c&HFFFFFF&}mar")
        self.assertEqual(
            karaoke_rows[2]["text"],
            "{\\1c&H14FF39&}sol luz mar")
        self.assertNotIn("\\1c", plain_ass, "plain ASS must have no colour overrides")
        # The colour states are monotonic: spoken words stay green.
        green, white = GREEN_HEX, WHITE_HEX
        self.assertEqual(
            [word_colours(row["text"]) for row in karaoke_rows],
            [[("sol", green), ("luz", white), ("mar", white)],
             [("sol", green), ("luz", green), ("mar", white)],
             [("sol", green), ("luz", green), ("mar", green)]])
        # Event times are contiguous ASS centiseconds covering the whole cue.
        boundaries = [ass_cs(row["start"]) for row in karaoke_rows]
        boundaries.append(ass_cs(karaoke_rows[-1]["end"]))
        self.assertEqual(boundaries, [60, 120, 180, 210])
        self.assertEqual([row["end"] for row in karaoke_rows[:-1]],
                         [row["start"] for row in karaoke_rows[1:]])

        # The track builder keeps the plain cues byte-for-byte (text/timing),
        # and the karaoke sidecars are the plain builder's SRT/VTT outputs.
        transcript = subtitles.load_transcript(self.transcript)
        ranges = [dict(item) for item in self.karaoke_recipe["edit"]["ranges"]]
        target = round(sum(item["out_s"] - item["in_s"] for item in ranges), 6)
        tracks = subtitles.build_cue_tracks(
            transcript, offset_s=OFFSET_S, ranges=ranges, duration_s=target,
            style=self.style)
        cues = subtitles.build_cues(
            transcript, offset_s=OFFSET_S, ranges=ranges, duration_s=target,
            style=self.style)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([{key: cue[key] for key in ("start", "end", "text")}
                          for cue in tracks], cues)
        self.assertEqual(
            (tracks[0]["start"], tracks[0]["end"], tracks[0]["text"]),
            (CUE_START_S, CUE_END_S, "sol luz mar"))
        self.assertEqual(
            [(word["text"], word["start"], word["end"])
             for word in tracks[0]["words"]],
            [(text, start, end) for text, start, end in WORDS])
        for kind, formatter in (("srt", subtitles.format_srt),
                                ("vtt", subtitles.format_vtt)):
            karaoke_bytes = read_bytes(
                os.path.join(self.karaoke_out, "captions.es." + kind))
            plain_bytes = read_bytes(
                os.path.join(self.plain_out, "captions.es." + kind))
            self.assertEqual(karaoke_bytes, plain_bytes,
                             "%s sidecar bytes changed under highlight" % kind)
            self.assertEqual(karaoke_bytes.decode("utf-8"),
                             formatter(cues, style=self.style),
                             "%s is not the plain builder's output" % kind)
        srt_text = read_text(os.path.join(self.karaoke_out, "captions.es.srt"))
        vtt_text = read_text(os.path.join(self.karaoke_out, "captions.es.vtt"))
        self.assertIn("00:00:00,600 --> 00:00:02,100", srt_text)
        self.assertIn("00:00:00.600 --> 00:00:02.100", vtt_text)
        self.assertEqual(srt_text.count("-->"), 1)
        self.assertEqual(vtt_text.count("-->"), 1)
        self.assertIn("sol luz mar", srt_text)
        self.assertIn("sol luz mar", vtt_text)

    def test_03_decoded_frames_show_progressive_word_colours(self):
        band_w, band_h = CAPTION_BAND[2], CAPTION_BAND[3]
        for _word, start, _end in WORDS:
            self.assertAlmostEqual(
                start * FPS, round(start * FPS), places=6,
                msg="fixture word starts must land on an exact 30 fps frame time")
        # Word boxes come from the plain render's white fill mask: the
        # geometry that every karaoke state must reuse.
        plain_mid = decode_frames(
            os.path.join(self.plain_out, "video.mp4"), [19], band=CAPTION_BAND)[0]
        plain_pixels = classify_pixels(plain_mid)
        boxes, runs = word_boxes(plain_pixels, band_w, band_h)
        self.assertEqual(
            len(boxes), 3,
            "expected one fill blob per word in the plain render; column runs=%r"
            % (runs,))
        for index in range(len(boxes) - 1):
            gap = boxes[index + 1][0] - boxes[index][1] - 1
            self.assertGreaterEqual(
                gap, WORD_BOX_GAP,
                "word boxes %r touch or almost touch (gap %d empty columns); runs=%r"
                % (boxes, gap, runs))
        named_boxes = [(WORDS[index][0], boxes[index][0], boxes[index][1])
                       for index in range(len(boxes))]
        for word, x0, x1 in named_boxes:
            self.assertGreater(
                box_counts(plain_pixels, band_w, band_h, x0, x1)["white"],
                MIN_WORD_FILL,
                "plain render word %r has no white fill in box x=%d..%d" % (word, x0, x1))

        # Frame plan: word starts are at frames 18 / 36 / 54 (0.60/1.20/1.80 s).
        # Each boundary is read at frame-1 (before), frame (at) and frame+1
        # (after); 62 is the last all-green frame, 63 is the exact cue end, and
        # 10 / 17 are before the cue (17 == the frame before the first word).
        frame_numbers = [10, 17, 18, 19, 35, 36, 37, 53, 54, 55, 62, 63, 65]
        want_spoken = {10: None, 17: None, 18: 1, 19: 1, 35: 1, 36: 2, 37: 2,
                       53: 2, 54: 3, 55: 3, 62: 3, 63: None, 65: None}
        for number in frame_numbers:
            self.assertEqual(
                expected_spoken(number / float(FPS), CUE_START_S, CUE_END_S),
                want_spoken[number],
                "frame plan expectation drifted at frame %d" % number)
        decoded = self._check_frames(
            os.path.join(self.karaoke_out, "video.mp4"), frame_numbers,
            CUE_START_S, CUE_END_S, named_boxes)

        # No green before the first word: before the cue is visible there are
        # no caption pixels at all, the frame before the word start is blank,
        # and the first word is green exactly on its start frame (18).
        for number in (10, 17):
            self.assertEqual(
                decoded[number][1].count(GREEN), 0,
                "green highlight appeared before the first word at frame %d" % number)
        for state_frame in (18, 19, 35):
            in_box = box_counts(decoded[state_frame][1], band_w, band_h,
                                boxes[0][0], boxes[0][1])
            self.assertGreaterEqual(in_box["green"], MIN_WORD_FILL,
                                    "frame %d: first word not green yet" % state_frame)
        # Once the next word starts the previous word STAYS green: at 36/37
        # the first word is still green and only words 1-2 are; at 54/55/62
        # all three are green (and no white fill is left).
        for state_frame in (36, 37):
            in_first = box_counts(decoded[state_frame][1], band_w, band_h,
                                  boxes[0][0], boxes[0][1])
            self.assertGreaterEqual(
                in_first["green"], MIN_WORD_FILL,
                "frame %d: first word lost its green after the next word started; "
                "measured green=%d white=%d" % (state_frame, in_first["green"],
                                                in_first["white"]))
        for state_frame in (54, 55, 62):
            for index, (word, x0, x1) in enumerate(named_boxes):
                in_box = box_counts(decoded[state_frame][1], band_w, band_h, x0, x1)
                self.assertGreaterEqual(
                    in_box["green"], MIN_WORD_FILL,
                    "frame %d: word %r is not green once all words are spoken "
                    "(green=%d white=%d)" % (state_frame, word, in_box["green"],
                                             in_box["white"]))
            self.assertLessEqual(
                class_counts(decoded[state_frame][1])["white"], 3 * MAX_WRONG_FILL,
                "frame %d: white fill still present after all words turned green"
                % state_frame)

        # Decoded hues, not just the classifier buckets: fill green is
        # green-dominant, outline is purple, the unspoken fill is near-white.
        self._assert_mean_colours(decoded[19][0], decoded[19][1], 19,
                                  expect_white=True)
        self._assert_mean_colours(decoded[55][0], decoded[55][1], 55,
                                  expect_white=False)

    def test_04_plain_and_karaoke_frames_share_geometry_modulo_fill(self):
        band_w, band_h = CAPTION_BAND[2], CAPTION_BAND[3]
        hi_video = os.path.join(self.karaoke_out, "video.mp4")
        plain_video = os.path.join(self.plain_out, "video.mp4")
        frame_numbers = [10, 19, 37, 55]
        hi_raw = decode_frames(hi_video, frame_numbers, band=CAPTION_BAND)
        plain_raw = decode_frames(plain_video, frame_numbers, band=CAPTION_BAND)
        hi_px = [classify_pixels(raw) for raw in hi_raw]
        plain_px = [classify_pixels(raw) for raw in plain_raw]

        # Before the cue both renders are byte-identical and caption-free.
        self.assertEqual(hi_raw[0], plain_raw[0],
                         "plain vs karaoke differ before the caption appears")
        for label, pixels in (("karaoke", hi_px[0]), ("plain", plain_px[0])):
            counts = class_counts(pixels)
            self.assertEqual(counts["green"] + counts["white"] + counts["purple"], 0,
                             "%s frame 10 unexpectedly has caption ink: %r"
                             % (label, counts))

        # The plain render is static white for all three mid-cue frames.
        plain_fill_counts = []
        for raw, pixels in zip(plain_raw[1:], plain_px[1:]):
            counts = class_counts(pixels)
            self.assertEqual(counts["green"], 0,
                             "plain render has green fill: %r" % (counts,))
            plain_fill_counts.append(counts["white"])
        self.assertLessEqual(max(plain_fill_counts) - min(plain_fill_counts), 20,
                             "plain white fill count is not stable: %r"
                             % (plain_fill_counts,))

        boxes, runs = word_boxes(plain_px[1], band_w, band_h)
        self.assertEqual(len(boxes), 3,
                         "plain render word boxes not found; runs=%r" % (runs,))
        plain_box_white = [box_counts(plain_px[1], band_w, band_h, x0, x1)["white"]
                           for x0, x1 in boxes]
        self.assertTrue(all(count > MIN_WORD_FILL for count in plain_box_white),
                        "plain word fills too small: %r" % (plain_box_white,))
        plain_fill_bbox = class_bbox(plain_px[1], band_w, band_h, (WHITE,))
        plain_purple_bbox = class_bbox(plain_px[1], band_w, band_h, (PURPLE,))
        plain_counts = class_counts(plain_px[1])

        for index, state in ((1, 1), (2, 2), (3, 3)):
            frame = frame_numbers[index]
            pixels = hi_px[index]
            counts = class_counts(pixels)
            fill = class_overlap(pixels, plain_px[index], FILL_CODES, (WHITE,))
            self.assertGreaterEqual(
                fill["iou"], MIN_FILL_IOU,
                "frame %d: karaoke fill shape differs from plain (IoU %.3f, "
                "both=%d, union=%d, karaoke fill=%d, plain white=%d)"
                % (frame, fill["iou"], fill["both"], fill["union"],
                   counts["green"] + counts["white"], plain_counts["white"]))
            hi_fill_bbox = class_bbox(pixels, band_w, band_h, FILL_CODES)
            self.assertIsNotNone(hi_fill_bbox,
                                 "frame %d: karaoke frame has no fill pixels" % frame)
            for side, (hi_value, plain_value) in enumerate(
                    zip(hi_fill_bbox, plain_fill_bbox)):
                self.assertLessEqual(
                    abs(hi_value - plain_value), MAX_BBOX_DRIFT,
                    "frame %d: fill bbox drifted on side %d: karaoke=%r plain=%r"
                    % (frame, side, hi_fill_bbox, plain_fill_bbox))

            purple = class_overlap(pixels, plain_px[index], (PURPLE,), (PURPLE,))
            self.assertGreaterEqual(
                purple["iou"], MIN_PURPLE_IOU,
                "frame %d: purple outline shape differs from plain (IoU %.3f, "
                "both=%d, union=%d, karaoke purple=%d, plain purple=%d)"
                % (frame, purple["iou"], purple["both"], purple["union"],
                   counts["purple"], plain_counts["purple"]))
            self.assertLessEqual(
                abs(counts["purple"] - plain_counts["purple"]),
                0.25 * plain_counts["purple"],
                "frame %d: purple outline pixel count changed: karaoke=%d plain=%d"
                % (frame, counts["purple"], plain_counts["purple"]))
            hi_purple_bbox = class_bbox(pixels, band_w, band_h, (PURPLE,))
            for side, (hi_value, plain_value) in enumerate(
                    zip(hi_purple_bbox, plain_purple_bbox)):
                self.assertLessEqual(
                    abs(hi_value - plain_value), MAX_BBOX_DRIFT,
                    "frame %d: purple bbox drifted on side %d: karaoke=%r plain=%r"
                    % (frame, side, hi_purple_bbox, plain_purple_bbox))

            # Same text geometry per word: karaoke's fill pixel count in each
            # word box (green + white) matches the plain white fill count
            # within 15% (measured deltas: 0-9%).
            for box_index, (x0, x1) in enumerate(boxes):
                in_box = box_counts(pixels, band_w, band_h, x0, x1)
                hi_fill = in_box["green"] + in_box["white"]
                tolerance = max(20, int(0.15 * plain_box_white[box_index]))
                self.assertAlmostEqual(
                    hi_fill, plain_box_white[box_index], delta=tolerance,
                    msg="frame %d: word box %d fill count karaoke=%d plain=%d "
                        "(tolerance %d); karaoke green=%d white=%d purple=%d"
                        % (frame, box_index, hi_fill, plain_box_white[box_index],
                           tolerance, in_box["green"], in_box["white"],
                           in_box["purple"]))

        # Whole-frame diff at the all-green state (frame 55): plain is white,
        # karaoke is green, so pixels must differ - but only inside the
        # caption area.  Everything outside is bit-identical.
        hi_full = decode_frames(hi_video, [55])[0]
        plain_full = decode_frames(plain_video, [55])[0]
        self.assertEqual(len(hi_full), VIDEO_W * VIDEO_H * 3)
        self.assertEqual(len(plain_full), VIDEO_W * VIDEO_H * 3)
        min_x, max_x, min_y, max_y = VIDEO_W, -1, VIDEO_H, -1
        diff_pixels = 0
        row_bytes = VIDEO_W * 3
        for y in range(VIDEO_H):
            start = y * row_bytes
            hi_row = hi_full[start:start + row_bytes]
            plain_row = plain_full[start:start + row_bytes]
            if hi_row == plain_row:
                continue
            for x in range(VIDEO_W):
                i = x * 3
                if hi_row[i:i + 3] != plain_row[i:i + 3]:
                    diff_pixels += 1
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    if y < min_y:
                        min_y = y
                    if y > max_y:
                        max_y = y
        bbox = (min_x, max_x, min_y, max_y)
        self.assertGreater(
            diff_pixels, MIN_FULL_DIFF,
            "all-green karaoke frame barely differs from the plain white frame: "
            "%d px, bbox %r" % (diff_pixels, bbox))
        self.assertGreaterEqual(min_x, 150, "diff outside caption text x-range: %r" % (bbox,))
        self.assertLessEqual(max_x, 400, "diff outside caption text x-range: %r" % (bbox,))
        self.assertGreaterEqual(min_y, 460, "diff outside caption band rows: %r" % (bbox,))
        self.assertLessEqual(max_y, 580, "diff outside caption band rows: %r" % (bbox,))

    def test_05_leading_padding_cue_is_white_until_first_word(self):
        # build_cue_tracks() gives a cue the start of its first token, so a
        # derive render can never show a visible pre-roll.  This hand-built
        # rich cue (cue 0.20-2.20 s, first word 0.60 s) exercises that state
        # through the real formatter and the same ffmpeg/libass burn path.
        pad_dir = os.path.join(self.tmp, "pad-lead")
        os.makedirs(os.path.join(pad_dir, "fonts"), exist_ok=True)
        for name in sorted(os.listdir(os.path.join(ROOT, "fonts"))):
            if name.lower().endswith((".ttf", ".otf")):
                shutil.copyfile(os.path.join(ROOT, "fonts", name),
                                os.path.join(pad_dir, "fonts", name))
        cue = {
            "start": LEAD_CUE_START_S, "end": LEAD_CUE_END_S,
            "text": " ".join(word for word, _s, _e in WORDS),
            "words": [{"text": word, "start": start, "end": end}
                      for word, start, end in WORDS],
        }
        ass_text = subtitles.format_ass(
            [cue], style=self.style, width=VIDEO_W, height=VIDEO_H,
            duration_s=self.source_duration, highlight=HIGHLIGHT)
        with open(os.path.join(pad_dir, "captions.ass"), "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write(ass_text)

        # The formatter emits four states: leading padding (visible, all
        # white), then one per word start, with the same word timings.
        green, white = GREEN_HEX, WHITE_HEX
        rows = parse_dialogues(ass_text)
        self.assertEqual(
            [(row["start"], row["end"]) for row in rows],
            [("0:00:00.20", "0:00:00.60"),
             ("0:00:00.60", "0:00:01.20"),
             ("0:00:01.20", "0:00:01.80"),
             ("0:00:01.80", "0:00:02.20")])
        self.assertEqual(
            [word_colours(row["text"]) for row in rows],
            [[("sol", white), ("luz", white), ("mar", white)],
             [("sol", green), ("luz", white), ("mar", white)],
             [("sol", green), ("luz", green), ("mar", white)],
             [("sol", green), ("luz", green), ("mar", green)]])
        plain_text = " ".join(word for word, _s, _e in WORDS)
        for row in rows:
            self.assertEqual(strip_colour_tags(row["text"]), plain_text)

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

        band_w, band_h = CAPTION_BAND[2], CAPTION_BAND[3]
        # Frame plan: 3 is before the padded cue; 6/9/12/17 are inside the
        # visible cue but before the first word (frames 0.20-0.5667 s);
        # 18/36/54 are the exact word-start frames; 62-65 are all-green
        # trailing padding; 66 is the exact cue end; 67 is after the cue.
        frame_numbers = [3, 6, 9, 12, 17, 18, 19, 36, 37, 54, 55, 62, 65, 66, 67]
        raw_frames = decode_frames(pad_video, frame_numbers, band=CAPTION_BAND)
        by_number = dict(zip(frame_numbers, raw_frames))
        all_green_pixels = classify_pixels(by_number[62])
        boxes, runs = word_boxes(all_green_pixels, band_w, band_h)
        self.assertEqual(
            len(boxes), 3,
            "expected one fill blob per word in the padded render; column runs=%r"
            % (runs,))
        named_boxes = [(WORDS[index][0], boxes[index][0], boxes[index][1])
                       for index in range(len(boxes))]

        decoded = self._check_frames(pad_video, frame_numbers,
                                     LEAD_CUE_START_S, LEAD_CUE_END_S,
                                     named_boxes)
        # The padded cue is on screen and entirely white (zero green pixels)
        # for every sampled frame before the first word's start at 0.60 s.
        for number in (6, 9, 12, 17):
            pixels = decoded[number][1]
            counts = class_counts(pixels)
            summary = ("frame %d (t=%.4f s): green=%d white=%d purple=%d edge=%d"
                       % (number, number / float(FPS), counts["green"],
                          counts["white"], counts["purple"], counts["edge"]))
            self.assertEqual(
                counts["green"], 0,
                "green highlight appeared in the cue before the first word; " + summary)
            self.assertGreater(
                counts["white"], 3 * MIN_WORD_FILL,
                "leading-padding cue is not visible white text; " + summary)
            self.assertGreater(
                counts["purple"], MIN_OUTLINE_PIXELS,
                "purple outline missing from the leading-padding cue; " + summary)
        # Before the padded cue starts, nothing is burned at all.
        self.assertEqual(class_counts(decoded[3][1])["purple"], 0,
                         "padded cue appeared before its 0.20 s start")
        # First word turns green on its start frame (18); the leading white
        # state ends exactly there.
        first_at = box_counts(decoded[18][1], band_w, band_h,
                              boxes[0][0], boxes[0][1])
        self.assertGreaterEqual(first_at["green"], MIN_WORD_FILL,
                                "first word not green on its 0.60 s start frame; %r"
                                % (first_at,))
        self.assertLessEqual(first_at["white"], MAX_WRONG_FILL,
                             "first word still white on its start frame; %r"
                             % (first_at,))
        # Trailing padding after the last word (frames 62, 65) is all green,
        # and the cue disappears at its 2.20 s end (frame 66).
        for number in (62, 65):
            counts = class_counts(decoded[number][1])
            self.assertLessEqual(counts["white"], 3 * MAX_WRONG_FILL,
                                 "trailing padding has white fill at frame %d: %r"
                                 % (number, counts))
            self.assertGreaterEqual(counts["green"], 3 * MIN_WORD_FILL,
                                    "trailing padding lost green fill at frame %d: %r"
                                    % (number, counts))
        for number in (66, 67):
            counts = class_counts(decoded[number][1])
            self.assertEqual(counts["green"] + counts["white"] + counts["purple"], 0,
                             "cue lingered past its 2.20 s end at frame %d: %r"
                             % (number, counts))
        # The padded (all-white) frames carry the same fill geometry: word
        # boxes computed from the all-green frame hold 315-419 white px each.
        for word, x0, x1 in named_boxes:
            in_box = box_counts(decoded[12][1], band_w, band_h, x0, x1)
            self.assertGreaterEqual(
                in_box["white"], MIN_WORD_FILL,
                "leading-padding frame: word %r box x=%d..%d has only %d white px"
                % (word, x0, x1, in_box["white"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
