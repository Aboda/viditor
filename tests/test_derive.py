#!/usr/bin/env python3
"""Tests for derive.py (the coreback.derivative/v1 renderer).

Run with:  python tests/test_derive.py

The integration tests generate a tiny synthetic working master with ffmpeg:
three solid-colour four-second segments (red / lime / blue) and a 48 kHz stereo
track with short 900 Hz "claps" at 1.5 s, 4.5 s and 9.3 s.  A synthetic
coreback.transcript/v1 transcript carries word times; both are cut with the
ranges [{1,3},{8,10}] so the output is 4 s: red at 0.5 s (source 1.5 s), blue at
2.5 s (source 9.5 s), a clap at 0.5 s (source 1.5 s) and a clap at 3.3 s
(source 9.3 s).  Captions are mapped through the +0.5 s sync offset.

No third-party Python packages are used.  The media helpers are independent of
tests/test_treat.py (patterns borrowed, module not imported).
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import derive  # noqa: E402
import subtitles  # noqa: E402

DERIVE = os.path.join(ROOT, "derive.py")
TOOL = "viditor-derive/1"
RESULT_SCHEMA = "coreback.derivative-result/v1"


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
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cli(args):
    return subprocess.run(
        [sys.executable, DERIVE] + list(args), capture_output=True, text=True,
        encoding="utf-8", errors="replace")


def ffmpeg(args):
    proc = subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error"] + list(args),
        capture_output=True, text=True, encoding="utf-8", errors="replace")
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
        if math.isfinite(number) and number > 0:
            return number
    raise AssertionError("no positive duration in probe")


def make_clap_wav(path, duration=12.0, claps=(1.5, 4.5, 9.3), sample_rate=48000):
    """Quiet deterministic noise plus 80 ms 900 Hz tone bursts ("claps")."""
    total = int(round(duration * sample_rate))
    seed = 123456789
    burst = 0.08
    frames = bytearray()
    for i in range(total):
        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        value = ((seed >> 8) % 20001 - 10000) / 10000.0 * 0.02
        t = i / float(sample_rate)
        for clap_at in claps:
            dt = t - clap_at
            if 0.0 <= dt <= burst:
                value += 0.85 * math.sin(2 * math.pi * 900 * dt) * math.sin(math.pi * dt / burst)
        value = max(-1.0, min(1.0, value))
        sample = int(value * 32767)
        frames += struct.pack("<hh", sample, sample)
    handle = wave.open(path, "wb")
    try:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))
    finally:
        handle.close()


def make_source(path, wav_path):
    """A 12 s 320x240 30 fps "working master": red 0-4, lime 4-8, blue 8-12."""
    ffmpeg([
        "-f", "lavfi", "-i", "color=c=red:s=320x240:r=30:d=4",
        "-f", "lavfi", "-i", "color=c=lime:s=320x240:r=30:d=4",
        "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=30:d=4",
        "-i", wav_path,
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-map", "3:a:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", "30", "-g", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-t", "12.000",
        "-map_metadata", "-1",
        "-metadata", "title=derive test working master",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", path,
    ])


def make_transcript(path, offset=0.5):
    """Two Spanish segments whose +offset times land inside the cut ranges."""
    words1 = [("Hola", 0.70, 0.92), ("desde", 0.94, 1.20), ("la", 1.22, 1.32),
              ("primera", 1.34, 1.70), ("parte", 1.72, 2.05)]
    words2 = [("Esta", 7.90, 8.12), ("es", 8.14, 8.28), ("la", 8.30, 8.40),
              ("segunda", 8.42, 8.78), ("frase", 8.80, 9.08)]

    def words(items):
        return [{"word": word, "start": start, "end": end}
                for word, start, end in items]

    doc = {
        "schema": "coreback.transcript/v1",
        "language": "es",
        "language_probability": 0.99,
        "duration_s": 12.0,
        "segments": [
            {"start": 0.70, "end": 2.05,
             "text": "Hola desde la primera parte", "words": words(words1)},
            {"start": 7.90, "end": 9.08,
             "text": "Esta es la segunda frase", "words": words(words2)},
        ],
    }
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return doc


def pick_font():
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir and os.path.isfile(os.path.join(windir, "Fonts", "arial.ttf")):
        return "Arial"
    for directory in ("/usr/share/fonts/truetype/dejavu",
                      "/usr/share/fonts/truetype/liberation"):
        if os.path.isdir(directory):
            for name in os.listdir(directory):
                if name.lower().endswith(".ttf"):
                    return "DejaVu Sans" if "dejavu" in name.lower() else "Liberation Sans"
    return subtitles.DEFAULT_STYLE["font"]


def encode_profile(width=540, height=960, preset="veryfast", crf=30):
    return {
        "width": width, "height": height, "fps": 30, "vcodec": "libx264",
        "preset": preset, "crf": crf, "gop": 30, "bframes": 0,
        "pix_fmt": "yuv420p", "profile": "high", "acodec": "aac",
        "audio_bitrate": "96k", "audio_rate": 48000, "channels": 2,
        "faststart": True,
    }


def caption_style():
    style = dict(subtitles.DEFAULT_STYLE)
    style.update({
        "name": "derive_test_v1", "font": pick_font(), "font_size": 36,
        "outline": 2, "shadow": 1, "margin_l": 30, "margin_r": 30,
        "margin_v": 150, "max_line_chars": 26, "max_lines": 2,
        "max_cue_chars": 52, "max_cue_duration_s": 5.0,
        "min_cue_duration_s": 0.8, "max_word_gap_s": 1.5,
    })
    return style


def decode_pcm_8k(path):
    raw = subprocess.check_output([
        FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "8000",
        "-f", "s16le", "-"])
    samples = array.array("h")
    samples.frombytes(raw[:len(raw) - (len(raw) % 2)])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def peak_time(pcm, start_s, end_s, rate=8000):
    a = max(0, int(start_s * rate))
    b = min(len(pcm), int(end_s * rate))
    if b <= a:
        return None, 0
    index = max(range(a, b), key=lambda i: abs(pcm[i]))
    return index / float(rate), pcm[index]


def extract_rgb(path, at_s, width, height):
    raw = subprocess.check_output([
        FFMPEG, "-v", "error", "-ss", "%.3f" % at_s, "-i", path, "-frames:v", "1",
        "-vf", "scale=%d:%d:flags=neighbor" % (width, height),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    expected = width * height * 3
    if len(raw) != expected:
        raise AssertionError("unexpected raw frame size %d (want %d)" % (len(raw), expected))
    return raw


def center_pixel(raw, width, height):
    index = ((height // 2) * width + width // 2) * 3
    return tuple(raw[index:index + 3])


def frame_diff(a, b, threshold=40):
    """Return (changed_pixels, changed_fraction) between two rgb24 frames."""
    changed = 0
    for i in range(0, len(a) - 2, 3):
        if (abs(a[i] - b[i]) > threshold
                or abs(a[i + 1] - b[i + 1]) > threshold
                or abs(a[i + 2] - b[i + 2]) > threshold):
            changed += 1
    return changed, changed / float(len(a) // 3)


def count_timing_lines(path):
    """Independent tiny SRT/VTT timing scan: [(start_s, end_s), ...]."""
    import re
    pattern = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})"
        r"\s*-->\s*"
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})")

    def seconds(text):
        parts = [float(part) for part in text.replace(",", ".").split(":")]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        return parts[0] * 60 + parts[1]

    found = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            match = pattern.search(line)
            if match:
                found.append((seconds(match.group(1)), seconds(match.group(2))))
    return found


# --------------------------------------------------------------------------
# recipe fixtures


# The two design-vector recipes from the real pair; the ids are shared with
# Martha's Go implementation and the operator records helper.
SAMPLE_B04 = {
    "schema": "coreback.derivative/v1",
    "set_id": "set-917536cb1df7f16d",
    "treatment_id": "t-520d2f44c07d2d8e",
    "title": "B04 — El espectáculo es el esposo",
    "source": {
        "kind": "working_master",
        "key": "derived/sets/set-917536cb1df7f16d/t-520d2f44c07d2d8e/working-1080p.mp4",
        "sha256": "3fb72b8a5b945c7814a1a9640e929c863f353d79091a5b7c2136e3008806488a",
        "size_bytes": 2038176504,
        "duration_s": 673.738,
    },
    "edit": {"ranges": [{"in_s": 379.441, "out_s": 411.841}]},
    "render_video": True,
    "encode": {
        "width": 1080, "height": 1920, "fps": 30, "vcodec": "libx264",
        "preset": "medium", "crf": 17, "gop": 60, "bframes": 2,
        "pix_fmt": "yuv420p", "profile": "high", "acodec": "aac",
        "audio_bitrate": "256k", "audio_rate": 48000, "channels": 2,
        "faststart": True,
    },
    "captions": {
        "mode": "burn+sidecar",
        "language": "es",
        "source": {
            "bucket": "voice",
            "media_id": "d0f11b31ac34b24986b94685dca01661a2a45aaa652de27f9ba54f014031ebd2",
            "key": "derived/d0f11b31ac34b24986b94685dca01661a2a45aaa652de27f9ba54f014031ebd2/transcript.json",
            "sha256": "d54f0a4324b160b262ec115f1bcafb6e47a055d370aaf5aa9f61ab408c0f53ca",
            "offset_s": 40.441,
        },
        "style": {
            "name": "shorts_portrait_v2", "font": "Roboto Medium", "font_size": 48,
            "bold": False, "primary_color": "#FFFFFF", "outline_color": "#FF2BD6",
            "outline": 4, "shadow": 1, "margin_l": 70, "margin_r": 70,
            "margin_v": 560, "alignment": 2, "max_line_chars": 32,
            "max_lines": 2, "max_cue_chars": 62, "max_cue_duration_s": 5.0,
            "min_cue_duration_s": 0.8, "max_word_gap_s": 1.5,
        },
    },
    "status": "requested",
    "outputs": None,
    "notes": "Ready sample from the Crisp Cool working master; burned captions for review; ASR text unchanged.",
    "created_by": "andthenbeyond@gmail.com",
    "created_at": "2026-12-20T23:09:17Z",
    "derivative_id": "d-f9951f6487233000",
}

MASTER_CAPTIONS = {
    "schema": "coreback.derivative/v1",
    "set_id": "set-917536cb1df7f16d",
    "treatment_id": "t-520d2f44c07d2d8e",
    "title": "Crisp Cool master — Spanish captions (ASR v1)",
    "source": {
        "kind": "working_master",
        "key": "derived/sets/set-917536cb1df7f16d/t-520d2f44c07d2d8e/working-1080p.mp4",
        "sha256": "3fb72b8a5b945c7814a1a9640e929c863f353d79091a5b7c2136e3008806488a",
        "size_bytes": 2038176504,
        "duration_s": 673.738,
    },
    "edit": {"ranges": [{"in_s": 0.0, "out_s": 673.738}]},
    "render_video": False,
    "encode": None,
    "captions": {
        "mode": "sidecar",
        "language": "es",
        "source": {
            "bucket": "voice",
            "media_id": "d0f11b31ac34b24986b94685dca01661a2a45aaa652de27f9ba54f014031ebd2",
            "key": "derived/d0f11b31ac34b24986b94685dca01661a2a45aaa652de27f9ba54f014031ebd2/transcript.json",
            "sha256": "d54f0a4324b160b262ec115f1bcafb6e47a055d370aaf5aa9f61ab408c0f53ca",
            "offset_s": 40.441,
        },
        "style": dict(SAMPLE_B04["captions"]["style"]),
    },
    "status": "requested",
    "outputs": None,
    "notes": "Full working-master timeline; ASR subtitles, no corrections yet.",
    "created_by": "andthenbeyond@gmail.com",
    "created_at": "2026-12-20T23:09:17Z",
    "derivative_id": "d-74cc690f35109bbf",
}


def v3_karaoke_recipe(base=None):
    """The v3 + progressive karaoke variant of a real v2 recipe (new id)."""
    recipe = json.loads(json.dumps(SAMPLE_B04 if base is None else base))
    recipe["captions"]["style"]["name"] = "shorts_portrait_v3"
    recipe["captions"]["style"]["outline_color"] = "#D24DFF"
    recipe["captions"]["highlight"] = {"mode": "karaoke", "color": "#39FF14"}
    recipe["title"] = "B04 — El espectáculo es el esposo (style v3)"
    recipe["notes"] = "v3 karaoke test vector: purple contour plus progressive green highlight."
    recipe["derivative_id"] = "d-65879d98265a29af"
    return recipe


SAMPLE_B04_V3 = v3_karaoke_recipe()


def marker_recipe(audio_gain_db=None):
    """B04 style v3 + marker highlight, optionally with an audio gain."""
    recipe = json.loads(json.dumps(SAMPLE_B04))
    recipe["captions"]["style"]["name"] = "shorts_portrait_v3"
    recipe["captions"]["style"]["outline_color"] = "#D24DFF"
    recipe["captions"]["highlight"] = {"mode": "marker", "color": "#39FF14"}
    recipe["title"] = "B04 — El espectáculo es el esposo (marker highlight)"
    recipe["notes"] = "follow-up test vector: marker highlight%s." % (
        "" if audio_gain_db is None else " plus +%s dB audio gain" % audio_gain_db)
    if audio_gain_db is not None:
        recipe["audio"] = {"gain_db": audio_gain_db}
        recipe["derivative_id"] = "d-d3d2163a5cab7d1e"
    else:
        recipe["derivative_id"] = "d-784aa1223fc7f0e8"
    return recipe


SAMPLE_B04_MARKER = marker_recipe()
SAMPLE_B04_MARKER_AUDIO = marker_recipe(28.6)


def marker_current_recipe(audio_gain_db=None):
    """B04 style v3 + experimental current-word marker background."""
    recipe = marker_recipe(audio_gain_db)
    recipe["captions"]["highlight"] = {
        "mode": "marker_current", "color": "#39FF14"}
    recipe["title"] = "B04 — El espectáculo es el esposo (marker_current highlight)"
    recipe["notes"] = "experimental test vector: current-word marker highlight%s." % (
        "" if audio_gain_db is None else " plus +%s dB audio gain" % audio_gain_db)
    if audio_gain_db is not None:
        recipe["derivative_id"] = "d-2c511fa3255d7007"
    else:
        recipe["derivative_id"] = "d-6cd3ac486941d87c"
    return recipe


SAMPLE_B04_MARKER_CURRENT = marker_current_recipe()
SAMPLE_B04_MARKER_CURRENT_AUDIO = marker_current_recipe(28.6)


PLAIN_SOURCE_SHA = "a" * 64
PLAIN_TRANSCRIPT_SHA = "d" * 64
PLAIN_MEDIA_ID = "c" * 64


def plain_recipe():
    """A structurally valid recipe that never touches media."""
    recipe = {
        "schema": "coreback.derivative/v1",
        "set_id": "set-" + "1" * 16,
        "treatment_id": "t-" + "2" * 16,
        "title": "Plain test derivative",
        "source": {
            "kind": "working_master",
            "key": "derived/sets/set-%s/t-%s/working-1080p.mp4" % ("1" * 16, "2" * 16),
            "sha256": PLAIN_SOURCE_SHA,
            "size_bytes": 1000,
            "duration_s": 10.0,
        },
        "edit": {"ranges": [{"in_s": 1.0, "out_s": 3.0}, {"in_s": 4.0, "out_s": 5.5}]},
        "render_video": True,
        "encode": encode_profile(),
        "captions": {
            "mode": "burn+sidecar",
            "language": "es",
            "source": {
                "bucket": "voice",
                "media_id": PLAIN_MEDIA_ID,
                "key": "derived/%s/transcript.json" % PLAIN_MEDIA_ID,
                "sha256": PLAIN_TRANSCRIPT_SHA,
                "offset_s": 0.5,
            },
            "style": dict(subtitles.DEFAULT_STYLE),
        },
        "status": "requested",
        "outputs": None,
        "notes": "",
        "created_by": "derive-test",
        "created_at": "2026-12-20T00:00:00Z",
    }
    recipe["derivative_id"] = derive.compute_derivative_id(recipe)
    return recipe


def reseal(recipe):
    recipe["derivative_id"] = derive.compute_derivative_id(recipe)
    return recipe


# --------------------------------------------------------------------------
# derivative identity (no media, no ffmpeg)


class DerivativeIdTests(unittest.TestCase):
    def test_real_pair_vectors_match_shared_contract(self):
        self.assertEqual(derive.compute_derivative_id(SAMPLE_B04), "d-f9951f6487233000")
        self.assertEqual(derive.compute_derivative_id(MASTER_CAPTIONS), "d-74cc690f35109bbf")
        # Both real recipes pass the full recipe validation.
        b04 = derive.validate_recipe(json.loads(json.dumps(SAMPLE_B04)))
        self.assertEqual(b04["derivative_id"], "d-f9951f6487233000")
        self.assertEqual(b04["mode"], "burn+sidecar")
        self.assertEqual(b04["expected_frames"], 972)
        self.assertAlmostEqual(b04["target_duration_s"], 32.4, places=6)
        master = derive.validate_recipe(json.loads(json.dumps(MASTER_CAPTIONS)))
        self.assertFalse(master["render_video"])
        self.assertTrue(master["sidecar"])
        self.assertFalse(master["burn"])

    def test_v3_karaoke_vector_and_optional_highlight_determinant(self):
        recipe = json.loads(json.dumps(SAMPLE_B04_V3))
        self.assertEqual(derive.compute_derivative_id(recipe), "d-65879d98265a29af")
        ctx = derive.validate_recipe(json.loads(json.dumps(recipe)))
        self.assertEqual(ctx["highlight"], {"mode": "karaoke", "color": "#39FF14"})
        self.assertEqual(ctx["style"]["name"], "shorts_portrait_v3")
        self.assertEqual(ctx["style"]["outline_color"], "#D24DFF")
        canonical = derive.canonical_json(derive.derivative_determinant(recipe))
        self.assertIn('"captions":{"highlight":{"color":"#39FF14","mode":"karaoke"},"language":"es"',
                      canonical)
        self.assertIn('"outline_color":"#D24DFF"', canonical)

        # Absent and null highlight are both plain captions and must keep the
        # exact old canonical JSON/id (v1/v2 backward compatibility).
        for old in (SAMPLE_B04, MASTER_CAPTIONS):
            plain = json.loads(json.dumps(old))
            with_null = json.loads(json.dumps(old))
            with_null["captions"]["highlight"] = None
            self.assertEqual(derive.compute_derivative_id(plain),
                             derive.compute_derivative_id(with_null))
            self.assertEqual(derive.canonical_json(derive.derivative_determinant(plain)),
                             derive.canonical_json(derive.derivative_determinant(with_null)))
            self.assertEqual(derive.validate_recipe(plain)["highlight"], None)
            self.assertEqual(derive.validate_recipe(with_null)["highlight"], None)
        self.assertEqual(derive.compute_derivative_id(SAMPLE_B04), "d-f9951f6487233000")
        self.assertEqual(derive.compute_derivative_id(MASTER_CAPTIONS), "d-74cc690f35109bbf")

        # A present highlight changes the id; only the two contract fields enter
        # the determinant (extra keys are ignored/projected away).
        bare = json.loads(json.dumps(SAMPLE_B04))
        bare["captions"]["style"] = dict(SAMPLE_B04_V3["captions"]["style"])
        bare_no_highlight = json.loads(json.dumps(bare))
        bare_no_highlight["derivative_id"] = derive.compute_derivative_id(bare_no_highlight)
        self.assertNotEqual(derive.compute_derivative_id(bare_no_highlight),
                            "d-65879d98265a29af")
        extra = json.loads(json.dumps(recipe))
        extra["captions"]["highlight"]["ignored"] = True
        self.assertEqual(derive.compute_derivative_id(extra), "d-65879d98265a29af")
        self.assertEqual(derive.canonical_json(derive.derivative_determinant(extra)),
                         canonical)
        recolor = json.loads(json.dumps(recipe))
        recolor["captions"]["highlight"]["color"] = "#00FF00"
        self.assertNotEqual(derive.compute_derivative_id(recolor), "d-65879d98265a29af")

    def test_determinant_is_exactly_the_documented_subset(self):
        det = derive.derivative_determinant(SAMPLE_B04)
        self.assertEqual(set(det), {"set_id", "treatment_id", "source", "edit",
                                    "render_video", "encode", "captions"})
        self.assertEqual(set(det["source"]),
                         {"kind", "key", "sha256", "size_bytes", "duration_s"})
        self.assertEqual(set(det["edit"]), {"ranges"})
        self.assertEqual(set(det["edit"]["ranges"][0]), {"in_s", "out_s"})
        self.assertNotIn("title", det)
        self.assertNotIn("derivative_id", det)
        self.assertNotIn("schema", det)
        canonical = derive.canonical_json(det)
        self.assertEqual(len(canonical.encode("utf-8")), 1306)
        self.assertIn('"in_s":379.441', canonical)
        self.assertIn('"fps":30', canonical)

    def test_marker_and_audio_vectors_and_optional_determinants(self):
        marker = json.loads(json.dumps(SAMPLE_B04_MARKER))
        self.assertEqual(derive.compute_derivative_id(marker), "d-784aa1223fc7f0e8")
        ctx = derive.validate_recipe(marker)
        self.assertEqual(ctx["highlight"], {"mode": "marker", "color": "#39FF14"})
        self.assertIsNone(ctx["audio"])
        self.assertNotIn("audio", derive.derivative_determinant(marker))
        self.assertIn('"highlight":{"color":"#39FF14","mode":"marker"}',
                      derive.canonical_json(derive.derivative_determinant(marker)))

        audio = json.loads(json.dumps(SAMPLE_B04_MARKER_AUDIO))
        self.assertEqual(derive.compute_derivative_id(audio), "d-d3d2163a5cab7d1e")
        ctx = derive.validate_recipe(audio)
        self.assertEqual(ctx["audio"], {"gain_db": 28.6})
        canonical = derive.canonical_json(derive.derivative_determinant(audio))
        self.assertTrue(canonical.startswith(
            '{"audio":{"gain_db":28.6},"captions":{"highlight":{"color":"#39FF14","mode":"marker"}'),
            canonical[:180])
        # audio absent and null both mean no gain and keep the exact old canonical
        for base in (SAMPLE_B04, SAMPLE_B04_V3, SAMPLE_B04_MARKER):
            plain = json.loads(json.dumps(base))
            with_null = json.loads(json.dumps(base))
            with_null["audio"] = None
            self.assertEqual(derive.compute_derivative_id(plain),
                             derive.compute_derivative_id(with_null))
            self.assertEqual(derive.canonical_json(derive.derivative_determinant(plain)),
                             derive.canonical_json(derive.derivative_determinant(with_null)))
            self.assertIsNone(derive.validate_recipe(with_null)["audio"])
        # Only gain_db enters the determinant; extra audio keys are ignored.
        extra = json.loads(json.dumps(audio))
        extra["audio"]["note"] = "ignored"
        self.assertEqual(derive.compute_derivative_id(extra),
                         "d-d3d2163a5cab7d1e")
        self.assertEqual(derive.canonical_json(derive.derivative_determinant(extra)),
                         canonical)
        louder = json.loads(json.dumps(audio))
        louder["audio"]["gain_db"] = 28.5
        self.assertNotEqual(derive.compute_derivative_id(louder),
                            "d-d3d2163a5cab7d1e")
        recolored = json.loads(json.dumps(marker))
        recolored["captions"]["highlight"]["mode"] = "karaoke"
        recolored["derivative_id"] = derive.compute_derivative_id(recolored)
        self.assertEqual(recolored["derivative_id"], "d-65879d98265a29af")

    def test_excluded_fields_do_not_change_the_id(self):
        base = derive.compute_derivative_id(SAMPLE_B04)
        for field, value in (("title", "Another title"), ("status", "ready"),
                             ("outputs", {"video": {}}), ("notes", "changed"),
                             ("created_by", "someone@example.com"),
                             ("created_at", "2030-01-01T00:00:00Z"),
                             ("derivative_id", "d-0000000000000000"),
                             ("schema", "other")):
            changed = json.loads(json.dumps(SAMPLE_B04))
            changed[field] = value
            self.assertEqual(derive.compute_derivative_id(changed), base, field)

    def test_marker_current_vector_and_determinant(self):
        self.assertEqual(derive.HIGHLIGHT_MODES,
                         ("karaoke", "marker", "marker_current"))
        current = json.loads(json.dumps(SAMPLE_B04_MARKER_CURRENT))
        self.assertEqual(derive.compute_derivative_id(current),
                         "d-6cd3ac486941d87c")
        ctx = derive.validate_recipe(json.loads(json.dumps(current)))
        self.assertEqual(ctx["highlight"],
                         {"mode": "marker_current", "color": "#39FF14"})
        self.assertIsNone(ctx["audio"])
        canonical = derive.canonical_json(derive.derivative_determinant(current))
        self.assertIn('"highlight":{"color":"#39FF14","mode":"marker_current"}',
                      canonical)
        self.assertNotIn('"audio":', canonical)
        # The mode is part of the determinant: marker_current differs from marker.
        marker = json.loads(json.dumps(SAMPLE_B04_MARKER))
        self.assertEqual(derive.compute_derivative_id(marker),
                         "d-784aa1223fc7f0e8")
        self.assertNotEqual(derive.compute_derivative_id(current),
                            derive.compute_derivative_id(marker))
        # Extra keys are ignored and projected away, matching Go/coreback.
        extra = json.loads(json.dumps(current))
        extra["captions"]["highlight"]["lead_ms"] = 60
        self.assertEqual(derive.compute_derivative_id(extra),
                         "d-6cd3ac486941d87c")
        self.assertEqual(derive.canonical_json(
            derive.derivative_determinant(extra)), canonical)
        recolor = json.loads(json.dumps(current))
        recolor["captions"]["highlight"]["color"] = "#00FF00"
        self.assertNotEqual(derive.compute_derivative_id(recolor),
                            "d-6cd3ac486941d87c")

        # Pinned B04 marker_current + audio 28.6 vector; the existing
        # marker+audio id must remain unchanged.
        audio = json.loads(json.dumps(SAMPLE_B04_MARKER_CURRENT_AUDIO))
        self.assertEqual(derive.compute_derivative_id(audio),
                         "d-2c511fa3255d7007")
        ctx = derive.validate_recipe(json.loads(json.dumps(audio)))
        self.assertEqual(ctx["highlight"],
                         {"mode": "marker_current", "color": "#39FF14"})
        self.assertEqual(ctx["audio"], {"gain_db": 28.6})
        canon_audio = derive.canonical_json(derive.derivative_determinant(audio))
        self.assertTrue(canon_audio.startswith(
            '{"audio":{"gain_db":28.6},"captions":{"highlight":'
            '{"color":"#39FF14","mode":"marker_current"}'), canon_audio[:220])
        self.assertEqual(derive.compute_derivative_id(SAMPLE_B04_MARKER_AUDIO),
                         "d-d3d2163a5cab7d1e")

    def test_letterbox_vector_and_determinant(self):
        # B04 + marker_current + audio 28.6 + letterbox 20/20 (the benchmark
        # geometry) and its no-audio sibling.
        boxed = marker_current_recipe(28.6)
        boxed["letterbox"] = {"top_pct": 20, "bottom_pct": 20}
        reseal(boxed)
        self.assertEqual(derive.compute_derivative_id(boxed),
                         "d-34b32461876698de")
        ctx = derive.validate_recipe(json.loads(json.dumps(boxed)))
        self.assertEqual(ctx["letterbox"], {"top_pct": 20.0, "bottom_pct": 20.0})
        self.assertEqual(ctx["letterbox_px"], (384, 384))
        canonical = derive.canonical_json(derive.derivative_determinant(boxed))
        self.assertIn('"letterbox":{"bottom_pct":20,"top_pct":20}', canonical)
        self.assertTrue(canonical.startswith(
            '{"audio":{"gain_db":28.6},"captions":{"highlight":'), canonical[:80])

        boxed_plain = marker_current_recipe()
        boxed_plain["letterbox"] = {"top_pct": 20, "bottom_pct": 20}
        self.assertEqual(derive.compute_derivative_id(boxed_plain),
                         "d-04f477ace45bdf7c")

        marker_boxed = json.loads(json.dumps(SAMPLE_B04_MARKER_AUDIO))
        marker_boxed["letterbox"] = {"top_pct": 20, "bottom_pct": 20}
        self.assertEqual(derive.compute_derivative_id(marker_boxed),
                         "d-0050211fe51e7c7b")

        # Absent/null letterbox is omitted: every existing id is unchanged.
        with_null = json.loads(json.dumps(SAMPLE_B04_MARKER_CURRENT_AUDIO))
        with_null["letterbox"] = None
        self.assertEqual(derive.compute_derivative_id(with_null),
                         "d-2c511fa3255d7007")
        self.assertNotIn('"letterbox"', derive.canonical_json(
            derive.derivative_determinant(with_null)))
        # Extra keys are ignored / projected away; the percentages change the id.
        extra = json.loads(json.dumps(boxed))
        extra["letterbox"]["ignored"] = "bars"
        self.assertEqual(derive.compute_derivative_id(extra),
                         "d-34b32461876698de")
        changed = json.loads(json.dumps(boxed))
        changed["letterbox"]["top_pct"] = 10
        self.assertNotEqual(derive.compute_derivative_id(changed),
                            "d-34b32461876698de")

    def test_every_determinant_field_changes_the_id(self):
        base = derive.compute_derivative_id(SAMPLE_B04)
        mutations = (
            lambda r: r.__setitem__("set_id", "set-" + "0" * 16),
            lambda r: r.__setitem__("treatment_id", "t-" + "0" * 16),
            lambda r: r["source"].__setitem__("kind", "review_proxy"),
            lambda r: r["source"].__setitem__("key", "derived/other.mp4"),
            lambda r: r["source"].__setitem__("sha256", "0" * 64),
            lambda r: r["source"].__setitem__("size_bytes", 1),
            lambda r: r["source"].__setitem__("duration_s", 673.0),
            lambda r: r["edit"]["ranges"][0].__setitem__("in_s", 379.0),
            lambda r: r["edit"]["ranges"][0].__setitem__("out_s", 411.0),
            lambda r: r["edit"]["ranges"].append({"in_s": 500.0, "out_s": 501.0}),
            lambda r: r.__setitem__("render_video", False),
            lambda r: r["encode"].__setitem__("crf", 18),
            lambda r: r["encode"].__setitem__("width", 720),
            lambda r: r["captions"].__setitem__("mode", "burn"),
            lambda r: r["captions"].__setitem__("language", "en"),
            lambda r: r["captions"]["source"].__setitem__("offset_s", 40.0),
            lambda r: r["captions"]["source"].__setitem__("sha256", "0" * 64),
            lambda r: r["captions"]["style"].__setitem__("font_size", 49),
            lambda r: r["captions"]["style"].__setitem__("primary_color", "#FFEEEE"),
            lambda r: r.__setitem__("letterbox", {"top_pct": 20, "bottom_pct": 20}),
            lambda r: r.__setitem__("letterbox", {"top_pct": 10, "bottom_pct": 20}),
        )
        for index, mutate in enumerate(mutations):
            changed = json.loads(json.dumps(SAMPLE_B04))
            mutate(changed)
            self.assertNotEqual(derive.compute_derivative_id(changed), base,
                                "mutation %d did not change the id" % index)

    def test_integral_numbers_are_canonical_and_key_order_is_irrelevant(self):
        base = json.loads(json.dumps(MASTER_CAPTIONS))
        base_id = derive.compute_derivative_id(base)
        changed = json.loads(json.dumps(base))
        changed["edit"]["ranges"][0]["in_s"] = 0          # 0.0 -> 0
        changed["edit"]["ranges"][0]["out_s"] = 673.738
        changed["captions"]["style"]["max_cue_duration_s"] = 5  # 5.0 -> 5
        # dict insertion order must not matter
        shuffled = {key: changed[key] for key in reversed(list(changed))}
        self.assertEqual(derive.compute_derivative_id(changed), base_id)
        self.assertEqual(derive.compute_derivative_id(shuffled), base_id)
        self.assertIn('"in_s":0,', derive.canonical_json(
            derive.derivative_determinant(changed)))

    def test_range_order_changes_the_id(self):
        recipe = plain_recipe()
        first = derive.compute_derivative_id(recipe)
        recipe["edit"]["ranges"] = list(reversed(recipe["edit"]["ranges"]))
        self.assertNotEqual(derive.compute_derivative_id(recipe), first)

    def test_highlight_null_key_is_removed_from_the_determinant_only(self):
        recipe = json.loads(json.dumps(SAMPLE_B04_V3))
        recipe["captions"].pop("highlight")
        recipe["derivative_id"] = derive.compute_derivative_id(recipe)
        det = derive.derivative_determinant(recipe)
        self.assertNotIn("highlight", det["captions"])
        with_null = json.loads(json.dumps(recipe))
        with_null["captions"]["highlight"] = None
        self.assertEqual(derive.compute_derivative_id(recipe),
                         derive.compute_derivative_id(with_null))
        self.assertNotIn("highlight", recipe["captions"])



# --------------------------------------------------------------------------
# recipe validation (no media, no ffmpeg)


class RecipeValidationTests(unittest.TestCase):
    def test_plain_recipe_is_valid(self):
        ctx = derive.validate_recipe(plain_recipe())
        self.assertEqual(ctx["mode"], "burn+sidecar")
        self.assertTrue(ctx["sidecar"])
        self.assertTrue(ctx["burn"])
        self.assertAlmostEqual(ctx["target_duration_s"], 3.5, places=6)
        self.assertIsNone(ctx["highlight"])
        self.assertEqual(ctx["style"]["name"], "shorts_portrait_v3")
        self.assertEqual(ctx["style"]["outline_color"], "#D24DFF")

    def assertRefused(self, needle, mutate, seal=True):
        recipe = plain_recipe()
        mutate(recipe)
        if seal:
            reseal(recipe)
        with self.assertRaises(derive.DeriveError) as caught:
            derive.validate_recipe(recipe)
        self.assertIn(needle, str(caught.exception).lower())

    def test_bad_schema_identity_and_status(self):
        self.assertRefused("schema", lambda r: r.__setitem__("schema", "coreback.other/v1"), seal=False)
        self.assertRefused("set-<16 hex>", lambda r: r.__setitem__("set_id", "set-xyz"), seal=False)
        self.assertRefused("t-<16 hex>", lambda r: r.__setitem__("treatment_id", "t-xyz"), seal=False)
        self.assertRefused("derivative_id", lambda r: r.__setitem__("derivative_id", "nope"), seal=False)
        self.assertRefused("does not match the recipe determinant",
                           lambda r: r.__setitem__("derivative_id", "d-" + "0" * 16), seal=False)
        self.assertRefused("requested", lambda r: r.__setitem__("status", "ready"), seal=False)
        self.assertRefused("must not already carry outputs",
                           lambda r: r.__setitem__("outputs", {"video": {}}), seal=False)
        self.assertRefused("title", lambda r: r.__setitem__("title", ""), seal=False)
        self.assertRefused("required", lambda r: r.pop("title"), seal=False)

    def test_bad_source(self):
        self.assertRefused("working_master", lambda r: r["source"].__setitem__("kind", "review_proxy"))
        self.assertRefused("working master key", lambda r: r["source"].__setitem__("key", "derived/sets/x/working-1080p.mp4"))
        self.assertRefused("64 lowercase hex", lambda r: r["source"].__setitem__("sha256", "A" * 64))
        self.assertRefused("size_bytes", lambda r: r["source"].__setitem__("size_bytes", 0))
        self.assertRefused("size_bytes", lambda r: r["source"].__setitem__("size_bytes", 10.5))
        self.assertRefused("duration_s", lambda r: r["source"].__setitem__("duration_s", 0))
        self.assertRefused("duration_s", lambda r: r["source"].pop("duration_s"))

    def test_bad_ranges(self):
        self.assertRefused("non-empty", lambda r: r["edit"].__setitem__("ranges", []))
        self.assertRefused("overlaps",
                           lambda r: r["edit"].__setitem__("ranges", [{"in_s": 1.0, "out_s": 3.0}, {"in_s": 2.5, "out_s": 4.0}]))
        self.assertRefused("overlaps",
                           lambda r: r["edit"].__setitem__("ranges", [{"in_s": 8.0, "out_s": 9.0}, {"in_s": 1.0, "out_s": 2.0}]))
        self.assertRefused("must be >= 0", lambda r: r["edit"].__setitem__("ranges", [{"in_s": -1.0, "out_s": 2.0}]))
        self.assertRefused("greater than in_s", lambda r: r["edit"].__setitem__("ranges", [{"in_s": 2.0, "out_s": 2.0}]))
        self.assertRefused("greater than in_s", lambda r: r["edit"].__setitem__("ranges", [{"in_s": 3.0, "out_s": 2.0}]))
        self.assertRefused("exceeds source.duration_s",
                           lambda r: r["edit"].__setitem__("ranges", [{"in_s": 1.0, "out_s": 10.001}]))
        self.assertRefused("in_s", lambda r: r["edit"].__setitem__("ranges", [{"out_s": 2.0}]))
        # adjacent ranges are legal
        recipe = plain_recipe()
        recipe["edit"]["ranges"] = [{"in_s": 1.0, "out_s": 3.0}, {"in_s": 3.0, "out_s": 5.0}]
        reseal(recipe)
        ctx = derive.validate_recipe(recipe)
        self.assertAlmostEqual(ctx["target_duration_s"], 4.0, places=6)

    def test_bad_video_and_encode(self):
        self.assertRefused("must be a boolean", lambda r: r.__setitem__("render_video", "true"))
        self.assertRefused("must be an object when render_video is true",
                           lambda r: r.__setitem__("encode", None))
        self.assertRefused("must be null when render_video is false",
                           lambda r: r.__setitem__("render_video", False))
        self.assertRefused("encode.crf", lambda r: r["encode"].__setitem__("crf", 52))
        self.assertRefused("encode.width", lambda r: r["encode"].__setitem__("width", 541))
        self.assertRefused("encode.profile", lambda r: r["encode"].__setitem__("profile", "main"))
        self.assertRefused("encode.faststart", lambda r: r["encode"].__setitem__("faststart", False))
        self.assertRefused("encode.vcodec", lambda r: r["encode"].__setitem__("vcodec", "libx265"))
        self.assertRefused("encode.acodec", lambda r: r["encode"].__setitem__("acodec", "opus"))
        self.assertRefused("encode.audio_rate", lambda r: r["encode"].__setitem__("audio_rate", 44100))
        self.assertRefused("encode.preset", lambda r: r["encode"].__setitem__("preset", "turbo"))
        self.assertRefused("encode.fps", lambda r: r["encode"].__setitem__("fps", 0))
        self.assertRefused("encode.gop", lambda r: r["encode"].__setitem__("gop", -1))
        self.assertRefused("encode.audio_bitrate", lambda r: r["encode"].__setitem__("audio_bitrate", "fast"))
        self.assertRefused("encode.pix_fmt", lambda r: r["encode"].__setitem__("pix_fmt", "yuv444p"))

    def test_bad_captions(self):
        self.assertRefused("captions.mode",
                           lambda r: r["captions"].__setitem__("mode", "off"))
        self.assertRefused("only allows captions.mode 'sidecar'",
                           lambda r: (r.__setitem__("render_video", False), r.__setitem__("encode", None)))
        self.assertRefused("captions.language",
                           lambda r: r["captions"].__setitem__("language", "../es"))
        self.assertRefused("captions.source.bucket",
                           lambda r: r["captions"]["source"].__setitem__("bucket", "video"))
        self.assertRefused("captions.source.key",
                           lambda r: r["captions"]["source"].__setitem__("key", "derived/other/transcript.json"))
        self.assertRefused("captions.source.sha256",
                           lambda r: r["captions"]["source"].__setitem__("sha256", "xyz"))
        self.assertRefused("captions.source.offset_s",
                           lambda r: r["captions"]["source"].__setitem__("offset_s", "soon"))
        self.assertRefused("captions.style.font", lambda r: r["captions"]["style"].pop("font"))
        self.assertRefused("primary_color",
                           lambda r: r["captions"]["style"].__setitem__("primary_color", "white"))
        self.assertRefused("alignment",
                           lambda r: r["captions"]["style"].__setitem__("alignment", 0))
        self.assertRefused("font_size",
                           lambda r: r["captions"]["style"].__setitem__("font_size", 0))
        self.assertRefused("bold", lambda r: r["captions"]["style"].__setitem__("bold", "yes"))
        self.assertRefused("max_cue_duration_s",
                           lambda r: r["captions"]["style"].__setitem__("max_cue_duration_s", 0))

    def test_highlight_validation_and_sidecar_rule(self):
        recipe = plain_recipe()
        recipe["captions"]["highlight"] = {"mode": "karaoke", "color": "#39ff14"}
        reseal(recipe)
        ctx = derive.validate_recipe(recipe)
        self.assertEqual(ctx["highlight"], {"mode": "karaoke", "color": "#39ff14"})
        # Extra keys are tolerated and projected away, matching Go/coreback.
        extra = json.loads(json.dumps(recipe))
        extra["captions"]["highlight"]["lead_ms"] = 60
        reseal(extra)
        self.assertEqual(derive.validate_recipe(extra)["highlight"], ctx["highlight"])
        self.assertEqual(derive.compute_derivative_id(extra),
                         derive.compute_derivative_id(recipe))

        self.assertRefused("captions.highlight: must be an object",
                           lambda r: r["captions"].__setitem__("highlight", "karaoke"))
        self.assertRefused("captions.highlight.mode",
                           lambda r: r["captions"].__setitem__(
                               "highlight", {"mode": "bounce", "color": "#39FF14"}))
        self.assertRefused("captions.highlight.mode",
                           lambda r: r["captions"].__setitem__(
                               "highlight", {"color": "#39FF14"}))
        self.assertRefused("captions.highlight.color",
                           lambda r: r["captions"].__setitem__(
                               "highlight", {"mode": "karaoke"}))
        self.assertRefused("captions.highlight.color",
                           lambda r: r["captions"].__setitem__(
                               "highlight", {"mode": "karaoke", "color": "green"}))
        self.assertRefused("captions.highlight.color",
                           lambda r: r["captions"].__setitem__(
                               "highlight", {"mode": "karaoke", "color": "#39FF1"}))
        self.assertRefused(
            "captions.highlight: only valid with captions.mode burn",
            lambda r: (r.__setitem__("render_video", False),
                       r.__setitem__("encode", None),
                       r["captions"].__setitem__("mode", "sidecar"),
                       r["captions"].__setitem__(
                           "highlight", {"mode": "karaoke", "color": "#39FF14"})))
        # null is explicitly plain captions and is allowed even on a sidecar.
        side = plain_recipe()
        side["render_video"] = False
        side["encode"] = None
        side["captions"]["mode"] = "sidecar"
        side["captions"]["highlight"] = None
        reseal(side)
        side_ctx = derive.validate_recipe(side)
        self.assertIsNone(side_ctx["highlight"])
        self.assertEqual(side_ctx["derivative_id"], derive.compute_derivative_id(side))

    def test_marker_current_highlight_validation_and_sidecar_rule(self):
        self.assertEqual(derive.HIGHLIGHT_MODES,
                         ("karaoke", "marker", "marker_current"))
        # marker_current is accepted on both burn modes and projected to its
        # two contract fields; extra keys are ignored.
        for mode in ("burn", "burn+sidecar"):
            recipe = plain_recipe()
            recipe["captions"]["mode"] = mode
            recipe["captions"]["highlight"] = {
                "mode": "marker_current", "color": "#39FF14"}
            reseal(recipe)
            ctx = derive.validate_recipe(recipe)
            self.assertEqual(ctx["highlight"],
                             {"mode": "marker_current", "color": "#39FF14"})
            self.assertEqual(ctx["mode"], mode)
            extra = json.loads(json.dumps(recipe))
            extra["captions"]["highlight"]["lead_ms"] = 60
            reseal(extra)
            self.assertEqual(derive.validate_recipe(extra)["highlight"],
                             ctx["highlight"])
            self.assertEqual(derive.compute_derivative_id(extra),
                             derive.compute_derivative_id(recipe))
            # The mode is determinant: marker_current differs from marker.
            marker = json.loads(json.dumps(recipe))
            marker["captions"]["highlight"]["mode"] = "marker"
            reseal(marker)
            self.assertNotEqual(derive.compute_derivative_id(marker),
                                derive.compute_derivative_id(recipe))

        # marker_current is refused on sidecar-only recipes, rendered or not.
        for render_video in (True, False):
            recipe = plain_recipe()
            recipe["captions"]["mode"] = "sidecar"
            if not render_video:
                recipe["render_video"] = False
                recipe["encode"] = None
            recipe["captions"]["highlight"] = {
                "mode": "marker_current", "color": "#39FF14"}
            reseal(recipe)
            with self.assertRaises(derive.DeriveError) as caught:
                derive.validate_recipe(recipe)
            self.assertIn(
                "captions.highlight: only valid with captions.mode burn",
                str(caught.exception))

        # Unknown modes are still refused, and the error names every mode.
        unknown = plain_recipe()
        unknown["captions"]["highlight"] = {
            "mode": "bounce", "color": "#39FF14"}
        reseal(unknown)
        with self.assertRaises(derive.DeriveError) as caught:
            derive.validate_recipe(unknown)
        self.assertIn("karaoke, marker, marker_current", str(caught.exception))

    def test_sidecar_only_recipe_is_valid(self):
        recipe = json.loads(json.dumps(MASTER_CAPTIONS))
        # keep the fixture's real ids; validation is structural and id-only
        ctx = derive.validate_recipe(recipe)
        self.assertFalse(ctx["render_video"])
        self.assertIsNone(ctx["encode"])

    def test_audio_gain_validation_projection_and_filter(self):
        recipe = plain_recipe()
        recipe["audio"] = {"gain_db": 28.6}
        reseal(recipe)
        ctx = derive.validate_recipe(recipe)
        self.assertEqual(ctx["audio"], {"gain_db": 28.6})
        chain = derive.build_filter(ctx)
        self.assertIn("[acat]volume=28.6dB,aresample=48000", chain)
        # No audio object keeps the old filter graph (no volume filter).
        self.assertNotIn("volume=", derive.build_filter(
            derive.validate_recipe(plain_recipe())))

        with_null = plain_recipe()
        with_null["audio"] = None
        reseal(with_null)
        self.assertEqual(derive.compute_derivative_id(plain_recipe()),
                         derive.compute_derivative_id(with_null))
        self.assertIsNone(derive.validate_recipe(with_null)["audio"])
        extra = json.loads(json.dumps(recipe))
        extra["audio"]["ignored"] = True
        reseal(extra)
        self.assertEqual(derive.compute_derivative_id(extra),
                         derive.compute_derivative_id(recipe))
        self.assertEqual(derive.validate_recipe(extra)["audio"], {"gain_db": 28.6})

        self.assertRefused("audio: must be an object",
                           lambda r: r.__setitem__("audio", "loud"))
        self.assertRefused("audio.gain_db: required",
                           lambda r: r.__setitem__("audio", {}))
        self.assertRefused("audio.gain_db",
                           lambda r: r.__setitem__("audio", {"gain_db": True}))
        self.assertRefused("audio.gain_db",
                           lambda r: r.__setitem__("audio", {"gain_db": "loud"}))
        self.assertRefused("audio.gain_db",
                           lambda r: r.__setitem__("audio", {"gain_db": 48.1}))
        self.assertRefused("audio.gain_db",
                           lambda r: r.__setitem__("audio", {"gain_db": -24.1}))
        side = plain_recipe()
        side["render_video"] = False
        side["encode"] = None
        side["captions"]["mode"] = "sidecar"
        side["audio"] = {"gain_db": 1.0}
        reseal(side)
        with self.assertRaises(derive.DeriveError) as caught:
            derive.validate_recipe(side)
        self.assertIn("audio:", str(caught.exception).lower())
        side["audio"] = None
        reseal(side)
        self.assertIsNone(derive.validate_recipe(side)["audio"])
        self.assertTrue(ctx["sidecar"])

    def test_letterbox_validation_projection_and_filter(self):
        self.assertEqual(derive.LETTERBOX_KEYS, ("top_pct", "bottom_pct"))
        recipe = plain_recipe()
        recipe["letterbox"] = {"top_pct": 20, "bottom_pct": 20}
        reseal(recipe)
        ctx = derive.validate_recipe(recipe)
        self.assertEqual(ctx["letterbox"], {"top_pct": 20.0, "bottom_pct": 20.0})
        self.assertEqual(ctx["letterbox_px"], (192, 192))
        chain = derive.build_filter(ctx)
        self.assertIn("setsar=1,crop=540:576:0:192,pad=540:960:0:192:black",
                      chain)
        self.assertIn("letterbox top 20% bottom 20%", ctx["comment"])
        self.assertEqual(ctx["encode"]["height"], 960)

        # No letterbox keeps the pre-existing filter graph (no crop/pad).
        plain_ctx = derive.validate_recipe(plain_recipe())
        plain_chain = derive.build_filter(plain_ctx)
        self.assertNotIn("crop=", plain_chain)
        self.assertNotIn("pad=", plain_chain)
        self.assertNotIn("letterbox", plain_ctx["comment"])
        self.assertIsNone(plain_ctx["letterbox"])
        self.assertIsNone(plain_ctx["letterbox_px"])

        # Absent/null is the same recipe (old ids unchanged); extra keys are
        # ignored and projected away.
        with_null = plain_recipe()
        with_null["letterbox"] = None
        reseal(with_null)
        self.assertEqual(derive.compute_derivative_id(plain_recipe()),
                         derive.compute_derivative_id(with_null))
        extra = json.loads(json.dumps(recipe))
        extra["letterbox"]["ignored"] = True
        reseal(extra)
        self.assertEqual(derive.compute_derivative_id(extra),
                         derive.compute_derivative_id(recipe))
        self.assertEqual(derive.validate_recipe(extra)["letterbox"],
                         {"top_pct": 20.0, "bottom_pct": 20.0})

        # Asymmetric bars and a rounding case: 10% / 20% of 960 -> 96 / 192;
        # 12.5% top -> 120; 33.75% bottom of 1080 -> 364.5 -> 365 (odd: refused).
        asym = plain_recipe()
        asym["letterbox"] = {"top_pct": 10, "bottom_pct": 20}
        reseal(asym)
        asym_ctx = derive.validate_recipe(asym)
        self.assertEqual(asym_ctx["letterbox_px"], (96, 192))
        self.assertIn("crop=540:672:0:96,pad=540:960:0:96:black",
                      derive.build_filter(asym_ctx))
        self.assertIn("letterbox top 10% bottom 20%", asym_ctx["comment"])

        self.assertRefused("letterbox: must be an object",
                           lambda r: r.__setitem__("letterbox", "bars"))
        self.assertRefused("letterbox.top_pct: required",
                           lambda r: r.__setitem__("letterbox", {"bottom_pct": 20}))
        self.assertRefused("letterbox.bottom_pct: required",
                           lambda r: r.__setitem__("letterbox", {"top_pct": 20}))
        self.assertRefused("letterbox.top_pct",
                           lambda r: r.__setitem__("letterbox", {"top_pct": "20", "bottom_pct": 20}))
        self.assertRefused("letterbox.top_pct",
                           lambda r: r.__setitem__("letterbox", {"top_pct": -1, "bottom_pct": 20}))
        self.assertRefused("letterbox.bottom_pct",
                           lambda r: r.__setitem__("letterbox", {"top_pct": 20, "bottom_pct": 100}))
        self.assertRefused("below 100",
                           lambda r: r.__setitem__("letterbox", {"top_pct": 60, "bottom_pct": 40}))
        self.assertRefused("must be positive",
                           lambda r: r.__setitem__("letterbox", {"top_pct": 0, "bottom_pct": 0}))
        self.assertRefused("cover 0 rows",
                           lambda r: r.__setitem__("letterbox", {"top_pct": 0.01, "bottom_pct": 0.01}))
        # 960 * 0.3375 = 324 -> even; use 960 * 0.33 = 316.8 -> 317 rows (odd).
        self.assertRefused("even number of rows",
                           lambda r: r.__setitem__("letterbox", {"top_pct": 33, "bottom_pct": 20}))
        # A letterbox only exists on a rendered video.
        self.assertRefused("render_video:false",
                           lambda r: (r.__setitem__("render_video", False),
                                      r.__setitem__("encode", None),
                                      r["captions"].__setitem__("mode", "sidecar"),
                                      r.__setitem__("letterbox", {"top_pct": 20, "bottom_pct": 20})))
        # The bar-black test helper is strict about both bars.
        good = {"top_bar_mean": 0.0, "top_bar_bright": 0,
                "bottom_bar_mean": 0.1, "bottom_bar_bright": 2}
        self.assertTrue(derive._letterbox_bars_black(good, 192, 192))
        self.assertTrue(derive._letterbox_bars_black(good, 0, 0))
        self.assertFalse(derive._letterbox_bars_black(
            dict(good, top_bar_mean=9.0), 192, 192))
        self.assertFalse(derive._letterbox_bars_black(
            dict(good, bottom_bar_bright=41), 192, 192))
        one_sided = plain_recipe()
        one_sided["letterbox"] = {"top_pct": 20, "bottom_pct": 0}
        reseal(one_sided)
        one_ctx = derive.validate_recipe(one_sided)
        self.assertEqual(one_ctx["letterbox_px"], (192, 0))
        self.assertIn("crop=540:768:0:192,pad=540:960:0:192:black",
                      derive.build_filter(one_ctx))

    def test_notes_created_by_created_at_are_optional_and_excluded(self):
        recipe = plain_recipe()
        for key in ("notes", "created_by", "created_at"):
            recipe.pop(key)
        reseal(recipe)
        ctx = derive.validate_recipe(recipe)
        self.assertEqual(ctx["derivative_id"], derive.compute_derivative_id(recipe))


# --------------------------------------------------------------------------
# end-to-end synthetic renders


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available")
class DeriveRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="viditor-derive-test-")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.wav = os.path.join(cls.tmp, "claps.wav")
        make_clap_wav(cls.wav)
        cls.source = os.path.join(cls.tmp, "working-1080p.mp4")
        make_source(cls.source, cls.wav)
        cls.source_sha = sha256(cls.source)
        cls.source_size = os.path.getsize(cls.source)
        cls.source_probe = ffprobe_json(cls.source)
        cls.source_duration = round(media_duration(cls.source_probe), 3)
        cls.transcript = os.path.join(cls.tmp, "transcript.json")
        make_transcript(cls.transcript)
        cls.transcript_sha = sha256(cls.transcript)
        cls.media_id = hashlib.sha256(b"derive-test-voice-original").hexdigest()
        cls.set_id = "set-" + hashlib.sha256(("set|" + cls.source_sha).encode()).hexdigest()[:16]
        cls.treatment_id = "t-" + hashlib.sha256(("treat|" + cls.source_sha).encode()).hexdigest()[:16]
        cls.style = caption_style()
        cls.encode = encode_profile()
        cls.ranges = [{"in_s": 1.0, "out_s": 3.0}, {"in_s": 8.0, "out_s": 10.0}]
        cls.offset_s = 0.5
        cls.off_recipe = cls.make_recipe("off")
        cls.burn_recipe = cls.make_recipe("burn+sidecar")
        cls.karaoke_recipe = cls.make_recipe("burn+sidecar", highlight=True)
        cls.audio_recipe = cls.make_recipe("off", audio_gain_db=-6.0)
        cls.side_recipe = cls.make_recipe(
            "sidecar", render_video=False,
            ranges=[{"in_s": 0.0, "out_s": cls.source_duration}])
        cls.burn_only_recipe = cls.make_recipe("burn")
        cls.off_out = os.path.join(cls.tmp, "out-off")
        cls.burn_out = os.path.join(cls.tmp, "out-burn")
        cls.karaoke_out = os.path.join(cls.tmp, "out-karaoke")
        cls.audio_out = os.path.join(cls.tmp, "out-audio")
        cls.side_out = os.path.join(cls.tmp, "out-side")
        cls.burn_only_out = os.path.join(cls.tmp, "out-burn-only")
        cls.proc_off = cls.make("off", cls.off_recipe, cls.off_out)
        cls.proc_burn = cls.make("burn+sidecar", cls.burn_recipe, cls.burn_out)
        cls.proc_karaoke = cls.make("karaoke", cls.karaoke_recipe, cls.karaoke_out)
        cls.proc_audio = cls.make("audio", cls.audio_recipe, cls.audio_out)
        cls.proc_side = cls.make("sidecar", cls.side_recipe, cls.side_out)
        cls.proc_burn_only = cls.make("burn", cls.burn_only_recipe, cls.burn_only_out)
        cls.proc_empty_verify = cls.verify_empty()

    @classmethod
    def make_recipe(cls, mode, render_video=True, ranges=None, title=None,
                    highlight=False, audio_gain_db=None):
        recipe = {
            "schema": "coreback.derivative/v1",
            "set_id": cls.set_id,
            "treatment_id": cls.treatment_id,
            "title": title or "Deriva de prueba — B04",
            "source": {
                "kind": "working_master",
                "key": "derived/sets/%s/%s/working-1080p.mp4" % (cls.set_id, cls.treatment_id),
                "sha256": cls.source_sha,
                "size_bytes": cls.source_size,
                "duration_s": cls.source_duration,
            },
            "edit": {"ranges": [dict(item) for item in (ranges or cls.ranges)]},
            "render_video": render_video,
            "encode": dict(cls.encode) if render_video else None,
            "captions": None,
            "status": "requested",
            "outputs": None,
            "notes": "derive test recipe",
            "created_by": "derive-test",
            "created_at": "2026-12-20T00:00:00Z",
        }
        if mode != "off":
            recipe["captions"] = {
                "mode": mode,
                "language": "es",
                "source": {
                    "bucket": "voice",
                    "media_id": cls.media_id,
                    "key": "derived/%s/transcript.json" % cls.media_id,
                    "sha256": cls.transcript_sha,
                    "offset_s": cls.offset_s,
                },
                "style": dict(cls.style),
            }
            if highlight:
                recipe["captions"]["highlight"] = {"mode": "karaoke",
                                                    "color": "#39FF14"}
        if audio_gain_db is not None:
            recipe["audio"] = {"gain_db": audio_gain_db}
        recipe["derivative_id"] = derive.compute_derivative_id(recipe)
        return recipe

    @classmethod
    def _recipe_path(cls, name, recipe):
        path = os.path.join(cls.tmp, name + ".json")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(recipe, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        return path

    @classmethod
    def run_recipe(cls, name, recipe, out_dir, extra=(), transcript=True, source=None):
        args = ["--recipe", cls._recipe_path(name, recipe),
                "--source", source or cls.source,
                "--out-dir", out_dir, "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE,
                "--rendered-by", "derive-test"]
        if transcript and recipe.get("captions") is not None:
            args += ["--transcript", cls.transcript]
        return run_cli(args + list(extra))

    @classmethod
    def make(cls, name, recipe, out_dir, extra=(), transcript=True, source=None):
        proc = cls.run_recipe(name, recipe, out_dir, extra=extra,
                              transcript=transcript, source=source)
        if proc.returncode != 0:
            raise AssertionError("derive failed for %s:\nstdout: %s\nstderr: %s"
                                 % (name, proc.stdout[-2000:], proc.stderr[-2000:]))
        return proc

    @classmethod
    def verify_empty(cls):
        out = os.path.join(cls.tmp, "out-verify-empty")
        return run_cli(["--recipe", cls._recipe_path("verify-empty", cls.burn_recipe),
                        "--source", cls.source, "--transcript", cls.transcript,
                        "--out-dir", out, "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE,
                        "--verify-only"])

    def result(self, out_dir):
        with open(os.path.join(out_dir, "result.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def failed_checks(self, doc):
        return sorted(key for key, value in doc["verification"]["checks"].items() if not value)

    def _refuse(self, label, recipe, needle, *, transcript=True, source=None):
        out = os.path.join(self.tmp, "refuse-" + label)
        proc = self.run_recipe("refuse-" + label, recipe, out, transcript=transcript, source=source)
        self.assertNotEqual(proc.returncode, 0, "expected refusal: %s" % proc.stdout)
        self.assertIn(needle, (proc.stderr + proc.stdout).lower(),
                      "stderr was: %s" % proc.stderr)
        self.assertFalse(os.path.exists(os.path.join(out, "result.json")),
                         "refusal must not write result.json")
        self.assertFalse(os.path.exists(os.path.join(out, "video.mp4")))
        return proc

    # ---- rendered fixtures -------------------------------------------------

    def test_01_off_render_ready_and_result_schema(self):
        self.assertEqual(self.proc_off.returncode, 0, self.proc_off.stderr)
        doc = self.result(self.off_out)
        self.assertEqual(doc["schema"], RESULT_SCHEMA)
        self.assertEqual(doc["status"], "ready")
        self.assertEqual(doc["set_id"], self.set_id)
        self.assertEqual(doc["treatment_id"], self.treatment_id)
        self.assertEqual(doc["derivative_id"], self.off_recipe["derivative_id"])
        self.assertEqual(doc["rendered_by"], "derive-test")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertEqual(doc["verification"]["tool"], TOOL)
        self.assertEqual(doc["verification"]["ffmpeg"], derive._ffmpeg_version(FFMPEG))
        self.assertEqual(set(doc["outputs"]), {"video"})
        video = doc["outputs"]["video"]
        prefix = "derived/sets/%s/%s/derivatives/%s/" % (
            self.set_id, self.treatment_id, self.off_recipe["derivative_id"])
        self.assertEqual(video["key"], prefix + "video.mp4")
        path = os.path.join(self.off_out, "video.mp4")
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(video["sha256"], sha256(path))
        self.assertEqual(video["size_bytes"], os.path.getsize(path))
        self.assertAlmostEqual(video["duration_s"], 4.0, delta=0.10)
        self.assertEqual((video["width"], video["height"]), (540, 960))
        self.assertEqual(video["fps"], 30)
        self.assertLessEqual(abs(video["frame_count"] - 120), 2)
        self.assertEqual(doc["render"]["tool"], TOOL)
        self.assertIsInstance(doc["render"]["command"], list)
        self.assertIn("-filter_complex", doc["render"]["command"])
        self.assertIn("trim=start=1:end=3", " ".join(doc["render"]["command"]))
        self.assertIn("atrim=start=1:end=3", " ".join(doc["render"]["command"]))
        self.assertNotIn("lut3d", " ".join(doc["render"]["command"]))
        self.assertEqual(doc["render"]["inputs"]["source"]["sha256"], self.source_sha)
        self.assertEqual(doc["render"]["inputs"]["source"]["size_bytes"], self.source_size)
        self.assertNotIn("transcript", doc["render"]["inputs"])
        self.assertTrue(os.path.isfile(os.path.join(self.off_out, "command.txt")))
        self.assertTrue(os.path.isfile(os.path.join(self.off_out, "logs", "ffmpeg.log")))
        self.assertGreater(os.path.getsize(os.path.join(self.off_out, "logs", "ffmpeg.log")), 0)
        self.assertFalse(os.path.exists(os.path.join(self.off_out, "captions.es.srt")))
        self.assertFalse(os.path.exists(os.path.join(self.off_out, "captions.ass")))
        # Metadata title/comment and codec/colour tags are recorded and probed.
        probe = ffprobe_json(path)
        tags = {key.lower(): value for key, value in (probe["format"].get("tags") or {}).items()}
        self.assertEqual(tags.get("title"), self.off_recipe["title"])
        self.assertIn(self.off_recipe["derivative_id"], tags.get("comment", ""))
        vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
        self.assertEqual(vstream["codec_name"], "h264")
        self.assertEqual(vstream["profile"], "High")
        self.assertEqual(vstream["pix_fmt"], "yuv420p")
        self.assertEqual(vstream["color_range"], "tv")
        self.assertEqual(vstream["color_space"], "bt709")
        self.assertEqual(vstream["color_primaries"], "bt709")
        self.assertEqual(vstream["color_transfer"], "bt709")
        self.assertEqual(vstream["avg_frame_rate"], "30/1")
        self.assertEqual(vstream["r_frame_rate"], "30/1")
        self.assertEqual(astream["codec_name"], "aac")
        self.assertEqual(astream["sample_rate"], "48000")
        self.assertEqual(astream["channels"], 2)
        # faststart: moov before mdat at the front of the file
        with open(path, "rb") as fh:
            head = fh.read(65536)
        self.assertGreaterEqual(head.find(b"moov"), 0)
        self.assertGreaterEqual(head.find(b"mdat"), 0)
        self.assertLess(head.find(b"moov"), head.find(b"mdat"))

    def test_02_cut_start_duration_video_and_audio(self):
        path = os.path.join(self.off_out, "video.mp4")
        # Range 1 (1-3 s) is source red; range 2 (8-10 s) is source blue.
        red = extract_rgb(path, 0.5, 540, 960)
        blue = extract_rgb(path, 2.5, 540, 960)
        r = center_pixel(red, 540, 960)
        b = center_pixel(blue, 540, 960)
        self.assertGreater(r[0], 150, "expected red at 0.5 s, got %r" % (r,))
        self.assertLess(max(r[1], r[2]), 110, "expected red at 0.5 s, got %r" % (r,))
        self.assertGreater(b[2], 150, "expected blue at 2.5 s, got %r" % (b,))
        self.assertLess(max(b[0], b[1]), 110, "expected blue at 2.5 s, got %r" % (b,))
        # The 4.5 s source clap is in a cut-out range and must not appear.
        pcm = decode_pcm_8k(path)
        self.assertGreater(len(pcm), 4 * 8000 - 400)
        for expected in (0.5, 3.3):       # 1.5 - 1.0 ; 2.0 + (9.3 - 8.0)
            at, amplitude = peak_time(pcm, expected - 0.2, expected + 0.2)
            self.assertIsNotNone(at)
            self.assertAlmostEqual(at, expected, delta=0.06)
            self.assertGreater(abs(amplitude), 3000)
        # Between the two claps the output is quiet: the cut-out 4.5 s clap
        # must not appear (it would have landed around 3.5 s in an audio-only cut).
        _, excluded = peak_time(pcm, 0.8, 2.9)
        self.assertLess(abs(excluded), 1500, "cut-out audio leaked into the output")
        self.assertLess(abs(pcm[0]), 2000, "audio must not start before range 1's audio")
        probe = ffprobe_json(path)
        self.assertAlmostEqual(media_duration(probe), 4.0, delta=0.10)
        vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        self.assertLessEqual(abs(int(vstream["nb_frames"]) - 120), 2)

    def test_03_burned_captions_are_visible_and_gap_is_unchanged(self):
        burn_path = os.path.join(self.burn_out, "video.mp4")
        off_path = os.path.join(self.off_out, "video.mp4")
        doc = self.result(self.burn_out)
        self.assertEqual(doc["status"], "ready")
        self.assertEqual(self.failed_checks(doc), [])
        self.assertEqual(set(doc["outputs"]), {"video", "captions"})
        self.assertNotEqual(sha256(burn_path), sha256(off_path))
        # 0.8 s is inside the first cue (0.2-1.55 s); 2.0 s is in the gap.
        burn_cue = extract_rgb(burn_path, 0.8, 540, 960)
        off_cue = extract_rgb(off_path, 0.8, 540, 960)
        changed, fraction = frame_diff(burn_cue, off_cue)
        self.assertGreater(changed, 500, "burned cue changed only %d pixels" % changed)
        self.assertGreater(fraction, 0.002)
        burn_gap = extract_rgb(burn_path, 2.0, 540, 960)
        off_gap = extract_rgb(off_path, 2.0, 540, 960)
        gap_changed, gap_fraction = frame_diff(burn_gap, off_gap)
        self.assertLess(gap_changed, 300,
                        "non-caption region changed in %d pixels" % gap_changed)
        self.assertLess(gap_fraction, 0.0006)
        # A later frame inside the second cue is burned too.
        burn_cue2 = extract_rgb(burn_path, 3.0, 540, 960)
        off_cue2 = extract_rgb(off_path, 3.0, 540, 960)
        changed2, _ = frame_diff(burn_cue2, off_cue2)
        self.assertGreater(changed2, 500)
        # Burned captions were applied from captions.ass in the out dir.
        self.assertTrue(os.path.isfile(os.path.join(self.burn_out, "captions.ass")))
        command = " ".join(doc["render"]["command"])
        self.assertIn("ass=captions.ass", command)
        self.assertIn("ass=captions.ass:fontsdir=fonts", command)
        self.assertTrue(os.path.isfile(
            os.path.join(self.burn_out, "fonts", "Roboto-Medium.ttf")))
        # The burned output additionally carries the two sidecars.
        caps = doc["outputs"]["captions"]
        self.assertEqual(caps["language"], "es")
        self.assertEqual(set(caps), {"language", "cue_count", "srt", "vtt"})

    def test_04_captions_entry_hashes_and_cue_bounds(self):
        doc = self.result(self.burn_out)
        caps = doc["outputs"]["captions"]
        prefix = "derived/sets/%s/%s/derivatives/%s/" % (
            self.set_id, self.treatment_id, self.burn_recipe["derivative_id"])
        for kind in ("srt", "vtt"):
            entry = caps[kind]
            path = os.path.join(self.burn_out, "captions.es." + kind)
            self.assertTrue(os.path.isfile(path))
            self.assertEqual(entry["key"], prefix + "captions.es." + kind)
            self.assertEqual(entry["sha256"], sha256(path))
            self.assertEqual(entry["size_bytes"], os.path.getsize(path))
        self.assertEqual(caps["cue_count"], 2)
        self.assertEqual(doc["verification"]["cue_count"], 2)
        for check in ("cue_count", "cue_bounds", "captions_srt_cue_count",
                      "captions_vtt_cue_count", "captions_srt_bounds",
                      "captions_vtt_bounds", "captions_srt_times",
                      "captions_vtt_times", "captions_srt_content",
                      "captions_vtt_content", "captions_srt_exists",
                      "captions_vtt_exists", "output_hashes",
                      "source_sha256", "transcript_sha256", "derivative_id",
                      "video_duration", "video_frame_count", "video_dimensions",
                      "video_fps", "video_color_bt709_tv", "audio_aac_48k_stereo",
                      "video_codec_h264", "video_profile_high"):
            self.assertIn(check, doc["verification"]["checks"])
            self.assertTrue(doc["verification"]["checks"][check], check)
        srt_times = count_timing_lines(os.path.join(self.burn_out, "captions.es.srt"))
        vtt_times = count_timing_lines(os.path.join(self.burn_out, "captions.es.vtt"))
        self.assertEqual(len(srt_times), 2)
        self.assertEqual(srt_times, vtt_times)
        # transcript + 0.5 s offset, remapped onto the 2 s ranges:
        # seg1 1.2-2.55 -> 0.2-1.55 ; seg2 8.4-9.58 -> 2.4-3.58.
        self.assertAlmostEqual(srt_times[0][0], 0.2, delta=0.002)
        self.assertAlmostEqual(srt_times[0][1], 1.55, delta=0.002)
        self.assertAlmostEqual(srt_times[1][0], 2.4, delta=0.002)
        self.assertAlmostEqual(srt_times[1][1], 3.58, delta=0.002)
        with open(os.path.join(self.burn_out, "captions.es.srt"), "r", encoding="utf-8") as fh:
            srt_text = fh.read()
        self.assertIn("Hola desde la primera parte", srt_text.replace("\n", " "))
        self.assertIn("Esta es la segunda frase", srt_text.replace("\n", " "))

    def test_05_sidecar_only_has_no_video_and_keeps_full_master(self):
        self.assertEqual(self.proc_side.returncode, 0, self.proc_side.stderr)
        doc = self.result(self.side_out)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertEqual(set(doc["outputs"]), {"captions"})
        self.assertNotIn("video", doc["outputs"])
        self.assertFalse(os.path.exists(os.path.join(self.side_out, "video.mp4")))
        self.assertFalse(os.path.exists(os.path.join(self.side_out, "video.partial.mp4")))
        caps = doc["outputs"]["captions"]
        self.assertEqual(caps["language"], "es")
        self.assertEqual(caps["cue_count"], 2)
        prefix = "derived/sets/%s/%s/derivatives/%s/" % (
            self.set_id, self.treatment_id, self.side_recipe["derivative_id"])
        for kind in ("srt", "vtt"):
            path = os.path.join(self.side_out, "captions.es." + kind)
            self.assertTrue(os.path.isfile(path))
            self.assertEqual(caps[kind]["key"], prefix + "captions.es." + kind)
            self.assertEqual(caps[kind]["sha256"], sha256(path))
            self.assertEqual(caps[kind]["size_bytes"], os.path.getsize(path))
        times = count_timing_lines(os.path.join(self.side_out, "captions.es.srt"))
        self.assertEqual(len(times), 2)
        # Full master range: no remap, only the +0.5 s sync offset.
        self.assertAlmostEqual(times[0][0], 1.2, delta=0.002)
        self.assertAlmostEqual(times[0][1], 2.55, delta=0.002)
        self.assertAlmostEqual(times[1][0], 8.4, delta=0.002)
        self.assertAlmostEqual(times[1][1], 9.58, delta=0.002)
        self.assertEqual(doc["render"]["command"], [])
        with open(os.path.join(self.side_out, "command.txt"), encoding="utf-8") as fh:
            self.assertIn("render_video is false", fh.read())
        with open(os.path.join(self.side_out, "logs", "ffmpeg.log"), encoding="utf-8") as fh:
            self.assertIn("no ffmpeg encode", fh.read())
        # Sidecars are exactly what the builder's formatters produce.
        cues = subtitles.build_cues(
            subtitles.load_transcript(self.transcript), offset_s=self.offset_s,
            ranges=[dict(r) for r in self.side_recipe["edit"]["ranges"]],
            duration_s=self.source_duration, style=self.style)
        self.assertEqual(len(cues), 2)
        with open(os.path.join(self.side_out, "captions.es.srt"), "r", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), subtitles.format_srt(cues, style=self.style))

    def test_06_burn_only_output_has_video_but_no_caption_output(self):
        self.assertEqual(self.proc_burn_only.returncode, 0, self.proc_burn_only.stderr)
        doc = self.result(self.burn_only_out)
        self.assertEqual(doc["status"], "ready")
        self.assertEqual(self.failed_checks(doc), [])
        self.assertEqual(set(doc["outputs"]), {"video"})
        self.assertNotIn("captions", doc["outputs"])
        self.assertFalse(os.path.exists(os.path.join(self.burn_only_out, "captions.es.srt")))
        self.assertFalse(os.path.exists(os.path.join(self.burn_only_out, "captions.es.vtt")))
        self.assertTrue(os.path.isfile(os.path.join(self.burn_only_out, "captions.ass")))
        self.assertIn("ass=captions.ass", " ".join(doc["render"]["command"]))
        self.assertEqual(doc["verification"]["cue_count"], 2)
        burn_frame = extract_rgb(os.path.join(self.burn_only_out, "video.mp4"), 0.8, 540, 960)
        off_frame = extract_rgb(os.path.join(self.off_out, "video.mp4"), 0.8, 540, 960)
        changed, _ = frame_diff(burn_frame, off_frame)
        self.assertGreater(changed, 500)

    def test_07_idempotent_rerun_keeps_outputs(self):
        names = ("video.mp4", "captions.es.srt", "captions.es.vtt", "result.json")
        before = {name: sha256(os.path.join(self.burn_out, name)) for name in names}
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, self.burn_out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("already rendered", proc.stdout)
        self.assertNotIn("rendering derivative", proc.stdout)
        for name, digest in before.items():
            self.assertEqual(sha256(os.path.join(self.burn_out, name)), digest, name)
        self.assertEqual(self.result(self.burn_out)["status"], "ready")

    def test_08_force_rerenders_the_same_derivative(self):
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, self.burn_out,
                               extra=["--force"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("rendering derivative", proc.stdout)
        self.assertNotIn("already rendered", proc.stdout)
        doc = self.result(self.burn_out)
        self.assertEqual(doc["status"], "ready")
        self.assertEqual(doc["derivative_id"], self.burn_recipe["derivative_id"])
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertEqual(doc["outputs"]["video"]["sha256"],
                         sha256(os.path.join(self.burn_out, "video.mp4")))
        self.assertEqual(doc["outputs"]["captions"]["srt"]["sha256"],
                         sha256(os.path.join(self.burn_out, "captions.es.srt")))

    def test_09_verify_only_rechecks_and_rewrites_result(self):
        before = self.result(self.burn_out)
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, self.burn_out,
                               extra=["--verify-only"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("verified existing outputs", proc.stdout)
        doc = self.result(self.burn_out)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertTrue(doc["verification"]["checks"]["recorded_outputs_intact"])
        self.assertEqual(doc["outputs"], before["outputs"])
        self.assertEqual(doc["render"]["command"], before["render"]["command"])
        self.assertTrue(doc["render"]["reused_existing_outputs"])

    def test_10_verify_only_fails_when_recorded_output_changed(self):
        copy_dir = os.path.join(self.tmp, "out-verify-tamper")
        shutil.copytree(self.burn_out, copy_dir)
        video = os.path.join(copy_dir, "video.mp4")
        with open(video, "ab") as fh:
            fh.write(b"\x00tamper")
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, copy_dir,
                               extra=["--verify-only"])
        self.assertEqual(proc.returncode, 1, proc.stdout)
        doc = self.result(copy_dir)
        self.assertEqual(doc["status"], "failed")
        self.assertFalse(doc["verification"]["all_ok"])
        self.assertIsNone(doc["outputs"])
        self.assertFalse(doc["verification"]["checks"]["recorded_outputs_intact"])
        self.assertTrue(doc["error"].startswith("verification failed"))
        self.assertTrue(os.path.isfile(video), "verify-only must not delete outputs")

    def test_11_verify_only_fails_on_missing_outputs(self):
        copy_dir = os.path.join(self.tmp, "out-verify-missing")
        shutil.copytree(self.burn_out, copy_dir)
        os.remove(os.path.join(copy_dir, "captions.es.srt"))
        os.remove(os.path.join(copy_dir, "video.mp4"))
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, copy_dir,
                               extra=["--verify-only"])
        self.assertEqual(proc.returncode, 1, proc.stdout)
        doc = self.result(copy_dir)
        self.assertEqual(doc["status"], "failed")
        self.assertIsNone(doc["outputs"])
        checks = doc["verification"]["checks"]
        self.assertFalse(checks["video_exists"])
        self.assertFalse(checks["captions_srt_exists"])
        self.assertFalse(checks["output_hashes"])

    def test_12_verify_only_on_empty_dir_writes_failed_result(self):
        self.assertEqual(self.proc_empty_verify.returncode, 1, self.proc_empty_verify.stdout)
        out = os.path.join(self.tmp, "out-verify-empty")
        doc = self.result(out)
        self.assertEqual(doc["schema"], RESULT_SCHEMA)
        self.assertEqual(doc["status"], "failed")
        self.assertIsNone(doc["outputs"])
        self.assertFalse(doc["verification"]["all_ok"])
        self.assertEqual(doc["derivative_id"], self.burn_recipe["derivative_id"])

    def test_13_dry_run_prints_command_and_writes_nothing(self):
        out = os.path.join(self.tmp, "out-dry-burn")
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, out, extra=["--dry-run"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("validated derivative", proc.stdout)
        self.assertIn("trim=start=1:end=3", proc.stdout)
        self.assertIn("atrim=start=1:end=3", proc.stdout)
        self.assertIn("trim=start=8:end=10", proc.stdout)
        self.assertIn("ass=captions.ass", proc.stdout)
        self.assertIn("-filter_complex", proc.stdout)
        self.assertIn("-metadata", proc.stdout)
        self.assertIn("title=Deriva de prueba — B04", proc.stdout)
        self.assertIn("2 cue(s)", proc.stdout)
        self.assertFalse(os.path.exists(out), "dry-run must not create the out dir")

    def test_14_dry_run_sidecar_only_prints_no_encode(self):
        out = os.path.join(self.tmp, "out-dry-side")
        proc = self.run_recipe("sidecar", self.side_recipe, out, extra=["--dry-run"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("render_video is false", proc.stdout)
        self.assertIn("captions.es.srt", proc.stdout)
        self.assertFalse(os.path.exists(out), "dry-run must not create the out dir")

    def test_15_wrong_source_hash_and_size_and_duration_are_refused(self):
        recipe = json.loads(json.dumps(self.off_recipe))
        recipe["source"]["sha256"] = "0" * 64
        reseal(recipe)
        self._refuse("bad-source-sha", recipe, "source sha-256")

        # A same-size source with one flipped byte is refused on the hash.
        bad_source = os.path.join(self.tmp, "flipped.mp4")
        shutil.copyfile(self.source, bad_source)
        with open(bad_source, "r+b") as fh:
            fh.seek(self.source_size // 2)
            original = fh.read(1)
            fh.seek(self.source_size // 2)
            fh.write(bytes([original[0] ^ 0xFF]))
        self.assertEqual(os.path.getsize(bad_source), self.source_size)
        self._refuse("flipped-source", self.off_recipe, "source sha-256", source=bad_source)

        recipe = json.loads(json.dumps(self.off_recipe))
        recipe["source"]["size_bytes"] += 1
        reseal(recipe)
        self._refuse("bad-source-size", recipe, "source size")

        recipe = json.loads(json.dumps(self.off_recipe))
        recipe["source"]["duration_s"] = round(self.source_duration + 2.0, 3)
        reseal(recipe)
        self._refuse("bad-source-duration", recipe, "source duration")

    def test_16_wrong_transcript_hash_is_refused(self):
        recipe = json.loads(json.dumps(self.burn_recipe))
        recipe["captions"]["source"]["sha256"] = "0" * 64
        reseal(recipe)
        self._refuse("bad-transcript-sha", recipe, "transcript sha-256")

        bad_transcript = os.path.join(self.tmp, "flipped-transcript.json")
        with open(self.transcript, "rb") as fh:
            data = bytearray(fh.read())
        data[-1] = data[-1] ^ 0x01
        with open(bad_transcript, "wb") as fh:
            fh.write(data)
        self.assertNotEqual(sha256(bad_transcript), self.transcript_sha)
        proc = run_cli(["--recipe", self._recipe_path("bad-transcript-file", self.burn_recipe),
                        "--source", self.source, "--transcript", bad_transcript,
                        "--out-dir", os.path.join(self.tmp, "refuse-bad-transcript-file"),
                        "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("transcript sha-256", proc.stderr.lower())
        self.assertFalse(os.path.exists(os.path.join(
            self.tmp, "refuse-bad-transcript-file", "result.json")))

    def test_17_bad_ranges_and_bad_id_are_refused_by_cli(self):
        for label, ranges, needle in (
                ("overlap", [{"in_s": 1.0, "out_s": 3.0}, {"in_s": 2.5, "out_s": 4.0}], "overlaps"),
                ("out-of-order", [{"in_s": 8.0, "out_s": 9.0}, {"in_s": 1.0, "out_s": 2.0}], "overlaps"),
                ("negative", [{"in_s": -1.0, "out_s": 2.0}], "must be >= 0"),
                ("empty-range", [{"in_s": 2.0, "out_s": 2.0}], "greater than in_s"),
                ("beyond-source", [{"in_s": 1.0, "out_s": 99.0}], "exceeds source.duration_s"),
                ("no-ranges", [], "non-empty")):
            recipe = json.loads(json.dumps(self.off_recipe))
            recipe["edit"]["ranges"] = ranges
            reseal(recipe)
            self._refuse("bad-range-" + label, recipe, needle, transcript=False)

        recipe = json.loads(json.dumps(self.off_recipe))
        recipe["encode"]["crf"] += 1     # determinant changed, id not recomputed
        self._refuse("bad-id", recipe, "does not match the recipe determinant",
                     transcript=False)

    def test_18_missing_transcript_and_invalid_caption_modes_are_refused(self):
        out = os.path.join(self.tmp, "refuse-missing-transcript")
        proc = run_cli(["--recipe", self._recipe_path("missing-transcript", self.burn_recipe),
                        "--source", self.source, "--out-dir", out,
                        "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--transcript", proc.stderr.lower())
        self.assertFalse(os.path.exists(os.path.join(out, "result.json")))

        recipe = json.loads(json.dumps(self.side_recipe))
        recipe["edit"]["ranges"] = [{"in_s": 1.0, "out_s": 3.0}]
        recipe["encode"] = dict(self.encode)       # invalid with render_video false
        reseal(recipe)
        self._refuse("sidecar-with-encode", recipe, "must be null when render_video is false")

        recipe = json.loads(json.dumps(self.burn_recipe))
        recipe["render_video"] = False
        recipe["encode"] = None
        recipe["edit"]["ranges"] = [{"in_s": 1.0, "out_s": 3.0}]
        reseal(recipe)
        self._refuse("sidecar-mode-burn", recipe, "only allows captions.mode 'sidecar'")

        recipe = json.loads(json.dumps(self.off_recipe))
        recipe["render_video"] = False
        recipe["encode"] = None
        reseal(recipe)
        self._refuse("no-captions-no-video", recipe, "requires captions.mode 'sidecar'")

        recipe = json.loads(json.dumps(self.off_recipe))
        recipe["encode"] = None
        reseal(recipe)
        self._refuse("video-without-encode", recipe, "must be an object when render_video is true")

    def test_19_out_dir_for_another_derivative_is_refused(self):
        copy_dir = os.path.join(self.tmp, "out-wrong-derivative")
        shutil.copytree(self.off_out, copy_dir)
        before = sha256(os.path.join(copy_dir, "result.json"))
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, copy_dir,
                               extra=["--force"])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("already holds a result", proc.stderr.lower())
        self.assertEqual(sha256(os.path.join(copy_dir, "result.json")), before)
        self.assertEqual(sha256(os.path.join(copy_dir, "video.mp4")),
                         sha256(os.path.join(self.off_out, "video.mp4")))

    def test_20_tampered_outputs_block_idempotent_rerun(self):
        copy_dir = os.path.join(self.tmp, "out-stale-ready")
        shutil.copytree(self.burn_out, copy_dir)
        with open(os.path.join(copy_dir, "captions.es.vtt"), "ab") as fh:
            fh.write(b"tamper")
        proc = self.run_recipe("burn+sidecar", self.burn_recipe, copy_dir)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing or changed", proc.stderr.lower())
        self.assertIn("--force", proc.stderr)
        doc = self.result(copy_dir)
        self.assertEqual(doc["status"], "ready")   # old result left untouched

    def test_21_ffmpeg_failure_writes_a_failed_result(self):
        out = os.path.join(self.tmp, "out-ffmpeg-fail")
        proc = run_cli(["--recipe", self._recipe_path("ffmpeg-fail", self.off_recipe),
                        "--source", self.source, "--out-dir", out,
                        "--ffmpeg", sys.executable, "--ffprobe", FFPROBE,
                        "--rendered-by", "derive-test"])
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn("ffmpeg encode failed", proc.stderr)
        doc = self.result(out)
        self.assertEqual(doc["schema"], RESULT_SCHEMA)
        self.assertEqual(doc["status"], "failed")
        self.assertIsNone(doc["outputs"])
        self.assertFalse(doc["verification"]["all_ok"])
        self.assertFalse(doc["verification"]["checks"]["ffmpeg_encode"])
        self.assertFalse(os.path.exists(os.path.join(out, "video.mp4")))
        self.assertFalse(os.path.exists(os.path.join(out, "video.partial.mp4")))
        self.assertEqual(doc["render"]["command"][0], sys.executable)
        self.assertTrue(os.path.isfile(os.path.join(out, "command.txt")))
        self.assertTrue(os.path.isfile(os.path.join(out, "logs", "ffmpeg.log")))

    def test_22_verify_only_sidecar_only(self):
        before = self.result(self.side_out)
        proc = self.run_recipe("sidecar", self.side_recipe, self.side_out,
                               extra=["--verify-only"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = self.result(self.side_out)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertTrue(doc["verification"]["checks"]["recorded_outputs_intact"])
        self.assertEqual(doc["outputs"], before["outputs"])
        self.assertFalse(os.path.exists(os.path.join(self.side_out, "video.mp4")))

    def test_23_unaligned_ranges_stay_within_frame_tolerance(self):
        recipe = self.make_recipe("off", render_video=True,
                                  ranges=[{"in_s": 0.71, "out_s": 1.9},
                                          {"in_s": 5.2, "out_s": 6.4}])
        recipe["encode"] = encode_profile(270, 480, crf=35)
        reseal(recipe)
        out = os.path.join(self.tmp, "out-unaligned")
        proc = self.run_recipe("unaligned", recipe, out)
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        doc = self.result(out)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        video = doc["outputs"]["video"]
        expected = int(round(2.39 * 30))
        self.assertAlmostEqual(video["duration_s"], 2.39, delta=0.10)
        self.assertLessEqual(abs(video["frame_count"] - expected), 2)
        self.assertEqual(doc["verification"]["frame_tolerance"], 2)
        # 0.71-1.9 of the red block, then 5.2-6.4 of the lime block.
        red = center_pixel(extract_rgb(os.path.join(out, "video.mp4"), 0.4, 270, 480), 270, 480)
        lime = center_pixel(extract_rgb(os.path.join(out, "video.mp4"), 1.9, 270, 480), 270, 480)
        self.assertGreater(red[0], 140)
        self.assertLess(max(red[1], red[2]), 110)
        self.assertGreater(lime[1], 140)
        self.assertLess(max(lime[0], lime[2]), 110)

    def test_24_progressive_karaoke_frames_and_plain_sidecars(self):
        self.assertEqual(self.proc_karaoke.returncode, 0,
                         self.proc_karaoke.stdout + "\n" + self.proc_karaoke.stderr)
        doc = self.result(self.karaoke_out)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertTrue(doc["verification"]["checks"]["cue_words"])
        self.assertEqual(doc["verification"]["cue_count"], 2)
        self.assertEqual(doc["derivative_id"], self.karaoke_recipe["derivative_id"])
        self.assertEqual(doc["outputs"]["captions"]["srt"]["key"],
                         "derived/sets/%s/%s/derivatives/%s/captions.es.srt"
                         % (self.set_id, self.treatment_id,
                            self.karaoke_recipe["derivative_id"]))

        with open(os.path.join(self.karaoke_out, "captions.ass"),
                  "r", encoding="utf-8") as ass_fh:
            ass = ass_fh.read()
        self.assertIn("{\\1c&H14FF39&}", ass)
        self.assertIn("{\\1c&HFFFFFF&}", ass)
        # The karaoke render carries the same plain sidecars as the same
        # recipe burned without highlight.
        for name in ("captions.es.srt", "captions.es.vtt"):
            with open(os.path.join(self.burn_out, name), "rb") as plain_fh, \
                    open(os.path.join(self.karaoke_out, name), "rb") as hi_fh:
                self.assertEqual(plain_fh.read(), hi_fh.read(), name)

        path = os.path.join(self.karaoke_out, "video.mp4")

        def caption_colours(at_s):
            raw = extract_rgb(path, at_s, 540, 960)
            green = white = purple = 0
            for index in range(0, len(raw), 3):
                red, gre, blue = raw[index], raw[index + 1], raw[index + 2]
                if red < 120 and gre > 150 and blue < 120:
                    green += 1
                elif red > 180 and gre > 180 and blue > 180:
                    white += 1
                elif red > 90 and blue > 140 and gre < 160:
                    purple += 1
            return green, white, purple

        # Cue 1 words (output timeline): Hola .20, desde .44, la .72,
        # primera .84, parte 1.22.  Cue 2: Esta 2.40, es 2.64, la 2.80,
        # segunda 2.92, frase 3.30.  Frames are sampled just before and just
        # after several boundaries; the red/blue source blocks never match
        # the green fill classifier.
        early = caption_colours(0.27)       # Hola only
        after_desde = caption_colours(0.50)  # Hola + desde
        after_la = caption_colours(0.75)     # Hola + desde + la
        all_cue1 = caption_colours(1.30)     # all five words green
        cue2_early = caption_colours(2.47)   # Esta only; cue resets to white
        cue2_after_es = caption_colours(2.70)  # Esta + es green
        all_cue2 = caption_colours(3.40)     # all five words green
        for label, (green, white, purple) in (
                ("early", early), ("after_desde", after_desde),
                ("after_la", after_la), ("all_cue1", all_cue1),
                ("cue2_early", cue2_early), ("cue2_after_es", cue2_after_es),
                ("all_cue2", all_cue2)):
            self.assertGreater(green, 80, "%s: no green fill (%r)" % (label, (green, white, purple)))
            self.assertGreater(purple, 80, "%s: no purple contour (%r)" % (label, (green, white, purple)))
        self.assertLess(early[0], after_desde[0], "green did not grow at desde")
        self.assertLess(after_desde[0], after_la[0], "green did not grow at la")
        self.assertLess(after_la[0], all_cue1[0], "green did not grow at parte")
        self.assertGreater(early[1], after_desde[1], "unspoken white did not shrink at desde")
        self.assertGreater(after_desde[1], after_la[1], "unspoken white did not shrink at la")
        self.assertGreater(after_la[1], all_cue1[1], "unspoken white did not shrink at parte")
        self.assertLess(all_cue1[1], 120, "all-spoken cue should have almost no white fill")
        self.assertLess(cue2_early[0], all_cue1[0], "cue 2 did not reset to mostly white")
        self.assertGreater(cue2_early[1], 200, "cue 2 needs unspoken white words at 2.47 s")
        self.assertLess(cue2_early[0], cue2_after_es[0], "green did not grow at es")
        self.assertGreater(cue2_early[1], cue2_after_es[1], "white did not shrink at es")
        self.assertLess(cue2_after_es[0], all_cue2[0], "green did not grow through cue 2")
        self.assertGreater(cue2_after_es[1], all_cue2[1], "white did not shrink through cue 2")
        self.assertLess(all_cue2[1], 120, "all-spoken cue 2 should have almost no white fill")

    def audio_volumes(self, path):
        proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-nostats", "-i", path, "-vn",
             "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", proc.stderr)
        peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", proc.stderr)
        self.assertIsNotNone(mean, proc.stderr[-1000:])
        self.assertIsNotNone(peak, proc.stderr[-1000:])
        return float(mean.group(1)), float(peak.group(1))

    def test_25_audio_gain_is_applied_measured_and_checked(self):
        self.assertEqual(self.proc_audio.returncode, 0,
                         self.proc_audio.stdout + "\n" + self.proc_audio.stderr)
        doc = self.result(self.audio_out)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])
        self.assertEqual(self.failed_checks(doc), [])
        self.assertEqual(doc["verification"]["audio"]["gain_db"], -6.0)
        self.assertTrue(doc["verification"]["checks"]["audio_gain_measured"])
        self.assertTrue(doc["verification"]["checks"]["audio_no_clipping"])
        peak = doc["verification"]["audio"]["output_true_peak_dbfs"]
        self.assertLess(peak, 0.0)
        self.assertGreater(peak, -24.0)
        self.assertIn("volume=-6dB", " ".join(doc["render"]["command"]))
        off_mean, off_peak = self.audio_volumes(
            os.path.join(self.off_out, "video.mp4"))
        gain_mean, gain_peak = self.audio_volumes(
            os.path.join(self.audio_out, "video.mp4"))
        self.assertAlmostEqual(gain_mean - off_mean, -6.0, delta=0.6,
                               msg="mean dB changed by %.2f (off %.2f -> %.2f)"
                                   % (gain_mean - off_mean, off_mean, gain_mean))
        self.assertAlmostEqual(gain_peak - off_peak, -6.0, delta=0.6)
        self.assertLess(gain_peak, 0.0, "gained audio must not clip")
        # Recipes without audio keep the old verification shape and filter.
        off_doc = self.result(self.off_out)
        self.assertNotIn("gain_db", off_doc["verification"]["audio"])
        self.assertNotIn("audio_gain_measured", off_doc["verification"]["checks"])
        self.assertNotIn("volume=", " ".join(off_doc["render"]["command"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
