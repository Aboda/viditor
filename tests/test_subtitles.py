#!/usr/bin/env python3
"""Tests for viditor/subtitles.py.

Run from projects/viditor:

    C:\\Python311\\python.exe -m unittest tests.test_subtitles -v

Everything is synthetic except RealTranscriptTests, which loads the local B04
voice transcript when that temp fixture happens to be present and skips itself
otherwise.
"""

from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import subtitles as st  # noqa: E402

REAL_TRANSCRIPT = r"C:\Users\above\AppData\Local\Temp\ao-check\voice-transcript.json"


# --------------------------------------------------------------------------
# builders and parsers shared by the tests


def seg(start, end, text, items=None):
    """A transcript segment; items is [(word, start, end), ...]."""
    doc = {"start": start, "end": end, "text": text}
    if items is not None:
        doc["words"] = [{"word": word, "start": w_start, "end": w_end}
                        for word, w_start, w_end in items]
    return doc


def make_transcript(*segments):
    return {"schema": "coreback.transcript/v1", "language": "es",
            "duration_s": 1000.0, "segments": list(segments)}


def text_words(cues):
    return " ".join(cue["text"] for cue in cues).split()


def read_text(path):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def parse_srt(text):
    """Parse the SRT output of format_srt into {index,start,end,text} blocks."""
    stripped = text.strip("\n")
    if not stripped:
        return []
    blocks = []
    for raw in stripped.split("\n\n"):
        lines = raw.split("\n")
        left, right = lines[1].split(" --> ")
        blocks.append({"index": int(lines[0]), "start": left, "end": right,
                       "text": "\n".join(lines[2:])})
    return blocks


def parse_vtt(text):
    """Parse the VTT output of format_vtt (the first block is WEBVTT)."""
    stripped = text.strip("\n")
    if not stripped:
        return []
    blocks = stripped.split("\n\n")
    assert blocks[0] == "WEBVTT", blocks[0]
    cues = []
    for raw in blocks[1:]:
        lines = raw.split("\n")
        left, right = lines[0].split(" --> ")
        cues.append({"start": left, "end": right, "text": "\n".join(lines[1:])})
    return cues


def ass_dialogues(text):
    """Dialogue rows: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text."""
    rows = []
    for line in text.splitlines():
        if line.startswith("Dialogue: "):
            rows.append(line[len("Dialogue: "):].split(",", 9))
    return rows


def ass_word_states(payload):
    """Decode our karaoke override tags into [(word, 'RRGGBB'), ...] + plain text.

    The formatter emits only ``{\\1c&HBBGGRR&}`` tags at word/chunk
    boundaries.  For these tests the plain text is the payload without tags,
    with ``\\N`` treated as whitespace.
    """
    tag = re.compile(r"\{\\1c&H([0-9A-F]{6})&\}")
    states = []
    current = ""
    colour = None
    pos = 0

    def flush():
        nonlocal current
        for word in current.split():
            states.append((word, colour))
        current = ""

    for match in tag.finditer(payload):
        current += payload[pos:match.start()].replace("\\N", " ")
        flush()
        colour = match.group(1)
        pos = match.end()
    current += payload[pos:].replace("\\N", " ")
    flush()
    plain = tag.sub("", payload).replace("\\N", " ")
    return states, plain


def ass_marker_states(payload):
    """Decode a marker layer into [(word, is_highlighted), ...].

    The background layer uses \\3a alpha switches: H00 means the word has an
    opaque green outline (highlighter visible), HFF means fully transparent.
    """
    tag = re.compile(r"\{[^}]*\}")
    states = []
    opaque = False
    pos = 0
    for match in tag.finditer(payload):
        chunk = payload[pos:match.start()].replace("\\N", " ")
        for word in chunk.split():
            states.append((word, opaque))
        block = match.group(0)
        if "\\3a&H00&" in block:
            opaque = True
        if "\\3a&HFF&" in block:
            opaque = False
        pos = match.end()
    for word in payload[pos:].replace("\\N", " ").split():
        states.append((word, opaque))
    return states


RECT_EVENT_RE = re.compile(
    r"^\{\\an7\\pos\(([-0-9.]+),([-0-9.]+)\)\\bord0\\shad0\\1a&H00&\\3a&HFF&"
    r"\\1c&H([0-9A-F]{6})&\\p1\}"
    r"m 0 0 l ([-0-9.]+) 0 l ([-0-9.]+) ([-0-9.]+) l 0 ([-0-9.]+)\{\\p0\}$")


def ass_rect_events(rows):
    """Decode marker_current layer-0 rows into rectangle dicts.

    Each row must be exactly one solid axis-aligned rectangle path at an
    ``\\an7\\pos`` origin, filled with the highlight colour and no border.
    """
    rects = []
    for row in rows:
        if row[0] != "0":
            continue
        match = RECT_EVENT_RE.match(row[9])
        assert match is not None, row[9]
        x, y, colour, width, width_again, height, height_again = match.groups()
        assert width == width_again and height == height_again, row[9]
        rects.append({"start": ass_cs(row[1]), "end": ass_cs(row[2]),
                      "x": float(x), "y": float(y), "width": float(width),
                      "height": float(height), "colour": colour,
                      "payload": row[9]})
    return rects


def srt_ms(stamp):
    hours, minutes, rest = stamp.split(":")
    seconds, millis = rest.split(",")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)


def vtt_ms(stamp):
    hours, minutes, rest = stamp.split(":")
    seconds, millis = rest.split(".")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)


def ass_cs(stamp):
    hours, minutes, rest = stamp.split(":")
    seconds, centis = rest.split(".")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 100 + int(centis)


class CaptionCase(unittest.TestCase):
    """Assertions for the caption invariants every build must satisfy."""

    def assertWellFormed(self, cues, duration, max_dur=5.0, max_chars=62):
        previous_end = None
        for cue in cues:
            self.assertEqual(set(cue), {"start", "end", "text"})
            self.assertIsInstance(cue["start"], float)
            self.assertIsInstance(cue["end"], float)
            self.assertIsInstance(cue["text"], str)
            self.assertGreater(cue["end"], cue["start"])
            self.assertGreaterEqual(cue["start"], 0.0)
            self.assertLessEqual(cue["end"], duration + 1e-9)
            self.assertEqual(cue["start"], round(cue["start"], 3))
            self.assertEqual(cue["end"], round(cue["end"], 3))
            self.assertEqual(cue["text"], " ".join(cue["text"].split()))
            self.assertTrue(cue["text"])
            self.assertNotIn("\n", cue["text"])
            if len(cue["text"].split()) > 1:
                self.assertLessEqual(len(cue["text"]), max_chars, cue["text"])
                self.assertLessEqual(round(cue["end"] - cue["start"], 3),
                                     max_dur + 1e-9, cue["text"])
            if previous_end is not None:
                self.assertGreaterEqual(cue["start"], previous_end - 1e-9, cues)
            previous_end = cue["end"]


# --------------------------------------------------------------------------
# style


class StyleTests(unittest.TestCase):
    def test_default_style_matches_contract(self):
        self.assertEqual(st.DEFAULT_STYLE, {
            "name": "shorts_portrait_v3",
            "font": "Roboto Medium",
            "font_size": 48,
            "bold": False,
            "primary_color": "#FFFFFF",
            "outline_color": "#D24DFF",
            "outline": 4,
            "shadow": 1,
            "margin_l": 70,
            "margin_r": 70,
            "margin_v": 560,
            "alignment": 2,
            "max_line_chars": 32,
            "max_lines": 2,
            "max_cue_chars": 62,
            "max_cue_duration_s": 5.0,
            "min_cue_duration_s": 0.8,
            "max_word_gap_s": 1.5,
        })

    def test_partial_override_keeps_defaults_and_does_not_mutate(self):
        override = {"max_cue_chars": 30, "bold": True}
        resolved = st.resolve_style(override)
        self.assertEqual(resolved["max_cue_chars"], 30)
        self.assertTrue(resolved["bold"])
        self.assertEqual(resolved["font"], "Roboto Medium")
        self.assertEqual(resolved["max_cue_duration_s"], 5.0)
        self.assertEqual(resolved["name"], "shorts_portrait_v3")
        self.assertTrue(set(st.DEFAULT_STYLE) <= set(resolved))
        self.assertEqual(override, {"max_cue_chars": 30, "bold": True})
        self.assertEqual(st.DEFAULT_STYLE["max_cue_chars"], 62)
        self.assertFalse(st.DEFAULT_STYLE["bold"])

    def test_invalid_style_values_fall_back(self):
        resolved = st.resolve_style({
            "font_size": 0,
            "max_line_chars": "oops",
            "max_lines": -1,
            "alignment": 99,
            "primary_color": "red",
            "bold": "yes",
            "max_cue_duration_s": 0,
            "min_cue_duration_s": -1,
            "max_word_gap_s": -2,
            "margin_v": "many",
        })
        for key in ("font_size", "max_line_chars", "max_lines", "alignment",
                    "primary_color", "bold", "max_cue_duration_s",
                    "min_cue_duration_s", "max_word_gap_s", "margin_v"):
            self.assertEqual(resolved[key], st.DEFAULT_STYLE[key], key)

    def test_preset_name_unknown_preset_and_bad_type(self):
        self.assertEqual(st.resolve_style("shorts_portrait_v3"), st.DEFAULT_STYLE)
        with self.assertRaises(st.SubtitleError):
            st.resolve_style("no_such_style")
        with self.assertRaises(st.SubtitleError):
            st.resolve_style(42)

    def test_explicit_v2_style_remains_valid_and_unchanged(self):
        v2 = {
            "name": "shorts_portrait_v2", "font": "Roboto Medium",
            "font_size": 48, "bold": False, "primary_color": "#FFFFFF",
            "outline_color": "#FF2BD6", "outline": 4, "shadow": 1,
            "margin_l": 70, "margin_r": 70, "margin_v": 560, "alignment": 2,
            "max_line_chars": 32, "max_lines": 2, "max_cue_chars": 62,
            "max_cue_duration_s": 5.0, "min_cue_duration_s": 0.8,
            "max_word_gap_s": 1.5,
        }
        resolved = st.resolve_style(dict(v2))
        self.assertEqual(resolved, v2)
        ass = st.format_ass([], style=v2)
        self.assertIn(
            "Style: Default,Roboto Medium,48,&H00FFFFFF,&H00FFFFFF,"
            "&H00D62BFF,&H80D62BFF,", ass)

    def test_colors_and_font_are_normalised(self):
        resolved = st.resolve_style({"primary_color": "#abcdef", "outline_color": "0f0",
                                     "font": "DejaVu Sans, Bold"})
        self.assertEqual(resolved["primary_color"], "#ABCDEF")
        self.assertEqual(resolved["outline_color"], "#00FF00")
        self.assertEqual(resolved["font"], "DejaVu Sans Bold")

    def test_unknown_style_keys_are_kept(self):
        resolved = st.resolve_style({"name": "custom_v2", "owner_note": "keep me"})
        self.assertEqual(resolved["name"], "custom_v2")
        self.assertEqual(resolved["owner_note"], "keep me")


# --------------------------------------------------------------------------
# offset


class OffsetTests(CaptionCase):
    def test_offset_shifts_all_cue_times(self):
        transcript = make_transcript(
            seg(0.0, 1.0, "hola mundo", [("hola", 0.0, 0.5), ("mundo", 0.5, 1.0)]),
            seg(2.0, 3.0, "otra vez", [("otra", 2.0, 2.4), ("vez", 2.4, 3.0)]),
        )
        base = st.build_cues(transcript, duration_s=10.0)
        shifted = st.build_cues(transcript, offset_s=2.5, duration_s=20.0)
        self.assertEqual(len(base), 2)
        self.assertEqual(len(shifted), 2)
        for before, after in zip(base, shifted):
            self.assertEqual(after["text"], before["text"])
            self.assertAlmostEqual(after["start"], before["start"] + 2.5, places=3)
            self.assertAlmostEqual(after["end"], before["end"] + 2.5, places=3)
        self.assertEqual(shifted, [
            {"start": 2.5, "end": 3.5, "text": "hola mundo"},
            {"start": 4.5, "end": 5.5, "text": "otra vez"},
        ])
        self.assertWellFormed(shifted, 20.0)

    def test_negative_offset_clips_at_zero(self):
        transcript = make_transcript(
            seg(0.0, 3.0, "uno dos", [("uno", 0.0, 1.5), ("dos", 1.5, 3.0)]))
        cues = st.build_cues(transcript, offset_s=-0.5, duration_s=5.0)
        self.assertEqual(cues, [{"start": 0.0, "end": 2.5, "text": "uno dos"}])
        self.assertWellFormed(cues, 5.0)

    def test_offset_pushes_cues_past_target_and_drops_them(self):
        transcript = make_transcript(
            seg(0.0, 1.0, "hola", [("hola", 0.0, 1.0)]))
        self.assertEqual(st.build_cues(transcript, offset_s=10.0, duration_s=5.0), [])

    def test_invalid_offset_raises(self):
        transcript = make_transcript(seg(0.0, 1.0, "x"))
        for bad in (float("nan"), float("inf"), "abc", True, None):
            with self.subTest(offset=bad):
                with self.assertRaises(st.SubtitleError):
                    st.build_cues(transcript, offset_s=bad, duration_s=5.0)


# --------------------------------------------------------------------------
# ranges


class RangeTests(CaptionCase):
    def test_single_range_clips_and_remaps(self):
        transcript = make_transcript(
            seg(9.0, 13.0, "uno dos tres cuatro",
                [("uno", 9.0, 10.6), ("dos", 10.6, 11.4),
                 ("tres", 11.4, 12.4), ("cuatro", 12.4, 12.8)]),
            seg(20.0, 21.0, "tarde", [("tarde", 20.0, 21.0)]),
        )
        cues = st.build_cues(transcript, ranges=[{"in_s": 10.0, "out_s": 12.0}])
        self.assertEqual(cues, [{"start": 0.0, "end": 2.0, "text": "uno dos tres"}])
        self.assertWellFormed(cues, 2.0)

    def test_dict_pair_and_tuple_range_forms_are_equivalent(self):
        transcript = make_transcript(
            seg(9.0, 13.0, "uno dos tres cuatro",
                [("uno", 9.0, 10.6), ("dos", 10.6, 11.4),
                 ("tres", 11.4, 12.4), ("cuatro", 12.4, 12.8)]),
        )
        forms = [
            [{"in_s": 10.0, "out_s": 12.0}],
            [(10.0, 12.0)],
            [[10.0, 12.0]],
            ((10.0, 12.0),),
        ]
        results = [st.build_cues(transcript, ranges=form) for form in forms]
        for result in results:
            self.assertEqual(result, results[0])

    def test_multiple_ranges_remap_in_given_order(self):
        transcript = make_transcript(
            seg(9.0, 13.0, "uno dos tres cuatro",
                [("uno", 9.0, 10.6), ("dos", 10.6, 11.4),
                 ("tres", 11.4, 12.4), ("cuatro", 12.4, 12.8)]),
            seg(20.0, 22.4, "cinco seis",
                [("cinco", 20.0, 21.0), ("seis", 21.2, 22.4)]),
        )
        cues = st.build_cues(transcript, ranges=[(10.0, 12.0), (20.0, 22.0)])
        self.assertEqual(cues, [
            {"start": 0.0, "end": 2.0, "text": "uno dos tres"},
            {"start": 2.0, "end": 4.0, "text": "cinco seis"},
        ])
        self.assertWellFormed(cues, 4.0)

    def test_duration_caps_the_concatenated_timeline(self):
        transcript = make_transcript(
            seg(9.0, 13.0, "uno dos tres cuatro",
                [("uno", 9.0, 10.6), ("dos", 10.6, 11.4),
                 ("tres", 11.4, 12.4), ("cuatro", 12.4, 12.8)]),
            seg(20.0, 22.4, "cinco seis",
                [("cinco", 20.0, 21.0), ("seis", 21.2, 22.4)]),
        )
        ranges = [(10.0, 12.0), (20.0, 22.0)]
        cues = st.build_cues(transcript, ranges=ranges, duration_s=3.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 2.0, "text": "uno dos tres"},
            {"start": 2.0, "end": 3.0, "text": "cinco"},
        ])
        self.assertWellFormed(cues, 3.0)
        self.assertEqual(st.timeline_duration(transcript, ranges=ranges), 4.0)
        self.assertEqual(st.timeline_duration(transcript, ranges=ranges, duration_s=3.0), 3.0)
        self.assertEqual(st.timeline_duration(transcript, ranges=ranges, duration_s=100.0), 4.0)
        self.assertEqual(st.timeline_duration(transcript, ranges=ranges, duration_s=0.0), 0.0)

    def test_straddling_word_is_shown_once_at_the_cut(self):
        transcript = make_transcript(
            seg(0.0, 4.0, "mitad", [("mitad", 11.0, 13.0)]))
        cues = st.build_cues(transcript, ranges=[(10.0, 12.0), (12.0, 14.0)])
        self.assertEqual(cues, [{"start": 1.0, "end": 2.0, "text": "mitad"}])
        self.assertEqual(text_words(cues), ["mitad"])
        self.assertWellFormed(cues, 4.0)

    def test_adjacent_ranges_leave_cut_adjacent_cues(self):
        transcript = make_transcript(
            seg(0.0, 4.0, "b c", [("b", 10.0, 11.0), ("c", 11.0, 12.0)]))
        cues = st.build_cues(transcript, ranges=[(9.0, 11.0), (11.0, 13.0)])
        self.assertEqual(cues, [
            {"start": 1.0, "end": 2.0, "text": "b"},
            {"start": 2.0, "end": 3.0, "text": "c"},
        ])
        self.assertWellFormed(cues, 4.0)

    def test_empty_ranges_list_gives_no_cues(self):
        transcript = make_transcript(seg(0.0, 1.0, "hola"))
        self.assertEqual(st.build_cues(transcript, ranges=[]), [])
        self.assertEqual(st.timeline_duration(transcript, ranges=[]), 0.0)
        self.assertEqual(st.build_cues(transcript, ranges=[], duration_s=10.0), [])

    def test_invalid_ranges_raise_subtitle_error(self):
        transcript = make_transcript(seg(0.0, 1.0, "hola"))
        bad_ranges = [
            [{"in_s": 2.0, "out_s": 1.0}],
            [{"in_s": 0.0, "out_s": 0.0}],
            [{"in_s": 0.0}],
            [{"in": 0.0, "out": 1.0}],
            [("a", 1.0)],
            [(0.0, 1.0, 2.0)],
            [None],
            [{"in_s": float("nan"), "out_s": 1.0}],
            "0-1",
            {"in_s": 0.0, "out_s": 1.0},
        ]
        for bad in bad_ranges:
            with self.subTest(ranges=bad):
                with self.assertRaises(st.SubtitleError):
                    st.build_cues(transcript, ranges=bad)

    def test_ranges_are_shifted_with_the_offset(self):
        transcript = make_transcript(
            seg(0.0, 4.0, "mitad", [("mitad", 0.0, 4.0)]))
        # offset 40.441 moves the word to 40.441-44.441; the range is on the
        # working-master timeline (after the shift).
        cues = st.build_cues(transcript, offset_s=40.441,
                             ranges=[(40.941, 43.941)], duration_s=5.0)
        self.assertEqual(cues, [{"start": 0.0, "end": 3.0, "text": "mitad"}])
        self.assertWellFormed(cues, 5.0)


# --------------------------------------------------------------------------
# splitting long segments


class SplittingTests(CaptionCase):
    def test_long_segment_splits_at_word_times_by_duration(self):
        items = [("w%d" % i, i * 0.75, (i + 1) * 0.75) for i in range(8)]
        transcript = make_transcript(
            seg(0.0, 6.0, " ".join(word for word, _, _ in items), items))
        cues = st.build_cues(transcript, duration_s=7.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 3.0, "text": "w0 w1 w2 w3"},
            {"start": 3.0, "end": 6.0, "text": "w4 w5 w6 w7"},
        ])
        self.assertWellFormed(cues, 7.0)
        self.assertEqual(text_words(cues), [word for word, _, _ in items])
        # Both groups end exactly at a word boundary, and the 8 words are
        # balanced 4 + 4 instead of a greedy 6 + 2.
        self.assertEqual([cue["end"] for cue in cues], [3.0, 6.0])

    def test_line_grid_splits_before_a_third_wrapped_line(self):
        items = [("palabra%d" % i, i * 0.3, (i + 1) * 0.3) for i in range(12)]
        transcript = make_transcript(
            seg(0.0, 3.6, " ".join(word for word, _, _ in items), items))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual([cue["text"] for cue in cues], [
            "palabra0 palabra1 palabra2 palabra3 palabra4 palabra5",
            "palabra6 palabra7 palabra8 palabra9 palabra10 palabra11",
        ])
        self.assertEqual([(cue["start"], cue["end"]) for cue in cues],
                         [(0.0, 1.8), (1.8, 3.6)])
        # seven 8-char words would be 62 chars but need three lines of 32;
        # the builder splits at six words so the formatted cue stays 2 x <=32.
        for block in parse_srt(st.format_srt(cues)):
            rows = block["text"].split("\n")
            self.assertLessEqual(len(rows), 2, rows)
            self.assertTrue(all(len(row) <= 32 for row in rows), rows)
        self.assertWellFormed(cues, 5.0)

    def test_char_budget_62_is_enforced_at_the_exact_boundary(self):
        first = "a" * 31
        second = "b" * 30
        # 31 + 1 + 30 = 62 joined characters: exactly the budget, and the two
        # long words wrap to two lines of at most 32 columns.
        transcript = make_transcript(
            seg(0.0, 2.0, "x", [(first, 0.0, 1.0), (second, 1.0, 2.0)]))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [{"start": 0.0, "end": 2.0,
                                 "text": first + " " + second}])
        self.assertEqual(len(cues[0]["text"]), 62)
        rows = parse_srt(st.format_srt(cues))[0]["text"].split("\n")
        self.assertEqual(rows, [first, second])

        # One character more (63) cannot fit; the words must split, even
        # though each is short enough for its own cue and line.
        longer = "a" * 32
        transcript = make_transcript(
            seg(0.0, 2.0, "x", [(longer, 0.0, 1.0), (second, 1.0, 2.0)]))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 1.0, "text": longer},
            {"start": 1.0, "end": 2.0, "text": second},
        ])
        self.assertTrue(all(len(cue["text"]) <= 62 for cue in cues))
        self.assertWellFormed(cues, 5.0)

    def test_balanced_split_moves_trailing_words_out_of_an_orphan_group(self):
        # The shape of the first master segment: 18 words / 91 joined chars.
        # A greedy split gave 25 / 55 / 9 chars with the last cue being only
        # "acomodas."; balancing keeps the same three cues as 25 / 30 / 34.
        items = [
            ("Este", 0.0, 1.6), ("está", 0.0, 1.6), ("acá", 1.6, 2.08),
            ("tu", 2.08, 2.48), ("historia", 2.48, 3.68), ("y", 3.68, 5.5),
            ("supongo", 5.5, 6.5), ("que", 6.5, 6.62), ("lo", 6.62, 6.7),
            ("vamos", 6.7, 6.82), ("a", 6.82, 6.94), ("hacer", 6.94, 7.08),
            ("todavía", 7.08, 7.24), ("más", 7.24, 7.46),
            ("grande", 7.46, 7.66), ("si", 7.66, 7.8), ("te", 7.8, 7.92),
            ("acomodas.", 7.92, 8.34),
        ]
        text = " ".join(word for word, _, _ in items)
        self.assertEqual(len(items), 18)
        self.assertEqual(len(text), 91)
        cues = st.build_cues(make_transcript(seg(0.0, 8.34, text, items)),
                             duration_s=10.0)
        self.assertEqual([len(cue["text"]) for cue in cues], [25, 30, 34])
        self.assertEqual([len(cue["text"].split()) for cue in cues], [5, 7, 6])
        self.assertEqual(cues[-1]["text"], "todavía más grande si te acomodas.")
        self.assertEqual(text_words(cues), [word for word, _, _ in items])
        self.assertGreater(len(cues[-1]["text"].split()), 3)
        self.assertEqual([(cue["start"], cue["end"]) for cue in cues],
                         [(0.0, 3.68), (3.68, 7.08), (7.08, 8.34)])
        self.assertWellFormed(cues, 10.0)

    def test_two_group_split_does_not_leave_a_one_word_tail(self):
        # 13 words / 68 chars: greedy gives 62 + "trece"; balanced gives 36 / 31.
        words = ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete",
                 "ocho", "nueve", "diez", "once", "doce", "trece"]
        items = [(word, i * 0.3, (i + 1) * 0.3) for i, word in enumerate(words)]
        text = " ".join(words)
        self.assertEqual(len(text), 68)
        cues = st.build_cues(make_transcript(seg(0.0, 3.9, text, items)),
                             duration_s=5.0)
        self.assertEqual([cue["text"] for cue in cues], [
            "uno dos tres cuatro cinco seis siete",
            "ocho nueve diez once doce trece",
        ])
        self.assertEqual([(cue["start"], cue["end"]) for cue in cues],
                         [(0.0, 2.1), (2.1, 3.9)])
        self.assertGreater(len(cues[-1]["text"].split()), 3)
        self.assertEqual(text_words(cues), words)
        self.assertWellFormed(cues, 5.0)

    def test_balanced_tie_prefers_a_clause_boundary(self):
        # The 12-character budget forces two cues.  Splitting after "b," and
        # after "ccc" both give 4 + 8 chars (same squared-length cost); the
        # clause punctuation after "b," breaks the tie.
        items = [("A", 0.0, 0.5), ("b,", 0.5, 1.0), ("ccc", 1.0, 2.0),
                 ("dddd", 2.0, 3.0)]
        cues = st.build_cues(
            make_transcript(seg(0.0, 3.0, "A b, ccc dddd", items)),
            duration_s=5.0, style={"max_cue_chars": 12})
        self.assertEqual(cues, [
            {"start": 0.0, "end": 1.0, "text": "A b,"},
            {"start": 1.0, "end": 3.0, "text": "ccc dddd"},
        ])
        self.assertEqual(text_words(cues), ["A", "b,", "ccc", "dddd"])
        self.assertWellFormed(cues, 5.0, max_chars=12)

    def test_rebalancing_does_not_merge_across_a_pause(self):
        # A >max_word_gap_s pause forces the split; the short second pause-run
        # is not padded by stealing words across the silence.
        items = [("Bueno", 0.0, 0.5), ("ya", 0.5, 0.8), ("vamos", 0.8, 1.2),
                 ("a", 1.2, 1.4), ("empezar", 1.4, 2.0),
                 ("ahora", 4.0, 4.4), ("mismo", 4.4, 4.9)]
        transcript = make_transcript(
            seg(0.0, 4.9, "Bueno ya vamos a empezar ahora mismo", items))
        cues = st.build_cues(transcript, duration_s=8.0)
        self.assertEqual([cue["text"] for cue in cues],
                         ["Bueno ya vamos a empezar", "ahora mismo"])
        self.assertEqual(cues[1]["start"], 4.0)
        self.assertGreaterEqual(cues[1]["start"] - cues[0]["end"], 1.5)
        self.assertWellFormed(cues, 8.0)

    def test_pause_split_survives_a_long_overlapping_token(self):
        # The first token's 30-second end overlaps the next words; once it is
        # cut off at max_cue_duration_s, the 2 s pause between "uno" and "dos"
        # must still split them (a run computed from the cumulative max end
        # alone would wrongly hide that pause).
        items = [("largo", 0.0, 30.0), ("uno", 10.0, 11.0), ("dos", 13.0, 14.0)]
        transcript = make_transcript(seg(0.0, 30.0, "largo uno dos", items))
        cues = st.build_cues(transcript, duration_s=20.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 5.0, "text": "largo"},
            {"start": 10.0, "end": 11.0, "text": "uno"},
            {"start": 13.0, "end": 14.0, "text": "dos"},
        ])
        self.assertWellFormed(cues, 20.0)

    def test_single_overlong_word_is_never_broken_and_duration_is_capped(self):
        word = "supercalifragilisticoespialidoso"
        transcript = make_transcript(seg(0.0, 8.0, word, [(word, 0.0, 8.0)]))
        cues = st.build_cues(transcript, duration_s=10.0,
                             style={"max_cue_chars": 10, "max_cue_duration_s": 2.0})
        self.assertEqual(cues, [{"start": 0.0, "end": 2.0, "text": word}])

    def test_segment_boundaries_are_cue_boundaries(self):
        transcript = make_transcript(
            seg(0.0, 0.5, "uno", [("uno", 0.0, 0.5)]),
            seg(0.5, 1.0, "dos", [("dos", 0.5, 1.0)]),
        )
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.5, "text": "uno"},
            {"start": 0.5, "end": 1.3, "text": "dos"},
        ])

    def test_no_word_or_punctuation_changes_in_cues_or_formats(self):
        spoken = ["¡Hola,", "mundo!", "¿Qué", "tal?", "cuesta", "3,50", "€", "hoy?"]
        items = [(word, i * 0.5, (i + 1) * 0.5) for i, word in enumerate(spoken)]
        source = " ".join(spoken)
        transcript = make_transcript(seg(0.0, 4.0, source, items))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], source)
        self.assertEqual((cues[0]["start"], cues[0]["end"]), (0.0, 4.0))
        self.assertEqual(text_words(cues), spoken)

        srt_blocks = parse_srt(st.format_srt(cues))
        self.assertEqual(len(srt_blocks), 1)
        self.assertEqual(srt_blocks[0]["text"].split(), spoken)

        vtt_blocks = parse_vtt(st.format_vtt(cues))
        self.assertEqual(len(vtt_blocks), 1)
        self.assertEqual(vtt_blocks[0]["text"].split(), spoken)

        dialogue = ass_dialogues(st.format_ass(cues))[0]
        self.assertEqual(dialogue[9].replace("\\N", " ").split(), spoken)

        # the builder must not have rewritten the input
        self.assertEqual(transcript["segments"][0]["text"], source)
        self.assertEqual([word["word"] for word in transcript["segments"][0]["words"]],
                         spoken)

    def test_accented_words_are_preserved_exactly(self):
        spoken = ["Este", "está", "acá", "y", "supongo", "que", "lo", "vamos",
                  "a", "hacer", "todavía", "más", "grande"]
        items = [(word, i * 0.3, (i + 1) * 0.3) for i, word in enumerate(spoken)]
        transcript = make_transcript(
            seg(0.0, 3.9, " ".join(spoken), items))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertGreater(len(cues), 1)  # 67 chars: longer than the 62 budget
        self.assertEqual(text_words(cues), spoken)
        srt = st.format_srt(cues)
        self.assertIn("todavía", srt)
        self.assertIn("está", srt)
        self.assertIn("más", srt)
        self.assertNotIn("\ufffd", srt)
        self.assertWellFormed(cues, 5.0)


# --------------------------------------------------------------------------
# word gaps


class GapTests(CaptionCase):
    def test_gap_over_max_word_gap_splits(self):
        transcript = make_transcript(seg(0.0, 3.0, "uno dos tres", [
            ("uno", 0.0, 0.5), ("dos", 2.01, 2.5), ("tres", 2.6, 3.0)]))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.8, "text": "uno"},
            {"start": 2.01, "end": 3.0, "text": "dos tres"},
        ])
        self.assertWellFormed(cues, 5.0)

    def test_gap_equal_to_max_word_gap_does_not_split(self):
        transcript = make_transcript(seg(0.0, 2.5, "uno dos", [
            ("uno", 0.0, 0.5), ("dos", 2.0, 2.5)]))
        self.assertEqual(st.build_cues(transcript, duration_s=5.0),
                         [{"start": 0.0, "end": 2.5, "text": "uno dos"}])

    def test_custom_gap_threshold(self):
        transcript = make_transcript(seg(0.0, 2.5, "uno dos", [
            ("uno", 0.0, 0.5), ("dos", 2.0, 2.5)]))
        cues = st.build_cues(transcript, duration_s=5.0,
                             style={"max_word_gap_s": 0.5})
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.8, "text": "uno"},
            {"start": 2.0, "end": 2.8, "text": "dos"},
        ])
        merged = st.build_cues(transcript, duration_s=5.0,
                               style={"max_word_gap_s": 3.0})
        self.assertEqual(merged, [{"start": 0.0, "end": 2.5, "text": "uno dos"}])


# --------------------------------------------------------------------------
# minimum display duration


class MinDurationTests(CaptionCase):
    def test_short_cue_is_extended_to_the_minimum(self):
        transcript = make_transcript(
            seg(0.0, 0.4, "Hola", [("Hola", 0.0, 0.4)]))
        self.assertEqual(st.build_cues(transcript, duration_s=5.0),
                         [{"start": 0.0, "end": 0.8, "text": "Hola"}])

    def test_extension_stops_at_the_next_cue(self):
        transcript = make_transcript(
            seg(0.0, 0.3, "uno", [("uno", 0.0, 0.3)]),
            seg(0.5, 1.0, "dos", [("dos", 0.5, 1.0)]),
        )
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.5, "text": "uno"},
            {"start": 0.5, "end": 1.3, "text": "dos"},
        ])
        self.assertLess(cues[0]["end"] - cues[0]["start"], 0.8)

    def test_extension_stops_at_a_range_end_and_never_crosses_a_cut(self):
        transcript = make_transcript(
            seg(0.05, 0.25, "uno", [("uno", 0.05, 0.25)]),
            seg(10.0, 12.0, "dos", [("dos", 10.0, 10.3)]),
        )
        cues = st.build_cues(transcript, ranges=[(0.0, 0.5), (10.0, 12.0)])
        self.assertEqual(cues, [
            {"start": 0.05, "end": 0.5, "text": "uno"},
            {"start": 0.5, "end": 1.3, "text": "dos"},
        ])
        self.assertWellFormed(cues, 2.5)

    def test_extension_stops_at_target_duration(self):
        transcript = make_transcript(
            seg(0.0, 0.3, "uno", [("uno", 0.0, 0.3)]))
        self.assertEqual(st.build_cues(transcript, duration_s=0.5),
                         [{"start": 0.0, "end": 0.5, "text": "uno"}])
        self.assertEqual(st.build_cues(transcript, duration_s=5.0),
                         [{"start": 0.0, "end": 0.8, "text": "uno"}])

    def test_min_duration_respects_max_cue_duration(self):
        transcript = make_transcript(
            seg(0.0, 0.2, "uno", [("uno", 0.0, 0.2)]))
        cues = st.build_cues(transcript, duration_s=5.0,
                             style={"min_cue_duration_s": 3.0,
                                    "max_cue_duration_s": 1.0})
        self.assertEqual(cues, [{"start": 0.0, "end": 1.0, "text": "uno"}])

    def test_zero_length_cue_is_dropped(self):
        transcript = make_transcript(seg(1.0001, 1.0002, "x"))
        self.assertEqual(st.build_cues(transcript, duration_s=5.0), [])


# --------------------------------------------------------------------------
# overlap removal


class OverlapTests(CaptionCase):
    def test_overlapping_word_times_trim_the_earlier_cue(self):
        transcript = make_transcript(seg(0.0, 2.0, "a b", [
            ("a", 0.0, 1.0), ("b", 0.9, 1.9)]))
        cues = st.build_cues(transcript, duration_s=3.0,
                             style={"max_cue_chars": 1})
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.9, "text": "a"},
            {"start": 0.9, "end": 1.9, "text": "b"},
        ])
        self.assertWellFormed(cues, 3.0)

    def test_later_cue_inside_previous_is_kept_without_overlap(self):
        transcript = make_transcript(
            seg(0.0, 2.0, "uno", [("uno", 0.0, 2.0)]),
            seg(0.5, 1.0, "dos", [("dos", 0.5, 1.0)]),
        )
        cues = st.build_cues(transcript, duration_s=3.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.5, "text": "uno"},
            {"start": 0.5, "end": 1.3, "text": "dos"},
        ])
        self.assertWellFormed(cues, 3.0)

    def test_same_start_cues_are_both_kept(self):
        transcript = make_transcript(
            seg(0.0, 2.0, "uno", [("uno", 0.0, 2.0)]),
            seg(0.0, 1.0, "dos", [("dos", 0.0, 1.0)]),
        )
        cues = st.build_cues(transcript, duration_s=3.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 1.0, "text": "dos"},
            {"start": 1.0, "end": 2.0, "text": "uno"},
        ])
        self.assertEqual(sorted(text_words(cues)), ["dos", "uno"])
        self.assertWellFormed(cues, 3.0)

    def test_messy_transcript_still_satisfies_every_invariant(self):
        transcript = make_transcript(
            seg(0.0, 5.0, "uno dos tres", [
                ("uno", 0.0, 3.0), ("dos", 2.0, 4.0), ("tres", 3.5, 5.5)]),
            seg(2.0, 3.0, "cuatro", [("cuatro", 2.0, 3.0)]),
            seg(5.0, 5.0, "cero", [("cero", 5.0, 5.0)]),
            seg(20.0, 21.0, "tarde", [("tarde", 20.0, 21.0)]),
        )
        cues = st.build_cues(transcript, duration_s=10.0)
        self.assertTrue(cues)
        self.assertNotIn("tarde", text_words(cues))
        self.assertWellFormed(cues, 10.0)


# --------------------------------------------------------------------------
# malformed / missing timing and other edge cases


class EdgeCaseTests(CaptionCase):
    def test_empty_transcript_yields_no_cues(self):
        self.assertEqual(st.build_cues({"segments": []}), [])
        self.assertEqual(st.build_cues({"segments": []}, duration_s=10.0), [])
        self.assertEqual(st.timeline_duration({"segments": []}), 0.0)
        self.assertEqual(st.timeline_duration({"segments": []}, duration_s=10.0), 10.0)

    def test_missing_or_wrong_segments_raises(self):
        for bad in ({}, {"segments": "x"}, {"segments": None}, [], "segments"):
            with self.subTest(transcript=bad):
                with self.assertRaises(st.SubtitleError):
                    st.build_cues(bad)

    def test_empty_and_non_text_segments_are_skipped(self):
        transcript = make_transcript(
            {"start": 0.0, "end": 1.0, "text": "   "},
            {"start": 1.0, "end": 2.0, "text": "", "words": []},
            {"start": 2.0, "end": 3.0, "text": "  ",
             "words": [{"word": "  ", "start": 2.0, "end": 3.0}]},
            "not a segment",
            None,
            seg(3.0, 4.0, "mundo", [("mundo", 3.0, 4.0)]),
        )
        self.assertEqual(st.build_cues(transcript, duration_s=6.0),
                         [{"start": 3.0, "end": 4.0, "text": "mundo"}])

    def test_wordless_segment_uses_its_text_and_span(self):
        transcript = make_transcript(seg(0.0, 2.0, "uno dos"))
        self.assertEqual(st.build_cues(transcript, duration_s=5.0),
                         [{"start": 0.0, "end": 2.0, "text": "uno dos"}])

    def test_wordless_long_segment_is_split_not_dropped(self):
        spoken = ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete",
                  "ocho", "nueve", "diez", "once", "doce", "trece", "catorce",
                  "quince", "dieciseis", "diecisiete", "dieciocho",
                  "diecinueve", "veinte"]
        transcript = make_transcript(seg(0.0, 10.0, " ".join(spoken)))
        cues = st.build_cues(transcript, duration_s=12.0)
        self.assertGreaterEqual(len(cues), 2)
        self.assertEqual(text_words(cues), spoken)
        self.assertWellFormed(cues, 12.0)
        # distributed word times keep the cue boundaries inside the span
        self.assertEqual(cues[0]["start"], 0.0)
        self.assertLess(cues[0]["end"], 10.0)

    def test_wordless_segment_without_timing_uses_cursor(self):
        transcript = {"segments": [
            {"start": 0.0, "end": 1.0, "text": "inicio"},
            {"text": "sigue"},
        ]}
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 1.0, "text": "inicio"},
            {"start": 1.0, "end": 1.8, "text": "sigue"},
        ])

    def test_fully_untimed_first_segment_starts_at_zero(self):
        transcript = {"segments": [{"text": "hola mundo"}]}
        cues = st.build_cues(transcript, duration_s=5.0)
        # The fallback duration is the reading-time estimate clamped to
        # min_cue_duration_s (10 chars / 14 cps < 0.8 s).
        self.assertEqual(cues, [{"start": 0.0, "end": 0.8, "text": "hola mundo"}])
        self.assertWellFormed(cues, 5.0)

    def test_per_word_invalid_times_fall_back(self):
        items = [("uno", None, None), ("dos", 10.5, None),
                 ("tres", "oops", 11.5), ("cuatro", 11.5, 11.2)]
        transcript = make_transcript(
            seg(10.0, 12.0, "uno dos tres cuatro", items))
        cues = st.build_cues(transcript, duration_s=20.0)
        self.assertEqual(cues, [{"start": 10.0, "end": 12.0,
                                 "text": "uno dos tres cuatro"}])
        self.assertWellFormed(cues, 20.0)

    def test_zero_length_asr_word_at_a_shared_boundary_is_kept(self):
        items = [(" Este", 0.0, 0.0), (" está", 0.0, 1.6), (" acá", 1.6, 2.0)]
        transcript = make_transcript(seg(0.0, 2.0, "Este está acá", items))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [{"start": 0.0, "end": 2.0,
                                 "text": "Este está acá"}])
        self.assertEqual(text_words(cues), ["Este", "está", "acá"])

    def test_zero_length_last_word_uses_the_next_boundary(self):
        items = [("Sí,", 10.8, 11.24), ("así", 11.84, 11.84), ("los", 11.84, 12.08)]
        transcript = make_transcript(seg(10.8, 12.08, "Sí, así los", items))
        cues = st.build_cues(transcript, duration_s=20.0)
        self.assertEqual(cues, [{"start": 10.8, "end": 12.08,
                                 "text": "Sí, así los"}])
        self.assertWellFormed(cues, 20.0)

    def test_inverted_and_missing_segment_times_do_not_crash(self):
        transcript = {"segments": [
            {"text": "sin tiempos"},
            {"start": "bad", "end": "bad", "text": "malos"},
            {"start": 5.0, "end": 2.0, "text": "invertido"},
            {"start": 1.0, "end": 3.0, "text": "palabras", "words": [
                {"word": "palabras", "start": None, "end": None},
                {"word": "rotas", "start": "x", "end": 2.5},
                {"word": "fin", "start": 2.5, "end": 2.5}]},
            {"start": 4.0, "end": 5.0, "text": ""},
        ]}
        cues = st.build_cues(transcript, duration_s=20.0)
        self.assertEqual(cues, [
            {"start": 0.0, "end": 0.8, "text": "sin tiempos"},
            {"start": 0.8, "end": 1.0, "text": "malos"},
            {"start": 1.0, "end": 3.0, "text": "palabras rotas fin"},
            {"start": 5.0, "end": 5.8, "text": "invertido"},
        ])
        self.assertWellFormed(cues, 20.0)
        self.assertEqual(text_words(cues),
                         ["sin", "tiempos", "malos", "palabras", "rotas", "fin", "invertido"])

    def test_numeric_strings_are_accepted_as_times(self):
        transcript = make_transcript(
            seg("1.0", "2.0", "hola", [("hola", "1.0", "2.0")]))
        self.assertEqual(st.build_cues(transcript, duration_s=5.0),
                         [{"start": 1.0, "end": 2.0, "text": "hola"}])

    def test_build_cues_does_not_mutate_the_transcript(self):
        transcript = make_transcript(
            seg(0.0, 1.0, "hola mundo", [("hola", 0.0, 0.4), ("mundo", 0.4, 1.0)]),
            seg(5.0, 6.0, "fuera"),
        )
        original = copy.deepcopy(transcript)
        st.build_cues(transcript, offset_s=2.5,
                      ranges=[(2.5, 4.0), (7.0, 8.5)], duration_s=3.0)
        self.assertEqual(transcript, original)

    def test_out_of_range_cues_are_dropped(self):
        transcript = make_transcript(
            seg(0.0, 1.0, "entra", [("entra", 0.0, 1.0)]),
            seg(9.0, 10.0, "fuera", [("fuera", 9.0, 10.0)]),
        )
        self.assertEqual(st.build_cues(transcript, duration_s=2.0),
                         [{"start": 0.0, "end": 1.0, "text": "entra"}])

    def test_natural_target_is_the_shifted_transcript_end(self):
        transcript = make_transcript(
            seg(1.0, 2.5, "hola", [("hola", 1.0, 2.5)]))
        self.assertEqual(st.timeline_duration(transcript), 2.5)
        self.assertEqual(st.timeline_duration(transcript, offset_s=1.0), 3.5)
        self.assertEqual(st.build_cues(transcript),
                         [{"start": 1.0, "end": 2.5, "text": "hola"}])
        self.assertEqual(st.build_cues(transcript, offset_s=1.0),
                         [{"start": 2.0, "end": 3.5, "text": "hola"}])

    def test_cue_times_are_rounded_to_milliseconds(self):
        transcript = make_transcript(
            seg(0.0, 1.0, "hola", [("hola", 0.1234, 0.9876)]))
        cues = st.build_cues(transcript, duration_s=5.0)
        self.assertEqual(cues, [{"start": 0.123, "end": 0.988, "text": "hola"}])
        self.assertWellFormed(cues, 5.0)

    def test_duration_s_validation(self):
        transcript = make_transcript(seg(0.0, 1.0, "hola"))
        for bad in (float("nan"), float("inf"), "abc", True):
            with self.subTest(duration=bad):
                with self.assertRaises(st.SubtitleError):
                    st.build_cues(transcript, duration_s=bad)


# --------------------------------------------------------------------------
# SRT


class SrtTests(CaptionCase):
    def test_srt_exact_syntax_and_sorting(self):
        cues = [
            {"start": 1.5, "end": 2.0, "text": "segundo"},
            {"start": 0.0, "end": 1.0, "text": "primero"},
        ]
        expected = ("1\n00:00:00,000 --> 00:00:01,000\nprimero\n\n"
                    "2\n00:00:01,500 --> 00:00:02,000\nsegundo\n")
        self.assertEqual(st.format_srt(cues), expected)
        self.assertNotIn("\r", st.format_srt(cues))
        self.assertTrue(st.format_srt(cues).endswith("\n"))

    def test_srt_hours_and_milliseconds(self):
        text = st.format_srt([{"start": 3661.007, "end": 3723.999, "text": "tarde"}])
        self.assertIn("01:01:01,007 --> 01:02:03,999", text)
        block = parse_srt(text)[0]
        self.assertEqual((srt_ms(block["start"]), srt_ms(block["end"])),
                         (3661007, 3723999))

    def test_srt_rounds_times_to_nearest_millisecond(self):
        text = st.format_srt([{"start": 1.2346, "end": 2.3454, "text": "x"}])
        self.assertIn("00:00:01,235 --> 00:00:02,345", text)

    def test_srt_wraps_to_style_lines_without_changing_words(self):
        cue = {"start": 0.0, "end": 2.0,
               "text": "uno dos tres cuatro cinco seis siete ocho"}
        text = st.format_srt([cue], style={"max_line_chars": 12, "max_lines": 2})
        rows = parse_srt(text)[0]["text"].split("\n")
        self.assertEqual(rows, ["uno dos tres", "cuatro cinco seis siete ocho"])
        self.assertEqual(" ".join(rows).split(), cue["text"].split())

    def test_srt_uses_the_32_column_default_wrap(self):
        first = "a" * 31
        second = "b" * 30
        text = st.format_srt([{"start": 0.0, "end": 2.0,
                               "text": first + " " + second}])
        self.assertEqual(parse_srt(text)[0]["text"].split("\n"), [first, second])

    def test_srt_empty_is_empty_string(self):
        self.assertEqual(st.format_srt([]), "")
        self.assertEqual(st.format_srt(None), "")

    def test_srt_skips_invalid_cues_and_clamps_negative_start(self):
        cues = [
            {"start": 2.0, "end": 1.0, "text": "zero"},
            {"start": "x", "end": 2.0, "text": "bad"},
            {"start": 0.0, "end": 1.0, "text": "   "},
            {"start": -1.0, "end": 0.5, "text": "minus"},
            "junk",
        ]
        blocks = parse_srt(st.format_srt(cues))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["index"], 1)
        self.assertEqual(blocks[0]["text"], "minus")
        self.assertEqual((blocks[0]["start"], blocks[0]["end"]),
                         ("00:00:00,000", "00:00:00,500"))

    def test_srt_round_trips_cue_times_and_order(self):
        cues = [
            {"start": 3.0, "end": 4.0, "text": "tercero"},
            {"start": 0.0, "end": 1.25, "text": "primero"},
            {"start": 2.0, "end": 2.5, "text": "segundo"},
        ]
        blocks = parse_srt(st.format_srt(cues))
        self.assertEqual([block["index"] for block in blocks], [1, 2, 3])
        self.assertEqual([block["text"] for block in blocks],
                         ["primero", "segundo", "tercero"])
        self.assertEqual([(srt_ms(block["start"]), srt_ms(block["end"]))
                          for block in blocks],
                         [(0, 1250), (2000, 2500), (3000, 4000)])


# --------------------------------------------------------------------------
# VTT


class VttTests(CaptionCase):
    def test_vtt_exact_output(self):
        cues = [
            {"start": 1.5, "end": 2.0, "text": "segundo"},
            {"start": 0.0, "end": 1.25, "text": "primero"},
        ]
        expected = ("WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nprimero\n\n"
                    "00:00:01.500 --> 00:00:02.000\nsegundo\n")
        self.assertEqual(st.format_vtt(cues), expected)
        self.assertNotIn("\r", st.format_vtt(cues))

    def test_vtt_empty_has_header_only(self):
        self.assertEqual(st.format_vtt([]), "WEBVTT\n")
        self.assertEqual(st.format_vtt(None), "WEBVTT\n")
        self.assertEqual(parse_vtt("WEBVTT\n"), [])

    def test_vtt_escapes_cue_text_markup(self):
        original = "A < B & C > D --> E"
        text = st.format_vtt([{"start": 0.0, "end": 1.0, "text": original}])
        self.assertIn("A &lt; B &amp; C &gt; D --&gt; E", text)
        payload = parse_vtt(text)[0]["text"]
        self.assertNotIn("-->", payload)
        self.assertEqual(html.unescape(payload), original)

    def test_vtt_sorted_hours_and_wrapping(self):
        text = st.format_vtt([
            {"start": 3661.007, "end": 3723.999, "text": "tarde"},
            {"start": 0.0, "end": 1.0, "text": "primero"},
        ])
        blocks = parse_vtt(text)
        self.assertEqual([(block["start"], block["end"]) for block in blocks], [
            ("00:00:00.000", "00:00:01.000"),
            ("01:01:01.007", "01:02:03.999"),
        ])
        self.assertEqual([block["text"] for block in blocks], ["primero", "tarde"])

        wrapped = st.format_vtt(
            [{"start": 0.0, "end": 1.0,
              "text": "uno dos tres cuatro cinco seis siete ocho"}],
            style={"max_line_chars": 12, "max_lines": 2})
        rows = parse_vtt(wrapped)[0]["text"].split("\n")
        self.assertEqual(rows, ["uno dos tres", "cuatro cinco seis siete ocho"])
        self.assertEqual(" ".join(rows).split(),
                         "uno dos tres cuatro cinco seis siete ocho".split())

    def test_vtt_clamps_negative_start(self):
        blocks = parse_vtt(st.format_vtt(
            [{"start": -2.0, "end": 0.5, "text": "menos"}]))
        self.assertEqual([(block["start"], block["end"]) for block in blocks],
                         [("00:00:00.000", "00:00:00.500")])


# --------------------------------------------------------------------------
# ASS


class AssTests(CaptionCase):
    STYLE_FIELD_NAMES = [
        "Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour",
        "OutlineColour", "BackColour", "Bold", "Italic", "Underline",
        "StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle",
        "Outline", "Shadow", "Alignment", "MarginL", "MarginR", "MarginV",
        "Encoding",
    ]

    def style_lookup(self, ass):
        style_line = next(line for line in ass.splitlines() if line.startswith("Style: "))
        fields = style_line[len("Style: "):].split(",")
        self.assertEqual(len(fields), len(self.STYLE_FIELD_NAMES))
        return dict(zip(self.STYLE_FIELD_NAMES, fields))

    def test_ass_header_and_default_style(self):
        ass = st.format_ass([])
        self.assertTrue(ass.startswith("[Script Info]\n"))
        self.assertTrue(ass.endswith("\n"))
        for expected in ("ScriptType: v4.00+\n", "WrapStyle: 2\n",
                         "PlayResX: 1080\n", "PlayResY: 1920\n",
                         "[V4+ Styles]\n", "[Events]\n"):
            self.assertIn(expected, ass)
        self.assertEqual(ass_dialogues(ass), [])
        format_line = next(line for line in ass.splitlines()
                           if line.startswith("Format: Name, Fontname"))
        self.assertEqual(format_line[len("Format: "):].split(", "),
                         self.STYLE_FIELD_NAMES)
        lookup = self.style_lookup(ass)
        self.assertEqual(lookup, {
            "Name": "Default",
            "Fontname": "Roboto Medium",
            "Fontsize": "48",
            "PrimaryColour": "&H00FFFFFF",
            "SecondaryColour": "&H00FFFFFF",
            "OutlineColour": "&H00FF4DD2",
            "BackColour": "&H80FF4DD2",
            "Bold": "0",
            "Italic": "0",
            "Underline": "0",
            "StrikeOut": "0",
            "ScaleX": "100",
            "ScaleY": "100",
            "Spacing": "0",
            "Angle": "0",
            "BorderStyle": "1",
            "Outline": "4",
            "Shadow": "1",
            "Alignment": "2",
            "MarginL": "70",
            "MarginR": "70",
            "MarginV": "560",
            "Encoding": "1",
        })

    def test_ass_custom_style_and_resolution(self):
        style = {
            "font": "Arial", "font_size": 64, "bold": False,
            "primary_color": "#00FF00", "outline_color": "#FF0000",
            "outline": 2, "shadow": 0, "margin_l": 10, "margin_r": 20,
            "margin_v": 30, "alignment": 8,
        }
        ass = st.format_ass([], style=style, width=720, height=1280)
        self.assertIn("PlayResX: 720\n", ass)
        self.assertIn("PlayResY: 1280\n", ass)
        lookup = self.style_lookup(ass)
        self.assertEqual(lookup["Fontname"], "Arial")
        self.assertEqual(lookup["Fontsize"], "64")
        self.assertEqual(lookup["PrimaryColour"], "&H0000FF00")
        self.assertEqual(lookup["OutlineColour"], "&H000000FF")
        self.assertEqual(lookup["Bold"], "0")
        self.assertEqual(lookup["Outline"], "2")
        self.assertEqual(lookup["Shadow"], "0")
        self.assertEqual(lookup["Alignment"], "8")
        self.assertEqual((lookup["MarginL"], lookup["MarginR"], lookup["MarginV"]),
                         ("10", "20", "30"))

    def test_ass_times_sorting_and_field_layout(self):
        cues = [
            {"start": 2.0, "end": 3.0, "text": "con, coma"},
            {"start": 0.0, "end": 1.239, "text": "primero"},
            {"start": 3723.0, "end": 3723.5, "text": "tarde"},
        ]
        rows = ass_dialogues(st.format_ass(cues))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(len(row), 10)
            self.assertEqual(row[0], "0")
            self.assertEqual(row[3], "Default")
            self.assertEqual(row[4], "")
        self.assertEqual([row[1] for row in rows],
                         ["0:00:00.00", "0:00:02.00", "1:02:03.00"])
        self.assertEqual([row[2] for row in rows],
                         ["0:00:01.24", "0:00:03.00", "1:02:03.50"])
        self.assertEqual([row[9] for row in rows],
                         ["primero", "con, coma", "tarde"])
        self.assertEqual(ass_cs(rows[2][1]), 372300)

    def test_ass_centisecond_rounding(self):
        rows = ass_dialogues(st.format_ass(
            [{"start": 1.234, "end": 2.005, "text": "x"}]))
        self.assertEqual((rows[0][1], rows[0][2]), ("0:00:01.23", "0:00:02.01"))

    def test_ass_wraps_to_at_most_two_lines(self):
        cue = {"start": 0.0, "end": 1.0,
               "text": "uno dos tres cuatro cinco seis siete ocho"}
        style = {"max_line_chars": 12, "max_lines": 2}
        rows = ass_dialogues(st.format_ass([cue], style=style))
        lines = rows[0][9].split("\\N")
        self.assertEqual(lines, ["uno dos tres", "cuatro cinco seis siete ocho"])
        self.assertEqual(" ".join(lines).split(), cue["text"].split())

        first = "a" * 31
        second = "b" * 30
        rows = ass_dialogues(st.format_ass(
            [{"start": 0.0, "end": 2.0, "text": first + " " + second}]))
        self.assertEqual(rows[0][9].split("\\N"), [first, second])

    def test_ass_escapes_braces_and_backslashes(self):
        text = "Hola {mundo} a\\b y \\N literal"
        rows = ass_dialogues(st.format_ass(
            [{"start": 0.0, "end": 1.0, "text": text}]))
        payload = rows[0][9]
        self.assertEqual(payload, "Hola \\{mundo\\} a\\\\b y \\\\N literal")
        self.assertEqual(payload.replace("\\{", "").replace("\\}", "").count("{"), 0)
        self.assertEqual(payload.replace("\\{", "").replace("\\}", "").count("}"), 0)

    def test_ass_duration_clips_cues(self):
        cues = [
            {"start": 0.0, "end": 1.0, "text": "uno"},
            {"start": 2.0, "end": 2.5, "text": "dos"},
            {"start": 3.0, "end": 4.0, "text": "tres"},
        ]
        rows = ass_dialogues(st.format_ass(cues, duration_s=3.5))
        self.assertEqual([(row[1], row[2], row[9]) for row in rows], [
            ("0:00:00.00", "0:00:01.00", "uno"),
            ("0:00:02.00", "0:00:02.50", "dos"),
            ("0:00:03.00", "0:00:03.50", "tres"),
        ])
        rows = ass_dialogues(st.format_ass(cues, duration_s=2.5))
        self.assertEqual([row[9] for row in rows], ["uno", "dos"])
        self.assertEqual(rows[-1][2], "0:00:02.50")
        rows = ass_dialogues(st.format_ass(cues, duration_s=2.0))
        self.assertEqual([row[9] for row in rows], ["uno"])

    def test_ass_drops_a_cue_that_collapses_at_centisecond_precision(self):
        self.assertEqual(ass_dialogues(st.format_ass(
            [{"start": 1.000, "end": 1.004, "text": "diminuto"}])), [])
        rows = ass_dialogues(st.format_ass(
            [{"start": 1.000, "end": 1.005, "text": "ok"}]))
        self.assertEqual((rows[0][1], rows[0][2]), ("0:00:01.00", "0:00:01.01"))

    def test_ass_skips_bad_cues(self):
        rows = ass_dialogues(st.format_ass([
            {"start": 2.0, "end": 1.0, "text": "zero"},
            {"start": "oops", "end": 2.0, "text": "bad"},
            {"start": 0.0, "end": 1.0, "text": "   "},
            {"start": -1.0, "end": 0.5, "text": "minus"},
            "junk",
        ]))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0][1], rows[0][2], rows[0][9]),
                         ("0:00:00.00", "0:00:00.50", "minus"))

    def test_ass_wrap_overflow_never_loses_words(self):
        # A non-builder cue long enough to need four lines: the formatter keeps
        # the two-line cap by merging the overflow into the last line.
        cue = {"start": 0.0, "end": 1.0,
               "text": "uno dos tres cuatro cinco seis siete ocho nueve diez"}
        rows = ass_dialogues(st.format_ass(
            [cue], style={"max_line_chars": 10, "max_lines": 2}))
        lines = rows[0][9].split("\\N")
        self.assertEqual(len(lines), 2)
        self.assertEqual(" ".join(lines).split(), cue["text"].split())


# --------------------------------------------------------------------------
# cue word tracks and progressive karaoke


class CueTrackTests(CaptionCase):
    def _words(self, cue):
        return [(word["text"], word["start"], word["end"]) for word in cue["words"]]

    def test_tracks_add_word_spans_without_changing_cues(self):
        items = [("uno", 0.0, 0.2), ("dos", 0.2, 0.4), ("tres", 0.4, 0.6),
                 ("cuatro", 0.6, 0.9), ("cinco", 0.9, 1.2), ("seis", 1.2, 1.5)]
        transcript = make_transcript(seg(0.0, 1.5, " ".join(w for w, _, _ in items), items))
        style = {"max_cue_chars": 14, "max_line_chars": 32, "max_lines": 2}
        tracks = st.build_cue_tracks(transcript, duration_s=3.0, style=style)
        cues = st.build_cues(transcript, duration_s=3.0, style=style)
        self.assertGreater(len(tracks), 1)
        self.assertEqual([{k: cue[k] for k in ("start", "end", "text")} for cue in tracks],
                         cues)
        self.assertWellFormed(cues, 3.0, max_chars=14)
        flat = []
        for cue in tracks:
            self.assertEqual(set(cue), {"start", "end", "text", "words"})
            self.assertEqual(" ".join(word["text"] for word in cue["words"]), cue["text"])
            for word in cue["words"]:
                self.assertEqual(set(word), {"text", "start", "end"})
                self.assertGreaterEqual(word["start"], cue["start"])
                self.assertLessEqual(word["end"], cue["end"])
                self.assertGreaterEqual(word["end"], word["start"])
                flat.append((word["text"], word["start"], word["end"]))
        self.assertEqual(flat, items)

    def test_range_remap_clips_word_spans_and_drops_unshown_words(self):
        transcript = make_transcript(seg(8.0, 12.0, "antes cortada despues final", [
            ("antes", 8.0, 9.5), ("cortada", 9.5, 10.5),
            ("despues", 10.5, 11.0), ("final", 11.5, 12.0)]))
        tracks = st.build_cue_tracks(
            transcript, ranges=[{"in_s": 10.0, "out_s": 11.6}], duration_s=11.6)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["text"], "cortada despues final")
        self.assertEqual(self._words(tracks[0]), [
            ("cortada", 0.0, 0.5), ("despues", 0.5, 1.0), ("final", 1.5, 1.6)])

    def test_overlap_trimming_clips_the_earlier_cue_words(self):
        transcript = make_transcript(seg(0.0, 2.0, "a b", [
            ("a", 0.0, 1.0), ("b", 0.9, 1.9)]))
        style = {"max_cue_chars": 1}
        tracks = st.build_cue_tracks(transcript, duration_s=3.0, style=style)
        self.assertEqual([cue["text"] for cue in tracks], ["a", "b"])
        self.assertEqual(self._words(tracks[0]), [("a", 0.0, 0.9)])
        self.assertEqual(self._words(tracks[1]), [("b", 0.9, 1.9)])

    def test_min_duration_extension_leaves_word_spans_and_zero_duration_short(self):
        transcript = make_transcript(seg(0.0, 1.3, "hola mundo", [
            ("hola", 0.5, 0.6), ("mundo", 1.0, 1.2)]),
            seg(2.0, 2.0, "cero", [("cero", 2.0, 2.0)]))
        tracks = st.build_cue_tracks(transcript, duration_s=5.0)
        first = tracks[0]
        self.assertEqual((first["start"], first["end"]), (0.5, 1.3))
        self.assertEqual(self._words(first), [("hola", 0.5, 0.6), ("mundo", 1.0, 1.2)])
        self.assertIn("cero", [cue["text"] for cue in tracks])
        for cue in tracks:
            for word in cue["words"]:
                self.assertGreaterEqual(word["end"], word["start"])
                self.assertGreaterEqual(word["start"], cue["start"])
                self.assertLessEqual(word["end"], cue["end"])

    def test_messy_overlapping_and_zero_length_words_still_build_tracks(self):
        transcript = make_transcript(
            seg(0.0, 5.0, "uno dos tres", [
                ("uno", 0.0, 3.0), ("dos", 2.0, 4.0), ("tres", 3.5, 5.5)]),
            seg(2.0, 3.0, "cuatro", [("cuatro", 2.0, 3.0)]),
            seg(5.0, 5.0, "cero", [("cero", 5.0, 5.0)]),
            seg(20.0, 21.0, "tarde", [("tarde", 20.0, 21.0)]),
        )
        tracks = st.build_cue_tracks(transcript, duration_s=10.0)
        self.assertTrue(tracks)
        self.assertNotIn("tarde", " ".join(cue["text"] for cue in tracks).split())
        for cue in tracks:
            self.assertEqual(" ".join(word["text"] for word in cue["words"]), cue["text"])
            for word in cue["words"]:
                self.assertGreaterEqual(word["start"], cue["start"])
                self.assertLessEqual(word["end"], cue["end"])
                self.assertGreaterEqual(word["end"], word["start"])


class KaraokeFormatTests(unittest.TestCase):
    HIGHLIGHT = {"mode": "karaoke", "color": "#39FF14"}
    GREEN = "14FF39"
    WHITE = "FFFFFF"

    def states(self, row):
        return ass_word_states(row[9])

    def test_resolve_highlight_contract(self):
        self.assertIsNone(st.resolve_highlight(None))
        self.assertEqual(st.resolve_highlight(
            {"mode": "karaoke", "color": "#39ff14", "ignored": True}),
            {"mode": "karaoke", "color": "#39FF14"})
        for bad in (42, "karaoke", [], {},
                    {"mode": "bounce", "color": "#39FF14"},
                    {"mode": "karaoke"},
                    {"color": "#39FF14"},
                    {"mode": "karaoke", "color": "green"},
                    {"mode": "karaoke", "color": "#39FF1"},
                    {"mode": "karaoke", "color": "39FF14"}):
            with self.assertRaises(st.SubtitleError, msg=repr(bad)):
                st.resolve_highlight(bad)

    def test_progressive_speech_and_leading_padding_states(self):
        cue = {"start": 0.0, "end": 2.0, "text": "hola mundo verde", "words": [
            {"text": "hola", "start": 0.5, "end": 1.0},
            {"text": "mundo", "start": 1.0, "end": 1.5},
            {"text": "verde", "start": 1.5, "end": 1.8},
        ]}
        rows = ass_dialogues(st.format_ass([cue], highlight=self.HIGHLIGHT))
        self.assertEqual([(row[1], row[2]) for row in rows], [
            ("0:00:00.00", "0:00:00.50"),
            ("0:00:00.50", "0:00:01.00"),
            ("0:00:01.00", "0:00:01.50"),
            ("0:00:01.50", "0:00:02.00"),
        ])
        expected = [
            [("hola", self.WHITE), ("mundo", self.WHITE), ("verde", self.WHITE)],
            [("hola", self.GREEN), ("mundo", self.WHITE), ("verde", self.WHITE)],
            [("hola", self.GREEN), ("mundo", self.GREEN), ("verde", self.WHITE)],
            [("hola", self.GREEN), ("mundo", self.GREEN), ("verde", self.GREEN)],
        ]
        for row, want in zip(rows, expected):
            states, plain = self.states(row)
            self.assertEqual(states, want)
            self.assertEqual(plain.split(), cue["text"].split())
        # Spoken words staying green after the next word starts, and the trailing
        # cue padding after the last word still showing all words green.
        self.assertEqual(self.states(rows[2])[0][:2],
                         [("hola", self.GREEN), ("mundo", self.GREEN)])
        self.assertEqual(self.states(rows[3])[0],
                         [("hola", self.GREEN), ("mundo", self.GREEN),
                          ("verde", self.GREEN)])

    def test_boundaries_around_b04_like_word_starts(self):
        # Synthetic equivalent of the B04 words `dejarlo` ~=15.84 and `pasar`
        # ~=16.26 (the real sample is checked at frame level separately).
        transcript = make_transcript(seg(15.0, 17.0, "dejarlo pasar", [
            ("dejarlo", 15.84, 16.45), ("pasar", 16.26, 16.90)]))
        tracks = st.build_cue_tracks(transcript, duration_s=17.0)
        rows = ass_dialogues(st.format_ass(tracks, highlight=self.HIGHLIGHT))
        self.assertEqual([(row[1], row[2]) for row in rows], [
            ("0:00:15.84", "0:00:16.26"), ("0:00:16.26", "0:00:16.90")])
        first, _plain = self.states(rows[0])
        second, _plain = self.states(rows[1])
        self.assertEqual(first, [("dejarlo", self.GREEN), ("pasar", self.WHITE)])
        # `dejarlo` stays green once `pasar` starts.
        self.assertEqual(second, [("dejarlo", self.GREEN), ("pasar", self.GREEN)])
        self.assertLessEqual(ass_cs(rows[0][2]), 1626)
        self.assertEqual(ass_cs(rows[1][1]), 1626)

    def test_zero_and_overlapping_words_never_emit_backwards_or_empty_events(self):
        transcript = make_transcript(
            seg(0.0, 2.0, "a b c", [("a", 0.0, 1.0), ("b", 0.9, 1.9),
                                    ("c", 1.5, 1.5)]),
            seg(2.0, 2.0, "d", [("d", 2.0, 2.0)]))
        tracks = st.build_cue_tracks(transcript, duration_s=3.0,
                                     style={"max_cue_chars": 3})
        rows = ass_dialogues(st.format_ass(tracks, highlight=self.HIGHLIGHT))
        self.assertTrue(rows)
        previous_end = None
        for row in rows:
            self.assertLess(ass_cs(row[1]), ass_cs(row[2]))
            if previous_end is not None:
                self.assertGreaterEqual(ass_cs(row[1]), previous_end)
            previous_end = ass_cs(row[2])
            states, _plain = self.states(row)
            self.assertTrue(all(colour in (self.GREEN, self.WHITE)
                                for _word, colour in states))
        words = [word for cue in tracks for word in cue["words"]]
        self.assertEqual(" ".join(word["text"] for word in words), "a b c d")

    def test_karaoke_keeps_exact_text_wrap_and_plain_sidecars(self):
        words = ["uno", "dos", "tres", "cuatro", "seis"]
        items = [(word, index * 0.2, (index + 1) * 0.2) for index, word in enumerate(words)]
        transcript = make_transcript(seg(0.0, 1.0, " ".join(words), items))
        style = {"max_line_chars": 12, "max_lines": 2, "max_cue_chars": 62,
                 "min_cue_duration_s": 0.1}
        tracks = st.build_cue_tracks(transcript, duration_s=1.0, style=style)
        plain_ass = st.format_ass(tracks, style=style)
        hi_ass = st.format_ass(tracks, style=style, highlight=self.HIGHLIGHT)
        plain_rows = ass_dialogues(plain_ass)
        hi_rows = ass_dialogues(hi_ass)
        self.assertEqual(len(plain_rows), 1)
        self.assertEqual(len(plain_rows[0][9].split("\\N")), 2)
        self.assertGreater(len(hi_rows), len(plain_rows))
        plain_lines = plain_rows[0][9].split("\\N")
        seen = []
        for row in hi_rows:
            stripped = re.sub(r"\{\\1c&H[0-9A-F]{6}&\}", "", row[9])
            self.assertEqual(stripped.split("\\N"), plain_lines)
            states, plain_text = self.states(row)
            self.assertEqual(plain_text.split(), words)
            self.assertEqual([word for word, _colour in states], words)
            seen.append(row[9])
        self.assertTrue(seen)
        self.assertEqual([colour for _word, colour in self.states(hi_rows[-1])[0]],
                         [self.GREEN] * len(words))

        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        plain_dir = os.path.join(handle.name, "plain")
        hi_dir = os.path.join(handle.name, "hi")
        plain_files = st.write_caption_files(tracks, plain_dir, style=style,
                                             want_ass=True, duration_s=1.0)
        hi_files = st.write_caption_files(tracks, hi_dir, style=style, want_ass=True,
                                          duration_s=1.0, highlight=self.HIGHLIGHT)
        self.assertEqual(read_bytes(plain_files["srt"]), read_bytes(hi_files["srt"]))
        self.assertEqual(read_bytes(plain_files["vtt"]), read_bytes(hi_files["vtt"]))
        self.assertNotEqual(read_bytes(plain_files["ass"]), read_bytes(hi_files["ass"]))
        self.assertIn("{\\1c&H14FF39&}", read_text(hi_files["ass"]))

    def test_karaoke_validation_and_duration_clip(self):
        plain_cue = {"start": 0.0, "end": 1.0, "text": "hola"}
        with self.assertRaises(st.SubtitleError):
            st.format_ass([plain_cue], highlight=self.HIGHLIGHT)
        bad_words = {"start": 0.0, "end": 1.0, "text": "hola mundo",
                     "words": [{"text": "hola", "start": 0.0, "end": 0.5}]}
        with self.assertRaises(st.SubtitleError):
            st.format_ass([bad_words], highlight=self.HIGHLIGHT)
        with self.assertRaises(st.SubtitleError):
            st.format_ass([dict(bad_words, words=[
                {"text": "hola", "start": 0.0, "end": 0.5},
                {"text": "mundo", "start": "bad", "end": 1.0}])],
                highlight=self.HIGHLIGHT)
        cue = {"start": 0.0, "end": 3.0, "text": "hola mundo", "words": [
            {"text": "hola", "start": 0.2, "end": 0.8},
            {"text": "mundo", "start": 2.2, "end": 2.8},
        ]}
        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        with self.assertRaises(st.SubtitleError):
            st.write_caption_files([cue], handle.name, want_ass=False,
                                   highlight=self.HIGHLIGHT)
        files = st.write_caption_files([cue], handle.name, want_ass=True,
                                       duration_s=2.0, highlight=self.HIGHLIGHT)
        rows = ass_dialogues(read_text(files["ass"]))
        self.assertEqual([(row[1], row[2]) for row in rows],
                         [("0:00:00.00", "0:00:00.20"),
                          ("0:00:00.20", "0:00:02.00")])
        self.assertEqual(self.states(rows[0])[0],
                         [("hola", self.WHITE), ("mundo", self.WHITE)])
        self.assertEqual(self.states(rows[1])[0],
                         [("hola", self.GREEN), ("mundo", self.WHITE)])
        self.assertIn("00:00:00,000 --> 00:00:02,000", read_text(files["srt"]))

    def test_plain_ass_is_unaffected_by_word_tracks(self):
        transcript = make_transcript(seg(0.0, 1.0, "hola mundo", [
            ("hola", 0.0, 0.5), ("mundo", 0.5, 1.0)]))
        tracks = st.build_cue_tracks(transcript, duration_s=1.0)
        cues = st.build_cues(transcript, duration_s=1.0)
        self.assertEqual(st.format_ass(tracks), st.format_ass(cues))
        self.assertNotIn("\\1c", st.format_ass(tracks))
        self.assertEqual(st.format_srt(tracks), st.format_srt(cues))
        self.assertEqual(st.format_vtt(tracks), st.format_vtt(cues))


class MarkerFormatTests(unittest.TestCase):
    MARKER = {"mode": "marker", "color": "#39FF14"}
    GREEN = "14FF39"

    def test_default_highlight_is_marker_and_both_modes_resolve(self):
        self.assertEqual(st.DEFAULT_HIGHLIGHT,
                         {"mode": "marker", "color": "#39FF14"})
        self.assertEqual(st.resolve_highlight(st.DEFAULT_HIGHLIGHT), self.MARKER)
        self.assertEqual(st.resolve_highlight(
            {"mode": "marker", "color": "#39ff14", "ignored": True}),
            {"mode": "marker", "color": "#39FF14"})
        self.assertEqual(st.resolve_highlight(
            {"mode": "karaoke", "color": "#39FF14"}),
            {"mode": "karaoke", "color": "#39FF14"})
        self.assertEqual(st.resolve_highlight(
            {"mode": "marker_current", "color": "#39FF14"}),
            {"mode": "marker_current", "color": "#39FF14"})
        self.assertEqual(st.HIGHLIGHT_MODES,
                         ("karaoke", "marker", "marker_current"))

    def marker_rows(self, cue, style=None, **kwargs):
        rows = ass_dialogues(st.format_ass([cue], style=style,
                                            highlight=self.MARKER, **kwargs))
        return ([row for row in rows if row[0] == "0"],
                [row for row in rows if row[0] == "1"])

    def test_marker_is_background_only_and_keeps_text_white_and_plain(self):
        cue = {"start": 0.0, "end": 2.0, "text": "hola mundo verde", "words": [
            {"text": "hola", "start": 0.5, "end": 1.0},
            {"text": "mundo", "start": 1.0, "end": 1.5},
            {"text": "verde", "start": 1.5, "end": 1.8},
        ]}
        background, text = self.marker_rows(cue)
        # The lettering is one unchanged plain Dialogue event for the whole cue:
        # no interior colour tags, no word-state recolouring.
        self.assertEqual(len(text), 1)
        self.assertEqual((text[0][1], text[0][2], text[0][9]),
                         ("0:00:00.00", "0:00:02.00", "hola mundo verde"))
        self.assertNotIn("\\1c", text[0][9])

        # No marker before the first word; the background starts at 0.50 s and
        # grows/continues behind previously spoken words.
        self.assertEqual([(row[1], row[2]) for row in background], [
            ("0:00:00.50", "0:00:01.00"),
            ("0:00:01.00", "0:00:01.50"),
            ("0:00:01.50", "0:00:02.00"),
        ])
        want = [
            [("hola", True), ("mundo", False), ("verde", False)],
            [("hola", True), ("mundo", True), ("verde", False)],
            [("hola", True), ("mundo", True), ("verde", True)],
        ]
        for row, expected in zip(background, want):
            self.assertEqual(ass_marker_states(row[9]), expected)
            payload = row[9]
            self.assertIn("\\bord12", payload)          # 48 px * 0.25 marker padding
            self.assertIn("\\1a&HFF&", payload)          # transparent interior
            self.assertIn("\\shad0", payload)
            self.assertNotIn("\\1c", payload)            # never recolours letter fill
            self.assertIn("\\3c&H%s&" % self.GREEN, payload)
        # The last row has all spoken words in green background and no reset.
        self.assertNotIn("\\3a&HFF&", background[-1][9].split("\\3c&H" + self.GREEN + "&", 1)[1])

    def test_marker_previous_word_stays_highlighted_after_next_starts(self):
        cue = {"start": 0.0, "end": 2.0, "text": "uno dos tres", "words": [
            {"text": "uno", "start": 0.0, "end": 0.5},
            {"text": "dos", "start": 0.5, "end": 1.0},
            {"text": "tres", "start": 1.0, "end": 1.4},
        ]}
        background, text = self.marker_rows(cue)
        self.assertEqual(len(text), 1)
        self.assertEqual([ass_marker_states(row[9]) for row in background], [
            [("uno", True), ("dos", False), ("tres", False)],
            [("uno", True), ("dos", True), ("tres", False)],
            [("uno", True), ("dos", True), ("tres", True)],
        ])

    def test_marker_resets_to_transparent_on_a_new_line(self):
        # ASS override state carries across \N.  When line 1 is fully spoken
        # but line 2 is still unspoken, the background layer must emit an
        # explicit transparent-outline reset for line 2 (regression caught by
        # the B04 sample review).
        cue = {"start": 0.0, "end": 1.2, "text": "uno dos tres cuatro cinco seis",
               "words": [
                   {"text": "uno", "start": 0.0, "end": 0.2},
                   {"text": "dos", "start": 0.2, "end": 0.4},
                   {"text": "tres", "start": 0.4, "end": 0.6},
                   {"text": "cuatro", "start": 0.6, "end": 0.8},
                   {"text": "cinco", "start": 0.8, "end": 1.0},
                   {"text": "seis", "start": 1.0, "end": 1.2},
               ]}
        style = {"max_line_chars": 17, "max_lines": 2}
        background, text = self.marker_rows(cue, style=style)
        self.assertEqual(len(text), 1)
        self.assertIn("\\N", text[0][9])
        row = next(row for row in background if row[1] == "0:00:00.40")
        self.assertEqual(ass_marker_states(row[9]), [
            ("uno", True), ("dos", True), ("tres", True),
            ("cuatro", False), ("cinco", False), ("seis", False),
        ])
        self.assertIn("\\3a&HFF&", row[9].split("\\N", 1)[1])

    def test_marker_padding_scales_and_sidecars_stay_byte_identical(self):
        words = ["uno", "dos", "tres", "cuatro", "seis"]
        items = [(word, index * 0.2, (index + 1) * 0.2)
                 for index, word in enumerate(words)]
        transcript = make_transcript(seg(0.0, 1.0, " ".join(words), items))
        style = {"font_size": 36, "max_line_chars": 12, "max_lines": 2,
                 "max_cue_chars": 62, "min_cue_duration_s": 0.1}
        tracks = st.build_cue_tracks(transcript, duration_s=1.0, style=style)
        rows = ass_dialogues(st.format_ass(tracks, style=style,
                                           highlight=self.MARKER))
        background = [row for row in rows if row[0] == "0"]
        text = [row for row in rows if row[0] == "1"]
        self.assertTrue(background)
        self.assertEqual(len(text), 1)
        self.assertIn("\\bord9", background[0][9])  # 36 px * 0.25, rounded
        self.assertNotIn("\\1c", text[0][9])
        # Text rows reproduce the exact plain wrap; only the background is new.
        stripped_bg = re.sub(r"\{[^}]*\}", "", background[-1][9])
        self.assertEqual(stripped_bg, text[0][9])
        self.assertIn("\\N", text[0][9])

        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        plain = st.write_caption_files(tracks, os.path.join(handle.name, "plain"),
                                       style=style, want_ass=True, duration_s=1.0)
        marked = st.write_caption_files(tracks, os.path.join(handle.name, "marked"),
                                        style=style, want_ass=True, duration_s=1.0,
                                        highlight=self.MARKER)
        self.assertEqual(read_bytes(plain["srt"]), read_bytes(marked["srt"]))
        self.assertEqual(read_bytes(plain["vtt"]), read_bytes(marked["vtt"]))
        self.assertNotEqual(read_bytes(plain["ass"]), read_bytes(marked["ass"]))
        self.assertIn("\\3c&H%s&" % self.GREEN, read_text(marked["ass"]))
        self.assertNotIn("\\3c&H%s&" % self.GREEN, read_text(plain["ass"]))

    def test_marker_requires_word_spans_and_is_validated(self):
        with self.assertRaises(st.SubtitleError):
            st.format_ass([{"start": 0.0, "end": 1.0, "text": "hola"}],
                          highlight=self.MARKER)
        with self.assertRaises(st.SubtitleError):
            st.resolve_highlight({"mode": "highlighter", "color": "#39FF14"})


class MarkerCurrentFormatTests(unittest.TestCase):
    """marker_current: current-word-only solid rectangle behind lettering."""

    CURRENT = {"mode": "marker_current", "color": "#39FF14"}
    GREEN = "14FF39"

    def rows(self, cue, style=None, **kwargs):
        text = st.format_ass([cue], style=style, highlight=self.CURRENT, **kwargs)
        all_rows = ass_dialogues(text)
        return ([row for row in all_rows if row[0] == "0"],
                [row for row in all_rows if row[0] == "1"], text)

    def test_contract_and_resolve(self):
        self.assertEqual(
            st.resolve_highlight({"mode": "marker_current", "color": "#39ff14",
                                  "ignored": True, "geometry": "x"}),
            {"mode": "marker_current", "color": "#39FF14"})
        self.assertEqual(st.HIGHLIGHT_MODES,
                         ("karaoke", "marker", "marker_current"))
        self.assertEqual(st.DEFAULT_HIGHLIGHT,
                         {"mode": "marker", "color": "#39FF14"})
        for bad in ({"mode": "marker_current"},
                    {"mode": "marker_current", "color": "green"},
                    {"mode": "current", "color": "#39FF14"}):
            with self.assertRaises(st.SubtitleError, msg=repr(bad)):
                st.resolve_highlight(bad)

    def test_only_active_word_has_a_rectangle_no_leading_gap_or_trailing(self):
        cue = {"start": 0.0, "end": 2.0, "text": "hola mundo verde", "words": [
            {"text": "hola", "start": 0.5, "end": 1.0},
            {"text": "mundo", "start": 1.0, "end": 1.5},
            {"text": "verde", "start": 1.5, "end": 1.8},
        ]}
        background, text, _ass = self.rows(cue)
        rects = ass_rect_events(background)
        # Exactly one rectangle per word interval; nothing before 0.50, in the
        # 1.80-2.00 trailing padding, and no accumulation after a word ends.
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects],
                         [(50, 100), (100, 150), (150, 180)])
        self.assertEqual([rect["colour"] for rect in rects],
                         [self.GREEN] * 3)
        # The layer-1 lettering stays the unchanged plain cue for the whole cue.
        self.assertEqual(len(text), 1)
        self.assertEqual((text[0][1], text[0][2], text[0][9]),
                         ("0:00:00.00", "0:00:02.00", "hola mundo verde"))
        self.assertNotIn("\\1c", text[0][9])
        # Each rectangle is positioned on the active word (golden 48 px style
        # geometry, from the bundled Roboto Medium metrics): padded 7.20 px on
        # each side, 33.60 px above and 14.40 px below the 1350.14 baseline.
        self.assertEqual(
            [(rect["x"], rect["y"], rect["width"], rect["height"])
             for rect in rects],
            [(386.88, 1316.54, 84.31, 48.0),
             (465.86, 1316.54, 127.80, 48.0),
             (588.32, 1316.54, 104.80, 48.0)])
        for rect in rects:
            self.assertIn("\\p1", rect["payload"])
            self.assertIn("\\bord0", rect["payload"])
            self.assertIn("\\shad0", rect["payload"])
            self.assertIn("\\1a&H00&", rect["payload"])
            self.assertIn("\\3a&HFF&", rect["payload"])
            self.assertIn("\\1c&H%s&" % self.GREEN, rect["payload"])

    def test_adjacent_b04_like_words_flip_at_the_same_boundary(self):
        # Synthetic equivalent of B04 cue 5: every start is the previous end,
        # so the highlight must hand over at the boundary and never accumulate.
        cue = {"start": 15.02, "end": 17.36,
               "text": "y ahora tengo que dejarlo pasar y consentirla",
               "words": [
                   {"text": "y", "start": 15.02, "end": 15.28},
                   {"text": "ahora", "start": 15.28, "end": 15.42},
                   {"text": "tengo", "start": 15.42, "end": 15.66},
                   {"text": "que", "start": 15.66, "end": 15.84},
                   {"text": "dejarlo", "start": 15.84, "end": 16.26},
                   {"text": "pasar", "start": 16.26, "end": 16.52},
                   {"text": "y", "start": 16.52, "end": 16.72},
                   {"text": "consentirla", "start": 16.72, "end": 17.36},
               ]}
        background, text, _ass = self.rows(cue)
        rects = ass_rect_events(background)
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects], [
            (1502, 1528), (1528, 1542), (1542, 1566), (1566, 1584),
            (1584, 1626), (1626, 1652), (1652, 1672), (1672, 1736)])
        # 15.80 s: only `que`; 15.90 s: only `dejarlo`; 16.30 s: only `pasar`;
        # 16.60 s: only line-2 `y`; 16.80 s: only `consentirla`.
        for at_cs, expected in ((1580, 3), (1590, 4), (1630, 5),
                                (1660, 6), (1680, 7)):
            active = [index for index, rect in enumerate(rects)
                      if rect["start"] <= at_cs < rect["end"]]
            self.assertEqual(active, [expected], "at %.2f s" % (at_cs / 100.0))
        # First four words are on line 1, the last four on line 2; rectangles
        # never leak to the other line or to earlier words.
        self.assertEqual([rect["y"] for rect in rects],
                         [1268.54] * 6 + [1316.54] * 2)
        self.assertEqual(text[0][9], "y ahora tengo que dejarlo pasar\\Ny consentirla")
        # No two rectangles are active at the same time and the events tile
        # the cue exactly (15.02 -> 17.36) with positive durations.
        for index in range(len(rects) - 1):
            self.assertEqual(rects[index]["end"], rects[index + 1]["start"])
        self.assertEqual(rects[0]["start"], 1502)
        self.assertEqual(rects[-1]["end"], 1736)

    def test_gap_and_trailing_padding_are_plain(self):
        cue = {"start": 0.0, "end": 3.0, "text": "uno dos tres", "words": [
            {"text": "uno", "start": 0.4, "end": 0.8},
            {"text": "dos", "start": 1.5, "end": 1.9},
            {"text": "tres", "start": 1.9, "end": 2.2},
        ]}
        background, text, _ass = self.rows(cue)
        self.assertEqual([(rect["start"], rect["end"])
                          for rect in ass_rect_events(background)],
                         [(40, 80), (150, 190), (190, 220)])
        # Leading padding (0.00-0.40), the 0.80-1.50 gap and trailing padding
        # (2.20-3.00) have no layer-0 event at all.
        self.assertEqual(len(text), 1)
        self.assertEqual(text[0][1], "0:00:00.00")
        self.assertEqual(text[0][2], "0:00:03.00")

    def test_overlaps_ties_and_zero_duration_words_are_deterministic(self):
        cue = {"start": 0.0, "end": 3.0, "text": "a b c d e f", "words": [
            {"text": "a", "start": 0.0, "end": 1.0},
            {"text": "b", "start": 0.9, "end": 1.9},   # overlaps a
            {"text": "c", "start": 1.5, "end": 1.5},   # zero duration
            {"text": "d", "start": 1.6, "end": 1.4},   # inverted span
            {"text": "e", "start": 2.0, "end": 2.0},   # zero duration
            {"text": "f", "start": 2.0, "end": 2.4},
        ]}
        background, text, _ass = self.rows(cue)
        rects = ass_rect_events(background)
        # a is truncated at b's start; zero/inverted words emit nothing; f
        # wins the tie with e at 2.00 s.  No event has <=0 duration or overlaps.
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects],
                         [(0, 90), (90, 150), (200, 240)])
        for index in range(len(rects) - 1):
            self.assertLessEqual(rects[index]["end"], rects[index + 1]["start"])
        self.assertEqual(text[0][9], "a b c d e f")

        tied = {"start": 0.0, "end": 1.0, "text": "x y", "words": [
            {"text": "x", "start": 0.0, "end": 0.5},
            {"text": "y", "start": 0.0, "end": 0.5},
        ]}
        background, text, _ass = self.rows(tied)
        rects = ass_rect_events(background)
        # Identical starts: only the later word in text order highlights.
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects],
                         [(0, 50)])
        self.assertEqual(text[0][9], "x y")
        # The surviving rectangle sits on `y` (the second word), not on `x`.
        self.assertEqual((rects[0]["x"], rects[0]["width"],
                          rects[0]["y"], rects[0]["height"]),
                         (537.62, 32.12, 1316.54, 48.0))

    def test_multiline_geometry_puts_the_rectangle_on_the_active_line(self):
        cue = {"start": 0.0, "end": 1.2,
               "text": "uno dos tres cuatro cinco seis",
               "words": [
                   {"text": "uno", "start": 0.0, "end": 0.2},
                   {"text": "dos", "start": 0.2, "end": 0.4},
                   {"text": "tres", "start": 0.4, "end": 0.6},
                   {"text": "cuatro", "start": 0.6, "end": 0.8},
                   {"text": "cinco", "start": 0.8, "end": 1.0},
                   {"text": "seis", "start": 1.0, "end": 1.2},
               ]}
        style = {"max_line_chars": 17, "max_lines": 2}
        background, text, _ass = self.rows(cue, style=style)
        rects = ass_rect_events(background)
        self.assertEqual(text[0][9], "uno dos tres\\Ncuatro cinco seis")
        # Exactly one rectangle per state (no line-2 leak while line 1 plays).
        self.assertEqual(len(rects), 6)
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects],
                         [(0, 20), (20, 40), (40, 60),
                          (60, 80), (80, 100), (100, 120)])
        # Three words on each line: line 1 y=1268.54, line 2 y=1316.54; the
        # block is always one font size (48 px) tall.
        self.assertEqual([rect["y"] for rect in rects],
                         [1268.54] * 3 + [1316.54] * 3)
        self.assertEqual({rect["height"] for rect in rects}, {48.0})
        self.assertEqual(
            [round(rect["x"], 2) for rect in rects],
            [431.51, 501.76, 570.87, 394.07, 507.72, 605.14])
        self.assertEqual(
            [round(rect["width"], 2) for rect in rects],
            [75.59, 74.45, 77.61, 118.98, 102.76, 80.79])

    def test_long_hard_broken_word_gets_one_rectangle_per_line(self):
        cue = {"start": 0.0, "end": 1.0, "text": "supercalifragilistico",
               "words": [{"text": "supercalifragilistico",
                          "start": 0.0, "end": 1.0}]}
        style = {"max_line_chars": 10, "max_lines": 2}
        background, text, _ass = self.rows(cue, style=style)
        self.assertEqual(text[0][9], "supercalif\\Nragilistic o")
        rects = ass_rect_events(background)
        # The single word spans both lines: one event interval, two rectangles.
        self.assertEqual(len(rects), 2)
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects],
                         [(0, 100), (0, 100)])
        self.assertEqual([rect["y"] for rect in rects], [1268.54, 1316.54])
        self.assertEqual([(rect["x"], rect["width"]) for rect in rects],
                         [(451.77, 176.46), (447.79, 184.42)])

    def test_font_size_scales_rectangle_and_padding(self):
        cue = {"start": 0.0, "end": 1.0, "text": "hola mundo", "words": [
            {"text": "hola", "start": 0.1, "end": 0.5},
            {"text": "mundo", "start": 0.5, "end": 0.9},
        ]}
        background, _text, _ass = self.rows(cue, style={"font_size": 36})
        rects = ass_rect_events(background)
        self.assertEqual([(rect["start"], rect["end"]) for rect in rects],
                         [(10, 50), (50, 90)])
        # 36 px style: block height 36 (0.70 + 0.30), top 1327.40, baseline
        # 1352.60; horizontal padding 5.40 px per side.
        self.assertEqual([(rect["x"], rect["y"], rect["width"], rect["height"])
                          for rect in rects],
                         [(462.46, 1327.40, 63.23, 36.0),
                          (521.69, 1327.40, 95.85, 36.0)])

    def test_duration_clipping_and_style_requirements(self):
        cue = {"start": 0.0, "end": 3.0, "text": "hola mundo", "words": [
            {"text": "hola", "start": 0.2, "end": 0.8},
            {"text": "mundo", "start": 1.5, "end": 2.5},
        ]}
        background, text, _ass = self.rows(cue, duration_s=2.0)
        self.assertEqual([(rect["start"], rect["end"])
                          for rect in ass_rect_events(background)],
                         [(20, 80), (150, 200)])
        self.assertEqual(text[0][2], "0:00:02.00")

        words_cue = {"start": 0.0, "end": 1.0, "text": "hola", "words": [
            {"text": "hola", "start": 0.0, "end": 1.0}]}
        with self.assertRaises(st.SubtitleError):
            st.format_ass([{"start": 0.0, "end": 1.0, "text": "hola"}],
                          highlight=self.CURRENT)
        for style in ({"font": "Arial"}, {"alignment": 1}, {"bold": True}):
            with self.assertRaises(st.SubtitleError, msg=repr(style)):
                st.format_ass([words_cue], style=style, highlight=self.CURRENT)

    def test_old_modes_unchanged_and_sidecars_stay_byte_identical(self):
        words = ["uno", "dos", "tres", "cuatro", "seis"]
        items = [(word, index * 0.2, (index + 1) * 0.2)
                 for index, word in enumerate(words)]
        transcript = make_transcript(seg(0.0, 1.0, " ".join(words), items))
        style = {"max_line_chars": 12, "max_lines": 2, "max_cue_chars": 62,
                 "min_cue_duration_s": 0.1}
        tracks = st.build_cue_tracks(transcript, duration_s=1.0, style=style)
        plain_ass = st.format_ass(tracks, style=style)
        karaoke_ass = st.format_ass(tracks, style=style,
                                    highlight={"mode": "karaoke", "color": "#39FF14"})
        marker_ass = st.format_ass(tracks, style=style, highlight=MarkerFormatTests.MARKER)
        current_ass = st.format_ass(tracks, style=style, highlight=self.CURRENT)
        # Legacy modes keep their own renderers: no vector rectangles leak in.
        self.assertNotIn("\\p1", karaoke_ass)
        self.assertNotIn("\\p1", marker_ass)
        self.assertIn("{\\1c&H14FF39&}", karaoke_ass)
        self.assertIn("\\bord12", marker_ass)
        self.assertIn("\\p1", current_ass)
        # The layer-1 lettering of marker_current is the plain formatter's text
        # event, only moved to layer 1 (same times, same wrap, same escapes).
        plain_rows = ass_dialogues(plain_ass)
        current_rows = ass_dialogues(current_ass)
        current_text = [row for row in current_rows if row[0] == "1"]
        self.assertEqual(len(plain_rows), len(current_text))
        self.assertEqual([row[1:] for row in plain_rows],
                         [row[1:] for row in current_text])

        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        plain = st.write_caption_files(tracks, os.path.join(handle.name, "plain"),
                                       style=style, want_ass=True, duration_s=1.0)
        current = st.write_caption_files(tracks, os.path.join(handle.name, "current"),
                                         style=style, want_ass=True,
                                         duration_s=1.0, highlight=self.CURRENT)
        self.assertEqual(read_bytes(plain["srt"]), read_bytes(current["srt"]))
        self.assertEqual(read_bytes(plain["vtt"]), read_bytes(current["vtt"]))
        self.assertNotEqual(read_bytes(plain["ass"]), read_bytes(current["ass"]))
        self.assertIn("\\p1", read_text(current["ass"]))
        self.assertNotIn("\\p1", read_text(plain["ass"]))
        # Same input renders the same bytes (deterministic layout).
        self.assertEqual(current_ass,
                         st.format_ass(tracks, style=style, highlight=self.CURRENT))


# --------------------------------------------------------------------------
# writers


class WriterTests(CaptionCase):
    def setUp(self):
        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        self.out = handle.name
        self.cues = [
            {"start": 0.0, "end": 1.5, "text": "Hola mundo"},
            {"start": 2.0, "end": 3.0, "text": "Segunda frase"},
        ]

    def test_write_sidecars_names_paths_and_contents(self):
        paths = st.write_sidecars(self.cues, self.out)
        self.assertEqual(set(paths), {"srt", "vtt"})
        self.assertEqual(paths["srt"], os.path.join(self.out, "captions.es.srt"))
        self.assertEqual(paths["vtt"], os.path.join(self.out, "captions.es.vtt"))
        for path in paths.values():
            self.assertTrue(os.path.isfile(path))
        srt_bytes = read_bytes(paths["srt"])
        self.assertNotIn(b"\r", srt_bytes)
        self.assertTrue(srt_bytes.startswith(b"1\n"))
        self.assertTrue(srt_bytes.endswith(b"\n"))
        self.assertEqual(srt_bytes.decode("utf-8"), st.format_srt(self.cues))
        self.assertEqual(read_text(paths["vtt"]), st.format_vtt(self.cues))
        self.assertTrue(read_text(paths["vtt"]).startswith("WEBVTT\n\n"))
        self.assertFalse(os.path.exists(os.path.join(self.out, "captions.ass")))

    def test_write_caption_files_optional_ass(self):
        paths = st.write_caption_files(self.cues, self.out, want_ass=False)
        self.assertEqual(set(paths), {"srt", "vtt"})
        self.assertFalse(os.path.exists(os.path.join(self.out, "captions.ass")))

        paths = st.write_caption_files(self.cues, self.out, want_ass=True)
        self.assertEqual(set(paths), {"srt", "vtt", "ass"})
        self.assertEqual(paths["ass"], os.path.join(self.out, "captions.ass"))
        self.assertEqual(read_text(paths["ass"]), st.format_ass(self.cues))
        self.assertTrue(paths["ass"].endswith("captions.ass"))

    def test_language_token_in_sidecar_names_and_validation(self):
        paths = st.write_sidecars(self.cues, self.out, language="es-MX")
        self.assertEqual(os.path.basename(paths["srt"]), "captions.es-MX.srt")
        self.assertEqual(os.path.basename(paths["vtt"]), "captions.es-MX.vtt")
        ass_paths = st.write_caption_files(self.cues, self.out, language="es-MX",
                                           want_ass=True)
        self.assertEqual(os.path.basename(ass_paths["ass"]), "captions.ass")

        bad_dir = os.path.join(self.out, "bad-language")
        for bad in ("../evil", "es/mx", "es mx", "", "es.srt", "..", None, 5):
            with self.subTest(language=bad):
                with self.assertRaises(st.SubtitleError):
                    st.write_sidecars(self.cues, bad_dir, language=bad)
        self.assertFalse(os.path.exists(bad_dir))

    def test_writer_clips_to_duration(self):
        cues = [
            {"start": 0.0, "end": 1.5, "text": "uno"},
            {"start": 1.5, "end": 4.0, "text": "dos"},
        ]
        paths = st.write_caption_files(cues, self.out, duration_s=2.0, want_ass=True)
        srt = read_text(paths["srt"])
        self.assertIn("00:00:01,500 --> 00:00:02,000", srt)
        self.assertNotIn("00:00:04,000", srt)
        rows = ass_dialogues(read_text(paths["ass"]))
        self.assertEqual(rows[-1][2], "0:00:02.00")
        self.assertEqual(len(rows), 2)

        # A cue whose start is exactly at the bound has no display time left.
        paths = st.write_sidecars(cues, os.path.join(self.out, "half"),
                                  duration_s=1.5)
        blocks = parse_srt(read_text(paths["srt"]))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["text"], "uno")

    def test_writer_empty_cues_and_nested_out_dir(self):
        nested = os.path.join(self.out, "a", "b")
        paths = st.write_caption_files([], nested, want_ass=True)
        self.assertTrue(os.path.isdir(nested))
        self.assertEqual(read_text(paths["srt"]), "")
        self.assertEqual(read_text(paths["vtt"]), "WEBVTT\n")
        self.assertIn("[Events]", read_text(paths["ass"]))
        self.assertTrue(all(os.path.isfile(path) for path in paths.values()))

    def test_writing_is_deterministic(self):
        first = st.write_caption_files(self.cues, os.path.join(self.out, "one"),
                                       want_ass=True)
        second = st.write_caption_files(self.cues, os.path.join(self.out, "two"),
                                        want_ass=True)
        self.assertEqual(set(first), set(second))
        for key in first:
            self.assertEqual(read_bytes(first[key]), read_bytes(second[key]))
            self.assertNotIn(b"\r", read_bytes(first[key]))

    def test_writer_accepts_generator_of_cues(self):
        paths = st.write_sidecars((cue for cue in self.cues), self.out)
        self.assertEqual(read_text(paths["srt"]), st.format_srt(self.cues))


# --------------------------------------------------------------------------
# command line


class CliTests(unittest.TestCase):
    def setUp(self):
        handle = tempfile.TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        self.tmp = handle.name
        self.transcript = {
            "schema": "coreback.transcript/v1",
            "language": "es",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "hola",
                 "words": [{"word": "hola", "start": 0.0, "end": 1.0}]},
                {"start": 3.0, "end": 4.0, "text": "mundo",
                 "words": [{"word": "mundo", "start": 3.0, "end": 4.0}]},
            ],
        }
        self.transcript_path = os.path.join(self.tmp, "transcript.json")
        with open(self.transcript_path, "w", encoding="utf-8") as handle:
            json.dump(self.transcript, handle, ensure_ascii=False)

    def run_cli(self, *args, cwd=None):
        return subprocess.run(
            [sys.executable, os.path.join(PROJECT_DIR, "subtitles.py")] + list(args),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=cwd or PROJECT_DIR)

    def test_cli_writes_sidecars_and_prints_one_json_summary(self):
        out = os.path.join(self.tmp, "out")
        result = self.run_cli("--transcript", self.transcript_path,
                              "--offset", "40.441", "--ranges", "40.941-44.0",
                              "--out-dir", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        summary = json.loads(lines[0])
        expected = st.build_cues(self.transcript, offset_s=40.441,
                                 ranges=[(40.941, 44.0)])
        self.assertEqual(summary["tool"], st.TOOL)
        self.assertEqual(summary["language"], "es")
        self.assertEqual(summary["cue_count"], 2)
        self.assertEqual(summary["cue_count"], len(expected))
        self.assertEqual(summary["duration_s"],
                         st.timeline_duration(self.transcript, offset_s=40.441,
                                              ranges=[(40.941, 44.0)]))
        self.assertEqual(summary["first_cue_s"], expected[0]["start"])
        self.assertEqual(summary["last_cue_end_s"], expected[-1]["end"])
        self.assertEqual(summary["files"], {
            "srt": os.path.join(out, "captions.es.srt"),
            "vtt": os.path.join(out, "captions.es.vtt"),
        })
        self.assertEqual(read_text(summary["files"]["srt"]), st.format_srt(expected))
        self.assertEqual(read_text(summary["files"]["vtt"]), st.format_vtt(expected))
        self.assertFalse(os.path.exists(os.path.join(out, "captions.ass")))

    def test_cli_ass_style_file_report_and_hashes(self):
        style = {"max_line_chars": 12, "max_lines": 2, "bold": False, "font_size": 40}
        style_path = os.path.join(self.tmp, "style.json")
        with open(style_path, "w", encoding="utf-8") as handle:
            json.dump(style, handle)
        out = os.path.join(self.tmp, "out")
        report = os.path.join(self.tmp, "report.json")
        result = self.run_cli("--transcript", self.transcript_path,
                              "--duration", "6.0", "--out-dir", out,
                              "--language", "es-MX", "--ass",
                              "--style", style_path, "--report", report)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout.strip())
        self.assertEqual(set(summary["files"]), {"srt", "vtt", "ass"})
        self.assertEqual(os.path.basename(summary["files"]["ass"]), "captions.ass")
        self.assertEqual(os.path.basename(summary["files"]["srt"]), "captions.es-MX.srt")
        self.assertEqual(summary["report"], report)
        self.assertEqual(summary["cue_count"], 2)

        with open(report, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        self.assertEqual(doc["schema"], "viditor.caption-report/v1")
        self.assertEqual(doc["tool"], st.TOOL)
        self.assertEqual(doc["language"], "es-MX")
        self.assertEqual(doc["offset_s"], 0.0)
        self.assertIsNone(doc["ranges"])
        self.assertEqual(doc["target_duration_s"], 6.0)
        self.assertEqual(doc["cue_count"], 2)
        self.assertEqual(set(doc["checks"]),
                         {"cues_positive", "cues_sorted", "cues_non_overlapping",
                          "cues_within_duration", "all_ok"})
        self.assertTrue(doc["checks"]["all_ok"], doc["checks"])
        self.assertEqual(doc["style"]["font_size"], 40.0)
        self.assertFalse(doc["style"]["bold"])
        self.assertEqual(doc["cues"],
                         st.build_cues(self.transcript, duration_s=6.0, style=style))
        self.assertEqual(doc["transcript_sha256"],
                         hashlib.sha256(read_bytes(self.transcript_path)).hexdigest())
        self.assertEqual(set(doc["files"]), {"srt", "vtt", "ass"})
        for key, entry in doc["files"].items():
            path = summary["files"][key]
            data = read_bytes(path)
            self.assertEqual(entry["path"], path)
            self.assertEqual(entry["size_bytes"], len(data))
            self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        ass = read_text(summary["files"]["ass"])
        self.assertIn("Style: Default,Roboto Medium,40,", ass)
        # the custom bold:false and font_size:40 really reach the ASS style
        style_line = next(line for line in ass.splitlines() if line.startswith("Style: "))
        fields = style_line[len("Style: "):].split(",")
        names = next(line for line in ass.splitlines()
                     if line.startswith("Format: Name, Fontname"))[len("Format: "):].split(", ")
        lookup = dict(zip(names, fields))
        self.assertEqual(lookup["Fontname"], "Roboto Medium")
        self.assertEqual(lookup["Fontsize"], "40")
        self.assertEqual(lookup["Bold"], "0")
        self.assertEqual(lookup["PrimaryColour"], "&H00FFFFFF")

    def test_cli_inline_style_json(self):
        style = {"min_cue_duration_s": 3.0}
        out = os.path.join(self.tmp, "inline")
        result = self.run_cli("--transcript", self.transcript_path,
                              "--duration", "6", "--out-dir", out,
                              "--style", '{"min_cue_duration_s": 3.0}')
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout.strip())
        expected = st.build_cues(self.transcript, duration_s=6.0, style=style)
        self.assertEqual(expected, [
            {"start": 0.0, "end": 3.0, "text": "hola"},
            {"start": 3.0, "end": 6.0, "text": "mundo"},
        ])
        self.assertEqual(summary["cue_count"], 2)
        self.assertEqual(summary["last_cue_end_s"], 6.0)
        self.assertEqual(read_text(summary["files"]["srt"]),
                         st.format_srt(expected, style=style))

    def test_cli_default_out_dir_is_the_current_directory(self):
        work = os.path.join(self.tmp, "cwd")
        os.makedirs(work)
        result = self.run_cli("--transcript", self.transcript_path,
                              "--duration", "6", cwd=work)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout.strip())
        self.assertEqual(summary["files"]["srt"],
                         os.path.join(".", "captions.es.srt"))
        self.assertTrue(os.path.isfile(os.path.join(work, "captions.es.srt")))
        self.assertTrue(os.path.isfile(os.path.join(work, "captions.es.vtt")))

    def test_cli_empty_transcript_succeeds_with_zero_cues(self):
        path = os.path.join(self.tmp, "empty.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"segments": []}, handle)
        out = os.path.join(self.tmp, "empty-out")
        result = self.run_cli("--transcript", path, "--out-dir", out, "--ass")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout.strip())
        self.assertEqual(summary["cue_count"], 0)
        self.assertIsNone(summary["first_cue_s"])
        self.assertIsNone(summary["last_cue_end_s"])
        self.assertEqual(summary["duration_s"], 0.0)
        self.assertEqual(read_text(summary["files"]["srt"]), "")
        self.assertEqual(read_text(summary["files"]["vtt"]), "WEBVTT\n")
        self.assertEqual(read_text(summary["files"]["ass"]), st.format_ass([]))

    def test_cli_bad_inputs_exit_2_without_writing(self):
        out = os.path.join(self.tmp, "badout")
        cases = [
            ("--transcript", os.path.join(self.tmp, "missing.json"), "--out-dir", out),
            ("--transcript", self.transcript_path, "--ranges", "abc", "--out-dir", out),
            ("--transcript", self.transcript_path, "--ranges", "5-2", "--out-dir", out),
            ("--transcript", self.transcript_path,
             "--style", os.path.join(self.tmp, "missing-style.json"), "--out-dir", out),
            ("--transcript", self.transcript_path, "--style", "{not json}",
             "--out-dir", out),
            ("--transcript", self.transcript_path, "--language", "../evil",
             "--out-dir", out),
        ]
        for args in cases:
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("error:", result.stderr)
                self.assertEqual(result.stdout.strip(), "")
        self.assertFalse(os.path.exists(out))

    def test_cli_karaoke_highlight_ass_report_and_refusals(self):
        out = os.path.join(self.tmp, "hi-out")
        report = os.path.join(self.tmp, "hi-report.json")
        highlight = json.dumps({"mode": "karaoke", "color": "#39FF14"})
        result = self.run_cli(
            "--transcript", self.transcript_path, "--duration", "6.0",
            "--out-dir", out, "--ass", "--highlight", highlight,
            "--report", report)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout.strip())
        self.assertEqual(summary["highlight"],
                         {"mode": "karaoke", "color": "#39FF14"})
        self.assertEqual(set(summary["files"]), {"srt", "vtt", "ass"})
        ass = read_text(summary["files"]["ass"])
        self.assertIn("{\\1c&H14FF39&}", ass)
        with open(report, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        self.assertEqual(doc["highlight"], {"mode": "karaoke", "color": "#39FF14"})
        self.assertEqual(doc["style"]["name"], "shorts_portrait_v3")
        self.assertEqual(doc["style"]["outline_color"], "#D24DFF")
        self.assertTrue(doc["checks"]["all_ok"])
        self.assertTrue(all("words" in cue for cue in doc["cues"]))
        self.assertEqual([word["text"] for cue in doc["cues"] for word in cue["words"]],
                         ["hola", "mundo"])

        bad_out = os.path.join(self.tmp, "hi-bad-out")
        no_ass = self.run_cli(
            "--transcript", self.transcript_path, "--out-dir", bad_out,
            "--highlight", highlight)
        self.assertEqual(no_ass.returncode, 2)
        self.assertIn("requires --ass", no_ass.stderr)
        bad = self.run_cli(
            "--transcript", self.transcript_path, "--out-dir", bad_out, "--ass",
            "--highlight", '{"mode":"bounce","color":"#39FF14"}')
        self.assertEqual(bad.returncode, 2)
        self.assertIn("highlight.mode", bad.stderr)
        self.assertFalse(os.path.exists(bad_out))

    def test_cli_range_report_fields(self):
        out = os.path.join(self.tmp, "rout")
        report = os.path.join(self.tmp, "r.json")
        result = self.run_cli("--transcript", self.transcript_path,
                              "--offset", "40.441", "--ranges", "40.941-44.0",
                              "--out-dir", out, "--report", report)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(report, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        self.assertEqual(doc["ranges"], [{"in_s": 40.941, "out_s": 44.0}])
        self.assertEqual(doc["offset_s"], 40.441)
        self.assertEqual(doc["target_duration_s"], 3.059)
        self.assertTrue(doc["checks"]["all_ok"], doc["checks"])
        self.assertEqual(doc["transcript_sha256"],
                         hashlib.sha256(read_bytes(self.transcript_path)).hexdigest())
        self.assertEqual(doc["files"]["srt"]["path"],
                         os.path.join(out, "captions.es.srt"))
        self.assertEqual([(cue["start"], cue["end"]) for cue in doc["cues"]],
                         [(0.0, 0.8), (2.5, 3.059)])


# --------------------------------------------------------------------------
# the real B04 excerpt (skipped when the local temp fixture is absent)


@unittest.skipUnless(os.path.isfile(REAL_TRANSCRIPT),
                     "real B04 voice transcript fixture is not present")
class RealTranscriptTests(unittest.TestCase):
    OFFSET = 40.441
    RANGE = (379.441, 411.841)
    DURATION = 32.4

    @classmethod
    def setUpClass(cls):
        cls.transcript = st.load_transcript(REAL_TRANSCRIPT)
        cls.cues = st.build_cues(cls.transcript, offset_s=cls.OFFSET,
                                 ranges=[{"in_s": cls.RANGE[0],
                                          "out_s": cls.RANGE[1]}],
                                 duration_s=cls.DURATION)

    def test_b04_shape_and_cue_count_match_the_design_example(self):
        self.assertEqual(self.transcript.get("schema"), "coreback.transcript/v1")
        self.assertEqual(len(self.cues), 11)
        for cue in self.cues:
            self.assertGreater(cue["end"], cue["start"])
            self.assertGreaterEqual(cue["start"], 0.0)
            self.assertLessEqual(cue["end"], self.DURATION)
            self.assertLessEqual(len(cue["text"]), 62)
            self.assertLessEqual(round(cue["end"] - cue["start"], 3), 5.0)
        for earlier, later in zip(self.cues, self.cues[1:]):
            self.assertLessEqual(earlier["end"], later["start"])
        self.assertEqual(self.cues[0], {
            "start": 0.24, "end": 2.8, "text": "Bueno, la mujer logró hacer"})
        self.assertEqual(self.cues[-1], {
            "start": 30.51, "end": 32.13,
            "text": "Y que tienen poco o no lo control..."})

    def test_b04_preserves_every_asr_word_in_the_range(self):
        selected = []
        for segment in self.transcript["segments"]:
            start = segment["start"] + self.OFFSET
            end = segment["end"] + self.OFFSET
            if end > self.RANGE[0] and start < self.RANGE[1]:
                selected.extend(word["word"].strip() for word in segment["words"])
        spoken = [word for word in selected if word]
        out_words = text_words(self.cues)
        self.assertEqual(out_words, spoken)
        self.assertEqual(len(spoken), 71)
        joined = " ".join(out_words)
        for token in ("espectáculo", "esposo", "situación", "control..."):
            self.assertIn(token, joined)

    def test_b04_sidecars_and_ass_are_consistent_with_the_cues(self):
        with tempfile.TemporaryDirectory() as out:
            paths = st.write_caption_files(self.cues, out, language="es",
                                           want_ass=True, duration_s=self.DURATION)
            srt = read_text(paths["srt"])
            vtt = read_text(paths["vtt"])
            ass = read_text(paths["ass"])
            self.assertNotIn("\r", srt + vtt + ass)

            srt_blocks = parse_srt(srt)
            self.assertEqual(len(srt_blocks), 11)
            self.assertEqual([block["index"] for block in srt_blocks],
                             list(range(1, 12)))
            vtt_blocks = parse_vtt(vtt)
            self.assertEqual(len(vtt_blocks), 11)
            rows = ass_dialogues(ass)
            self.assertEqual(len(rows), 11)

            for block, cue in zip(srt_blocks, self.cues):
                start_ms = int(round(cue["start"] * 1000))
                end_ms = int(round(cue["end"] * 1000))
                self.assertEqual(srt_ms(block["start"]), start_ms)
                self.assertEqual(srt_ms(block["end"]), end_ms)
                self.assertEqual(block["text"].split(), cue["text"].split())
                lines = block["text"].split("\n")
                self.assertLessEqual(len(lines), 2, cue)
                self.assertTrue(all(len(line) <= 32 for line in lines), lines)
            for block, cue in zip(vtt_blocks, self.cues):
                self.assertEqual(vtt_ms(block["start"]),
                                 int(round(cue["start"] * 1000)))
                self.assertEqual(vtt_ms(block["end"]),
                                 int(round(cue["end"] * 1000)))
                self.assertEqual(block["text"].split(), cue["text"].split())
            for row, cue in zip(rows, self.cues):
                start_ms = int(round(cue["start"] * 1000))
                end_ms = int(round(cue["end"] * 1000))
                self.assertEqual(ass_cs(row[1]), (start_ms + 5) // 10)
                self.assertEqual(ass_cs(row[2]), (end_ms + 5) // 10)
                self.assertEqual(row[3], "Default")
                lines = row[9].split("\\N")
                self.assertEqual(" ".join(lines).split(), cue["text"].split())
                self.assertLessEqual(len(lines), 2, cue)
                self.assertTrue(all(len(line) <= 32 for line in lines), lines)

    def test_full_transcript_builds_clean_cues_without_changing_a_word(self):
        cues = st.build_cues(self.transcript, offset_s=self.OFFSET)
        self.assertGreater(len(cues), 150)
        previous_end = 0.0
        for cue in cues:
            self.assertGreater(cue["end"], cue["start"])
            self.assertGreaterEqual(cue["start"], previous_end - 1e-9)
            self.assertLessEqual(cue["end"], 667.151 + 1e-9)
            self.assertLessEqual(len(cue["text"]), 62, cue["text"])
            self.assertLessEqual(round(cue["end"] - cue["start"], 3), 5.0, cue)
            previous_end = cue["end"]
        source = []
        for segment in self.transcript["segments"]:
            for word in segment.get("words") or []:
                if word["word"].strip():
                    source.append(word["word"].strip())
        self.assertEqual(text_words(cues), source)
        self.assertEqual(cues[0]["start"], 40.441)
        self.assertEqual(cues[-1]["end"],
                         st.timeline_duration(self.transcript, offset_s=self.OFFSET))
        self.assertEqual(cues[-1]["end"], 667.151)


if __name__ == "__main__":
    unittest.main(verbosity=2)
