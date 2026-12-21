#!/usr/bin/env python3
"""subtitles.py -- build caption cues from a coreback.transcript/v1 transcript.

This is the standalone caption builder shared by viditor/derive.py.  It maps
the voice transcript's timeline to a target video timeline, writes SRT, VTT and
optionally an ASS file, and never changes a word or a punctuation mark.  An
optional progressive karaoke highlight changes only the ASS colours: each word
turns the highlight colour at its spoken start and stays that colour for the
rest of its cue:

  t_source = t_transcript + offset_s            (working-master timeline)
  t_out    = concatenated edit ranges over t_source (derivative timeline)

The builder then splits long segments at word boundaries using the word
timestamps, splits at pauses longer than ``max_word_gap_s``, and enforces the
cue text/duration limits from the style.  Multi-cue splits are balanced by
character count so a segment does not end in a tiny orphan cue when earlier
words can be moved into it.  Cues are millisecond precision, sorted,
non-overlapping and inside ``[0, target_duration]``.

Three burned caption highlight modes exist (``captions.highlight.mode``):
``karaoke`` recolours spoken-word fill progressively, ``marker`` paints a
progressive glyph-following highlighter outline behind spoken words, and the
experimental ``marker_current`` paints a solid rectangular background behind
**only the word currently being spoken** (earlier words return to plain).  The
rectangle is laid out deterministically from the bundled Roboto Medium font
metrics and drawn as an ASS vector shape below the unchanged white/purple
lettering.  SRT/VTT sidecars never carry highlight styling.

Standard-library Python only; no network, no R2.  Useful as a module::

    import subtitles
    transcript = subtitles.load_transcript("transcript.json")
    cues = subtitles.build_cues(transcript, offset_s=40.441,
                                ranges=[{"in_s": 379.441, "out_s": 411.841}],
                                duration_s=32.4)
    paths = subtitles.write_sidecars(cues, "out/", language="es")

or from the command line::

    python subtitles.py --transcript transcript.json --offset 40.441 \
        --ranges "379.441-411.841" --duration 32.4 --out-dir out/ \
        [--style style.json|'{"max_cue_chars": 50}'] [--language es] \
        [--ass] [--report out/report.json]

The CLI writes captions.<language>.srt and .vtt (and captions.ass with --ass),
prints one compact JSON summary line on stdout, and exits 0; invalid input or
I/O errors exit 2 with a message on stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys

TOOL = "viditor-subtitles/1"

# Resolved default style (v3, owner feedback 2026-12-20) from
# projects/martha/docs/KARAOKE-CAPTIONS-HANDOFF.md. v1/v2 recipes already in R2
# keep their own resolved style objects and remain valid.
DEFAULT_STYLE = {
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
}

# Caption files live in the derivative's own directory, so the language is a
# plain token in a file name, never a path fragment.
LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,8}(?:[-_][A-Za-z0-9]{1,8})*$")
HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
RGB_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
HIGHLIGHT_MODES = ("karaoke", "marker", "marker_current")
DEFAULT_HIGHLIGHT = {"mode": "marker", "color": "#39FF14"}
# Marker mode paints a thick highlight behind spoken words; the padding scales
# with the caption font so compact test styles and the 48 px production style
# both look like a highlighter stroke rather than a hard glyph shadow.
MARKER_PADDING_RATIO = 0.25
# marker_current paints a solid rectangular block behind only the active word.
# The block is measured from the bundled Roboto Medium metrics: horizontal
# padding is a fraction of the font size on each side, and the rectangle spans
# from RECT_TOP_RATIO above the baseline to RECT_BOTTOM_RATIO below it (at
# 48 px: 33.6 px above and 14.4 px below -> a 48 px tall block behind the
# 35.1 px tall lowercase/ascender/descender glyph band).
RECT_PADDING_X_RATIO = 0.15
RECT_TOP_RATIO = 0.70
RECT_BOTTOM_RATIO = 0.30
# The rectangle geometry is measured with the bundled font; a different font
# has different advances and metrics, so marker_current refuses it instead of
# silently drawing the block in the wrong place.
ROBOTO_MEDIUM_FONT = "Roboto Medium"
ROBOTO_MEDIUM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "fonts", "Roboto-Medium.ttf")
_FONT_METRICS_CACHE = {}

EPS = 1e-9

# Rough reading speed used only for fallback timings when the transcript has
# no usable timing at all.  It never adjusts a timestamp that is present.
CHARS_PER_SECOND = 14.0

# Used only to break ties between equally balanced cue partitions, so a split
# can prefer a clause/sentence boundary without ever overriding the limits.
CLAUSE_PUNCTUATION = ".!?…,;:"
CLOSING_PUNCTUATION = "\"'»”’)]}"


class SubtitleError(ValueError):
    """A caption input error with a human-readable message."""


# --------------------------------------------------------------------------
# small helpers


def _num(value):
    """A finite float from a JSON number/string, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _clean_text(value):
    """Collapse whitespace only; words and punctuation are left untouched."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _ms_round(seconds):
    """Seconds -> integer milliseconds, round half up."""
    return int(math.floor(seconds * 1000.0 + 0.5 + 1e-9))


def _ms_floor(seconds):
    """Seconds -> integer milliseconds, never beyond the given instant."""
    return int(math.floor(seconds * 1000.0 + 1e-6))


def _ms_text(ms):
    """Stable seconds float for a millisecond count (0.001 precision)."""
    return round(ms / 1000.0, 3)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_color(value, fallback):
    """Return '#RRGGBB' for a valid hex colour, else the fallback."""
    if isinstance(value, str):
        text = value.strip()
        match = HEX_COLOR_RE.match(text)
        if match:
            digits = match.group(1)
            if len(digits) == 3:
                digits = "".join(ch * 2 for ch in digits)
            return "#" + digits.upper()
    return fallback


def resolve_highlight(highlight):
    """Return None for plain captions, or a validated highlight object.

    The optional recipe object is
    ``{"mode": "karaoke"|"marker"|"marker_current", "color": "#RRGGBB"}``.
    ``karaoke`` changes the interior fill of spoken words; ``marker`` keeps the
    lettering white and paints a progressive highlighter outline behind spoken
    words; ``marker_current`` keeps the lettering white and paints a solid
    rectangular background behind only the currently spoken word.  Absent/None
    means plain captions.  Both fields are required when present; the colour is
    normalised to uppercase and only the two contract fields are kept so extra
    recipe noise cannot affect rendering or reports.
    """
    if highlight is None:
        return None
    if not isinstance(highlight, dict):
        raise SubtitleError("highlight: expected an object or null")
    mode = highlight.get("mode")
    if mode not in HIGHLIGHT_MODES:
        raise SubtitleError("highlight.mode: must be %s"
                            % " or ".join(repr(item) for item in HIGHLIGHT_MODES))
    color = highlight.get("color")
    if not isinstance(color, str) or not RGB_COLOR_RE.match(color):
        raise SubtitleError("highlight.color: must be #RRGGBB")
    return {"mode": mode, "color": color.upper()}


def _num_text(value):
    """Format a style number for ASS (integers without a decimal point)."""
    number = _num(value)
    if number is None:
        return "0"
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return ("%.3f" % number).rstrip("0").rstrip(".")


# --------------------------------------------------------------------------
# style resolution


def resolve_style(style=None):
    """Return a full style dict: defaults overlaid with *style*.

    *style* may be None, a mapping with any subset of DEFAULT_STYLE's keys, or
    the built-in preset name.  The mapping is never mutated and invalid values
    for known keys fall back to the defaults.  Unknown keys are kept.
    """
    resolved = dict(DEFAULT_STYLE)
    if style is None:
        return resolved
    if isinstance(style, str):
        if style == DEFAULT_STYLE["name"]:
            return resolved
        raise SubtitleError("style: unknown preset %r (built in: %r)"
                            % (style, DEFAULT_STYLE["name"]))
    if not isinstance(style, dict):
        raise SubtitleError("style: expected an object, a preset name or null")
    for key, value in style.items():
        resolved[key] = value

    for key in ("name", "font"):
        value = resolved.get(key)
        if isinstance(value, str):
            value = " ".join(value.replace(",", " ").split())
            resolved[key] = value or DEFAULT_STYLE[key]
        else:
            resolved[key] = DEFAULT_STYLE[key]
    for key in ("primary_color", "outline_color"):
        resolved[key] = _normalize_color(resolved.get(key), DEFAULT_STYLE[key])

    bold = resolved.get("bold")
    if isinstance(bold, (int, float)) and not isinstance(bold, bool):
        bold = bool(bold)
    if not isinstance(bold, bool):
        bold = DEFAULT_STYLE["bold"]
    resolved["bold"] = bold

    font_size = _num(resolved.get("font_size"))
    if font_size is None or font_size <= 0:
        font_size = DEFAULT_STYLE["font_size"]
    resolved["font_size"] = font_size

    for key in ("outline", "shadow"):
        value = _num(resolved.get(key))
        if value is None or value < 0:
            value = DEFAULT_STYLE[key]
        resolved[key] = value

    for key in ("margin_l", "margin_r", "margin_v"):
        value = _num(resolved.get(key))
        if value is None or value < 0:
            value = DEFAULT_STYLE[key]
        resolved[key] = int(round(value))

    alignment = _num(resolved.get("alignment"))
    if alignment is None or alignment != int(alignment) or not 1 <= int(alignment) <= 9:
        alignment = DEFAULT_STYLE["alignment"]
    resolved["alignment"] = int(alignment)

    for key in ("max_line_chars", "max_lines", "max_cue_chars"):
        value = _num(resolved.get(key))
        if value is None or value < 1:
            value = DEFAULT_STYLE[key]
        resolved[key] = int(round(value))

    for key in ("max_cue_duration_s", "max_word_gap_s"):
        value = _num(resolved.get(key))
        if value is None or value <= 0:
            value = DEFAULT_STYLE[key]
        resolved[key] = value

    value = _num(resolved.get("min_cue_duration_s"))
    if value is None or value < 0:
        value = DEFAULT_STYLE["min_cue_duration_s"]
    resolved["min_cue_duration_s"] = value

    return resolved


# --------------------------------------------------------------------------
# transcript loading and token extraction


def load_transcript(path):
    """Read a coreback.transcript/v1 JSON file and return the dict.

    Raises SubtitleError (a ValueError) when the file cannot be read, is not
    JSON, or does not carry a ``segments`` list.
    """
    try:
        filename = os.fspath(path)
    except TypeError as exc:
        raise SubtitleError("transcript: expected a file path: %s" % exc)
    try:
        with open(filename, "r", encoding="utf-8-sig") as handle:
            doc = json.load(handle)
    except OSError as exc:
        raise SubtitleError("cannot read transcript %s: %s" % (filename, exc))
    except ValueError as exc:
        raise SubtitleError("transcript %s is not valid JSON: %s" % (filename, exc))
    if not isinstance(doc, dict):
        raise SubtitleError("transcript %s: top-level JSON must be an object" % filename)
    if not isinstance(doc.get("segments"), list):
        raise SubtitleError("transcript %s: segments must be a list" % filename)
    return doc


def _segment_default_duration(text, style):
    estimate = len(text) / CHARS_PER_SECOND
    low = max(0.05, float(style["min_cue_duration_s"]))
    high = float(style["max_cue_duration_s"])
    if high < low:
        high = low
    return max(low, min(high, estimate))


def _word_default_duration(text):
    return max(0.08, min(0.8, len(text) / CHARS_PER_SECOND))


def _next_word_time(words, index, key):
    for position in range(index + 1, len(words)):
        value = words[position].get(key)
        if value is not None:
            return value
    return None


def _resolve_word_tokens(parsed, seg_start, seg_end, cursor):
    """Fill gaps in word timing from neighbours / segment bounds / estimates.

    The word order is text order and is never sorted or changed.  Each input
    entry is {"text", "start" (or None), "end" (or None)}.
    """
    anchor_end = None
    if seg_end is not None and (seg_start is None or seg_end > seg_start):
        anchor_end = seg_end
    resolved = []
    prev_end = None
    for index, word in enumerate(parsed):
        start = word["start"]
        end = word["end"]
        if start is None:
            if prev_end is not None:
                start = prev_end
            elif seg_start is not None:
                start = seg_start
            else:
                next_start = _next_word_time(parsed, index, "start")
                start = next_start if next_start is not None else cursor
        if end is None or end <= start:
            # A zero/negative/invalid end borrows the next word's boundary
            # first (the real ASR repeats a boundary on zero-length words),
            # then the segment end, then a short reading-time estimate.
            next_start = _next_word_time(parsed, index, "start")
            next_end = _next_word_time(parsed, index, "end")
            if next_start is not None and next_start > start:
                end = next_start
            elif next_end is not None and next_end > start:
                end = next_end
            elif anchor_end is not None and anchor_end > start:
                end = anchor_end
            else:
                end = start + _word_default_duration(word["text"])
        resolved.append({"text": word["text"], "start": start, "end": end})
        prev_end = end
    return resolved


def _extract_segment_tokens(segments, style):
    """Turn transcript segments into lists of sanitised word tokens.

    Every usable segment yields a token list; a wordless segment falls back to
    one token per whitespace-separated word with times spread over the segment
    span.  Segments without text are skipped.  Missing or nonsensical timing
    falls back to neighbours, segment bounds or a short reading-time estimate;
    no input shape can raise here.
    """
    result = []
    cursor = 0.0
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        raw_words = segment.get("words")
        parsed = []
        if isinstance(raw_words, list):
            for word in raw_words:
                if not isinstance(word, dict):
                    continue
                text = _clean_text(word.get("word"))
                if not text:
                    text = _clean_text(word.get("text"))
                if not text:
                    continue
                parsed.append({
                    "text": text,
                    "start": _num(word.get("start")),
                    "end": _num(word.get("end")),
                })
        seg_start = _num(segment.get("start"))
        seg_end = _num(segment.get("end"))
        seg_text = _clean_text(segment.get("text"))
        if not parsed and not seg_text:
            continue

        if parsed:
            tokens = _resolve_word_tokens(parsed, seg_start, seg_end, cursor)
            cursor = max(cursor, max(token["end"] for token in tokens))
            result.append(tokens)
            continue

        estimate = _segment_default_duration(seg_text, style)
        if seg_start is not None and seg_end is not None and seg_end > seg_start:
            start, end = seg_start, seg_end
        elif seg_start is not None:
            start, end = seg_start, seg_start + estimate
        elif seg_end is not None:
            end = seg_end
            start = max(0.0, end - estimate)
            if end <= start:
                end = start + estimate
        else:
            start = max(0.0, cursor)
            end = start + estimate
        if start < 0:
            start = 0.0
        if end <= start:
            end = start + estimate

        pieces = seg_text.split()
        weights = [len(piece) + 1 for piece in pieces]
        total = float(sum(weights)) or 1.0
        span = end - start
        tokens = []
        at = start
        for index, piece in enumerate(pieces):
            if index == len(pieces) - 1:
                token_end = end
            else:
                token_end = at + span * (weights[index] / total)
            tokens.append({"text": piece, "start": at, "end": token_end})
            at = token_end
        cursor = max(cursor, end)
        result.append(tokens)
    return result


# --------------------------------------------------------------------------
# build_cues


def _normalize_ranges(ranges):
    """None -> None; list of dicts/pairs -> list of (in_s, out_s) floats."""
    if ranges is None:
        return None
    if isinstance(ranges, (str, bytes, dict)):
        raise SubtitleError("ranges: expected a list of {in_s, out_s} objects or (in_s, out_s) pairs")
    try:
        items = list(ranges)
    except TypeError:
        raise SubtitleError("ranges: expected a list of {in_s, out_s} objects or (in_s, out_s) pairs")
    normalized = []
    for index, item in enumerate(items):
        if isinstance(item, dict):
            in_s = _num(item.get("in_s"))
            out_s = _num(item.get("out_s"))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            in_s = _num(item[0])
            out_s = _num(item[1])
        else:
            raise SubtitleError("ranges[%d]: expected {in_s, out_s} or (in_s, out_s)" % index)
        if in_s is None or out_s is None:
            raise SubtitleError("ranges[%d]: in_s and out_s must be finite numbers" % index)
        if out_s <= in_s:
            raise SubtitleError("ranges[%d]: out_s (%s) must be greater than in_s (%s)"
                                % (index, out_s, in_s))
        normalized.append((in_s, out_s))
    return normalized


def _empty_plan(resolved):
    return {"style": resolved, "segments": [], "windows": [],
            "target_s": 0.0, "target_ms": 0}


def _plan(transcript, offset_s=0.0, ranges=None, duration_s=None, style=None):
    """Resolve tokens, timeline windows and the target duration."""
    resolved = resolve_style(style)
    offset = _num(offset_s)
    if offset is None:
        raise SubtitleError("offset_s: must be a finite number")
    duration = None
    if duration_s is not None:
        duration = _num(duration_s)
        if duration is None:
            raise SubtitleError("duration_s: must be a finite number")
    normalized_ranges = _normalize_ranges(ranges)
    if not isinstance(transcript, dict):
        raise SubtitleError("transcript: expected a JSON object")
    segments = transcript.get("segments")
    if not isinstance(segments, list):
        raise SubtitleError("transcript: segments must be a list")

    segment_tokens = _extract_segment_tokens(segments, resolved)
    if offset:
        for tokens in segment_tokens:
            for token in tokens:
                token["start"] += offset
                token["end"] += offset

    ends = [token["end"] for tokens in segment_tokens for token in tokens]
    natural_end = max(ends) if ends else 0.0

    if normalized_ranges is None:
        target_s = natural_end if duration is None else duration
        if target_s <= 0:
            return _empty_plan(resolved)
        raw_ranges = [(0.0, target_s)]
    else:
        raw_ranges = normalized_ranges
        full_length = sum(out_s - in_s for in_s, out_s in raw_ranges)
        target_s = full_length if duration is None else min(full_length, duration)
        if target_s <= 0 or not raw_ranges:
            return _empty_plan(resolved)

    target_ms = _ms_floor(target_s)
    if target_ms <= 0:
        plan = _empty_plan(resolved)
        plan["target_s"] = target_s
        return plan

    # Each window is the visible part of an edit range on the concatenated
    # output timeline: source part [in_s, in_s + visible] maps to
    # [out_start, out_start + visible].
    windows = []
    cumulative = 0.0
    for in_s, out_s in raw_ranges:
        remaining = target_s - cumulative
        if remaining <= EPS:
            break
        length = out_s - in_s
        visible = min(length, remaining)
        if visible > EPS:
            windows.append({
                "in_s": in_s,
                "out_s": in_s + visible,
                "out_start": cumulative,
                "out_end": cumulative + visible,
            })
        cumulative += length

    return {"style": resolved, "segments": segment_tokens, "windows": windows,
            "target_s": target_s, "target_ms": target_ms}


def timeline_duration(transcript, offset_s=0.0, ranges=None, duration_s=None, style=None):
    """Return the effective target duration in seconds (ms precision).

    With ``ranges=None`` this is ``duration_s`` when given, otherwise the
    natural end of the shifted transcript.  With ranges it is the concatenated
    range length, capped by ``duration_s`` when that is given.
    """
    plan = _plan(transcript, offset_s=offset_s, ranges=ranges,
                 duration_s=duration_s, style=style)
    return _ms_text(plan["target_ms"])


def _limits(style):
    max_line_chars = int(style["max_line_chars"])
    max_lines = int(style["max_lines"])
    return {
        "max_chars": max(1, min(int(style["max_cue_chars"]), max_line_chars * max_lines)),
        "line_chars": max_line_chars,
        "max_lines": max_lines,
        "max_dur_s": float(style["max_cue_duration_s"]),
        "min_dur_s": float(style["min_cue_duration_s"]),
        "gap_s": float(style["max_word_gap_s"]),
    }


def _wrap_lines(text, width):
    """Greedy word wrap; hard-break only a word longer than a whole line."""
    words = text.split()
    if not words:
        return []
    if width <= 0:
        return [" ".join(words)]
    lines = []
    current = ""
    for word in words:
        if len(word) <= width:
            if current and len(current) + 1 + len(word) <= width:
                current += " " + word
            else:
                if current:
                    lines.append(current)
                current = word
        else:
            if current:
                lines.append(current)
                current = ""
            chunks = [word[at:at + width] for at in range(0, len(word), width)]
            lines.extend(chunks[:-1])
            current = chunks[-1]
    if current:
        lines.append(current)
    return lines


def _ends_clause(text):
    """True when *text* ends in clause punctuation (optionally before a closer)."""
    stripped = text.rstrip()
    while stripped and stripped[-1] in CLOSING_PUNCTUATION:
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in CLAUSE_PUNCTUATION


def _gap_runs(tokens, gap_s):
    """Split tokens at pauses longer than *gap_s* (forced cue boundaries)."""
    runs = []
    current = []
    max_end = None
    for token in tokens:
        if current and token["start"] - max_end > gap_s + EPS:
            runs.append(current)
            current = []
            max_end = None
        current.append(token)
        max_end = token["end"] if max_end is None else max(max_end, token["end"])
    if current:
        runs.append(current)
    return runs


def _balance_run(run, limits):
    """Partition one pause-free run into the fewest valid, evenly sized cues.

    Dynamic programming over group boundaries.  A group is valid when it spans
    no more than max_cue_duration_s, has no more than the effective character
    budget and wraps to at most max_lines lines of max_line_chars.  A single
    token is always a valid group, so an atomic over-long word is kept whole.

    Among partitions with the minimum number of groups, the sum of squared
    group text lengths is minimised, which keeps cue text even and avoids a
    tiny trailing orphan when the previous group can give words back.  Ties
    prefer a boundary after clause punctuation, then a longer earlier group.
    """
    count = len(run)
    if count <= 1:
        return [run] if run else []

    prefix_chars = [0] * (count + 1)
    for position, token in enumerate(run):
        prefix_chars[position + 1] = prefix_chars[position] + len(token["text"])

    # valid_ends[start] = [(end, chars), ...] for every valid group run[start:end].
    valid_ends = [[] for _ in range(count)]
    for start in range(count):
        min_start = run[start]["start"]
        max_end = run[start]["end"]
        for end in range(start + 1, count + 1):
            if end > start + 1:
                token = run[end - 1]
                # A pause >max_word_gap_s is a forced cue boundary.  Checking
                # it per candidate group (not just once per run) keeps the
                # rule correct when an earlier token has an unusually long end
                # that would otherwise mask a pause between later words.
                if token["start"] - max_end > limits["gap_s"] + EPS:
                    break
                if token["start"] < min_start:
                    min_start = token["start"]
                if token["end"] > max_end:
                    max_end = token["end"]
            chars = prefix_chars[end] - prefix_chars[start] + (end - start - 1)
            if end > start + 1:
                valid = (max_end - min_start <= limits["max_dur_s"] + EPS
                         and chars <= limits["max_chars"])
                if valid:
                    text = " ".join(item["text"] for item in run[start:end])
                    valid = len(_wrap_lines(text, limits["line_chars"])) <= limits["max_lines"]
                if not valid:
                    break
            valid_ends[start].append((end, chars))

    # best[i] = (group_count, squared_char_sum, non_clause_boundaries) for the
    # best partition of run[i:].  A single-token group is always available, so
    # best[i] is never None after its iteration.
    best = [None] * (count + 1)
    best[count] = (0, 0, 0)
    next_end = [None] * count
    for start in range(count - 1, -1, -1):
        chosen_cost = None
        chosen_end = None
        for end, chars in reversed(valid_ends[start]):
            following = best[end]
            if following is None:
                continue
            non_clause = 1 if (end < count and not _ends_clause(run[end - 1]["text"])) else 0
            cost = (following[0] + 1,
                    following[1] + chars * chars,
                    following[2] + non_clause)
            if chosen_cost is None or cost < chosen_cost:
                chosen_cost = cost
                chosen_end = end
        best[start] = chosen_cost
        next_end[start] = chosen_end

    groups = []
    position = 0
    while position < count:
        end = next_end[position]
        groups.append(run[position:end])
        position = end
    return groups


def _group_tokens(tokens, limits):
    """Group one segment's tokens into rich cue groups.

    Tokens are first split at pauses longer than max_word_gap_s; each pause-free
    run is then partitioned into the fewest valid cues, balanced by character
    count (a trailing one- or two-word orphan is moved back into the previous
    cue when the limits allow).  Splits never cut a word: a single atomic word
    longer than the character/line/duration limit stays in its own cue and its
    end is capped at max_cue_duration_s.

    Each group keeps the token objects in text order so their individual spans
    survive grouping and can become karaoke word timings.  ``text`` is still
    exactly ``" ".join(token["text"] ...)``.
    """
    if not tokens:
        return []
    groups_out = []
    for run in _gap_runs(tokens, limits["gap_s"]):
        for group in _balance_run(run, limits):
            start = min(item["start"] for item in group)
            end = max(item["end"] for item in group)
            text = " ".join(item["text"] for item in group)
            if end - start > limits["max_dur_s"] + EPS:
                end = start + limits["max_dur_s"]
            groups_out.append({"text": text, "start": start, "end": end,
                               "tokens": group})
    return groups_out


def _clamp_word_spans(tokens, start_ms, end_ms):
    """Clip every token span to the final cue bounds, in text order.

    A word clipped before the cue start is already being spoken at the cue
    start, so its clipped start equals that start.  A word clipped at the cue
    end cannot turn green before the cue disappears.  The text and order are
    never changed.
    """
    words = []
    for token in tokens:
        word_start = min(max(_ms_round(token["start"]), start_ms), end_ms)
        word_end = min(max(_ms_round(token["end"]), word_start), end_ms)
        words.append({"text": token["text"],
                      "start": _ms_text(word_start),
                      "end": _ms_text(word_end)})
    return words


def build_cue_tracks(transcript, offset_s=0.0, ranges=None, duration_s=None,
                     style=None):
    """Build cues plus their per-word spans on the derivative timeline.

    Returns a time-sorted list of ``{"start", "end", "text", "words"}`` dicts.
    Every cue has the same ms-rounded start/end/text and invariants as
    :func:`build_cues`.  ``words`` keeps the original word order and exact
    token text as ``{"text", "start", "end"}`` dicts, clipped to the final cue
    bounds.  This is the input for progressive karaoke ASS events; plain cue
    callers can keep using :func:`build_cues`.
    """
    plan = _plan(transcript, offset_s=offset_s, ranges=ranges,
                 duration_s=duration_s, style=style)
    resolved = plan["style"]
    windows = plan["windows"]
    target_ms = plan["target_ms"]
    if target_ms <= 0 or not windows:
        return []
    limits = _limits(resolved)
    max_dur_ms = max(1, _ms_round(limits["max_dur_s"]))
    min_dur_ms = min(max(0, _ms_round(limits["min_dur_s"])), max_dur_ms)

    # Assign each word to the edit range it overlaps most, so a word that
    # straddles a cut is shown once (clipped), never duplicated in both
    # adjacent cues.  Ties go to the earlier range.
    assigned = [[] for _ in windows]
    sequence = 0
    for seg_index, tokens in enumerate(plan["segments"]):
        for token in tokens:
            best = -1
            best_overlap = 0.0
            for window_index, window in enumerate(windows):
                overlap = (min(token["end"], window["out_s"])
                           - max(token["start"], window["in_s"]))
                if overlap > best_overlap + 1e-12:
                    best = window_index
                    best_overlap = overlap
            if best < 0:
                continue
            window = windows[best]
            source_start = max(token["start"], window["in_s"])
            source_end = min(token["end"], window["out_s"])
            start = window["out_start"] + (source_start - window["in_s"])
            end = window["out_start"] + (source_end - window["in_s"])
            if end <= start + 1e-12:
                continue
            assigned[best].append({"seg": seg_index, "text": token["text"],
                                   "start": start, "end": end, "order": sequence})
            sequence += 1

    raw_cues = []
    for window_index, window in enumerate(windows):
        window_start_ms = _ms_round(window["out_start"])
        window_end_ms = min(_ms_round(window["out_end"]), target_ms)
        tokens = assigned[window_index]
        if not tokens or window_end_ms <= window_start_ms:
            continue
        # Segment boundaries are cue boundaries: never merge words across two
        # ASR segments, but do split within one segment by word timing.
        groups = []
        for token in tokens:
            if groups and groups[-1][0] == token["seg"]:
                groups[-1][1].append(token)
            else:
                groups.append((token["seg"], [token]))
        for _seg_index, seg_tokens in groups:
            for group in _group_tokens(seg_tokens, limits):
                text = group["text"]
                start_s = group["start"]
                end_s = group["end"]
                start_ms = max(_ms_round(start_s), window_start_ms, 0)
                end_ms = min(_ms_round(end_s), window_end_ms, target_ms)
                if end_ms <= start_ms:
                    continue
                raw_cues.append({"start": start_ms, "end": end_ms, "text": text,
                                 "window": window_index, "order": len(raw_cues),
                                 "tokens": group["tokens"]})

    # Keep a small minimum display time where there is room before the next
    # cue (or the end of this window / target).
    for window_index, window in enumerate(windows):
        window_end_ms = min(_ms_round(window["out_end"]), target_ms)
        window_cues = [cue for cue in raw_cues if cue["window"] == window_index]
        window_cues.sort(key=lambda cue: (cue["start"], cue["end"], cue["order"]))
        for index, cue in enumerate(window_cues):
            if cue["end"] - cue["start"] >= min_dur_ms:
                continue
            wanted_end = cue["start"] + min_dur_ms
            limit = window_cues[index + 1]["start"] if index + 1 < len(window_cues) else window_end_ms
            limit = min(limit, window_end_ms, target_ms)
            if limit > cue["end"]:
                cue["end"] = min(wanted_end, limit)

    # Global sort and overlap removal.  A small overlap shortens the earlier
    # cue; a later cue starting at/before the previous cue's start is moved
    # after the previous cue (or dropped if nothing is left).
    raw_cues.sort(key=lambda cue: (cue["start"], cue["end"], cue["order"]))
    fixed = []
    for cue in raw_cues:
        if cue["start"] < 0:
            cue["start"] = 0
        if cue["end"] > target_ms:
            cue["end"] = target_ms
        if cue["end"] <= cue["start"]:
            continue
        if fixed:
            previous = fixed[-1]
            if cue["start"] < previous["end"]:
                if cue["start"] > previous["start"]:
                    previous["end"] = cue["start"]
                else:
                    cue["start"] = previous["end"]
        if cue["end"] > cue["start"]:
            fixed.append(cue)

    tracks = []
    for cue in fixed:
        tracks.append({
            "start": _ms_text(cue["start"]),
            "end": _ms_text(cue["end"]),
            "text": cue["text"],
            "words": _clamp_word_spans(cue["tokens"], cue["start"], cue["end"]),
        })
    return tracks


def build_cues(transcript, offset_s=0.0, ranges=None, duration_s=None, style=None):
    """Build caption cues on the target derivative timeline.

    Returns a time-sorted list of ``{"start": float, "end": float, "text": str}``
    with millisecond-rounded seconds.  Cues never overlap, always satisfy
    ``0 <= start < end <= target_duration``, keep at most ``max_cue_chars``
    characters, wrap to at most ``max_lines`` lines of ``max_line_chars``
    (both unless one atomic word is longer) and last at most
    ``max_cue_duration_s`` seconds (unless one atomic word is longer).

    The return shape is intentionally unchanged for existing callers; use
    :func:`build_cue_tracks` when per-word spans are needed.
    """
    return [{"start": cue["start"], "end": cue["end"], "text": cue["text"]}
            for cue in build_cue_tracks(
                transcript, offset_s=offset_s, ranges=ranges,
                duration_s=duration_s, style=style)]


# --------------------------------------------------------------------------
# text wrapping and cue preparation for the formatters


def _wrap_text(text, width, max_lines):
    """Greedy word wrap; hard-break only a word longer than a whole line.

    Returns at most ``max_lines`` lines.  If wrapping still needs more lines
    (because of hard-broken long words), the overflow is merged into the last
    allowed line so no text is ever dropped for formatting.
    """
    lines = _wrap_lines(text, width)
    if max_lines <= 0:
        return [" ".join(text.split())] if text.split() else []
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [" ".join(lines[max_lines - 1:])]
    return lines


def _prepare_cues(cues, style=None, duration_s=None):
    """Validate/sort/round cues and wrap their text for a formatter.

    Returns ``(rows, resolved_style, bound_ms)`` where each row is a dict with
    ``start_ms``, ``end_ms``, ``index``, ``lines`` and the original ``cue``
    (needed by the karaoke formatter for word spans).  ``bound_ms`` is None
    unless a finite duration_s was given; rows are clipped to it.  Invalid cues
    are skipped, negative starts are clamped to zero, zero-length cues dropped.
    """
    resolved = resolve_style(style)
    bound_ms = None
    if duration_s is not None:
        duration = _num(duration_s)
        if duration is None:
            raise SubtitleError("duration_s: must be a finite number")
        bound_ms = _ms_floor(duration)
    if cues is None:
        items = []
    else:
        try:
            items = list(cues)
        except TypeError:
            raise SubtitleError("cues: expected an iterable of cue objects")
    rows = []
    for index, cue in enumerate(items):
        if not isinstance(cue, dict):
            continue
        start = _num(cue.get("start"))
        end = _num(cue.get("end"))
        if start is None or end is None:
            continue
        text = _clean_text(cue.get("text"))
        if not text:
            continue
        start_ms = max(0, _ms_round(start))
        end_ms = _ms_round(end)
        if bound_ms is not None:
            if start_ms >= bound_ms:
                continue
            end_ms = min(end_ms, bound_ms)
        if end_ms <= start_ms:
            continue
        lines = _wrap_text(text, int(resolved["max_line_chars"]), int(resolved["max_lines"]))
        if not lines:
            continue
        rows.append({"start_ms": start_ms, "end_ms": end_ms, "index": index,
                     "lines": lines, "cue": cue})
    rows.sort(key=lambda row: (row["start_ms"], row["end_ms"], row["index"]))
    return rows, resolved, bound_ms


# --------------------------------------------------------------------------
# SRT / VTT / ASS formatters


def _srt_time(ms):
    hours = ms // 3600000
    minutes = (ms // 60000) % 60
    seconds = (ms // 1000) % 60
    millis = ms % 1000
    return "%02d:%02d:%02d,%03d" % (hours, minutes, seconds, millis)


def _vtt_time(ms):
    hours = ms // 3600000
    minutes = (ms // 60000) % 60
    seconds = (ms // 1000) % 60
    millis = ms % 1000
    return "%02d:%02d:%02d.%03d" % (hours, minutes, seconds, millis)


def _ass_time_cs(centiseconds):
    hours = centiseconds // 360000
    minutes = (centiseconds // 6000) % 60
    seconds = (centiseconds // 100) % 60
    hundredths = centiseconds % 100
    return "%d:%02d:%02d.%02d" % (hours, minutes, seconds, hundredths)


def _vtt_escape(text):
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _ass_escape(text):
    # Backslash first: ASS/libass reads \\ as a literal backslash and \{ / \}
    # as literal braces; \N is added afterwards as the only line-break token.
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _ass_colour(value, fallback, alpha=0):
    """'#RRGGBB' -> ASS '&HAABBGGRR' (alpha 00 = opaque)."""
    text = _normalize_color(value, fallback)
    red = int(text[1:3], 16)
    green = int(text[3:5], 16)
    blue = int(text[5:7], 16)
    return "&H%02X%02X%02X%02X" % (alpha, blue, green, red)


def _positive_dim(value, fallback):
    number = _num(value)
    if number is None or number <= 0:
        return fallback
    return max(1, int(round(number)))


def _ass_style_line(style):
    primary = _ass_colour(style.get("primary_color"), "#FFFFFF", 0)
    outline = _ass_colour(style.get("outline_color"), "#000000", 0)
    back = _ass_colour(style.get("outline_color"), "#000000", 0x80)
    bold = -1 if style["bold"] else 0
    fields = [
        "Default",
        style["font"],
        _num_text(style["font_size"]),
        primary,
        primary,
        outline,
        back,
        str(bold), "0", "0", "0",
        "100", "100", "0", "0",
        "1", _num_text(style["outline"]), _num_text(style["shadow"]),
        str(int(style["alignment"])),
        str(int(style["margin_l"])), str(int(style["margin_r"])), str(int(style["margin_v"])),
        "1",
    ]
    return "Style: " + ",".join(fields)


def _ass_override_colour(value, fallback):
    """'#RRGGBB' -> ASS inline override colour '&HBBGGRR&' (for \\1c)."""
    text = _normalize_color(value, fallback)
    red = int(text[1:3], 16)
    green = int(text[3:5], 16)
    blue = int(text[5:7], 16)
    return "&H%02X%02X%02X&" % (blue, green, red)


# --------------------------------------------------------------------------
# marker_current: rectangular current-word background
#
# ASS has no text-extent query, so the rectangle's position has to be computed
# before the ASS file is written.  libass lays this caption text out with the
# bundled Roboto Medium font, so the same geometry is derived deterministically
# from that font file itself (a small stdlib TTF reader: hmtx advances for the
# horizontal positions, OS/2 winAscent/winDescent for libass's font-size scale
# and line height).  There is no third-party dependency and no renderer
# round-trip.  Verified against decoded frames in tests/test_karaoke_render.py.


def _load_font_metrics(path=None):
    """Read the metrics needed to lay out Roboto Medium text, cached per path.

    The returned dict has ``units_per_em``, ``win_ascent``, ``win_descent``,
    ``advances`` (per glyph id) and ``cmap`` (codepoint -> glyph id).  Only the
    TrueType/OpenType tables needed for advance widths are parsed.  Any
    problem raises :class:`SubtitleError` so marker_current never silently
    falls back to guessed geometry.
    """
    path = ROBOTO_MEDIUM_PATH if path is None else os.fspath(path)
    cached = _FONT_METRICS_CACHE.get(path)
    if cached is not None:
        return cached
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise SubtitleError(
            "marker_current: cannot read the bundled %s font %s: %s"
            % (ROBOTO_MEDIUM_FONT, path, exc))
    try:
        metrics = _parse_font_metrics(data)
    except (struct.error, IndexError, KeyError, ValueError) as exc:
        raise SubtitleError(
            "marker_current: cannot parse the bundled %s font %s: %s"
            % (ROBOTO_MEDIUM_FONT, path, exc))
    metrics["path"] = path
    _FONT_METRICS_CACHE[path] = metrics
    return metrics


def _parse_font_metrics(data):
    """Parse unitsPerEm, OS/2 win metrics, hmtx advances and cmap from a TTF."""
    if data[:4] not in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
        raise ValueError("not a TrueType/OpenType font")
    table_count = struct.unpack_from(">H", data, 4)[0]
    tables = {}
    for index in range(table_count):
        record = 12 + index * 16
        tag = data[record:record + 4].decode("latin1")
        offset, length = struct.unpack_from(">II", data, record + 8)
        tables[tag] = (offset, length)
    for needed in ("head", "hhea", "OS/2", "hmtx", "maxp", "cmap"):
        if needed not in tables:
            raise ValueError("missing %s table" % needed)

    head = tables["head"][0]
    units_per_em = struct.unpack_from(">H", data, head + 18)[0]
    if units_per_em <= 0:
        raise ValueError("unitsPerEm must be positive")

    hhea = tables["hhea"][0]
    num_metrics = struct.unpack_from(">H", data, hhea + 34)[0]
    os2 = tables["OS/2"][0]
    win_ascent, win_descent = struct.unpack_from(">HH", data, os2 + 74)
    if win_ascent + win_descent <= 0:
        raise ValueError("OS/2 winAscent + winDescent must be positive")

    maxp = tables["maxp"][0]
    num_glyphs = struct.unpack_from(">H", data, maxp + 4)[0]
    hmtx = tables["hmtx"][0]
    if num_metrics < 1 or num_glyphs < num_metrics:
        raise ValueError("invalid hmtx metric count")
    advances = []
    for index in range(num_metrics):
        advances.append(struct.unpack_from(">H", data, hmtx + index * 4)[0])
    # Glyphs past numberOfHMetrics have no advance entry of their own; they
    # reuse the last advance (a standard OpenType rule).
    advances.extend([advances[-1]] * (num_glyphs - num_metrics))

    cmap_start = tables["cmap"][0]
    subtable_count = struct.unpack_from(">H", data, cmap_start + 2)[0]
    full = None
    basic = None
    for index in range(subtable_count):
        platform, encoding, offset = struct.unpack_from(
            ">HHI", data, cmap_start + 4 + index * 8)
        subtable = cmap_start + offset
        fmt = struct.unpack_from(">H", data, subtable)[0]
        if fmt == 12 and (platform, encoding) in ((3, 10), (0, 4), (0, 6)):
            full = subtable
            break
        if fmt == 4 and (platform, encoding) in ((3, 1), (0, 3)) and basic is None:
            basic = subtable
    if full is None:
        full = basic
    if full is None:
        raise ValueError("no Unicode cmap subtable")

    cmap = {}
    fmt = struct.unpack_from(">H", data, full)[0]
    if fmt == 12:
        groups = struct.unpack_from(">I", data, full + 12)[0]
        for index in range(groups):
            start, end, glyph = struct.unpack_from(">III", data, full + 16 + index * 12)
            for codepoint in range(start, end + 1):
                cmap[codepoint] = glyph + (codepoint - start)
    else:
        seg_x2 = struct.unpack_from(">H", data, full + 6)[0]
        segments = seg_x2 // 2
        ends = full + 14
        starts = ends + seg_x2 + 2
        deltas = starts + seg_x2
        ranges = deltas + seg_x2
        for index in range(segments):
            end = struct.unpack_from(">H", data, ends + index * 2)[0]
            start = struct.unpack_from(">H", data, starts + index * 2)[0]
            delta = struct.unpack_from(">h", data, deltas + index * 2)[0]
            range_offset = struct.unpack_from(">H", data, ranges + index * 2)[0]
            if start > end:
                continue
            for codepoint in range(start, end + 1):
                if codepoint == 0xFFFF:
                    continue
                if range_offset == 0:
                    glyph = (codepoint + delta) & 0xFFFF
                else:
                    address = (ranges + index * 2 + range_offset
                               + (codepoint - start) * 2)
                    glyph = struct.unpack_from(">H", data, address)[0]
                    if glyph:
                        glyph = (glyph + delta) & 0xFFFF
                if glyph:
                    cmap[codepoint] = glyph

    return {"units_per_em": units_per_em, "win_ascent": win_ascent,
            "win_descent": win_descent, "advances": advances, "cmap": cmap}


def _metrics_advance_units(metrics, text):
    """Sum of the bundled font's advance widths for *text*, in font units."""
    total = 0
    advances = metrics["advances"]
    cmap = metrics["cmap"]
    for char in text:
        glyph = cmap.get(ord(char))
        if glyph is None or glyph >= len(advances):
            raise SubtitleError(
                "highlight.mode 'marker_current': bundled %s has no glyph for %r"
                % (ROBOTO_MEDIUM_FONT, char))
        total += advances[glyph]
    return total


def _marker_current_metrics(style):
    """Validate marker_current's style assumptions and return the font metrics.

    The rectangle is positioned from the bundled Roboto Medium metrics and
    libass's bottom-center line layout.  Other fonts, bold synthetic faces or
    other alignments would move the text away from the computed boxes, so
    they are refused with a clear error instead of drifting silently.
    """
    font = " ".join(str(style.get("font", "")).split()).lower()
    if font != ROBOTO_MEDIUM_FONT.lower():
        raise SubtitleError(
            "highlight.mode 'marker_current': rectangle layout is measured with "
            "the bundled %s font (style.font is %r)"
            % (ROBOTO_MEDIUM_FONT, style.get("font")))
    if style.get("bold"):
        raise SubtitleError(
            "highlight.mode 'marker_current': rectangle layout needs bold:false "
            "(the bundled regular weight)")
    if int(style.get("alignment", 0)) != 2:
        raise SubtitleError(
            "highlight.mode 'marker_current': rectangle layout supports "
            "bottom-center alignment only (alignment: 2)")
    return _load_font_metrics()


def _ass_coord(value):
    """Format a drawing coordinate/position for ASS with 2-decimal precision."""
    return "%.2f" % value


def _ass_rect_path(width, height):
    """ASS vector drawing (\p1) path for a solid axis-aligned rectangle."""
    return ("m 0 0 l %s 0 l %s %s l 0 %s"
            % (_ass_coord(width), _ass_coord(width), _ass_coord(height),
               _ass_coord(height)))


def _current_word_intervals(words, start_cs, end_cs):
    """Return ``(start_cs, end_cs, word_index)`` spans for current-only state.

    A word is highlighted only on the ASS centisecond grid while it is the
    word being spoken: from its rounded start (rounded/clamped exactly like
    the existing karaoke/marker word state; starts never move backwards) to
    its rounded end, clipped to the cue.  The next word's start always ends
    the previous highlight, so malformed overlapping or tied timings never
    produce two highlights, backwards/negative durations or empty events.
    Zero-length words (end <= start, including ties and inverted spans) never
    highlight.  Gaps between words, leading padding and trailing padding emit
    nothing.  Word text/order is untouched.
    """
    starts = []
    running = start_cs
    for word in words:
        word_cs = (word["start_ms"] + 5) // 10
        word_cs = min(max(word_cs, start_cs), end_cs)
        if word_cs < running:
            word_cs = running
        starts.append(word_cs)
        running = word_cs
    intervals = []
    for index, word in enumerate(words):
        start = starts[index]
        end = (word["end_ms"] + 5) // 10
        end = min(max(end, start), end_cs)
        if index + 1 < len(words) and starts[index + 1] < end:
            end = starts[index + 1]
        if end > start:
            intervals.append((start, end, index))
    return intervals


def _marker_current_geometry(style, metrics, chunks, play_x, play_y):
    """Per-line, per-word x extents and baselines for the rectangle layout.

    libass requests the font with FT_SIZE_REQUEST_TYPE_REAL_DIM, so the style's
    font size spans the OS/2 winAscent + winDescent font units (Roboto Medium:
    2701).  The glyph scale is therefore ``font_size / (win_ascent +
    win_descent)`` px per font unit, a line box is exactly ``font_size`` tall
    (consecutive baselines are ``font_size`` apart), and the last baseline is
    ``play_y - margin_v - win_descent * scale``.  Centered lines are centered
    in the margin box, i.e. at ``(play_x + margin_l - margin_r) / 2``.
    """
    font_size = float(style["font_size"])
    scale = font_size / float(metrics["win_ascent"] + metrics["win_descent"])
    space = _metrics_advance_units(metrics, " ") * scale
    center = (play_x + int(style["margin_l"]) - int(style["margin_r"])) / 2.0
    baseline0 = (play_y - int(style["margin_v"])
                 - metrics["win_descent"] * scale
                 - (len(chunks) - 1) * font_size)
    spans = {}
    for line_index, line in enumerate(chunks):
        widths = [_metrics_advance_units(metrics, chunk["text"]) * scale
                  for chunk in line]
        line_width = sum(widths) + space * (len(line) - 1)
        x = center - line_width / 2.0
        for chunk, width in zip(line, widths):
            key = (chunk["word"], line_index)
            span = spans.get(key)
            if span is None:
                spans[key] = [x, x + width]
            else:
                span[1] = x + width
            x += width + space
    return {"font_size": font_size, "baseline0": baseline0, "spans": spans}


def _marker_current_events(cue, start_ms, end_ms, start_cs, end_cs, style,
                           highlight, metrics, play_x, play_y):
    """Layer-0 rectangular background events for one cue (marker_current).

    Each returned event covers one active word's centisecond interval and is a
    single solid green ASS vector rectangle positioned behind that word (words
    hard-broken across lines get one rectangle per line segment).  Empty
    intervals are not emitted, so there is no rectangle before the first word,
    in a gap, after a word ends, or during trailing cue padding.  The caller
    draws the unchanged white/purple lettering on layer 1 for the full cue.
    """
    words = _highlight_words(cue, start_ms, end_ms)
    width = int(style["max_line_chars"])
    max_lines = int(style["max_lines"])
    chunks = _wrap_highlight_chunks(words, width, max_lines)
    plain_from_chunks = [" ".join(chunk["text"] for chunk in line)
                         for line in chunks]
    plain_lines = _wrap_text(_clean_text(cue.get("text")), width, max_lines)
    if plain_from_chunks != plain_lines:
        raise SubtitleError(
            "highlight: internal word wrapping does not match plain captions")

    geometry = _marker_current_geometry(style, metrics, chunks, play_x, play_y)
    font_size = geometry["font_size"]
    pad_x = RECT_PADDING_X_RATIO * font_size
    above = RECT_TOP_RATIO * font_size
    below = RECT_BOTTOM_RATIO * font_size
    fill = _ass_override_colour(highlight["color"], DEFAULT_HIGHLIGHT["color"])

    events = []
    for first_cs, last_cs, word_index in _current_word_intervals(
            words, start_cs, end_cs):
        rects = []
        for (owner, line_index), span in geometry["spans"].items():
            if owner != word_index:
                continue
            baseline = geometry["baseline0"] + line_index * font_size
            rects.append((line_index, span[0] - pad_x, baseline - above,
                          span[1] + pad_x, baseline + below))
        rects.sort()
        for _line_index, x0, y0, x1, y1 in rects:
            text = ("{\\an7\\pos(%s,%s)\\bord0\\shad0\\1a&H00&\\3a&HFF&\\1c%s\\p1}%s{\\p0}"
                    % (_ass_coord(x0), _ass_coord(y0), fill,
                       _ass_rect_path(x1 - x0, y1 - y0)))
            events.append((first_cs, last_cs, text))
    return events


def _wrap_highlight_chunks(words, width, max_lines):
    """Wrap words exactly like :func:`_wrap_text`, keeping token ownership.

    Returns lines of ``{"text", "word"}`` chunks.  A token containing spaces
    becomes several chunks that share the same word index, and the existing
    hard-break fallback for an over-long word keeps every chunk on the same
    word.  ``" ".join(chunk text)`` for each line must reproduce the plain
    wrapped lines byte for byte.
    """
    lines = []
    current = []
    current_len = 0
    for word_index, word in enumerate(words):
        for part_text in str(word.get("text", "")).split():
            if width <= 0:
                current.append({"text": part_text, "word": word_index})
                continue
            if len(part_text) <= width:
                if current and current_len + 1 + len(part_text) <= width:
                    current.append({"text": part_text, "word": word_index})
                    current_len += 1 + len(part_text)
                else:
                    if current:
                        lines.append(current)
                    current = [{"text": part_text, "word": word_index}]
                    current_len = len(part_text)
            else:
                if current:
                    lines.append(current)
                    current = []
                    current_len = 0
                chunks = [part_text[at:at + width]
                          for at in range(0, len(part_text), width)]
                for chunk in chunks[:-1]:
                    lines.append([{"text": chunk, "word": word_index}])
                current = [{"text": chunks[-1], "word": word_index}]
                current_len = len(chunks[-1])
    if current:
        lines.append(current)
    if max_lines <= 0:
        flat = [item for line in lines for item in line]
        return [flat] if flat else []
    if len(lines) > max_lines:
        tail = [item for line in lines[max_lines - 1:] for item in line]
        lines = lines[:max_lines - 1] + [tail]
    return lines


def _highlight_event_text(lines, green_words, base_tag, green_tag):
    """Build one ASS Dialogue text with already-spoken words in the highlight colour."""
    out_lines = []
    for line in lines:
        pieces = []
        current = None
        for index, chunk in enumerate(line):
            tag = green_tag if chunk["word"] in green_words else base_tag
            if tag != current:
                pieces.append("{\\1c%s}" % tag)
                current = tag
            pieces.append(_ass_escape(chunk["text"]))
            if index != len(line) - 1:
                pieces.append(" ")
        out_lines.append("".join(pieces))
    return "\\N".join(out_lines)


def _highlight_words(cue, start_ms, end_ms):
    """Validate a rich cue's word list and clip its spans to the cue bounds."""
    raw_words = cue.get("words")
    if not isinstance(raw_words, list) or not raw_words:
        raise SubtitleError(
            "highlight: every cue needs a non-empty words list (use build_cue_tracks)")
    words = []
    texts = []
    for index, word in enumerate(raw_words):
        if not isinstance(word, dict):
            raise SubtitleError("highlight: cue word %d must be an object" % index)
        text = _clean_text(word.get("text"))
        if not text:
            raise SubtitleError("highlight: cue word %d has no text" % index)
        start = _num(word.get("start"))
        end = _num(word.get("end"))
        if start is None or end is None:
            raise SubtitleError("highlight: cue word %d needs finite start/end" % index)
        word_start = min(max(_ms_round(start), start_ms), end_ms)
        word_end = min(max(_ms_round(end), word_start), end_ms)
        words.append({"text": text, "start_ms": word_start, "end_ms": word_end})
        texts.append(text)
    if " ".join(texts) != _clean_text(cue.get("text")):
        raise SubtitleError("highlight: cue words do not match the cue text")
    return words


def _highlight_layout(cue, start_ms, end_ms, start_cs, end_cs, style):
    """Shared word-state schedule for karaoke and marker highlights."""
    words = _highlight_words(cue, start_ms, end_ms)
    width = int(style["max_line_chars"])
    max_lines = int(style["max_lines"])
    chunks = _wrap_highlight_chunks(words, width, max_lines)
    plain_from_chunks = [" ".join(chunk["text"] for chunk in line) for line in chunks]
    plain_lines = _wrap_text(_clean_text(cue.get("text")), width, max_lines)
    if plain_from_chunks != plain_lines:
        raise SubtitleError("highlight: internal word wrapping does not match plain captions")

    # Make state changes monotonic on the centisecond grid; a malformed
    # overlapping transcript never produces a backwards or negative duration.
    green_from = []
    running = start_cs
    for word in words:
        word_cs = (word["start_ms"] + 5) // 10
        word_cs = min(max(word_cs, start_cs), end_cs)
        if word_cs < running:
            word_cs = running
        green_from.append(word_cs)
        running = word_cs

    points = [start_cs]
    for word_cs in green_from:
        if start_cs < word_cs < end_cs and word_cs != points[-1]:
            points.append(word_cs)
    points.append(end_cs)

    return chunks, green_from, points


def _karaoke_events(cue, start_ms, end_ms, start_cs, end_cs, style, highlight):
    """Build progressive karaoke Dialogue rows for one cue.

    Each word gets a state-change time at its spoken start (rounded to the ASS
    centisecond grid, in text order and clipped to the cue).  One Dialogue
    event is emitted per visual state: previously spoken words use the
    highlight colour for their fill, unspoken words use the style's body
    colour.  Repeating the same wrapped text in every state keeps the line
    breaks and position identical; only inline ``\\1c`` fill colours change.
    This is the original v3 ``karaoke`` mode and is kept unchanged so old
    recipes still render the same.
    """
    chunks, green_from, points = _highlight_layout(
        cue, start_ms, end_ms, start_cs, end_cs, style)
    base_tag = _ass_override_colour(style.get("primary_color"), "#FFFFFF")
    green_tag = _ass_override_colour(highlight["color"], DEFAULT_HIGHLIGHT["color"])
    events = []
    for index in range(len(points) - 1):
        at_cs = points[index]
        until_cs = points[index + 1]
        if until_cs <= at_cs:
            continue
        green_words = {word_index for word_index, word_cs in enumerate(green_from)
                       if word_cs <= at_cs}
        events.append((at_cs, until_cs,
                       _highlight_event_text(chunks, green_words, base_tag, green_tag)))
    return events


def _marker_background_text(lines, green_words, highlight):
    """Build the ASS text for a transparent-fill, green-outline marker layer.

    The background layer keeps the exact full cue text and line layout so each
    word stays in its plain-caption position.  Unspoken words are fully
    transparent; spoken words keep their fill transparent but get an opaque
    thick outline in the highlight colour.  The white/purple text layer is
    drawn above this, so only a coloured highlighter background appears behind
    spoken words.
    """
    green_tag = _ass_override_colour(highlight["color"], DEFAULT_HIGHLIGHT["color"])
    out_lines = []
    # ASS state carries across \N line breaks, so do not reset the generator's
    # colour state at the start of each line: an unspoken line after a spoken
    # one must emit an explicit transparent \3a reset.
    current_green = False
    for line in lines:
        pieces = []
        for index, chunk in enumerate(line):
            is_green = chunk["word"] in green_words
            if is_green != current_green:
                if is_green:
                    pieces.append("{\\3a&H00&\\3c%s}" % green_tag)
                else:
                    pieces.append("{\\3a&HFF&}")
                current_green = is_green
            pieces.append(_ass_escape(chunk["text"]))
            if index != len(line) - 1:
                pieces.append(" ")
        out_lines.append("".join(pieces))
    return "\\N".join(out_lines)


def _marker_events(cue, start_ms, end_ms, start_cs, end_cs, style, highlight):
    """Build progressive highlighter-background events plus the plain text row.

    Returns ``(background_events, text)``.  Background events are drawn on
    layer 0; the caller draws the unchanged white/purple lettering on layer 1
    for the full cue.  Every state repeats the same wrapped text, so word
    positions and line breaks do not change when a marker appears.
    """
    chunks, green_from, points = _highlight_layout(
        cue, start_ms, end_ms, start_cs, end_cs, style)
    font_size = _num(style.get("font_size"))
    if font_size is None or font_size <= 0:
        font_size = 48.0
    padding = max(2, int(round(font_size * MARKER_PADDING_RATIO)))
    lead = "{\\1a&HFF&\\3a&HFF&\\4a&HFF&\\bord%d\\shad0}" % padding

    background = []
    for index in range(len(points) - 1):
        at_cs = points[index]
        until_cs = points[index + 1]
        if until_cs <= at_cs:
            continue
        green_words = {word_index for word_index, word_cs in enumerate(green_from)
                       if word_cs <= at_cs}
        if not green_words:
            continue  # leading cue padding with nothing spoken yet: no marker
        background.append((at_cs, until_cs,
                           lead + _marker_background_text(chunks, green_words, highlight)))
    plain_text = "\\N".join(_ass_escape(line) for line in _wrap_text(
        _clean_text(cue.get("text")), int(style["max_line_chars"]),
        int(style["max_lines"])))
    return background, plain_text


def format_srt(cues, style=None):
    """SRT text: sorted, HH:MM:SS,mmm, blank line between numbered cues."""
    rows, _resolved, _bound_ms = _prepare_cues(cues, style)
    blocks = []
    for number, row in enumerate(rows, 1):
        blocks.append("%d\n%s --> %s\n%s\n"
                      % (number, _srt_time(row["start_ms"]), _srt_time(row["end_ms"]),
                         "\n".join(row["lines"])))
    return "\n".join(blocks)


def format_vtt(cues, style=None):
    """WebVTT text: WEBVTT header, HH:MM:SS.mmm, escaped text, sorted cues."""
    rows, _resolved, _bound_ms = _prepare_cues(cues, style)
    output = ["WEBVTT", ""]
    for row in rows:
        output.append("%s --> %s" % (_vtt_time(row["start_ms"]), _vtt_time(row["end_ms"])))
        output.extend(_vtt_escape(line) for line in row["lines"])
        output.append("")
    return "\n".join(output)


def format_ass(cues, style=None, width=1080, height=1920, duration_s=None,
               highlight=None):
    """ASS (v4.00+) with PlayResX/Y and a Default style from *style*.

    Times use H:MM:SS.cc (centiseconds), wrapped lines are joined with the
    literal ``\\N`` hard-break token, and braces/backslashes in spoken text
    are escaped so they cannot become override tags.  When *duration_s* is
    given, cues are clipped to ``[0, duration_s]``.  With *highlight* the cues
    must carry ``words`` spans (from :func:`build_cue_tracks`).  Mode
    ``karaoke`` emits progressive fill-colour states with ``\\1c`` overrides
    (the original v3 look); mode ``marker`` keeps the white/purple lettering
    and emits a layer-0 green highlighter background behind spoken words while
    the unchanged text is drawn on layer 1.  Without *highlight* the output is
    byte-for-byte the plain ASS formatter.

    Mode ``marker_current`` is the current-word-only rectangular experiment:
    only the word whose ``start <= t < end`` is active gets a solid layer-0
    rectangle behind it, and earlier words return to plain.  The rectangle is
    measured from the bundled Roboto Medium metrics, so this mode requires the
    ``Roboto Medium`` style with ``bold:false`` and bottom-center alignment
    (``alignment: 2``); the layer-1 lettering is the unchanged plain text.
    """
    rows, resolved, bound_ms = _prepare_cues(cues, style, duration_s)
    highlight = resolve_highlight(highlight)
    play_x = _positive_dim(width, 1080)
    play_y = _positive_dim(height, 1920)
    bound_cs = bound_ms // 10 if bound_ms is not None else None
    metrics = None
    if highlight is not None and highlight["mode"] == "marker_current":
        metrics = _marker_current_metrics(resolved)

    lines_out = [
        "[Script Info]",
        "; Generated by %s" % TOOL,
        "Title: Captions",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "PlayResX: %d" % play_x,
        "PlayResY: %d" % play_y,
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        _ass_style_line(resolved),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for row in rows:
        start_ms = row["start_ms"]
        end_ms = row["end_ms"]
        start_cs = (start_ms + 5) // 10
        end_cs = (end_ms + 5) // 10
        if bound_cs is not None:
            if start_cs >= bound_cs:
                continue
            end_cs = min(end_cs, bound_cs)
        if end_cs <= start_cs:
            continue
        if highlight is None:
            text = "\\N".join(_ass_escape(line) for line in row["lines"])
            lines_out.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s"
                             % (_ass_time_cs(start_cs), _ass_time_cs(end_cs), text))
            continue
        if highlight["mode"] == "marker":
            background, plain_text = _marker_events(
                row["cue"], start_ms, end_ms, start_cs, end_cs, resolved, highlight)
            for event_start, event_end, text in background:
                lines_out.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s"
                                 % (_ass_time_cs(event_start), _ass_time_cs(event_end), text))
            lines_out.append("Dialogue: 1,%s,%s,Default,,0,0,0,,%s"
                             % (_ass_time_cs(start_cs), _ass_time_cs(end_cs), plain_text))
        elif highlight["mode"] == "marker_current":
            background = _marker_current_events(
                row["cue"], start_ms, end_ms, start_cs, end_cs, resolved,
                highlight, metrics, play_x, play_y)
            for event_start, event_end, text in background:
                lines_out.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s"
                                 % (_ass_time_cs(event_start), _ass_time_cs(event_end), text))
            plain_text = "\\N".join(_ass_escape(line) for line in row["lines"])
            lines_out.append("Dialogue: 1,%s,%s,Default,,0,0,0,,%s"
                             % (_ass_time_cs(start_cs), _ass_time_cs(end_cs), plain_text))
        else:
            events = _karaoke_events(row["cue"], start_ms, end_ms, start_cs, end_cs,
                                     resolved, highlight)
            for event_start, event_end, text in events:
                lines_out.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s"
                                 % (_ass_time_cs(event_start), _ass_time_cs(event_end), text))
    return "\n".join(lines_out) + "\n"


# --------------------------------------------------------------------------
# writers


def _validate_language(language):
    if not isinstance(language, str) or not LANGUAGE_RE.match(language):
        raise SubtitleError("language %r: expected a plain language token such as 'es' or 'es-MX'"
                            % (language,))
    return language


def _write_text(path, text):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _clip_cues_to_duration(cues, duration_s):
    """Return ms-rounded cue copies clipped to [0, duration_s]."""
    duration = _num(duration_s)
    if duration is None:
        raise SubtitleError("duration_s: must be a finite number")
    bound_ms = _ms_floor(duration)
    if cues is None:
        items = []
    else:
        try:
            items = list(cues)
        except TypeError:
            raise SubtitleError("cues: expected an iterable of cue objects")
    clipped = []
    for cue in items:
        if not isinstance(cue, dict):
            continue
        start = _num(cue.get("start"))
        end = _num(cue.get("end"))
        if start is None or end is None:
            continue
        start_ms = max(0, _ms_round(start))
        end_ms = min(_ms_round(end), bound_ms)
        if start_ms >= bound_ms or end_ms <= start_ms:
            continue
        text = cue.get("text")
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        clipped_cue = {"start": _ms_text(start_ms), "end": _ms_text(end_ms),
                       "text": text}
        # Preserve karaoke word spans (clipped to the same final cue bounds);
        # SRT/VTT ignore them, but the ASS highlight must still see them after
        # the writer's duration clipping.
        raw_words = cue.get("words")
        if isinstance(raw_words, list) and raw_words:
            words = []
            complete = True
            for word in raw_words:
                if not isinstance(word, dict):
                    complete = False
                    break
                word_start = _num(word.get("start"))
                word_end = _num(word.get("end"))
                word_text = word.get("text")
                if word_start is None or word_end is None or not isinstance(word_text, str):
                    complete = False
                    break
                clipped_start = min(max(_ms_round(word_start), start_ms), end_ms)
                clipped_end = min(max(_ms_round(word_end), clipped_start), end_ms)
                words.append({"text": word_text, "start": _ms_text(clipped_start),
                              "end": _ms_text(clipped_end)})
            if complete:
                clipped_cue["words"] = words
        clipped.append(clipped_cue)
    return clipped


def write_caption_files(cues, out_dir, language="es", style=None, want_ass=False,
                        duration_s=None, highlight=None):
    """Write captions.<language>.srt and .vtt (+ captions.ass with want_ass).

    Returns a dict of output paths: {"srt": ..., "vtt": ...} plus "ass" when
    requested.  Files are UTF-8, LF, no BOM.  When duration_s is provided all
    emitted timings are clipped to that bound.  *highlight* is passed to the
    ASS formatter only: SRT/VTT stay plain text and cannot carry karaoke styling.
    """
    resolved = resolve_style(style)
    highlight = resolve_highlight(highlight)
    if highlight is not None and not want_ass:
        raise SubtitleError("highlight: requires want_ass=True (it only applies to ASS)")
    _validate_language(language)
    out_dir_path = os.fspath(out_dir)
    if duration_s is not None:
        cues = _clip_cues_to_duration(cues, duration_s)

    files = {}
    srt_path = os.path.join(out_dir_path, "captions.%s.srt" % language)
    vtt_path = os.path.join(out_dir_path, "captions.%s.vtt" % language)
    _write_text(srt_path, format_srt(cues, style=resolved))
    _write_text(vtt_path, format_vtt(cues, style=resolved))
    files["srt"] = srt_path
    files["vtt"] = vtt_path
    if want_ass:
        ass_path = os.path.join(out_dir_path, "captions.ass")
        _write_text(ass_path, format_ass(cues, style=resolved, duration_s=duration_s,
                                         highlight=highlight))
        files["ass"] = ass_path
    return files


def write_sidecars(cues, out_dir, language="es", style=None, duration_s=None):
    """Write captions.<language>.srt and .vtt; return {"srt": path, "vtt": path}."""
    return write_caption_files(cues, out_dir, language=language, style=style,
                               want_ass=False, duration_s=duration_s)


# --------------------------------------------------------------------------
# CLI


def _parse_ranges_arg(value):
    """Parse 'in-out,in-out' (seconds) into a list of (in_s, out_s) pairs."""
    text = str(value).strip()
    if not text:
        return []
    parsed = []
    for position, piece in enumerate(text.split(",")):
        piece = piece.strip()
        if not piece:
            raise SubtitleError("--ranges: empty range at position %d in %r" % (position, value))
        parts = piece.split("-")
        if len(parts) != 2:
            raise SubtitleError("--ranges: %r is not 'in-out' seconds" % piece)
        try:
            in_s = float(parts[0].strip())
            out_s = float(parts[1].strip())
        except ValueError:
            raise SubtitleError("--ranges: %r is not 'in-out' seconds" % piece)
        if not (math.isfinite(in_s) and math.isfinite(out_s)) or out_s <= in_s:
            raise SubtitleError("--ranges: %r needs finite numbers with out > in" % piece)
        parsed.append((in_s, out_s))
    return parsed


def _load_style_arg(value):
    """Read a style object from a JSON file path or an inline JSON string."""
    raw = str(value).strip()
    if not raw:
        raise SubtitleError("--style: empty value")
    if raw.startswith("{"):
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise SubtitleError("--style: inline JSON is invalid: %s" % exc)
    else:
        if not os.path.exists(raw) and raw == DEFAULT_STYLE["name"]:
            return dict(DEFAULT_STYLE)
        try:
            with open(raw, "r", encoding="utf-8-sig") as handle:
                text = handle.read()
        except OSError as exc:
            raise SubtitleError("cannot read style file %s: %s" % (raw, exc))
        try:
            doc = json.loads(text)
        except ValueError as exc:
            raise SubtitleError("style file %s is not valid JSON: %s" % (raw, exc))
    if isinstance(doc, dict) and isinstance(doc.get("style"), dict) and "font" not in doc:
        doc = doc["style"]
    if not isinstance(doc, dict):
        raise SubtitleError("style: expected a JSON object")
    return doc


def _load_highlight_arg(value):
    """Read a highlight object from a JSON file path or an inline JSON string."""
    raw = str(value).strip()
    if not raw:
        raise SubtitleError("--highlight: empty value")
    if raw.startswith("{"):
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise SubtitleError("--highlight: inline JSON is invalid: %s" % exc)
    else:
        try:
            with open(raw, "r", encoding="utf-8-sig") as handle:
                text = handle.read()
        except OSError as exc:
            raise SubtitleError("cannot read highlight file %s: %s" % (raw, exc))
        try:
            doc = json.loads(text)
        except ValueError as exc:
            raise SubtitleError("highlight file %s is not valid JSON: %s" % (raw, exc))
    if not isinstance(doc, dict):
        raise SubtitleError("highlight: expected a JSON object")
    return doc


def _write_json(path, document):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(document, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _file_entry(path):
    return {"path": path, "sha256": _sha256_file(path), "size_bytes": os.path.getsize(path)}


def _cue_checks(cues, target_s):
    positive = all(cue["end"] > cue["start"] >= 0 for cue in cues)
    ordered = all(cues[i]["start"] <= cues[i + 1]["start"] for i in range(len(cues) - 1))
    non_overlapping = all(cues[i]["end"] <= cues[i + 1]["start"] for i in range(len(cues) - 1))
    within = all(cue["start"] >= 0 and cue["end"] <= target_s + 1e-9 for cue in cues)
    checks = {
        "cues_positive": bool(positive),
        "cues_sorted": bool(ordered),
        "cues_non_overlapping": bool(non_overlapping),
        "cues_within_duration": bool(within),
    }
    checks["all_ok"] = all(checks.values())
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="subtitles.py",
        description="Build caption cues from a coreback.transcript/v1 transcript "
                    "and write SRT/VTT/ASS sidecars (no network).")
    parser.add_argument("--transcript", required=True,
                        help="coreback.transcript/v1 JSON file")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="sync offset in seconds: t_video = t_transcript + offset")
    parser.add_argument("--duration", type=float, default=None,
                        help="target derivative duration in seconds (optional)")
    parser.add_argument("--ranges", default=None,
                        help="edit ranges on the working-master timeline, 'in-out,in-out' seconds")
    parser.add_argument("--style", default=None,
                        help="caption style JSON file, or an inline JSON object")
    parser.add_argument("--out-dir", default=".", help="directory for caption files (default: .)")
    parser.add_argument("--language", default="es", help="caption language token (default: es)")
    parser.add_argument("--ass", action="store_true", help="also write captions.ass")
    parser.add_argument("--highlight", default=None,
                        help="word-highlight JSON file or inline object: mode karaoke, "
                             "marker or marker_current, e.g. "
                             "'{\"mode\":\"marker_current\",\"color\":\"#39FF14\"}'; requires --ass")
    parser.add_argument("--report", default=None, help="write a JSON build report here")
    args = parser.parse_args(argv)

    try:
        transcript = load_transcript(args.transcript)
        ranges = _parse_ranges_arg(args.ranges) if args.ranges is not None else None
        style = resolve_style(_load_style_arg(args.style) if args.style is not None else None)
        highlight = resolve_highlight(
            _load_highlight_arg(args.highlight) if args.highlight is not None else None)
        if highlight is not None and not args.ass:
            raise SubtitleError("--highlight requires --ass")
        if highlight is not None:
            cues = build_cue_tracks(transcript, offset_s=args.offset, ranges=ranges,
                                    duration_s=args.duration, style=style)
        else:
            cues = build_cues(transcript, offset_s=args.offset, ranges=ranges,
                              duration_s=args.duration, style=style)
        target = timeline_duration(transcript, offset_s=args.offset, ranges=ranges,
                                   duration_s=args.duration, style=style)
        files = write_caption_files(cues, args.out_dir, language=args.language,
                                    style=style, want_ass=args.ass,
                                    duration_s=args.duration, highlight=highlight)
        summary = {
            "tool": TOOL,
            "language": args.language,
            "cue_count": len(cues),
            "duration_s": target,
            "first_cue_s": cues[0]["start"] if cues else None,
            "last_cue_end_s": cues[-1]["end"] if cues else None,
            "files": files,
        }
        if highlight is not None:
            summary["highlight"] = highlight
        if args.report:
            checks = _cue_checks(cues, target)
            report = {
                "schema": "viditor.caption-report/v1",
                "tool": TOOL,
                "transcript": args.transcript,
                "transcript_sha256": _sha256_file(args.transcript),
                "language": args.language,
                "offset_s": args.offset,
                "ranges": ([{"in_s": in_s, "out_s": out_s} for in_s, out_s in ranges]
                           if ranges is not None else None),
                "target_duration_s": target,
                "style": style,
                "highlight": highlight,
                "cue_count": len(cues),
                "first_cue_s": summary["first_cue_s"],
                "last_cue_end_s": summary["last_cue_end_s"],
                "checks": checks,
                "cues": cues,
                "files": {key: _file_entry(path) for key, path in files.items()},
            }
            _write_json(args.report, report)
            summary["report"] = args.report
    except SubtitleError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    except OSError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    print(json.dumps(summary, ensure_ascii=True, separators=(",", ":")))
    return 0


__all__ = [
    "DEFAULT_STYLE",
    "DEFAULT_HIGHLIGHT",
    "HIGHLIGHT_MODES",
    "SubtitleError",
    "TOOL",
    "resolve_style",
    "resolve_highlight",
    "load_transcript",
    "build_cues",
    "build_cue_tracks",
    "timeline_duration",
    "format_srt",
    "format_vtt",
    "format_ass",
    "write_sidecars",
    "write_caption_files",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
