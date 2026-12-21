#!/usr/bin/env python3
"""subtitles.py -- build caption cues from a coreback.transcript/v1 transcript.

This is the standalone caption builder shared by viditor/derive.py.  It maps
the voice transcript's timeline to a target video timeline, writes SRT, VTT and
optionally an ASS file, and never changes a word or a punctuation mark:

  t_source = t_transcript + offset_s            (working-master timeline)
  t_out    = concatenated edit ranges over t_source (derivative timeline)

The builder then splits long segments at word boundaries using the word
timestamps, splits at pauses longer than ``max_word_gap_s``, and enforces the
cue text/duration limits from the style.  Multi-cue splits are balanced by
character count so a segment does not end in a tiny orphan cue when earlier
words can be moved into it.  Cues are millisecond precision, sorted,
non-overlapping and inside ``[0, target_duration]``.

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
import sys

TOOL = "viditor-subtitles/1"

# Resolved default style (v2, owner feedback 2026-12-20) from
# projects/martha/docs/SUBTITLES-AND-DERIVATIVES.md. v1 recipes already in R2
# keep their own resolved style object and remain valid.
DEFAULT_STYLE = {
    "name": "shorts_portrait_v2",
    "font": "Roboto Medium",
    "font_size": 48,
    "bold": False,
    "primary_color": "#FFFFFF",
    "outline_color": "#FF2BD6",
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
    """Group one segment's tokens into (text, start_s, end_s) cues.

    Tokens are first split at pauses longer than max_word_gap_s; each pause-free
    run is then partitioned into the fewest valid cues, balanced by character
    count (a trailing one- or two-word orphan is moved back into the previous
    cue when the limits allow).  Splits never cut a word: a single atomic word
    longer than the character/line/duration limit stays in its own cue and its
    end is capped at max_cue_duration_s.
    """
    if not tokens:
        return []
    cues = []
    for run in _gap_runs(tokens, limits["gap_s"]):
        for group in _balance_run(run, limits):
            start = min(item["start"] for item in group)
            end = max(item["end"] for item in group)
            text = " ".join(item["text"] for item in group)
            if end - start > limits["max_dur_s"] + EPS:
                end = start + limits["max_dur_s"]
            cues.append((text, start, end))
    return cues


def build_cues(transcript, offset_s=0.0, ranges=None, duration_s=None, style=None):
    """Build caption cues on the target derivative timeline.

    Returns a time-sorted list of ``{"start": float, "end": float, "text": str}``
    with millisecond-rounded seconds.  Cues never overlap, always satisfy
    ``0 <= start < end <= target_duration``, keep at most ``max_cue_chars``
    characters, wrap to at most ``max_lines`` lines of ``max_line_chars``
    (both unless one atomic word is longer) and last at most
    ``max_cue_duration_s`` seconds (unless one atomic word is longer).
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
            for text, start_s, end_s in _group_tokens(seg_tokens, limits):
                start_ms = max(_ms_round(start_s), window_start_ms, 0)
                end_ms = min(_ms_round(end_s), window_end_ms, target_ms)
                if end_ms <= start_ms:
                    continue
                raw_cues.append({"start": start_ms, "end": end_ms, "text": text,
                                 "window": window_index, "order": len(raw_cues)})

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

    return [{"start": _ms_text(cue["start"]), "end": _ms_text(cue["end"]),
             "text": cue["text"]} for cue in fixed]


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

    Returns ``(rows, resolved_style, bound_ms)`` where each row is
    ``(start_ms, end_ms, input_index, lines)``.  ``bound_ms`` is None unless a
    finite duration_s was given; rows are clipped to it.  Invalid cues are
    skipped, negative starts are clamped to zero, zero-length cues dropped.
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
        rows.append((start_ms, end_ms, index, lines))
    rows.sort(key=lambda row: (row[0], row[1], row[2]))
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


def format_srt(cues, style=None):
    """SRT text: sorted, HH:MM:SS,mmm, blank line between numbered cues."""
    rows, _resolved, _bound_ms = _prepare_cues(cues, style)
    blocks = []
    for number, (start_ms, end_ms, _index, lines) in enumerate(rows, 1):
        blocks.append("%d\n%s --> %s\n%s\n"
                      % (number, _srt_time(start_ms), _srt_time(end_ms), "\n".join(lines)))
    return "\n".join(blocks)


def format_vtt(cues, style=None):
    """WebVTT text: WEBVTT header, HH:MM:SS.mmm, escaped text, sorted cues."""
    rows, _resolved, _bound_ms = _prepare_cues(cues, style)
    output = ["WEBVTT", ""]
    for start_ms, end_ms, _index, lines in rows:
        output.append("%s --> %s" % (_vtt_time(start_ms), _vtt_time(end_ms)))
        output.extend(_vtt_escape(line) for line in lines)
        output.append("")
    return "\n".join(output)


def format_ass(cues, style=None, width=1080, height=1920, duration_s=None):
    """ASS (v4.00+) with PlayResX/Y and a Default style from *style*.

    Times use H:MM:SS.cc (centiseconds), wrapped lines are joined with the
    literal ``\\N`` hard-break token, and braces/backslashes in spoken text
    are escaped so they cannot become override tags.  When *duration_s* is
    given, cues are clipped to ``[0, duration_s]``.
    """
    rows, resolved, bound_ms = _prepare_cues(cues, style, duration_s)
    play_x = _positive_dim(width, 1080)
    play_y = _positive_dim(height, 1920)
    bound_cs = bound_ms // 10 if bound_ms is not None else None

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
    for start_ms, end_ms, _index, wrapped in rows:
        start_cs = (start_ms + 5) // 10
        end_cs = (end_ms + 5) // 10
        if bound_cs is not None:
            if start_cs >= bound_cs:
                continue
            end_cs = min(end_cs, bound_cs)
        if end_cs <= start_cs:
            continue
        text = "\\N".join(_ass_escape(line) for line in wrapped)
        lines_out.append("Dialogue: 0,%s,%s,Default,,0,0,0,,%s"
                         % (_ass_time_cs(start_cs), _ass_time_cs(end_cs), text))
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
        clipped.append({"start": _ms_text(start_ms), "end": _ms_text(end_ms),
                        "text": text})
    return clipped


def write_caption_files(cues, out_dir, language="es", style=None, want_ass=False,
                        duration_s=None):
    """Write captions.<language>.srt and .vtt (+ captions.ass with want_ass).

    Returns a dict of output paths: {"srt": ..., "vtt": ...} plus "ass" when
    requested.  Files are UTF-8, LF, no BOM.  When duration_s is provided all
    emitted timings are clipped to that bound.
    """
    resolved = resolve_style(style)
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
        _write_text(ass_path, format_ass(cues, style=resolved, duration_s=duration_s))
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
    parser.add_argument("--report", default=None, help="write a JSON build report here")
    args = parser.parse_args(argv)

    try:
        transcript = load_transcript(args.transcript)
        ranges = _parse_ranges_arg(args.ranges) if args.ranges is not None else None
        style = resolve_style(_load_style_arg(args.style) if args.style is not None else None)
        cues = build_cues(transcript, offset_s=args.offset, ranges=ranges,
                          duration_s=args.duration, style=style)
        target = timeline_duration(transcript, offset_s=args.offset, ranges=ranges,
                                   duration_s=args.duration, style=style)
        files = write_caption_files(cues, args.out_dir, language=args.language,
                                    style=style, want_ass=args.ass,
                                    duration_s=args.duration)
        summary = {
            "tool": TOOL,
            "language": args.language,
            "cue_count": len(cues),
            "duration_s": target,
            "first_cue_s": cues[0]["start"] if cues else None,
            "last_cue_end_s": cues[-1]["end"] if cues else None,
            "files": files,
        }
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
    "SubtitleError",
    "TOOL",
    "resolve_style",
    "load_transcript",
    "build_cues",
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
