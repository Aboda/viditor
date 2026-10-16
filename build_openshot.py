#!/usr/bin/env python3
"""build_openshot.py -- turn a video + an edit list into an OpenShot project.

Reads ``edition.json`` (an edit decision list) and the source video, then
writes an OpenShot 2.x project (``.osp``) whose timeline contains only the
segments marked ``"keep": true``. Removed segments are simply absent, so the
clips join with a hard cut, exactly like a manual delete on the timeline.

The video's real duration / frame rate / resolution are read straight from the
Matroska container by ``mkvprobe.py`` (no ffmpeg required). Every clip is
written in libopenshot's full JSON form (all transform properties plus the
keyframe-style ``has_video`` / ``has_audio`` flags), so the project loads
without "JSON is invalid" warnings.

Usage:
    python build_openshot.py                      # build the .osp
    python build_openshot.py --edl                # also emit a CMX3600 .edl
    python build_openshot.py --edition other.json --out other.osp
    python build_openshot.py --dry-run            # print the plan, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import mkvprobe

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EDITION = os.path.join(BASE_DIR, "edition.json")

# Frame rates we snap to when the measured rate is a "nice" number.
KNOWN_FPS = [
    (24000, 1001), (30000, 1001), (60000, 1001), (120000, 1001),
    (24, 1), (25, 1), (30, 1), (48, 1), (50, 1), (60, 1), (100, 1), (120, 1),
    (15, 1), (10, 1),
]

LAYER_NUMBER = 1000000  # OpenShot's first (bottom) layer, "L1"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def parse_mark(value):
    """Parse 'mm:ss' or 'hh:mm:ss' (int seconds allowed too) into seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = [p.strip() for p in str(value).split(":")]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError("invalid mark %r (expected mm:ss or hh:mm:ss)" % value)
    seconds = 0.0
    for n in nums:
        seconds = seconds * 60 + n
    return seconds


def format_mark(seconds):
    total = int(round(seconds))
    return "%02d:%02d" % (total // 60, total % 60)


def seconds_to_frames(seconds, num, den):
    return int(round(seconds * float(num) / float(den)))


def guess_fps_ratio(fps_float):
    """Pick a clean num/den for a measured fps (e.g. 23.976 -> 24000/1001)."""
    best = None
    for num, den in KNOWN_FPS:
        diff = abs(num / den - fps_float)
        if best is None or diff < best[0]:
            best = (diff, num, den)
    if best and best[0] <= 0.01:
        return best[1], best[2]
    # Fall back to a reduced rational approximation of the measured rate.
    den = 1000
    num = int(round(fps_float * den))
    g = math.gcd(num, den)
    return num // g, den // g


def profile_name(width, height, num, den):
    """Best-effort match of OpenShot's built-in profile description."""
    rate = num / den
    if abs(rate - 23.976) < 0.01:
        fps_str = "23.98"
    elif abs(rate - 29.97) < 0.01:
        fps_str = "29.97"
    elif abs(rate - 59.94) < 0.01:
        fps_str = "59.94"
    else:
        fps_str = "%g" % rate
    base = {
        (1920, 1080): "HD 1080p",
        (1280, 720): "HD 720p",
        (3840, 2160): "4K UHD",
        (2560, 1440): "QHD 1440p",
    }.get((width, height), "%dx%d" % (width, height))
    return "%s %s fps" % (base, fps_str)


# ---------------------------------------------------------------------------
# libopenshot JSON fragments
# ---------------------------------------------------------------------------
def _kf(value):
    """A single-point keyframe at frame 1, used for constant clip properties."""
    return {"Points": [{"co": {"X": 1.0, "Y": value}, "interpolation": 2}]}


def _wave_color(r=0.0, g=123.0, b=255.0, a=255.0):
    """The waveform preview colour stored on every clip."""
    def channel(y):
        return {"Points": [{
            "co": {"X": 1.0, "Y": y},
            "handle_left": {"X": 0.5, "Y": 1.0},
            "handle_right": {"X": 0.5, "Y": 0.0},
            "handle_type": 0,
            "interpolation": 0,
        }]}
    return {"alpha": channel(a), "blue": channel(b), "green": channel(g), "red": channel(r)}


def build_reader(meta, source_path):
    """The FFmpegReader description shared by the file list and each clip."""
    num, den = meta["fps_num"], meta["fps_den"]
    duration = meta["duration"]
    return {
        "acodec": "aac",
        "audio_bit_rate": 0,
        "audio_stream_index": 1,
        "audio_timebase": {"num": 1, "den": 1000},
        "channel_layout": 3,  # LAYOUT_STEREO
        "channels": meta["channels"],
        "display_ratio": {"num": 16, "den": 9},
        "duration": round(duration, 6),
        "file_size": str(meta["file_size"]),
        "fps": {"num": num, "den": den},
        "has_audio": True,
        "has_single_image": False,
        "has_video": True,
        "height": meta["height"],
        "interlaced_frame": False,
        "metadata": {"ENCODER": meta.get("encoder") or "Lavf"},
        "path": source_path,
        "pixel_format": 0,
        "pixel_ratio": {"num": 1, "den": 1},
        "sample_rate": meta["sample_rate"],
        "top_field_first": True,
        "type": "FFmpegReader",
        "vcodec": "h264",
        "video_bit_rate": 0,
        "video_length": str(seconds_to_frames(duration, num, den)),
        "video_stream_index": 0,
        "video_timebase": {"num": 1, "den": 1000},
        "width": meta["width"],
    }


def make_clip(clip_id, file_id, reader, position, start, end, title):
    """A fully-populated libopenshot clip covering [start, end] of the source."""
    return {
        "alpha": _kf(1.0),
        "anchor": 0,
        "channel_filter": _kf(-1.0),
        "channel_mapping": _kf(-1.0),
        "crop_height": _kf(1.0),
        "crop_width": _kf(1.0),
        "crop_x": _kf(0.0),
        "crop_y": _kf(0.0),
        "display": 0,
        "duration": round(end - start, 6),
        "effects": [],
        "end": round(end, 6),
        "file_id": file_id,
        "gravity": 4,
        "has_audio": _kf(-1.0),   # -1.0 enables the audio
        "has_video": _kf(-1.0),   # -1.0 enables the video
        "id": clip_id,
        "layer": LAYER_NUMBER,
        "location_x": _kf(0.0),
        "location_y": _kf(0.0),
        "mixing": 0,
        "perspective_c1_x": _kf(-1.0),
        "perspective_c1_y": _kf(-1.0),
        "perspective_c2_x": _kf(-1.0),
        "perspective_c2_y": _kf(-1.0),
        "perspective_c3_x": _kf(-1.0),
        "perspective_c3_y": _kf(-1.0),
        "perspective_c4_x": _kf(-1.0),
        "perspective_c4_y": _kf(-1.0),
        "position": round(position, 6),
        "reader": dict(reader),
        "rotation": _kf(0.0),
        "scale": 1,
        "scale_x": _kf(1.0),
        "scale_y": _kf(1.0),
        "shear_x": _kf(0.0),
        "shear_y": _kf(0.0),
        "start": round(start, 6),
        "time": _kf(1.0),
        "title": title,
        "volume": _kf(1.0),
        "wave_color": _wave_color(),
        "waveform": False,
    }


# ---------------------------------------------------------------------------
# Edition model
# ---------------------------------------------------------------------------
class Segment:
    __slots__ = ("chapter", "end", "keep", "label", "start")

    def __init__(self, start, end, label, keep, chapter=None):
        self.start = start
        self.end = end
        self.label = label
        self.keep = keep
        self.chapter = chapter or label

    @property
    def length(self):
        return self.end - self.start


def load_edition(path, source_duration):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    raw = data.get("sections") or []
    if not raw:
        raise ValueError("edition file has no 'sections'")

    marks = [
        {
            "start": parse_mark(item["mark"]),
            "keep": bool(item.get("keep", True)),
            "label": item.get("label", ""),
            "chapter": item.get("chapter") or item.get("label", ""),
        }
        for item in raw
    ]

    # Each section spans from its mark to the next mark (last one to the end).
    segments = []
    for i, mark in enumerate(marks):
        start = mark["start"]
        end = marks[i + 1]["start"] if i + 1 < len(marks) else source_duration
        end = min(end, source_duration)
        if end <= start:
            continue
        segments.append(Segment(start, end, mark["label"], mark["keep"], mark["chapter"]))
    return data, segments


# ---------------------------------------------------------------------------
# Project construction
# ---------------------------------------------------------------------------
def build_project(meta, edition, segments):
    num, den = meta["fps_num"], meta["fps_den"]
    source_path = meta["source_path"]
    title = os.path.basename(source_path)
    reader = build_reader(meta, source_path)

    file_entry = dict(reader)
    file_entry["id"] = "F1"
    file_entry["media_type"] = "video"

    clips = []
    markers = []
    position = 0.0
    clip_no = 0
    for seg in segments:
        if not seg.keep:
            continue
        clip_no += 1
        clips.append(make_clip("C%d" % clip_no, "F1", reader,
                               position, seg.start, seg.end, title))
        markers.append({
            "id": "M%d" % clip_no,
            "position": round(position, 6),
            "icon": "green.png",
        })
        position += seg.length

    project = {
        "id": "T0",
        "fps": {"num": num, "den": den},
        "display_ratio": {"num": 16, "den": 9},
        "pixel_ratio": {"num": 1, "den": 1},
        "width": meta["width"],
        "height": meta["height"],
        "sample_rate": meta["sample_rate"],
        "channels": meta["channels"],
        "channel_layout": 3,
        "settings": {},
        "clips": clips,
        "effects": [],
        "export_path": "",
        "import_path": "",
        "files": [file_entry],
        "duration": round(position, 6),
        "scale": 15,
        "tick_pixels": 100,
        "playhead_position": 0,
        "profile": profile_name(meta["width"], meta["height"], num, den),
        "layers": [
            {"id": "L%d" % n, "label": "", "number": n * 1000000, "y": 0, "lock": False}
            for n in range(1, 6)
        ],
        "markers": markers,
        "progress": [],
        "history": {"undo": [], "redo": []},
        "version": {"openshot-qt": "2.5.1", "libopenshot": "0.2.5"},
    }
    return project, num, den, os.path.splitext(title)[0]


# ---------------------------------------------------------------------------
# CMX3600 EDL (OpenShot imports this natively: File > Import Files)
# ---------------------------------------------------------------------------
def _tc(seconds, num, den):
    """Encode seconds so OpenShot's timecodeToSeconds() decodes it exactly.

    OpenShot reads a timecode as h*3600 + m*60 + s + frames/fps, so we keep the
    whole seconds and fold the sub-second remainder into the frame field.
    """
    fps_float = float(num) / float(den)
    fps_int = int(round(fps_float))
    whole = int(math.floor(seconds))
    frame = int(round((seconds - whole) * fps_float))
    if frame >= fps_int:
        whole += 1
        frame = 0
    hour, rem = divmod(whole, 3600)
    minute, sec = divmod(rem, 60)
    return "%02d:%02d:%02d:%02d" % (hour, minute, sec, frame)


def write_edl(path, source_path, segments, num, den):
    lines = ["TITLE: viditor edition", "FCM: NON-DROP FRAME"]
    position = 0.0
    index = 0
    for seg in segments:
        if not seg.keep:
            continue
        index += 1
        start_tc = _tc(seg.start, num, den)
        end_tc = _tc(seg.end, num, den)
        pos_tc = _tc(position, num, den)
        pos_end_tc = _tc(position + seg.length, num, den)
        # Emit a video AND an audio event so OpenShot keeps the audio on import.
        base = "%03d  AX       %%s     C        %s %s %s %s" % (
            index, start_tc, end_tc, pos_tc, pos_end_tc)
        lines.append(base % "V")
        lines.append(base % "A")
        lines.append("* FROM CLIP NAME: %s" % source_path)
        position += seg.length
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _pick_track(info, kind):
    for track in info["tracks"]:
        if track.get("type") == kind:
            return track
    return None


def load_plan(edition_path):
    """Read the source metadata and edit list into a reusable plan.

    Returns ``(edition, meta, segments, fps_num, fps_den)``. Shared by the
    project builder and the ffmpeg renderer.
    """
    with open(edition_path, "r", encoding="utf-8") as fh:
        edition = json.load(fh)

    source = os.path.abspath(os.path.expanduser(edition["source"]))
    if not os.path.exists(source):
        raise FileNotFoundError(source)

    info = mkvprobe.probe(source)
    video = _pick_track(info, 1)
    audio = _pick_track(info, 2)
    if not video or not video.get("width"):
        raise ValueError("no video track found in %s" % source)

    duration = info.get("duration_seconds") or 0.0
    fps_num, fps_den = guess_fps_ratio(video.get("fps") or 24.0)
    meta = {
        "source_path": source,
        "duration": duration,
        "fps": video.get("fps") or 24.0,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "width": video["width"],
        "height": video["height"],
        "sample_rate": (audio or {}).get("sample_rate") or 48000,
        "channels": (audio or {}).get("channels") or 2,
        "file_size": os.path.getsize(source),
        "encoder": info.get("writing_app"),
    }

    _, segments = load_edition(edition_path, duration)
    return edition, meta, segments, fps_num, fps_den


def _ffmeta_escape(value):
    return (value.replace("\\", "\\\\").replace("=", "\\=")
                 .replace(";", "\\;").replace("#", "\\#"))


def write_marks(prefix, segments):
    """Write chapter marks for the *edited* timeline.

    Emits ``<prefix>.chapters.txt`` (YouTube / players) and
    ``<prefix>.chapters.ffmeta`` (ffmpeg metadata, used to mux chapters in).
    """
    txt_path = prefix + ".chapters.txt"
    ffmeta_path = prefix + ".chapters.ffmeta"

    txt_lines = []
    ff_lines = [";FFMETADATA1"]
    position = 0.0
    for seg in segments:
        if not seg.keep:
            continue
        total = int(round(position))
        txt_lines.append("%d:%02d %s" % (total // 60, total % 60, seg.label))
        ff_lines += [
            "",
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            "START=%d" % int(round(position * 1000)),
            "END=%d" % int(round((position + seg.length) * 1000)),
            "title=%s" % _ffmeta_escape(seg.label),
        ]
        position += seg.length

    with open(txt_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(txt_lines) + "\n")
    with open(ffmeta_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(ff_lines) + "\n")
    return txt_path, ffmeta_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edition", default=DEFAULT_EDITION,
                        help="edit list JSON (default: edition.json)")
    parser.add_argument("--out", default=None,
                        help="output .osp path (default: from edition.json)")
    parser.add_argument("--edl", action="store_true",
                        help="also write a CMX3600 .edl next to the .osp")
    parser.add_argument("--no-mark", dest="mark", action="store_false",
                        help="do not write the chapter mark files")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the edit plan without writing any file")
    args = parser.parse_args(argv)

    if not os.path.exists(args.edition):
        print("error: edit list not found: %s" % args.edition, file=sys.stderr)
        if os.path.exists(os.path.join(BASE_DIR, "edition.example.json")):
            print("       copy edition.example.json to edition.json, then edit it.",
                  file=sys.stderr)
        return 2

    try:
        edition, meta, segments, fps_num, fps_den = load_plan(args.edition)
    except (OSError, ValueError) as ex:
        print("error: %s" % ex, file=sys.stderr)
        return 2

    project, fps_num, fps_den, stem = build_project(meta, edition, segments)

    kept = [s for s in segments if s.keep]
    removed = [s for s in segments if not s.keep]

    print("Source : %s" % meta["source_path"])
    print("        %.3fs  %dx%d  %.3f fps  (frame %d/%d)"
          % (meta["duration"], meta["width"], meta["height"], meta["fps"], fps_num, fps_den))
    print()
    print("Keep:")
    for seg in kept:
        print("  %s - %s  %-6.1fs  %s"
              % (format_mark(seg.start), format_mark(seg.end), seg.length, seg.label))
    if removed:
        print("Remove:")
        for seg in removed:
            print("  %s - %s  %-6.1fs  %s"
                  % (format_mark(seg.start), format_mark(seg.end), seg.length, seg.label))
    print()
    print("Edited length: %.1fs  (was %.1fs, removed %.1fs)"
          % (project["duration"], meta["duration"], meta["duration"] - project["duration"]))

    if args.dry_run:
        print("\n[dry-run] nothing written.")
        return 0

    out_path = args.out
    if not out_path:
        out_path = edition.get("output") or ("%s.edition.osp" % stem)
        if not os.path.isabs(out_path):
            out_path = os.path.join(BASE_DIR, out_path)

    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(project, fh, indent=2)
        fh.write("\n")
    print("\nWrote %s  (%d clips)" % (out_path, len(project["clips"])))

    if args.mark:
        txt_path, ffmeta_path = write_marks(os.path.splitext(out_path)[0], segments)
        print("Wrote %s" % txt_path)
        print("Wrote %s" % ffmeta_path)

    if args.edl:
        edl_path = os.path.splitext(out_path)[0] + ".edl"
        write_edl(edl_path, meta["source_path"], segments, fps_num, fps_den)
        print("Wrote %s" % edl_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
