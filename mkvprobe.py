#!/usr/bin/env python3
"""mkvprobe.py -- video container metadata reader (Matroska native, MP4 via ffprobe).

Matroska/WebM (EBML) is parsed directly, with no external dependency, so the
viditor build needs nothing installed to inspect an .mkv. MP4/MOV (ISO-BMFF),
which is what phones produce, is read through ``ffprobe`` -- the same toolchain
``render.py`` already requires -- and mapped onto the identical result shape.

It reports the fields the OpenShot project builder needs: duration, frame rate,
resolution (display dimensions after rotation), rotation and audio parameters.

Usage:
    python mkvprobe.py path/to/video.mp4         # human readable
    python mkvprobe.py --json path/to/video.mkv  # machine readable

ffprobe is located via the ``VIDITOR_FFPROBE`` / ``FFPROBE`` environment
variables, ``ffprobe`` on PATH, then ``viditor.local.json``
(``{"ffprobe": "..."}``; a configured ``{"ffmpeg": "..."}`` also works -- its
sibling ffprobe is used). ``probe(path, ffprobe=...)`` accepts an explicit
path for callers that already know it.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys

# --- EBML element IDs (raw, length marker included) --------------------------
ID_EBML = 0x1A45DFA3
ID_DOCTYPE = 0x4282
ID_DOCTYPE_VERSION = 0x4287
ID_SEGMENT = 0x18538067
ID_INFO = 0x1549A966
ID_TIMESTAMP_SCALE = 0x2AD7B1
ID_DURATION = 0x4489
ID_MUXING_APP = 0x4D80
ID_WRITING_APP = 0x5741
ID_DATE_UTC = 0x4461
ID_TITLE = 0x7BA9
ID_TRACKS = 0x1654AE6B
ID_TRACK_ENTRY = 0xAE
ID_TRACK_NUMBER = 0xD7
ID_TRACK_TYPE = 0x83
ID_CODEC_ID = 0x86
ID_DEFAULT_DURATION = 0x23E383
ID_LANGUAGE = 0x22B59C
ID_VIDEO = 0xE0
ID_PIXEL_WIDTH = 0xB0
ID_PIXEL_HEIGHT = 0xBA
ID_DISPLAY_WIDTH = 0x54B0
ID_DISPLAY_HEIGHT = 0x54BA
ID_AUDIO = 0xE1
ID_SAMPLING_FREQ = 0xB5
ID_CHANNELS = 0x9F
ID_BIT_DEPTH = 0x6264
ID_CLUSTER = 0x1F43B675
ID_TIMECODE = 0xE7

# Master elements we descend into; everything else is a leaf we read directly.
MASTERS = {
    ID_EBML,
    ID_SEGMENT,
    ID_INFO,
    ID_TRACKS,
    ID_TRACK_ENTRY,
    ID_VIDEO,
    ID_AUDIO,
}

# --- container sniffing ------------------------------------------------------
EBML_MAGIC = b"\x1aE\xdf\xa3"   # Matroska / WebM
ISO_BMFF_MAGIC = b"ftyp"        # ISO base media (MP4/MOV), at offset 4
PROBE_TIMEOUT = 120             # seconds; a hung ffprobe must not hang a render

# ISO-BMFF stream kinds -> the Matroska track numbers this module reports.
STREAM_TYPES = {"video": 1, "audio": 2, "subtitle": 17}


def detect_container_from_header(header):
    """Classify a media file from its first bytes: ``"matroska"``, ``"mp4"`` or None."""
    if header[:4] == EBML_MAGIC:
        return "matroska"
    if len(header) >= 8 and header[4:8] == ISO_BMFF_MAGIC:
        return "mp4"
    return None


def detect_container(path):
    """Read the first bytes of ``path`` (raising OSError if it is unreadable)."""
    with open(path, "rb") as handle:
        return detect_container_from_header(handle.read(16))


# --- ffprobe discovery / MP4 mapping ----------------------------------------
def _sibling_ffprobe(executable):
    """The ffprobe sitting next to ``executable`` (ffmpeg is usually paired)."""
    if not executable:
        return None
    name = "ffprobe.exe" if executable.lower().endswith(".exe") else "ffprobe"
    candidate = os.path.join(os.path.dirname(os.path.abspath(executable)), name)
    return candidate if os.path.isfile(candidate) else None


def find_ffprobe(explicit=None):
    """Locate ffprobe: explicit path, env vars, PATH, then viditor.local.json."""
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for variable in ("VIDITOR_FFPROBE", "FFPROBE"):
        value = os.environ.get(variable)
        if value:
            if os.path.isfile(value):
                return value
            sibling = _sibling_ffprobe(value)
            if sibling:
                return sibling
    found = shutil.which("ffprobe")
    if found:
        return found
    for variable in ("VIDITOR_FFMPEG", "FFMPEG"):
        sibling = _sibling_ffprobe(os.environ.get(variable))
        if sibling:
            return sibling
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viditor.local.json")
    config = {}
    if os.path.exists(local):
        try:
            with open(local, "r", encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError):
            config = {}
    configured = config.get("ffprobe")
    if configured and os.path.isfile(configured):
        return configured
    return _sibling_ffprobe(config.get("ffmpeg"))


def _first_number(value):
    """First finite float from a ffprobe value (string or number), or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _parse_rate(value):
    """A ffprobe rational ("30000/1001", "0/0") -> float, or None."""
    if not isinstance(value, str) or "/" not in value:
        return None
    numerator, _, denominator = value.partition("/")
    top = _first_number(numerator)
    bottom = _first_number(denominator)
    if top is None or bottom is None or bottom == 0.0 or top <= 0.0:
        return None
    return top / bottom


def _stream_rotation(stream):
    """Display-matrix or tag rotation in degrees, or None when unstated."""
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, dict) and item.get("rotation") is not None:
                rotation = _first_number(item.get("rotation"))
                if rotation is not None:
                    return rotation
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for key in ("rotate", "rotation"):
            rotation = _first_number(tags.get(key))
            if rotation is not None:
                return rotation
    return None


def mp4_info(path, probe):
    """Map ``ffprobe -show_format -show_streams`` JSON onto the probe() shape.

    ``width``/``height`` are the *display* dimensions: a phone records portrait
    video into a landscape container and marks it with a -90/+90 display
    matrix, and ffmpeg autorotates on render, so the display dimensions are
    what the project builder must describe. The coded dimensions are kept as
    ``coded_width``/``coded_height`` and the angle as ``rotation``.

    The frame rate comes from ``avg_frame_rate`` first: camera MP4s can declare
    a bogus ``r_frame_rate`` (a 120 fps tag on 30 fps slow-mo footage), and the
    average is the honest number.
    """
    fmt = probe.get("format") if isinstance(probe.get("format"), dict) else {}
    streams = [s for s in (probe.get("streams") or []) if isinstance(s, dict)]
    tags = fmt.get("tags") if isinstance(fmt.get("tags"), dict) else {}

    info = {
        "path": path,
        "format": "mp4" if path.lower().endswith((".mp4", ".m4v")) else "mov",
        "format_version": None,
        "muxing_app": None,
        "writing_app": tags.get("encoder") or tags.get("com.android.model"),
        "title": tags.get("title"),
        "timestamp_scale": 1_000_000,
        "duration": None,
        "tracks": [],
        "file_size": os.path.getsize(path),
        "probe_backend": "ffprobe",
    }

    duration = _first_number(fmt.get("duration"))
    if duration is None or duration <= 0.0:
        durations = [_first_number(stream.get("duration")) for stream in streams]
        durations = [d for d in durations if d is not None and d > 0.0]
        duration = max(durations) if durations else None
    if duration is not None:
        info["duration"] = duration
        info["duration_seconds"] = duration

    for stream in streams:
        codec_type = stream.get("codec_type")
        kind = STREAM_TYPES.get(codec_type)
        if kind is None:
            continue
        stream_tags = stream.get("tags") if isinstance(stream.get("tags"), dict) else {}
        width = stream.get("width")
        height = stream.get("height")
        rotation = _stream_rotation(stream)
        display_width, display_height = width, height
        if (width and height and rotation is not None
                and abs(int(round(rotation))) % 180 == 90):
            display_width, display_height = height, width

        fps = None
        default_duration_ns = None
        if kind == 1:
            fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(
                stream.get("r_frame_rate"))
            if fps:
                default_duration_ns = int(round(1e9 / fps))

        sample_rate = stream.get("sample_rate")
        sample_rate = int(float(sample_rate)) if _first_number(sample_rate) else None
        bit_depth = stream.get("bits_per_raw_sample") or stream.get("bits_per_sample")
        bit_depth = int(float(bit_depth)) if _first_number(bit_depth) else None

        info["tracks"].append({
            "number": stream.get("index"),
            "type": kind,
            "codec": stream.get("codec_name"),
            "default_duration_ns": default_duration_ns,
            "language": stream_tags.get("language"),
            "width": display_width,
            "height": display_height,
            "coded_width": width,
            "coded_height": height,
            "rotation": rotation,
            "sample_rate": sample_rate,
            "channels": stream.get("channels"),
            "bit_depth": bit_depth,
            "fps": fps,
        })
    return info


def probe_mp4(path, ffprobe=None):
    """Probe an MP4/MOV with ffprobe and return the mkvprobe info dict."""
    tool = find_ffprobe(ffprobe)
    if not tool:
        raise ValueError(
            "MP4/MOV input needs ffprobe, which was not found (put it on PATH, "
            "set VIDITOR_FFPROBE/FFPROBE, or add \"ffprobe\" to viditor.local.json)")
    command = [tool, "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", path]
    try:
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            timeout=PROBE_TIMEOUT, check=False)
    except (OSError, subprocess.SubprocessError) as ex:
        raise ValueError("ffprobe could not run: %s" % ex)
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()
        raise ValueError("ffprobe failed on %s: %s"
                         % (path, detail[-1] if detail
                            else "exit code %d" % completed.returncode))
    try:
        data = json.loads(completed.stdout or "{}")
    except ValueError as ex:
        raise ValueError("ffprobe output for %s is not valid JSON: %s" % (path, ex))
    return mp4_info(path, data)


class EBMLReader:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.f.seek(0, 2)
        self.file_size = self.f.tell()

    def close(self):
        self.f.close()

    # --- primitive readers -------------------------------------------------
    def read_id(self, f):
        raw = f.read(1)
        if not raw:
            return None
        first = raw[0]
        length = 1
        mask = 0x80
        while length <= 4 and not (first & mask):
            mask >>= 1
            length += 1
        if length > 4:
            raise ValueError("invalid EBML element id")
        data = raw + f.read(length - 1)
        return int.from_bytes(data, "big")

    def read_size(self, f):
        raw = f.read(1)
        if not raw:
            return None, True
        first = raw[0]
        length = 1
        mask = 0x80
        while length <= 8 and not (first & mask):
            mask >>= 1
            length += 1
        if length > 8:
            raise ValueError("invalid EBML size")
        value_bits = first & (mask - 1)
        rest = f.read(length - 1)
        value = value_bits
        for byte in rest:
            value = (value << 8) | byte
        unknown = value == (1 << (7 * length)) - 1
        return value, unknown

    @staticmethod
    def read_uint(data):
        return int.from_bytes(data, "big") if data else 0

    @staticmethod
    def read_float(data):
        if len(data) == 4:
            return struct.unpack(">f", data)[0]
        if len(data) == 8:
            return struct.unpack(">d", data)[0]
        return 0.0

    @staticmethod
    def read_string(data):
        return data.decode("utf-8", "replace").rstrip("\x00")

    # --- container walking -------------------------------------------------
    def iter_children(self, f, end):
        """Yield (element_id, size, data_start) for direct children up to `end`.

        `size` is None for unknown-sized elements (then data_start -> end).
        """
        while f.tell() < end:
            pos = f.tell()
            element_id = self.read_id(f)
            if element_id is None:
                return
            size, unknown = self.read_size(f)
            data_start = f.tell()
            if unknown:
                yield element_id, None, data_start
                return
            yield element_id, size, data_start
            next_pos = data_start + size
            if next_pos <= pos:  # corrupt / would not advance
                return
            f.seek(next_pos)

    def read_leaf(self, f, size):
        return f.read(size)

    # --- targeted parse ----------------------------------------------------
    def probe(self):
        f = self.f
        f.seek(0)
        info = {
            "path": self.path,
            "format": None,
            "format_version": None,
            "muxing_app": None,
            "writing_app": None,
            "title": None,
            "timestamp_scale": 1_000_000,  # Matroska default (ns)
            "duration": None,
            "tracks": [],
        }

        info["file_size"] = self.file_size

        # EBML header
        for element_id, size, data_start in self.iter_children(f, self.file_size):
            if element_id == ID_EBML:
                self._parse_ebml_header(f, data_start, size, info)
            elif element_id == ID_SEGMENT:
                seg_end = self.file_size if size is None else data_start + size
                self._parse_segment(f, data_start, seg_end, info)
                break
            else:
                if size is None:
                    break
                f.seek(data_start + size)

        self._finalize(info)
        return info

    def _parse_ebml_header(self, f, start, size, info):
        f.seek(start)
        end = start + size
        for element_id, esize, data_start in self.iter_children(f, end):
            f.seek(data_start)
            data = self.read_leaf(f, esize)
            if element_id == ID_DOCTYPE:
                info["format"] = self.read_string(data)
            elif element_id == ID_DOCTYPE_VERSION:
                info["format_version"] = self.read_uint(data)
            f.seek(data_start + esize)

    def _parse_segment(self, f, start, end, info):
        f.seek(start)
        for element_id, size, data_start in self.iter_children(f, end):
            if element_id == ID_INFO:
                self._parse_info(f, data_start, data_start + size, info)
            elif element_id == ID_TRACKS:
                self._parse_tracks(f, data_start, data_start + size, info)
            else:
                if size is None:
                    return
                f.seek(data_start + size)

    def _parse_info(self, f, start, end, info):
        f.seek(start)
        for element_id, size, data_start in self.iter_children(f, end):
            f.seek(data_start)
            data = self.read_leaf(f, size)
            if element_id == ID_TIMESTAMP_SCALE:
                info["timestamp_scale"] = self.read_uint(data)
            elif element_id == ID_DURATION:
                info["duration"] = self.read_float(data)
            elif element_id == ID_MUXING_APP:
                info["muxing_app"] = self.read_string(data)
            elif element_id == ID_WRITING_APP:
                info["writing_app"] = self.read_string(data)
            elif element_id == ID_TITLE:
                info["title"] = self.read_string(data)
            f.seek(data_start + size)

    def _parse_tracks(self, f, start, end, info):
        f.seek(start)
        for element_id, size, data_start in self.iter_children(f, end):
            if element_id == ID_TRACK_ENTRY:
                info["tracks"].append(self._parse_track_entry(f, data_start, data_start + size))
            else:
                f.seek(data_start + size)

    def _parse_track_entry(self, f, start, end):
        track = {
            "number": None,
            "type": None,
            "codec": None,
            "default_duration_ns": None,
            "language": None,
            "width": None,
            "height": None,
            "sample_rate": None,
            "channels": None,
            "bit_depth": None,
        }
        f.seek(start)
        for element_id, size, data_start in self.iter_children(f, end):
            if element_id == ID_VIDEO:
                self._parse_video(f, data_start, data_start + size, track)
            elif element_id == ID_AUDIO:
                self._parse_audio(f, data_start, data_start + size, track)
            else:
                f.seek(data_start)
                data = self.read_leaf(f, size)
                if element_id == ID_TRACK_NUMBER:
                    track["number"] = self.read_uint(data)
                elif element_id == ID_TRACK_TYPE:
                    track["type"] = self.read_uint(data)
                elif element_id == ID_CODEC_ID:
                    track["codec"] = self.read_string(data)
                elif element_id == ID_DEFAULT_DURATION:
                    track["default_duration_ns"] = self.read_uint(data)
                elif element_id == ID_LANGUAGE:
                    track["language"] = self.read_string(data)
                f.seek(data_start + size)
        return track

    def _parse_video(self, f, start, end, track):
        f.seek(start)
        for element_id, size, data_start in self.iter_children(f, end):
            f.seek(data_start)
            data = self.read_leaf(f, size)
            if element_id == ID_PIXEL_WIDTH:
                track["width"] = self.read_uint(data)
            elif element_id == ID_PIXEL_HEIGHT:
                track["height"] = self.read_uint(data)
            f.seek(data_start + size)

    def _parse_audio(self, f, start, end, track):
        f.seek(start)
        for element_id, size, data_start in self.iter_children(f, end):
            f.seek(data_start)
            data = self.read_leaf(f, size)
            if element_id == ID_SAMPLING_FREQ:
                track["sample_rate"] = self.read_float(data)
            elif element_id == ID_CHANNELS:
                track["channels"] = self.read_uint(data)
            elif element_id == ID_BIT_DEPTH:
                track["bit_depth"] = self.read_uint(data)
            f.seek(data_start + size)

    def _finalize(self, info):
        scale = info.get("timestamp_scale") or 1_000_000
        if info.get("duration") is not None:
            info["duration_seconds"] = info["duration"] * scale / 1e9

        for track in info["tracks"]:
            if track.get("type") == 1:  # video
                dd = track.get("default_duration_ns")
                track["fps"] = (1e9 / dd) if dd else None
            if track.get("sample_rate"):
                track["sample_rate"] = int(round(track["sample_rate"]))


def probe(path, ffprobe=None):
    """Read duration/fps/resolution/tracks from any supported container.

    Matroska/WebM is parsed in-process; MP4/MOV is read with ffprobe. An
    unrecognised header still goes down the EBML path, so the historical error
    for non-video files is unchanged.
    """
    container = detect_container(path)
    if container == "mp4":
        return probe_mp4(path, ffprobe)
    reader = EBMLReader(path)
    try:
        return reader.probe()
    finally:
        reader.close()


def _pretty(info):
    lines = []
    lines.append("File       : %s" % info["path"])
    version = info.get("format_version")
    lines.append("Format     : %s%s" % (info.get("format"),
                                       " (v%s)" % version if version is not None else ""))
    lines.append("Muxing app : %s" % info.get("muxing_app"))
    lines.append("Writing app: %s" % info.get("writing_app"))
    if info.get("title"):
        lines.append("Title      : %s" % info["title"])
    dur = info.get("duration_seconds")
    if dur is not None:
        m, s = divmod(dur, 60)
        lines.append("Duration   : %.3fs (%02d:%06.3f)" % (dur, int(m), s))
    for track in info["tracks"]:
        kind = {1: "video", 2: "audio", 17: "subtitle"}.get(track.get("type"), str(track.get("type")))
        lines.append("- Track %s: %s codec=%s" % (track.get("number"), kind, track.get("codec")))
        if common := track.get("fps"):
            lines.append("    fps       : %.5f (default_duration %s ns)" % (common, track.get("default_duration_ns")))
        if track.get("width"):
            lines.append("    resolution: %sx%s" % (track["width"], track["height"]))
        rotation = track.get("rotation")
        if rotation:
            lines.append("    rotation  : %+d deg (coded %sx%s)"
                         % (int(round(rotation)), track.get("coded_width"),
                            track.get("coded_height")))
        if track.get("sample_rate"):
            lines.append("    audio     : %s Hz, %s ch" % (track["sample_rate"], track.get("channels")))
    if info.get("probe_backend"):
        lines.append("Probe      : %s" % info["probe_backend"])
    return "\n".join(lines)


def main(argv):
    as_json = "--json" in argv
    args = [a for a in argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    info = probe(args[0])
    if as_json:
        print(json.dumps(info, indent=2))
    else:
        print(_pretty(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
