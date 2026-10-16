#!/usr/bin/env python3
"""mkvprobe.py -- dependency-free Matroska (.mkv) metadata reader.

Parses the EBML container directly so the viditor build has no external
dependency on ffmpeg / ffprobe. It reports the fields the OpenShot project
builder needs: duration, frame rate, resolution and audio parameters.

Usage:
    python mkvprobe.py path/to/video.mkv        # human readable
    python mkvprobe.py --json path/to/video.mkv # machine readable
"""

from __future__ import annotations

import json
import struct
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


def probe(path):
    reader = EBMLReader(path)
    try:
        return reader.probe()
    finally:
        reader.close()


def _pretty(info):
    lines = []
    lines.append("File       : %s" % info["path"])
    lines.append("Format     : %s (v%s)" % (info.get("format"), info.get("format_version")))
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
        if track.get("sample_rate"):
            lines.append("    audio     : %s Hz, %s ch" % (track["sample_rate"], track.get("channels")))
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
