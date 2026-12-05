#!/usr/bin/env python3
"""render.py -- render the edited video with ffmpeg (no OpenShot GUI needed).

Reads the same ``edition.json`` used by ``build_openshot.py``, keeps the
segments with ``"keep": true``, and writes a single h.264 / AAC mp4 with the
chapter marks embedded in the file.

ffmpeg is located via ``--ffmpeg``, then the ``VIDITOR_FFMPEG`` / ``FFMPEG``
environment variables, then ``ffmpeg`` on PATH, then an optional
``viditor.local.json`` (``{"ffmpeg": "..."}``), then a binary bundled by the
``imageio-ffmpeg`` pip package.

MP4/MOV sources are probed with the sibling ``ffprobe`` of the resolved ffmpeg
(when ``--ffmpeg`` names a full path), or via ``VIDITOR_FFPROBE``/``FFPROBE``/
PATH as described in ``mkvprobe.py``.

Usage:
    python render.py                      # write <stem>.edition.mp4
    python render.py --out cut.mp4
    python render.py --crf 20 --preset medium
    python render.py --dry-run            # print the ffmpeg command only
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys

import build_openshot as bo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EDITION = os.path.join(BASE_DIR, "edition.json")
LOCAL_CONFIG = os.path.join(BASE_DIR, "viditor.local.json")


def load_local_config():
    """Optional per-machine settings, e.g. {"ffmpeg": "C:\\\\path\\\\to\\\\ffmpeg.exe"}."""
    if os.path.exists(LOCAL_CONFIG):
        try:
            with open(LOCAL_CONFIG, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}
    return {}


def find_ffmpeg(explicit=None):
    """Locate ffmpeg: --ffmpeg, env vars, PATH, local config, imageio-ffmpeg."""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for var in ("VIDITOR_FFMPEG", "FFMPEG"):
        value = os.environ.get(var)
        if value and os.path.exists(value):
            return value
    found = shutil.which("ffmpeg")
    if found:
        return found
    configured = load_local_config().get("ffmpeg")
    if configured and os.path.exists(configured):
        return configured
    try:
        imageio_ffmpeg = importlib.import_module("imageio_ffmpeg")
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def set_ffprobe_hint(ffmpeg_path):
    """Point mkvprobe at ffprobe when only ``--ffmpeg`` was given.

    ``ffmpeg`` and ``ffprobe`` ship as a pair, so an explicit ffmpeg path is
    enough to locate the probe used for MP4/MOV sources. An already-set
    ``VIDITOR_FFPROBE`` always wins.
    """
    if os.environ.get("VIDITOR_FFPROBE"):
        return
    name = "ffprobe.exe" if ffmpeg_path.lower().endswith(".exe") else "ffprobe"
    candidate = os.path.join(os.path.dirname(os.path.abspath(ffmpeg_path)), name)
    if os.path.isfile(candidate):
        os.environ["VIDITOR_FFPROBE"] = candidate


def keep_ranges(segments):
    """Merge the kept sections into contiguous (start, end) source ranges."""
    ranges = []
    for seg in segments:
        if not seg.keep:
            continue
        if ranges and abs(ranges[-1][1] - seg.start) < 1e-6:
            ranges[-1][1] = seg.end
        else:
            ranges.append([seg.start, seg.end])
    return [(round(a, 3), round(b, 3)) for a, b in ranges]


def build_command(ffmpeg, source, ranges, out_path, chapters, crf, preset, limit=None):
    cmd = [ffmpeg, "-y", "-hide_banner", "-i", source]
    if chapters and os.path.exists(chapters):
        cmd += ["-f", "ffmetadata", "-i", chapters]

    chains = []
    labels = []
    for i, (a, b) in enumerate(ranges):
        chains.append("[0:v]trim=start=%.3f:end=%.3f,setpts=PTS-STARTPTS[v%d]" % (a, b, i))
        chains.append("[0:a]atrim=start=%.3f:end=%.3f,asetpts=PTS-STARTPTS[a%d]" % (a, b, i))
        labels.append("[v%d][a%d]" % (i, i))
    chains.append("%sconcat=n=%d:v=1:a=1[outv][outa]" % ("".join(labels), len(ranges)))

    cmd += ["-filter_complex", ";".join(chains), "-map", "[outv]", "-map", "[outa]"]
    if chapters and os.path.exists(chapters):
        cmd += ["-map_metadata", "1", "-map_chapters", "1"]
    cmd += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
    ]
    if limit:
        cmd += ["-t", str(limit)]
    cmd.append(out_path)
    return cmd


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edition", default=DEFAULT_EDITION,
                        help="edit list JSON (default: edition.json)")
    parser.add_argument("--out", default=None,
                        help="output mp4 path (default: from edition.json)")
    parser.add_argument("--ffmpeg", default=None, help="path to the ffmpeg binary")
    parser.add_argument("--crf", type=int, default=18, help="x264 quality (lower=better, default 18)")
    parser.add_argument("--preset", default="medium",
                        help="x264 preset (default medium)")
    parser.add_argument("--limit", type=float, default=None,
                        help="only render the first N seconds (preview)")
    parser.add_argument("--no-chapters", dest="chapters", action="store_false",
                        help="do not embed chapter marks")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the ffmpeg command without running it")
    args = parser.parse_args(argv)

    if args.ffmpeg:
        set_ffprobe_hint(args.ffmpeg)

    try:
        edition, meta, segments, _, _ = bo.load_plan(args.edition)
    except (OSError, ValueError) as ex:
        print("error: %s" % ex, file=sys.stderr)
        return 2

    ranges = keep_ranges(segments)
    if not ranges:
        print("error: nothing to keep in %s" % args.edition, file=sys.stderr)
        return 2

    stem = os.path.splitext(os.path.basename(meta["source_path"]))[0]
    osp = edition.get("output") or ("%s.edition.osp" % stem)
    osp = osp if os.path.isabs(osp) else os.path.join(BASE_DIR, osp)
    prefix = os.path.splitext(osp)[0]

    out_path = args.out or (prefix + ".mp4")
    if not os.path.isabs(out_path):
        out_path = os.path.join(BASE_DIR, out_path)

    chapters = None
    if args.chapters:
        _, chapters = bo.write_marks(prefix, segments)

    ffmpeg = find_ffmpeg(args.ffmpeg)
    if not ffmpeg:
        print("error: ffmpeg not found.", file=sys.stderr)
        print("  Install it and put it on PATH, or point at it with --ffmpeg,", file=sys.stderr)
        print("  the VIDITOR_FFMPEG/FFMPEG env var, or \"ffmpeg\" in viditor.local.json.",
              file=sys.stderr)
        return 3

    print("ffmpeg : %s" % ffmpeg)
    print("Source : %s" % meta["source_path"])
    print("Output : %s" % out_path)
    print("Keep   : %s" % ", ".join("%.1f-%.1f" % (a, b) for a, b in ranges))
    if chapters:
        print("Chapters: %s" % chapters)

    cmd = build_command(ffmpeg, meta["source_path"], ranges, out_path, chapters,
                        args.crf, args.preset, args.limit)

    if args.dry_run:
        print("\n" + " ".join(_quote(p) for p in cmd))
        return 0

    print("\nRendering (this re-encodes the kept parts; expect a few minutes)...\n")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print("\nerror: ffmpeg exited with code %d" % result.returncode, file=sys.stderr)
        return result.returncode

    size = os.path.getsize(out_path)
    print("\nDone: %s  (%.1f MB)" % (out_path, size / 1e6))
    return 0


def _quote(part):
    return '"%s"' % part if " " in part else part


if __name__ == "__main__":
    raise SystemExit(main())
