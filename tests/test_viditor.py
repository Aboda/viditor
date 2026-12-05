#!/usr/bin/env python3
"""Tests for viditor. Run with:  python tests/test_viditor.py"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import build_openshot as bo  # noqa: E402
import mkvprobe  # noqa: E402
import render  # noqa: E402
import upload_youtube as yt  # noqa: E402

# Optional real-fixture check for the MP4 path: point VIDITOR_TEST_MP4 at a real
# phone MP4, or leave it unset and the workspace's M0 fixture is used when
# present. The test skips itself when neither the file nor ffprobe exists, so
# the suite stays runnable on a bare interpreter.
MP4_FIXTURE = os.environ.get("VIDITOR_TEST_MP4") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "..", "..", "work", "m0", "clips", "g7power",
                 "VID_20261130_164254209.mp4"))


class ContainerTests(unittest.TestCase):
    def test_detect_ebml(self):
        header = b"\x1aE\xdf\xa3" + b"\x00" * 12
        self.assertEqual(mkvprobe.detect_container_from_header(header), "matroska")

    def test_detect_iso_bmff(self):
        header = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 8
        self.assertEqual(mkvprobe.detect_container_from_header(header), "mp4")

    def test_detect_unknown(self):
        self.assertIsNone(mkvprobe.detect_container_from_header(b"RIFF0000WAVE"))
        self.assertIsNone(mkvprobe.detect_container_from_header(b""))


class Mp4MapTests(unittest.TestCase):
    """The ffprobe JSON -> probe() mapping, without needing ffprobe itself."""

    def _probe(self):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".mp4")
        with os.fdopen(fd, "wb") as fh:
            fh.write(b"\x00" * 16)
        self.addCleanup(os.remove, path)
        data = {
            "format": {
                "duration": "12.138667",
                "tags": {"encoder": "Lavf60.16.100",
                         "com.android.model": "moto g(7) power"},
            },
            "streams": [
                {
                    "index": 0, "codec_type": "video", "codec_name": "h264",
                    "width": 1920, "height": 1080,
                    "avg_frame_rate": "16335000/545201",
                    "r_frame_rate": "120/1",
                    "side_data_list": [{"rotation": -90}],
                    "tags": {"language": "eng"},
                },
                {
                    "index": 1, "codec_type": "audio", "codec_name": "aac",
                    "sample_rate": "48000", "channels": 2,
                    "tags": {"language": "eng"},
                },
            ],
        }
        return mkvprobe.mp4_info(path, data)

    def test_duration_and_format(self):
        info = self._probe()
        self.assertEqual(info["format"], "mp4")
        self.assertAlmostEqual(info["duration_seconds"], 12.138667, places=6)
        self.assertEqual(info["writing_app"], "Lavf60.16.100")

    def test_video_uses_display_dims_and_average_fps(self):
        video = self._probe()["tracks"][0]
        self.assertEqual(video["type"], 1)
        # -90 degrees: portrait footage stored in a landscape container
        self.assertEqual((video["width"], video["height"]), (1080, 1920))
        self.assertEqual((video["coded_width"], video["coded_height"]), (1920, 1080))
        self.assertEqual(video["rotation"], -90)
        # avg_frame_rate, not the bogus r_frame_rate=120/1 tag
        self.assertAlmostEqual(video["fps"], 29.9614, places=3)
        self.assertEqual(video["default_duration_ns"], 33376247)

    def test_audio_track(self):
        audio = self._probe()["tracks"][1]
        self.assertEqual(audio["type"], 2)
        self.assertEqual(audio["sample_rate"], 48000)
        self.assertEqual(audio["channels"], 2)

    def test_build_openshot_accepts_probe_shape(self):
        # load_plan/authour expects video["width"], info["duration_seconds"], etc.
        info = self._probe()
        self.assertIsNotNone(info["tracks"][0].get("width"))
        self.assertIsNotNone(info.get("duration_seconds"))


@unittest.skipUnless(os.path.isfile(MP4_FIXTURE) and mkvprobe.find_ffprobe(),
                     "real MP4 fixture and ffprobe not available")
class Mp4IntegrationTests(unittest.TestCase):
    def test_probe_real_mp4(self):
        self.assertEqual(mkvprobe.detect_container(MP4_FIXTURE), "mp4")
        info = mkvprobe.probe(MP4_FIXTURE)
        self.assertEqual(info["probe_backend"], "ffprobe")
        video = [t for t in info["tracks"] if t["type"] == 1][0]
        audio = [t for t in info["tracks"] if t["type"] == 2][0]
        self.assertEqual((video["width"], video["height"]), (1080, 1920))
        self.assertEqual(video["rotation"], -90)
        self.assertAlmostEqual(info["duration_seconds"], 12.138667, places=3)
        self.assertAlmostEqual(video["fps"], 29.961, places=2)
        self.assertEqual((audio["sample_rate"], audio["channels"]), (48000, 2))


class MarkTests(unittest.TestCase):
    def test_parse_mark(self):
        self.assertEqual(bo.parse_mark("00:00"), 0.0)
        self.assertEqual(bo.parse_mark("04:01"), 241.0)
        self.assertEqual(bo.parse_mark("01:02:03"), 3723.0)
        self.assertEqual(bo.parse_mark(12), 12.0)

    def test_parse_mark_rejects_garbage(self):
        with self.assertRaises(ValueError):
            bo.parse_mark("not-a-time")

    def test_format_mark(self):
        self.assertEqual(bo.format_mark(0), "00:00")
        self.assertEqual(bo.format_mark(241), "04:01")
        self.assertEqual(bo.format_mark(1930.9), "32:11")


class FpsTests(unittest.TestCase):
    def test_guess_fps_ratio(self):
        self.assertEqual(bo.guess_fps_ratio(24000 / 1001), (24000, 1001))
        self.assertEqual(bo.guess_fps_ratio(29.97003), (30000, 1001))
        self.assertEqual(bo.guess_fps_ratio(30.0), (30, 1))
        self.assertEqual(bo.guess_fps_ratio(25.0), (25, 1))

    def test_seconds_to_frames(self):
        self.assertEqual(bo.seconds_to_frames(1.0, 24000, 1001), 24)
        self.assertEqual(bo.seconds_to_frames(0.0, 30, 1), 0)

    def test_profile_name(self):
        self.assertEqual(bo.profile_name(1920, 1080, 24000, 1001), "HD 1080p 23.98 fps")
        self.assertEqual(bo.profile_name(1280, 720, 30, 1), "HD 720p 30 fps")


class EditionTests(unittest.TestCase):
    def _write(self, sections):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"sections": sections}, fh)
        self.addCleanup(os.remove, path)
        return path

    def test_sections_span_to_next_mark(self):
        path = self._write([
            {"mark": "00:00", "keep": True, "label": "a"},
            {"mark": "00:10", "keep": False, "label": "b"},
            {"mark": "00:20", "keep": True, "label": "c", "chapter": "C"},
        ])
        _, segments = bo.load_edition(path, source_duration=30.0)
        self.assertEqual([(s.start, s.end) for s in segments], [(0, 10), (10, 20), (20, 30)])
        self.assertEqual([s.keep for s in segments], [True, False, True])
        # chapter falls back to label when absent
        self.assertEqual(segments[0].chapter, "a")
        self.assertEqual(segments[2].chapter, "C")

    def test_trailing_section_runs_to_end(self):
        path = self._write([{"mark": "00:05", "keep": True, "label": "x"}])
        _, segments = bo.load_edition(path, source_duration=42.0)
        self.assertEqual((segments[0].start, segments[0].end), (5, 42))


class KeepRangeTests(unittest.TestCase):
    def _seg(self, start, end, keep):
        return bo.Segment(start, end, "l", keep, "c")

    def test_merges_contiguous_keeps(self):
        segs = [self._seg(0, 10, True), self._seg(10, 20, True), self._seg(20, 30, False)]
        self.assertEqual(render.keep_ranges(segs), [(0.0, 20.0)])

    def test_leaves_gaps_for_cuts(self):
        segs = [self._seg(0, 10, True), self._seg(10, 20, False), self._seg(20, 30, True)]
        self.assertEqual(render.keep_ranges(segs), [(0.0, 10.0), (20.0, 30.0)])


class YouTubeTests(unittest.TestCase):
    def _seg(self, start, end, chapter):
        return bo.Segment(start, end, chapter, True, chapter)

    def test_short_chapter_is_folded(self):
        segs = [
            self._seg(0, 20, "Intro"),
            self._seg(20, 25, "Tiny"),   # 5s -> folded into the previous chapter
            self._seg(25, 60, "Main"),
        ]
        self.assertEqual(yt.youtube_chapters(segs), ["0:00 Intro", "0:25 Main"])

    def test_chapters_start_at_zero(self):
        segs = [self._seg(0, 30, "A"), self._seg(30, 60, "B"), self._seg(60, 90, "C")]
        chapters = yt.youtube_chapters(segs)
        self.assertTrue(chapters[0].startswith("0:00 "))

    def test_metadata_chapters_placeholder(self):
        meta = {"title": "T", "description": "Hi\n\nChapters:\n{chapters}", "privacy": "private"}
        segs = [self._seg(0, 30, "A"), self._seg(30, 60, "B")]
        metadata, chapters, description = yt.build_metadata(meta, segs)
        self.assertEqual(chapters, ["0:00 A", "0:30 B"])
        self.assertIn("0:00 A", description)
        self.assertNotIn("{chapters}", description)
        self.assertEqual(metadata["status"]["privacyStatus"], "private")
        self.assertFalse(metadata["status"]["selfDeclaredMadeForKids"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
