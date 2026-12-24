#!/usr/bin/env python3
"""Tests for treat.py (the working-master renderer).

Run with:  python tests/test_treat.py

The integration tests generate small synthetic colour/tone sources with
ffmpeg: a rotated landscape source (four colour quadrants), a dedicated-mic
track with two tonal "claps" and a loud camera tone that must never be mapped,
and a variable-frame-rate source.  They skip themselves when ffmpeg/ffprobe
are not available.  No third-party Python packages are used.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import treat  # noqa: E402

TREAT = os.path.join(ROOT, "treat.py")
FFMPEG = treat.find_ffmpeg()
FFPROBE = treat.find_ffprobe(FFMPEG) if FFMPEG else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cli(args):
    return subprocess.run([sys.executable, TREAT] + list(args), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def ffmpeg(args):
    proc = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error"] + list(args),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise AssertionError("ffmpeg failed: %s" % proc.stderr[-1200:])
    return proc


def make_quad_landscape(path, width=640, height=360, duration=6.0):
    half_w, half_h = width // 2, height // 2
    ffmpeg([
        "-f", "lavfi", "-i", "color=c=red:s=%dx%d:d=%s:r=24" % (half_w, half_h, duration),
        "-f", "lavfi", "-i", "color=c=lime:s=%dx%d:d=%s:r=24" % (half_w, half_h, duration),
        "-f", "lavfi", "-i", "color=c=blue:s=%dx%d:d=%s:r=24" % (half_w, half_h, duration),
        "-f", "lavfi", "-i", "color=c=white:s=%dx%d:d=%s:r=24" % (half_w, half_h, duration),
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=%s" % duration,
        "-filter_complex", "[0][1]hstack[t];[2][3]hstack[b];[t][b]vstack[v]",
        "-map", "[v]", "-map", "4:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", path,
        # Mimic the phone source's real colour tags: full-range BT.601. The
        # output must still be tagged BT.709 limited (see setparams in treat.py).
        "-color_range", "pc", "-colorspace", "smpte170m",
        "-color_primaries", "smpte170m", "-color_trc", "smpte170m",
    ])


def add_rotation(source, target, degrees=90):
    ffmpeg(["-display_rotation", str(degrees), "-i", source, "-c", "copy",
            "-movflags", "use_metadata_tags", target])


def make_quad_image(path, width=640, height=360):
    half_w, half_h = width // 2, height // 2
    ffmpeg([
        "-f", "lavfi", "-i", "color=c=red:s=%dx%d:d=0.2" % (half_w, half_h),
        "-f", "lavfi", "-i", "color=c=lime:s=%dx%d:d=0.2" % (half_w, half_h),
        "-f", "lavfi", "-i", "color=c=blue:s=%dx%d:d=0.2" % (half_w, half_h),
        "-f", "lavfi", "-i", "color=c=white:s=%dx%d:d=0.2" % (half_w, half_h),
        "-filter_complex", "[0][1]hstack[t];[2][3]hstack[b];[t][b]vstack",
        "-frames:v", "1", path,
    ])


def make_vfr_rotated(path, work_dir, entries=30, rotation=90):
    image = os.path.join(work_dir, "quad.png")
    make_quad_image(image)
    listing = os.path.join(work_dir, "vfr-list.txt")
    durations = ["0.08", "0.12", "0.16", "0.24"]
    with open(listing, "w", encoding="utf-8", newline="\n") as fh:
        for i in range(entries):
            fh.write("file '%s'\nduration %s\n" % (image.replace("\\", "/"), durations[i % 4]))
        fh.write("file '%s'\n" % image.replace("\\", "/"))
    raw = os.path.join(work_dir, "vfr-raw.mp4")
    ffmpeg(["-f", "concat", "-safe", "0", "-i", listing, "-fps_mode", "vfr",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
            raw])
    add_rotation(raw, path, rotation)


def make_mic_wav(path, duration=3.5, claps=(1.0, 2.8), sample_rate=44100):
    """Deterministic noise plus two 1 kHz tone bursts ("claps")."""
    total = int(round(duration * sample_rate))
    seed = 123456789
    frames = bytearray()
    clap_len = 0.04
    for i in range(total):
        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        value = ((seed >> 8) % 20001 - 10000) / 10000.0 * 0.05
        t = i / float(sample_rate)
        for clap_at in claps:
            dt = t - clap_at
            if 0.0 <= dt <= clap_len:
                value += 0.80 * math.sin(2 * math.pi * 1000 * dt) * math.sin(math.pi * dt / clap_len)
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


def write_look(looks_dir, look_id, lut_text, post=None):
    """Write a tiny versioned look (spec + .cube) and return its LUT SHA."""
    look_dir = os.path.join(looks_dir, look_id, "v1")
    os.makedirs(look_dir, exist_ok=True)
    cube_bytes = lut_text.encode("ascii")
    with open(os.path.join(look_dir, "identity.cube"), "wb") as fh:
        fh.write(cube_bytes)
    lut_sha = hashlib.sha256(cube_bytes).hexdigest()
    spec = {
        "schema": "viditor.look/v1",
        "id": look_id,
        "version": 1,
        "title": "test look",
        "lut": {"file": "identity.cube", "sha256": lut_sha},
        "post": list(post or []),
    }
    with open(os.path.join(look_dir, "spec.json"), "wb") as fh:
        fh.write(json.dumps(spec).encode("utf-8"))
    return lut_sha


def identity_cube_text():
    lines = ['TITLE "identity"', "LUT_3D_SIZE 2"]
    for b in (0, 1):
        for g in (0, 1):
            for r in (0, 1):
                lines.append("%.1f %.1f %.1f" % (r, g, b))
    return "\n".join(lines) + "\n"


def encode_profile(width, height, preset="ultrafast", crf=28, profile="main",
                   audio_bitrate="96k"):
    return {
        "width": width, "height": height, "fps": 30, "vcodec": "libx264",
        "preset": preset, "crf": crf, "gop": 60, "bframes": 2,
        "pix_fmt": "yuv420p", "profile": profile, "color": "bt709/tv",
        "acodec": "aac", "audio_bitrate": audio_bitrate, "audio_rate": 48000,
        "channels": 2, "faststart": True,
    }


def make_recipe(video, audio, look_id, lut_sha, end_s, offset,
                poster_at=2.0, confidence=0.6, drift_ppm=0.0,
                encode=None, review_encode=None, method="multi-window cross-correlation"):
    video_sha = sha256(video)
    audio_sha = sha256(audio)
    set_id = "set-" + hashlib.sha256(
        ("video:" + video_sha + "\nvoice:" + audio_sha).encode("utf-8")).hexdigest()[:16]
    recipe = {
        "schema": "coreback.treatment/v1",
        "set_id": set_id,
        "look": {"id": look_id, "version": 1, "lut_sha256": lut_sha},
        "timeline": {"kind": "full", "start_s": 0.0, "end_s": end_s, "time_base": "camera"},
        "sync": {"offset_s": offset, "method": method, "confidence": confidence,
                 "drift_ppm": drift_ppm},
        "audio": {"source": "voice", "camera_audio": "excluded"},
        "encode": encode or encode_profile(360, 640),
        "review_encode": review_encode or encode_profile(180, 320, crf=30),
        "poster": {"at_s": poster_at},
        "originals": [
            {"bucket": "video", "media_id": video_sha},
            {"bucket": "voice", "media_id": audio_sha},
        ],
        "status": "requested",
        "outputs": None,
        "created_by": "viditor-treat-test",
        "created_at": "2026-12-20T00:00:00Z",
    }
    recipe["treatment_id"] = treat.compute_treatment_id(recipe)
    return recipe, set_id


def sync_document(set_id, offset, windows=None):
    if windows is None:
        windows = [{"ref_start_s": i * 0.5, "window_s": 0.4,
                    "offset_s": round(offset + 0.001 * (i - 2), 4), "corr": 0.6}
                   for i in range(5)]
    return {"schema": "coreback.sync/v1", "set_id": set_id, "offset_s": offset,
            "method": "multi-window cross-correlation", "confidence": 0.6,
            "drift_ppm": 0.0, "windows": windows}


def decode_pcm_8k(path):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vn",
                                   "-ac", "1", "-ar", "8000", "-f", "s16le", "-"])
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def extract_rgb(path, at_s, width, height):
    raw = subprocess.check_output([
        FFMPEG, "-v", "error", "-ss", "%.3f" % at_s, "-i", path, "-frames:v", "1",
        "-vf", "scale=%d:%d:flags=neighbor" % (width, height),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    if len(raw) != width * height * 3:
        raise AssertionError("unexpected raw frame size %d" % len(raw))
    return raw


def quadrants(raw, width, height):
    def pixel(x, y):
        i = (y * width + x) * 3
        return tuple(raw[i:i + 3])
    return (pixel(width // 4, height // 4), pixel(3 * width // 4, height // 4),
            pixel(width // 4, 3 * height // 4), pixel(3 * width // 4, 3 * height // 4))


def peak_time(pcm, start_s, end_s, rate=8000):
    a = max(0, int(start_s * rate))
    b = min(len(pcm), int(end_s * rate))
    if b <= a:
        return None, 0
    index = max(range(a, b), key=lambda i: abs(pcm[i]))
    return index / float(rate), pcm[index]


class TreatmentIdTests(unittest.TestCase):
    """The real pair's treatment id is shared with Martha's Go implementation."""

    def real_recipe(self):
        return {
            "schema": "coreback.treatment/v1",
            "set_id": "set-917536cb1df7f16d",
            "look": {"id": "crisp_cool", "version": 1,
                     "lut_sha256": "c673b67394499ad4f55b55812b9ba18fb23cc50552d28b7c50fd175ca262da66"},
            "timeline": {"kind": "full", "start_s": 0.0, "end_s": 673.738,
                         "time_base": "camera"},
            "sync": {"offset_s": 40.441, "method": "multi-window cross-correlation",
                     "confidence": 0.409, "drift_ppm": -20.7},
            "audio": {"source": "voice", "camera_audio": "excluded"},
            "encode": {"width": 1080, "height": 1920, "fps": 30, "vcodec": "libx264",
                       "preset": "slow", "crf": 15, "gop": 60, "bframes": 2,
                       "pix_fmt": "yuv420p", "profile": "high", "color": "bt709/tv",
                       "acodec": "aac", "audio_bitrate": "320k", "audio_rate": 48000,
                       "channels": 2, "faststart": True},
            "review_encode": {"width": 720, "height": 1280, "fps": 30, "vcodec": "libx264",
                              "preset": "veryfast", "crf": 19, "gop": 60, "bframes": 2,
                              "pix_fmt": "yuv420p", "profile": "high", "color": "bt709/tv",
                              "acodec": "aac", "audio_bitrate": "160k", "audio_rate": 48000,
                              "channels": 2, "faststart": True},
            "poster": {"at_s": 342.0},
        }

    def test_real_pair_vector_matches_go_contract(self):
        recipe = self.real_recipe()
        canonical = treat.canonical_json(treat.treatment_determinant(recipe))
        self.assertEqual(len(canonical.encode("utf-8")), 850)
        self.assertEqual(hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16],
                         "520d2f44c07d2d8e")
        self.assertEqual(treat.compute_treatment_id(recipe), "t-520d2f44c07d2d8e")

    def test_changed_look_hash_is_new_treatment(self):
        recipe = self.real_recipe()
        changed = json.loads(json.dumps(recipe))
        changed["look"]["lut_sha256"] = "0" * 64
        self.assertEqual(treat.compute_treatment_id(changed), "t-06eeb3a065aae8be")
        self.assertNotEqual(treat.compute_treatment_id(changed),
                            treat.compute_treatment_id(recipe))

    def test_changed_encode_or_timeline_is_new_treatment(self):
        recipe = self.real_recipe()
        base = treat.compute_treatment_id(recipe)
        for mutate in (
                lambda r: r["encode"].__setitem__("crf", 16),
                lambda r: r["review_encode"].__setitem__("crf", 20),
                lambda r: r["timeline"].__setitem__("end_s", 673.0),
                lambda r: r["sync"].__setitem__("offset_s", 40.4411),
                lambda r: r["poster"].__setitem__("at_s", 300.0)):
            changed = json.loads(json.dumps(recipe))
            mutate(changed)
            self.assertNotEqual(treat.compute_treatment_id(changed), base)

    def test_same_recipe_is_stable(self):
        recipe = self.real_recipe()
        self.assertEqual(treat.compute_treatment_id(dict(recipe)),
                         treat.compute_treatment_id(dict(recipe)))

    def test_integral_floats_are_canonical_integers(self):
        recipe = self.real_recipe()
        self.assertIn('"start_s":0,', treat.canonical_json(treat.treatment_determinant(recipe)))
        self.assertIn('"at_s":342}', treat.canonical_json(treat.treatment_determinant(recipe)))


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available")
class TreatRenderTests(unittest.TestCase):
    """End-to-end synthetic render: rotation, VFR-free CFR, clap offset, full duration."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="viditor-treat-test-")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.video = os.path.join(cls.tmp, "video.mp4")
        cls.audio = os.path.join(cls.tmp, "audio.wav")
        cls.looks = os.path.join(cls.tmp, "looks")
        make_quad_landscape(os.path.join(cls.tmp, "landscape.mp4"))
        add_rotation(os.path.join(cls.tmp, "landscape.mp4"), cls.video, 90)
        make_mic_wav(cls.audio, duration=3.5, claps=(1.0, 2.8))
        cls.lut_sha = write_look(cls.looks, "quads", identity_cube_text())
        cls.offset = 1.5
        cls.end_s = 6.0
        recipe, set_id = make_recipe(cls.video, cls.audio, "quads", cls.lut_sha,
                                     cls.end_s, cls.offset)
        cls.recipe = recipe
        cls.set_id = set_id
        cls.recipe_path = os.path.join(cls.tmp, "recipe.json")
        with open(cls.recipe_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(recipe, fh, indent=2)
        cls.sync_path = os.path.join(cls.tmp, "sync.json")
        with open(cls.sync_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(sync_document(set_id, cls.offset), fh, indent=2)
        cls.out = os.path.join(cls.tmp, "out")
        cls.proc = cls.run_treat(cls.out)

    @classmethod
    def run_treat(cls, out_dir, recipe=None, sync=True, extra=(), sources=None):
        args = ["--treatment", recipe or cls.recipe_path,
                "--sources", sources or ("video=%s,audio=%s" % (cls.video, cls.audio)),
                "--looks-dir", cls.looks, "--out-dir", out_dir,
                "--ffmpeg", FFMPEG, "--rendered-by", "viditor-test"]
        if sync is True:
            args += ["--sync", cls.sync_path]
        elif sync:
            args += ["--sync", sync]
        return run_cli(args + list(extra))

    def result(self):
        with open(os.path.join(self.out, "result.json"), encoding="utf-8") as fh:
            return json.load(fh)

    def test_01_render_ready_with_all_checks(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        doc = self.result()
        self.assertEqual(doc["schema"], "coreback.treatment-result/v1")
        self.assertEqual(doc["status"], "ready")
        self.assertEqual(doc["treatment_id"], self.recipe["treatment_id"])
        self.assertEqual(doc["set_id"], self.set_id)
        verification = doc["verification"]
        self.assertTrue(verification["all_ok"])
        failed = sorted(k for k, v in verification["checks"].items() if not v)
        self.assertEqual(failed, [])
        self.assertEqual(verification["ffmpeg"], treat.ffmpeg_version(FFMPEG))
        self.assertEqual(verification["tool"], "viditor-treat/1")
        for key, name in (("working", "working-1080p.mp4"),
                          ("review", "review-720p.mp4"), ("poster", "poster.jpg")):
            entry = doc["outputs"][key]
            path = os.path.join(self.out, name)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(entry["sha256"], sha256(path))
            self.assertEqual(entry["size_bytes"], os.path.getsize(path))
            self.assertEqual(entry["key"], "derived/sets/%s/%s/%s"
                             % (self.set_id, self.recipe["treatment_id"], name))
        self.assertEqual(doc["render"]["tool"], "viditor-treat/1")
        self.assertEqual(doc["render"]["inputs"]["video"]["sha256"], sha256(self.video))
        self.assertEqual(doc["render"]["inputs"]["audio"]["sha256"], sha256(self.audio))
        self.assertEqual(doc["render"]["look"]["lut_sha256"], self.lut_sha)
        command = " ".join(doc["render"]["command"])
        self.assertIn("lut3d=file=identity.cube:interp=tetrahedral", command)
        self.assertIn("adelay=1500:all=1", command)
        self.assertNotIn("-shortest", command)
        # Camera audio (input 0) is never mapped; [aud] comes only from input 1.
        self.assertNotIn("-map 0:a", command)
        self.assertNotIn("-map 1:a:0", command)
        self.assertIn("-map [v] -map [aud]", command)
        self.assertIn("[1:a:0]aresample", command)
        self.assertTrue(os.path.exists(os.path.join(self.out, "command.txt")))

    def test_02_rotation_and_resolution_applied(self):
        working = os.path.join(self.out, "working-1080p.mp4")
        raw = extract_rgb(working, 1.0, 360, 640)
        tl, tr, bl, br = quadrants(raw, 360, 640)
        # 640x360 quadrants (TL red, TR lime, BL blue, BR white) rotated 90 deg:
        # TL=green, TR=white, BL=red, BR=blue.
        self.assertGreater(tl[1], 150)
        self.assertLess(max(tl[0], tl[2]), 90)
        self.assertGreater(min(tr), 180)
        self.assertGreater(bl[0], 150)
        self.assertLess(max(bl[1], bl[2]), 90)
        self.assertGreater(br[2], 150)
        self.assertLess(max(br[0], br[1]), 90)
        probe = treat.probe(FFPROBE, working)
        vstream = treat._stream(probe, "video")
        self.assertEqual((vstream["width"], vstream["height"]), (360, 640))
        self.assertEqual(vstream["avg_frame_rate"], "30/1")
        self.assertEqual(int(vstream["nb_frames"]), 180)

    def test_03_dedicated_audio_offset_claps_and_silence(self):
        working = os.path.join(self.out, "working-1080p.mp4")
        pcm = decode_pcm_8k(working)
        self.assertGreater(len(pcm), 6 * 8000 - 200)
        # Claps were at mic 1.0 s and 2.8 s; offset is +1.5 s.
        for expected in (2.5, 4.3):
            at, amplitude = peak_time(pcm, expected - 0.2, expected + 0.2)
            self.assertIsNotNone(at)
            self.assertAlmostEqual(at, expected, delta=0.04)
            self.assertGreater(abs(amplitude), 4000)
        # Camera audio is a loud 440 Hz tone from t=0; the output must be silent
        # before the mic starts (so camera audio was not mapped).
        lead = max(abs(v) for v in pcm[:int(1.2 * 8000)])
        self.assertLess(lead, 200, "camera audio leaked into the output")
        # The mic ends at 5.0 s; the remaining 1.0 s is padded silence.
        tail = max(abs(v) for v in pcm[int(5.35 * 8000):])
        self.assertLess(tail, 200, "audio was not padded/trimmed to the full timeline")
        doc = self.result()
        for key in ("working", "review"):
            self.assertLessEqual(abs(doc["verification"]["%s_audio_residual_lag_ms" % key]), 1.0)
            self.assertGreater(doc["verification"]["%s_audio_correlation" % key], 0.9)
        windows = doc["verification"]["audio_windows"]["working"]
        self.assertEqual(len(windows), 2, "expected an early and a late sync window")

    def test_04_idempotent_rerun(self):
        before = {name: sha256(os.path.join(self.out, name))
                  for name in ("working-1080p.mp4", "review-720p.mp4", "poster.jpg")}
        proc = self.run_treat(self.out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("already rendered", proc.stdout)
        for name, digest in before.items():
            self.assertEqual(sha256(os.path.join(self.out, name)), digest)

    def test_05_dry_run_validates_without_writing(self):
        out = os.path.join(self.tmp, "dry-out")
        proc = self.run_treat(out, extra=["--dry-run"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("validated treatment", proc.stdout)
        self.assertIn("adelay=1500:all=1", proc.stdout)
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(os.path.join(out, "result.json")))

    def _assert_refused(self, proc, out, needle):
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(needle, proc.stderr.lower())
        self.assertFalse(os.path.exists(os.path.join(out, "result.json")))
        self.assertFalse(os.path.exists(os.path.join(out, "working-1080p.mp4")))

    def test_06_bad_sync_is_refused(self):
        out = os.path.join(self.tmp, "bad-sync-none")
        proc = self.run_treat(out, sync=False)
        self._assert_refused(proc, out, "sync evidence required")

        out = os.path.join(self.tmp, "bad-sync-one-window")
        path = os.path.join(self.tmp, "sync-one.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(sync_document(self.set_id, self.offset,
                                    windows=[{"ref_start_s": 1.0, "window_s": 1.0,
                                              "offset_s": self.offset, "corr": 0.9}]), fh)
        proc = self.run_treat(out, sync=path)
        self._assert_refused(proc, out, "multi-window")

        out = os.path.join(self.tmp, "bad-sync-spread")
        path = os.path.join(self.tmp, "sync-spread.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(sync_document(self.set_id, self.offset, windows=[
                {"ref_start_s": i, "window_s": 1.0,
                 "offset_s": self.offset + 0.03 * i, "corr": 0.8} for i in range(5)]), fh)
        proc = self.run_treat(out, sync=path)
        self._assert_refused(proc, out, "disagree")

        out = os.path.join(self.tmp, "bad-sync-offset")
        path = os.path.join(self.tmp, "sync-offset.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(sync_document(self.set_id, self.offset + 0.1), fh)
        proc = self.run_treat(out, sync=path)
        self._assert_refused(proc, out, "does not match")

        out = os.path.join(self.tmp, "bad-sync-confidence")
        recipe = json.loads(json.dumps(self.recipe))
        recipe["sync"]["confidence"] = 0.1
        path = os.path.join(self.tmp, "recipe-low-confidence.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(recipe, fh)
        proc = self.run_treat(out, recipe=path)
        self._assert_refused(proc, out, "confidence")

    def test_07_bad_input_hash_is_refused(self):
        out = os.path.join(self.tmp, "bad-hash")
        proc = self.run_treat(out, sources="video=%s,audio=%s" % (self.video, self.video))
        self._assert_refused(proc, out, "does not match")

    def test_08_changed_recipe_needs_new_treatment_id(self):
        out = os.path.join(self.tmp, "stale-id")
        recipe = json.loads(json.dumps(self.recipe))
        recipe["encode"]["crf"] = 29
        path = os.path.join(self.tmp, "recipe-stale.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(recipe, fh)
        proc = self.run_treat(out, recipe=path)
        self._assert_refused(proc, out, "does not match the recipe determinant")

    def test_09_verify_only_rechecks_existing_outputs(self):
        proc = self.run_treat(self.out, extra=["--verify-only"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = self.result()
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])

    def test_10_verify_only_fails_on_missing_outputs(self):
        out = os.path.join(self.tmp, "verify-missing")
        proc = self.run_treat(out, extra=["--verify-only"])
        self.assertNotEqual(proc.returncode, 0)
        with open(os.path.join(out, "result.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["status"], "failed")


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available")
class TreatVFRTests(unittest.TestCase):
    """A VFR, rotated source becomes 30 fps CFR with rotation honoured."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="viditor-treat-vfr-")
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.video = os.path.join(cls.tmp, "vfr-rotated.mp4")
        cls.audio = os.path.join(cls.tmp, "audio.wav")
        cls.looks = os.path.join(cls.tmp, "looks")
        make_vfr_rotated(cls.video, cls.tmp, entries=30, rotation=90)
        probe = treat.probe(FFPROBE, cls.video)
        vstream = treat._stream(probe, "video")
        cls.source_avg_fps = treat._fraction(vstream.get("avg_frame_rate"))
        cls.end_s = round(treat._media_duration(probe, vstream), 3)
        make_mic_wav(cls.audio, duration=4.0, claps=(1.0, 2.8))
        cls.lut_sha = write_look(cls.looks, "quads", identity_cube_text())
        cls.offset = 0.4
        recipe, set_id = make_recipe(cls.video, cls.audio, "quads", cls.lut_sha,
                                     cls.end_s, cls.offset, poster_at=2.0)
        cls.recipe = recipe
        cls.recipe_path = os.path.join(cls.tmp, "recipe.json")
        with open(cls.recipe_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(recipe, fh, indent=2)
        cls.sync_path = os.path.join(cls.tmp, "sync.json")
        with open(cls.sync_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(sync_document(set_id, cls.offset), fh, indent=2)
        cls.out = os.path.join(cls.tmp, "out")
        cls.proc = run_cli([
            "--treatment", cls.recipe_path,
            "--sources", "video=%s,audio=%s" % (cls.video, cls.audio),
            "--sync", cls.sync_path, "--looks-dir", cls.looks,
            "--out-dir", cls.out, "--ffmpeg", FFMPEG, "--rendered-by", "viditor-test",
        ])

    def test_vfr_source_is_normalised_to_30fps_cfr(self):
        self.assertNotAlmostEqual(self.source_avg_fps, 30.0, places=1)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        working = os.path.join(self.out, "working-1080p.mp4")
        probe = treat.probe(FFPROBE, working)
        vstream = treat._stream(probe, "video")
        self.assertEqual(vstream["avg_frame_rate"], "30/1")
        self.assertEqual(vstream["r_frame_rate"], "30/1")
        expected = int(round(self.end_s * 30))
        self.assertLessEqual(abs(int(vstream["nb_frames"]) - expected), 1)
        with open(os.path.join(self.out, "result.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["status"], "ready")
        self.assertTrue(doc["verification"]["all_ok"])

    def test_vfr_rotation_quadrants_honoured(self):
        working = os.path.join(self.out, "working-1080p.mp4")
        raw = extract_rgb(working, 1.0, 360, 640)
        tl, tr, bl, br = quadrants(raw, 360, 640)
        self.assertGreater(tl[1], 150)
        self.assertLess(max(tl[0], tl[2]), 90)
        self.assertGreater(min(tr), 180)
        self.assertGreater(bl[0], 150)
        self.assertLess(max(bl[1], bl[2]), 90)
        self.assertGreater(br[2], 150)
        self.assertLess(max(br[0], br[1]), 90)


class FrameExpectationTests(unittest.TestCase):
    """A container can outlast its video stream (audio is longer); the frame
    expectation must follow the picture span, not the container end."""

    def test_expected_frames_use_video_stream_duration(self):
        if not (FFMPEG and FFPROBE):
            self.skipTest("ffmpeg/ffprobe not available")
        with tempfile.TemporaryDirectory(prefix="viditor-frame-") as tmp:
            path = os.path.join(tmp, "short-picture-long-audio.mp4")
            ffmpeg([
                "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=2.0",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.5",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", path,
            ])
            probe = treat.probe(FFPROBE, path)
            vstream = treat._stream(probe, "video")
            stream_duration = float(vstream["duration"])
            end_s = round(float(probe["format"]["duration"]), 3)
            self.assertGreater(end_s, stream_duration + 0.3)
            ctx = {"end_s": end_s, "video_stream_duration": stream_duration}
            encode = {"width": 360, "height": 640, "fps": 30, "profile": "high"}
            v = treat.verify_video(FFPROBE, path, encode, ctx)
            self.assertEqual(v["frame_count"], int(round(stream_duration * 30)))
            self.assertEqual(v["expected_frames"], v["frame_count"])
            self.assertTrue(v["checks"]["frame_count_matches"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
