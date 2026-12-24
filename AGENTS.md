# viditor — agent notes

Working notes for AI/human collaborators. `README.md` is the user-facing doc;
this file covers internals, conventions, and the sharp edges that cost time to
learn. Machine-specific facts (paths, accounts, the current video) live in
`AGENTS.local.md` if present — that file is git-ignored.

## Shape of the project

A code-first video editing pipeline. An edit is a JSON "edit decision list"
(`edition.json`); scripts turn it into an OpenShot project, a rendered mp4,
chapter metadata, and a YouTube upload. No GUI editing is required.

```
edition.example.json ──▶ build_openshot.py ──▶ <stem>.edition.osp
  (copy → edition.json)                      ├─ <stem>.edition.chapters.txt
                                             ├─ <stem>.edition.chapters.ffmeta
                                             └─ <stem>.edition.edl   (--edl)
mkvprobe.py ─ provides source metadata ─▶ render.py ─▶ <stem>.edition.mp4
                                     └──▶ upload_youtube.py ─▶ YouTube
```

| File | Role |
|------|------|
| `edition.example.json` | Template edit list (copied to the git-ignored `edition.json`) |
| `mkvprobe.py` | Metadata reader: MKV/EBML parsed natively; MP4/MOV via ffprobe (`probe(path)`) |
| `build_openshot.py` | Builds the `.osp` + chapter files; owns shared `load_plan()` |
| `render.py` | Renders the cut mp4 with ffmpeg; embeds chapters |
| `treat.py` | Renders an input-set treatment: versioned look/LUT, dedicated-mic sync, full timeline, working master + review proxy + poster + result.json |
| `subtitles.py` | Builds SRT/VTT/ASS caption cues from a transcript JSON + offset (+ optional cut ranges), the `shorts_portrait_v3` style and optional marker/karaoke ASS highlighting; shared by `derive.py` |
| `derive.py` | Renders a `coreback.derivative/v1` recipe from a ready working master: cut ranges, optional burned/sidecar captions, result.json + verification |
| `fonts/` | Bundled caption fonts: `Roboto-Medium.ttf` (Apache-2.0, licence + provenance in `fonts/README.md`); `derive.py` copies `.ttf`/`.otf` files to `<out>/fonts` for burns |
| `looks/<id>/v<version>/` | Versioned look registry: `spec.json` (parameters, post filters, pinned LUT SHA-256) + the exact `.cube` |
| `upload_youtube.py` | Uploads via YouTube Data API v3 |
| `youtube_auth.py` | One-time OAuth consent → `youtube_token.json` |
| `youtube.example.json` | Upload metadata template (copied to `youtube.json`) |
| `tests/test_viditor.py` | stdlib `unittest` suite |
| `tests/test_treat.py` | stdlib `unittest` suite for treat.py (synthetic rotation/VFR/clap/offset sources) |

Generated/git-ignored: `*.edition.osp|edl|mp4|chapters.*`, `*_assets/`,
`youtube_token.json`, `youtube_uploaded.json`.

## Conventions

- **Standard library only.** Do not add third-party Python dependencies; the
  scripts must run on a bare interpreter.
- **Treatments are not edits.** `treat.py` keeps the full camera timeline with
  no cuts or captions. `render.py` stays the editorial renderer. A treatment
  recipe is `coreback.treatment/v1`; the record schema and the shared treatment
  id formula live in `projects/martha/docs/INPUT-SET-TREATMENT.md` §10.
- **Derivatives start from the ready working master only.** `derive.py` takes
  `coreback.derivative/v1` (schema and shared formula in
  `projects/martha/docs/SUBTITLES-AND-DERIVATIVES.md` §4), verifies the working
  source's and voice transcript's SHA-256, never re-applies a LUT and never
  reads raw. Captions are the voice ASR text verbatim, shifted by the treatment
  sync offset; no correction gate. A changed range/caption style/transcript adds
  a new derivative id, never edits a previous one.
- **Burn only via ASS, then verify.** `derive.py` writes `captions.ass` in the
  out-dir, copies the bundled fonts to `out-dir/fonts`, and runs ffmpeg with the
  out-dir as cwd so libass needs only the bare relative filename and font dir:
  `ass=captions.ass:fontsdir=fonts`. Never rely on Roboto being installed on
  the machine. After the render, check duration, frame count, dimensions, fps,
  audio, BT.709/tv tags, faststart and cue bounds; `all_ok` requires all checks.
  **Frame expectation is the picture span, not the container:** use
  `min(timeline.end_s, source video-stream duration)` — a container/audio can
  outlast the video stream (e.g. 613.717 s container vs 613.671 s video at
  30 fps → 18,410 frames, not `round(end_s*30)=18,412`); audio still spans
  `end_s`, and the ±1 frame tolerance is unchanged (fix 2026-12-24).
  Pre-flight validation refusals write nothing; render/verification failures
  write a failed result.json and exit nonzero.
- **V3 highlight is picture-only styling.** `shorts_portrait_v3` is v2 geometry
  with a `#D24DFF` 4 px contour. Optional `captions.highlight` is valid only on
  `burn`/`burn+sidecar`; the default is
  `{"mode":"marker","color":"#39FF14"}`: layer-0 timed word-state events with a
  thick green `\bord` outline (transparent fill) behind spoken words, while
  layer 1 keeps the unchanged white/purple lettering, so letter interiors never
  change colour. The legacy `"karaoke"` mode (inline `\1c` fill progression)
  remains valid for old v3 recipes. The experimental `"marker_current"` mode
  (candidate only, default unchanged) is current-word-only: layer-0 solid
  `#39FF14` vector rectangles (`\p1`) behind just the word whose rounded
  `start <= t < end`; the next start truncates the previous word, gaps/padding
  emit nothing, and zero-length/inverted words never highlight. Its geometry is
  computed from the bundled `fonts/Roboto-Medium.ttf` with a small stdlib TTF
  reader (`hmtx` advances + OS/2 winAscent/winDescent reproduce libass's
  `font_size / 2701` scale and `font_size` line pitch): word advance span
  padded ±0.15·font_size, from baseline−0.70·font_size to baseline+0.30·font_size
  (48 px tall at 48 px, square corners). `marker_current` refuses a style whose
  font is not `Roboto Medium`, `bold:true`, or `alignment != 2`, because the
  block would drift from the text. `build_cue_tracks()` keeps per-word spans;
  SRT/VTT stay plain. Absent/null highlight must keep old canonical JSON and ids
  byte-identical; extra keys are ignored and only `mode`/`color` enter the
  determinant.
- **Optional audio gain.** Top-level `audio: {"gain_db": number}` (range
  -24..48, only with rendered video) inserts linear `volume=<gain>dB` before
  AAC and is omitted from the determinant when absent/null. `derive.py` records
  decoded true peak/integrated loudness and requires true peak < 0 dBFS; there
  is no automatic normalisation or limiter. Extra audio keys are projected away.
- **Optional letterbox.** Top-level `letterbox: {"top_pct": number,
  "bottom_pct": number}` (only with rendered video) removes that percentage of
  the encoded frame height from the top and bottom and fills those rows with
  opaque black: filter `crop=W:contentH:0:top_px,pad=W:H:0:top_px:black` after
  `setsar` and before `ass`. The middle band keeps the full width and pixel
  positions (no scaling); captions are drawn on the full frame afterwards.
  Percentages are 0..<100, sum >0 and <100; bar rows are rounded half-up at
  `encode.height` and must be even (yuv420p). Absent/null is omitted from the
  determinant and keeps old ids; only `top_pct`/`bottom_pct` enter it (extra
  keys are projected away). `derive.py` records `verification.letterbox` and
  adds `letterbox_bars_black` / `letterbox_content_visible` checks from one
  decoded mid-video greyscale frame (bars mean <= 8 and bright px <= 40;
  content max >= 64). `create_derivative` has no input for it yet: a direct
  recipe selects it.
- **Looks are versioned and pinned.** `looks/<id>/v<version>/spec.json` + the
  `.cube`; the recipe pins `look.lut_sha256`, and `treat.py` refuses on any
  mismatch. Never edit a look in place.
- Anything machine- or user-specific is git-ignored and read from a local file,
  never hard-coded: `edition.json`, `youtube.json`, `viditor.local.json`.
- Scripts compute their own `BASE_DIR` and write there, so they run from
  anywhere.
- Keep `build_openshot.load_plan()` as the single source of truth for source
  metadata + segments; other scripts import it rather than re-probing.
- Match the existing `%`-style string formatting.
- Line endings are pinned to LF via `.gitattributes` (`* text=auto eol=lf`) —
  scripts have shebangs and may run on Linux.

## The edit model

Each `sections[]` entry spans from its `mark` to the next entry's `mark` (the
last to the end of the source). `keep:false` removes it. `label` → internal
chapters; `chapter` (optional) → YouTube chapter names.

## OpenShot `.osp` format (the sharp edges)

OpenShot 2.x loads a project by calling libopenshot `Timeline.SetJson(<whole
project dict>)`. If anything is malformed it logs, in the app log:

```
Error applying JSON to timeline object in libopenshot: JSON is invalid (missing keys or invalid data types).
```

…and the timeline ends up **empty**. So clips must be complete and correctly
typed:

- `position` / `start` / `end` / `duration` are **seconds** (floats).
- Keyframe `X` coordinates are **frames**.
- `has_video` / `has_audio` are **keyframe objects, not booleans**, e.g.
  `{"Points":[{"co":{"X":1.0,"Y":-1.0},"interpolation":2}]}` — where
  **`Y:-1.0` enables** the stream (`0.0` disables).
- Every transform property should be present: `alpha, anchor, channel_filter,
  channel_mapping, crop_{height,width,x,y}, display, duration, effects, end,
  file_id, gravity, id, layer, location_x, location_y, mixing,
  perspective_c1_x..c4_y, position, reader, rotation, scale, scale_x, scale_y,
  shear_x, shear_y, start, time, title, volume, wave_color, waveform`.
- The reader (`files[]` entry) carries `type: "FFmpegReader"`, `path`, `fps
  {num,den}`, `width/height`, `duration`, `video_length` (**a string**),
  `has_video/has_audio`, audio fields, and (added by the app) `id`,
  `media_type`.
- Project level: `fps {num,den}`, `width/height`, `sample_rate`, `channels`,
  `channel_layout`, `profile` (a label such as `HD 1080p 23.98 fps`), `layers`,
  `markers {id,position,icon}` (icons: `blue|green|purple|red|yellow`).

The most reliable way to learn the exact shape is to read a real project file
that OpenShot itself wrote — on Windows/Unix these live in
`~/.openshot_qt/recovery/*.osp`. Do not hand-guess the JSON.

## Headless validation (no window)

```sh
QT_QPA_PLATFORM=offscreen openshot-qt "<file>.osp"
```

Then inspect `~/.openshot_qt/openshot-qt.log` for `Loaded project …` and the
absence of the error above, and kill the process after ~45 s. Opening a project
also creates `<project>_assets/`. `openshot-qt <file>.osp` auto-loads a project;
passing a media file auto-imports it. `openshot-qt-cli` is the same GUI app —
there is no CLI render.

## EDL import caveat

OpenShot's CMX3600 EDL importer places clips itself, but interprets timecodes
with the **current project's fps**, so the project profile must match the source
fps first. The generated `.edl` emits a `V` **and** an `A` event per cut because
that pair is what preserves audio on import.

## ffmpeg / rendering

- `render.py` builds one `filter_complex`: per kept range
  `[0:v]trim,setpts` + `[0:a]atrim,asetpts`, then `concat`, then `libx264` +
  AAC, `+faststart`, and `-map_metadata/-map_chapters 1` from the `.ffmeta`.
- ffmpeg discovery order: `--ffmpeg`, `VIDITOR_FFMPEG`/`FFMPEG`, `PATH`,
  `viditor.local.json`, `imageio-ffmpeg`.
- `treat.py` uses the same discovery plus its own `ffprobe` lookup. It runs
  ffmpeg with `cwd` = the look's directory so `lut3d=file=<name>.cube` needs no
  Windows drive-letter escaping. `-x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709`
  is required for ffmpeg 9 to actually tag primaries/transfer in the H.264
  stream; `-color_primaries`/`-color_trc` alone leave them null. Do NOT add
  `range=tv` to `-x264-params` (this libx264 prints a non-fatal "Error parsing
  option 'range = tv'" warning; the range is tagged by `-color_range tv`).
- `treat.py` never maps input 0's audio. Audio is `[1:a:0]` → `aresample` →
  `adelay=<offset ms>:all=1` → `apad=whole_dur` → `atrim` → `[aud]`. No
  `-shortest`; the full camera timeline is kept. The working encode is
  `libx264 -preset slow -crf 15`, the review encode `-preset veryfast -crf 19`.
- Audio verification is stdlib-only: decode to 8 kHz mono, decimate to 2 kHz,
  first-difference, and cross-correlate an early and a late window (±150 ms).
  Leading pre-offset silence and trailing padding are checked separately.
- Treat output is idempotent: a `result.json` with `status: ready` whose three
  output hashes still match makes a rerun a no-op; a changed recipe must get a
  new treatment id (and a new output directory), never a silent overwrite.
- MP4/MOV sources are probed with `ffprobe` (Matroska stays native). Discovery
  order: `probe(..., ffprobe=)`, `VIDITOR_FFPROBE`/`FFPROBE`, `PATH`, then
  `viditor.local.json`; `render.py --ffmpeg <path>` also points the probe at the
  sibling ffprobe automatically.
- `--limit SECONDS` gives a fast preview; `--preset ultrafast` for draft speed.

## YouTube upload

- Auth uses a **dedicated OAuth Desktop client** — gcloud's shared client is
  blocked for YouTube scopes ("This app is blocked"), and the broad
  `auth/youtube` scope is on gcloud's deprecated list.
- The client's registered redirect is `http://localhost`, so the loopback flow
  uses `localhost:PORT/`. `prompt=select_account consent` forces an account
  picker; `openid`+`email` are requested so the token records the account.
- Resumable upload: chunks must be a multiple of 256 KiB; a `308` means "send
  the next chunk". `urllib` must not auto-follow redirects here.
- YouTube requires every chapter to be **≥ 10 s** and the first at `0:00`;
  shorter sections are folded. A non-verified channel accepts >15-minute uploads
  and then removes them.

## Tests & verification

```sh
python tests/test_viditor.py
python tests/test_treat.py
python tests/test_subtitles.py
python tests/test_derive.py
python tests/test_karaoke_render.py
python tests/test_marker_current_render.py
python tests/test_letterbox_render.py
python build_openshot.py --dry-run     # keep/cut plan
python render.py --dry-run             # exact ffmpeg command
python render.py --limit 12 --preset ultrafast --out _preview.mp4
ffprobe -v error -show_chapters -show_entries format=duration -of default=noprint_wrappers=1 _preview.mp4
python upload_youtube.py --dry-run     # metadata + chapters
python upload_youtube.py --check       # account + channel
python subtitles.py --transcript transcript.json --offset 40.441 --duration 673.738 --out-dir out/
python derive.py --recipe derivative.json --source working-1080p.mp4 --transcript transcript.json --out-dir out/ --dry-run
```

## Machine-specific facts

See `AGENTS.local.md` (git-ignored) for this machine's paths, accounts, and the
current project's source video and YouTube channel.
