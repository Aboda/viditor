# Bundled caption fonts

`Roboto-Medium.ttf` is the static Roboto Medium face used by the
`shorts_portrait_v3` caption style (and the earlier v2 style). It is bundled so
rendered captions do not depend on a system font installation.

- Source: <https://github.com/googlefonts/roboto-2/blob/main/src/hinted/Roboto-Medium.ttf>
  (retrieved 2026-12-20)
- File SHA-256: `2879a5ecb7fbfa13a7fc3e2cdd7fecbf73aa45e91b541dfdfa2c442eed0aac21`
- License: Apache License 2.0; see `Roboto-LICENSE.txt` beside this file.

`derive.py` copies only `.ttf`/`.otf` files from this directory into
`<out-dir>/fonts` before a burn and passes `ass=captions.ass:fontsdir=fonts`
to ffmpeg. The licence text is a non-font file and is not copied into the
font directory.
