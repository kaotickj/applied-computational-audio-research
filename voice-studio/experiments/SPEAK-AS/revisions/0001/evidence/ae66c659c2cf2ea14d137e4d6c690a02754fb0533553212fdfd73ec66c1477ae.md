# Speak As — RC4 development

[Wiki home](https://github.com/kaotickj/plagues-voice-studio/wiki/Home) · [Version matrix](https://github.com/kaotickj/plagues-voice-studio/wiki/Supported-Versions) · [Release gates](https://github.com/kaotickj/plagues-voice-studio/wiki/Release-and-Support)

This describes the newer `feature/linux-bethesda-export` source, not published
RC1 installers. [Pinned source guide](https://github.com/kaotickj/plagues-voice-studio/blob/49e0cf9d74e662a85f087e41014969306ba58fed/SPEAK_AS.md) provides exact runtime
fields and limits; [Seed-VC setup/evidence](https://github.com/kaotickj/plagues-voice-studio/blob/49e0cf9d74e662a85f087e41014969306ba58fed/SEED_VC.md) identifies its
separate dependencies and licensing scope.

## Record, convert and save

1. Open **Narration Studio → Reference voice → Speak as…** and choose a saved voice.
2. Select the configured engine/device. Hold **Hold to speak**, then release to
   convert and play. Use headphones. Capture requires 16 kHz mono PCM16 input;
   recording is limited to 20 seconds and stops when the window loses focus.
3. Use **Replay last result**, or **Save WAV…** for permanent audio and matching
   metadata. Existing WAV/JSON files are not overwritten. Unsaved results are
   temporary; the original microphone take is not automatically exported.
4. **Cancel / release model / stop playback** stops owned work. Warm models are
   released after 60 idle seconds; cold or new-shape conversion can take minutes.

## Engine choices

- Seed-VC V1 F0-auto is preferred when all four Seed runtime fields are configured.
  It uses direct conversion; exact pitch, loudness, timing or identity is not guaranteed.
- Chatterbox direct conversion is next when its executable runtime and English
  S3Gen weights are available. It does not transcribe or invent a reply.
- IndexTTS transcription/re-synthesis is the alternate/fallback. Recognized words
  can change, and re-synthesis does not preserve the original timeline.

No runtime or model downloads occur through this dialog. Existing local runtime
configuration is required; session-edited fields do not persist a new setup.
Do not copy someone else's filesystem paths. Refer to the pinned guide for
`PVS_SPEAK_AS_CONFIG`, app-data configuration, explicit CPU/GPU choice and setup.

## What the evidence establishes

The feature source passed 905 tests and 17 subtests, with three skips. Recorded
Debian trials include GPU conversion and one natural Seed-VC input. A roughly
11.6-second trial differed in duration by about 5 ms; that is not proof of voice
fidelity or live-microphone quality. One repeated 4.23-second fixture took about
13 seconds warm, while cold/new-shape requests took minutes. These observations
are not a real-time guarantee. Windows/frozen GPU lifecycle, broader hardware,
final installers and stable release acceptance remain unqualified.
