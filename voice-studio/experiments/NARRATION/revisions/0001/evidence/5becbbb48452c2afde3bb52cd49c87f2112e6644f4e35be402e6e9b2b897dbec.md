# Voice and narration workflows

[Wiki home](https://github.com/kaotickj/plagues-voice-studio/wiki/Home) · [Quickstart](https://github.com/kaotickj/plagues-voice-studio/wiki/Quickstart) · [Engine setup](https://github.com/kaotickj/plagues-voice-studio/wiki/Engines-and-Models) · [Exports](https://github.com/kaotickj/plagues-voice-studio/wiki/Export-and-Bethesda)

This guide follows the UI in source commit `fa33c43586dfc754f38841a90947db0ba98da125`. See [supported versions](https://github.com/kaotickj/plagues-voice-studio/wiki/Supported-Versions) before treating a source feature as verified in a particular package. The application is created by **KaotickJay / Plagued Mods**.

## Newer Speak As feature branch

`feature/linux-bethesda-export` adds **Speak as…** in the reference-voice area.
It converts a microphone take using separately configured local runtimes and
supports permanent WAV/metadata save. This is newer than the main baseline
used by the rest of this page and is absent from published RC1 packages.
See [Speak As development](https://github.com/kaotickj/plagues-voice-studio/wiki/Speak-As) for controls and qualification limits.


## Choose the right workspace

| Workspace | Use it for | Output and scope |
| --- | --- | --- |
| **Narration Studio** | Chatterbox script narration, local narration directives and batch jobs | WAV or MP3; main-tab model, reference and export settings |
| **Voice Engines** | Qwen3-TTS, IndexTTS 2.5 or Kokoro; character profiles and Qwen/Index comparison | WAV; separate Python runtimes or explicit Linux native backend and settings |
| **Export Library** | Finding existing recordings and their saved scripts | Read-only script preview; playback and Bethesda handoff |
| **Bethesda Voice Export** | Windows or Linux Wine-based conversion of an existing recording into a game dialogue asset | External tools, exact Creation Kit names and explicit destination required; Linux needs configured Wine/prefix |
| **Plugins** menu | Writing copy or preparing pronunciations before narration | Reviewed text is sent to Narration Studio; no automatic speech generation |

Current merged RC4 source includes Linux Wine-based Bethesda conversion and handoffs. Published RC1 downloads may still have older controls and do not contain the November 8 implementation. Exporting an existing recording is independent of speech synthesis; it does not reserve a speech GPU. See [platform and test scope](https://github.com/kaotickj/plagues-voice-studio/wiki/Export-and-Bethesda).

The Batch Queue belongs to Narration Studio. It does not batch the separate Voice Engines tab or automatically run a plugin pipeline. [UI source](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/app.py), [optional-engine UI](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/engine_lab.py).

## Import a reference voice

1. Open **Narration Studio → Voice library → Import reference...**.
2. Choose WAV, FLAC, OGG or MP3 audio and give the saved voice a unique name.
3. Confirm that you own the recording or have the speaker's permission to clone the voice.
4. Choose the imported entry in **Voice library**. **Listen** previews the reference recording, not a generated voice.

The UI recommends 6–20 seconds of clean speech. The importer enforces **longer than five seconds and no more than two minutes**, mono or stereo, with a name of 1–80 characters. Decoding depends on the installed audio library; an extension alone does not establish a readable recording. New imports copy the audio into the managed voice library. Removing a writable entry deletes that saved copy after confirmation; discovered legacy/shared entries can be read-only. Keep the original recording and a backup. [Import validation](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/voices.py), [UI handling](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/app.py).

**Built-in voice (when available)** is conditional: selecting it cannot create a built-in speaker for a model that lacks one. Turbo requires a reference. Kokoro uses its own fixed presets and does not clone imported voices. See [engine differences](https://github.com/kaotickj/plagues-voice-studio/wiki/Engines-and-Models).

## Render a Chatterbox narration

1. Paste text into **Narration Studio**, or choose **Import text...** for a UTF-8 `.txt`/`.md` file. **Save text...** saves the current script separately from audio.
2. Select the **Model**, **Processor**, and reference voice. The **Language** control applies to Multilingual V3. Expressiveness and CFG controls apply to Original English and Multilingual V3, not Turbo/Nano.
3. Under **Export**, choose **WAV (PCM 16-bit)** or **MP3 (192 kbps)** and optionally set the output path. Leave it empty for an automatically named export. Relative custom paths resolve under the user's home folder.
4. Set **Max characters** for chunking and **Segment gap** for silence between chunks. Defaults are 220 characters and 180 ms; the UI ranges are 60–2,000 characters and 0–2,500 ms.
5. Choose a narration **Profile** and **Full document** or **Selected passage** scope. Use **Check tags** for application directives and **Preview render plan** (`Ctrl+Shift+P`) to review prepared text, segments and effective settings without generating. Choose **Generate now** when ready.
6. Follow the status/log and segment progress. Use **Play last result**, **Open export folder**, or **Browse all exports** after completion.

Chunking keeps long text manageable; it does not guarantee identical delivery across segment boundaries. Begin with a short representative passage, then audition names, punctuation, pauses and segment joins. A completed render establishes that an output was written; listening quality and speaker fidelity still need review. [Controls](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/app.py), [job snapshot and execution](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/app.py).

## Profiles, passages and clock pronunciation

**Current settings** remains the default. **Clear Narration** uses temperature 0.8, 220-character chunks, 180 ms gaps and applicable expressiveness/CFG 0.5. **Natural Narration (Original English)** changes CFG to 0.3 while retaining expressiveness/reference conditioning 0.5. Natural Narration is visibly unavailable for Nano, Turbo and Multilingual. Profiles do not add vocal effects; explicit manuscript tags remain. Two short listening comparisons favored the Natural setting, not every voice or passage.

Choose **Selected passage** to render the highlighted text into a new export. An empty selection is rejected. It does not splice or overwrite existing audio. Generate and Batch Queue use the same reviewed scope and settings snapshot. Switching profiles back to Current settings restores custom values.

For English, current source prepares unambiguous 12-hour `AM`/`PM` clocks before rendering, for example `2:05 PM` becomes `two oh five p.m.`. It preserves the original manuscript, protects URLs/email/markup, and leaves bare ratios, 24-hour clocks and invalid times untouched. Voice Engines has **Preview render text** for its prepared wording. This is conservative wording preparation, not general transcription or pronunciation correction.

Source: [profiles and job snapshots](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/jobs.py), [clock preparation](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/text_preparation.py), [preview UI](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/app.py).

## Application narration directives

These directives are interpreted by the application in Narration Studio. They are not SSML and are not universal model tokens.

```text
Welcome to the evening bulletin.[pause:800ms]
[emphasis]The bridge is open.[/emphasis]
[rate:0.90]Please cross carefully.[/rate]
[volume:0.85]Thank you for listening.[/volume]
```

| Directive | Supported range | What it does |
| --- | --- | --- |
| `[pause:0.8s]` or `[pause:800ms]` | 0–10 seconds per directive | Inserts silence; an explicit pause replaces the normal gap at that boundary |
| `[rate:0.90]...[/rate]` | 0.5–2.0 | Applies FFmpeg tempo processing after synthesis; higher is faster |
| `[volume:0.85]...[/volume]` | 0.0–2.0 | Applies linear gain after synthesis; high gain can clip |
| `[emphasis]...[/emphasis]` | Paired tag | Applies a modest gain lift (1.15×), rather than model-specific expressive prosody |

Different styles may be properly nested, but the same style cannot nest inside itself; closing tags must match their opening order. Invalid or unclosed application directives stop validation with a readable error. Native brackets such as `[laugh]` are passed through unchanged. Turbo/Nano support selected vocal-event tags; other models may speak unsupported tags literally. The optional Voice Engines editor does not use this Narration Studio directive renderer, so use plain spoken wording there unless an engine's own documentation supports a particular form. [Parser](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/narration_markup.py), [effects](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/engine.py).

## Build a batch queue

1. Set up one script, model, reference, tuning and output path in Narration Studio.
2. Choose **Add to batch queue**. Each job captures a snapshot of those settings.
3. Change the script/settings for the next job and add it separately.
4. Open **Batch Queue** and choose **Run queued jobs**. Jobs run sequentially.
5. Inspect **Status** for each job. **Remove selected** removes a queue entry while idle. **Clear finished** retains only queued jobs; it does not delete audio files.

Editing the main editor after queuing does not change earlier jobs. The queue is held in memory; the source does not implement saved queue sessions or automatic restart recovery. Save scripts separately for work that must survive closing the application. **Generate now** also creates a queue entry for that immediate render. [Queue implementation](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/app.py), [sequential worker](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/worker.py).

**Cancel after current segment** is cooperative: a currently running Chatterbox segment or model load may need to return before cancellation takes effect. Remaining jobs stop; already completed outputs remain. A cancelled current render is not presented as a completed recording. Do not close the process forcibly while expecting an incomplete output to be a final export.

## Use Qwen3, IndexTTS or Kokoro

First complete the engine-specific [runtime and model setup](https://github.com/kaotickj/plagues-voice-studio/wiki/Engines-and-Models). **Save runtime paths** records paths; it does not install software.

1. Open **Voice Engines**, check the runtime fields and choose **Save runtime paths**.
2. Select an **Engine**, its **Model**, language/compute choice and voice settings. Choose **Test selected engine** to check runtime readiness. A probe is not a listening test or a complete first-time installer test.
3. For Qwen/Index, choose a saved **Reference voice**. Qwen can also use the exact **Reference transcript** to help conditioning. Index's emotion and duration controls are engine-specific.
4. For Kokoro, choose a **Kokoro voice** preset. **Speaking speed** above 1.0 is faster. Index's **duration factor** above 1.0 is slower; the controls have opposite meanings.
5. For the Python backend, enter 1–5,000 characters of plain script (prepared text must also fit). Native Vulkan allows at most 1,000 prepared characters and a reference no longer than 30 seconds. Enter text or choose **Copy text from Narration Studio**, then remove application directives that are inappropriate for this engine.
6. Choose **Generate with selected engine**. Results appear in **Recordings and comparison** with render time and WAV path. Select a row for playback or folder access; Bethesda handoff is available in current merged source on Windows and Linux, subject to separate tool/prefix setup.

**Save profile** remembers a named character's per-engine choices; it does not train or fine-tune a model. **Compare cloning engines** runs Qwen3 then IndexTTS sequentially using the same text/reference and a common language: English, Spanish, Japanese or Chinese. It does not compare every engine or include Kokoro. Compare actual recordings as well as elapsed time. [Voice Engines controls](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/engine_lab.py), [request and comparison](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/engine_lab.py), [request limits](https://github.com/kaotickj/plagues-voice-studio/blob/fa33c43586dfc754f38841a90947db0ba98da125/src/chatterbox_studio/optional_engines.py).

Optional engines run through separate processes. **Cancel** requests stopping the owned engine process; wait for the UI to return to idle. Use **Live engine diagnostics → Open diagnostic logs** for the detailed log. Run memory-heavy jobs sequentially across separate applications too; the host cannot arbitrate every external AI program.

## Save, review and hand off

Keep the original script, the final audio, and its matching `.json` sidecar together. Export Library separates **Render input** from **Original manuscript** for newer metadata, including effective settings; it does not substitute whatever happens to be in the current editor. For a production line, listen to the recording and correct any transcript handoff to match the actual spoken words. See [export details](https://github.com/kaotickj/plagues-voice-studio/wiki/Export-and-Bethesda), [plugin preparation](https://github.com/kaotickj/plagues-voice-studio/wiki/Plugins-and-DJ-Tools), and [testing limits](https://github.com/kaotickj/plagues-voice-studio/wiki/Testing-and-Provenance).

## Verification scope

This page was written from source/UI declarations and inspected tests, without generating audio or exercising the user's installed app. `test_narration_markup.py`, `test_export_metadata.py`, `test_writer_plugin.py`, `test_optional_engines.py` and the GUI wiring tests encode regression expectations; inspection alone is not a new passing test run. Package-specific and historical results belong in [Testing and provenance](https://github.com/kaotickj/plagues-voice-studio/wiki/Testing-and-Provenance).
