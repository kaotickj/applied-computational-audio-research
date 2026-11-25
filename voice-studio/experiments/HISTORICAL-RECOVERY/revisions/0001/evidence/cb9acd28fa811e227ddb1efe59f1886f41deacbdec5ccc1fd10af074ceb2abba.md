# Testing and provenance

[Wiki home](https://github.com/kaotickj/plagues-voice-studio/wiki/Home) · [Version matrix](https://github.com/kaotickj/plagues-voice-studio/wiki/Supported-Versions) · [Release and support](https://github.com/kaotickj/plagues-voice-studio/wiki/Release-and-Support) · [Troubleshooting](https://github.com/kaotickj/plagues-voice-studio/wiki/Troubleshooting-and-Accessibility)

Documentation snapshot: **October 23, 2026**, source [`5b3ed5e7a811e7950820359a3b91ce45dcb810aa`](https://github.com/kaotickj/plagues-voice-studio/tree/5b3ed5e7a811e7950820359a3b91ce45dcb810aa). This page states what each kind of evidence can establish. It does not promote the RC to a stable release.

## Evidence labels

| Label | Meaning |
|---|---|
| Source/UI inspection | Behavior derived from code, widget labels, validation and test definitions at the pinned commit. No runtime success is implied. |
| Historical recorded test | A result written in repository validation documents or published release notes. Its date, platform and build matter; not rerun by this documentation task. |
| Mocked / synthetic test | Test doubles, generated fixtures or simulated external tools exercise a contract. They cannot establish actual downloads, model compatibility, listening quality or game behavior. |
| Current read-only observation | Release metadata, repository flags or local plugin manifests read during this task; no inference or live-app workflow was exercised. |
| Pending acceptance | Required real-world verification for which adequate current evidence is not available. |

## What this documentation task actually did

- Fetched current public source into an isolated checkout; the release audit's working checkout and its local code edits were not copied into the baseline or modified.
- Inspected committed application UI, engine adapters, model handling, plugin packaging, tests and validation records with two scoped documentation workers.
- Read GitHub release metadata, the annotated RC tag target and repository flags. An initial snapshot reported Wiki and Issues disabled. After the maintainer enabled features, a follow-up API read reported `has_wiki: true`, `has_issues: true` and `has_discussions: true`. An authenticated Wiki read displayed **Create the first page**; no pages were created or existing content overwritten.
- Read installed character-plugin manifests without loading their executable code. Their local presence is separate from shipped package content.
- Validated documentation navigation, local/repository link destinations, source permalink paths/line bounds, examples and archive contents. The handoff includes the exact check output.

**Not performed here:** dependency installation, online model downloads, model generation, GPU inference, audible playback, application/package installation, Windows execution, game/FaceFX/xWMA acceptance, or mutation of installed software, settings, voices or projects. This environment has no PyQt6, pytest, NumPy, soundfile or PyTorch installation; no source test suite was claimed to pass here. No fresh screenshot was taken from the user's running application.

## Historical speech and packaging evidence

The following are recorded results, not fresh executions:

| Record | What it reports | What it does not prove |
|---|---|---|
| [Final local RC acceptance](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/BUILD_VALIDATION.md#L75) | Frozen Windows offline Nano, Multilingual V3, both Qwen Base sizes, IndexTTS 2.5 and Kokoro; finite/non-silent output and matching script metadata. | Fresh online model installation; all Chatterbox choices; Linux; listening quality; reference fidelity; every hardware configuration. |
| [Windows acceptance and publication](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/RELEASE_READINESS.md#L28) | Isolated upgrade/reinstall/startup/uninstall retaining 15 seeded data files; source/package comparisons; published tag workflow `39527403701` passed. | Recovery of every real user profile; a rollback tested on the current user's computer; a new stable release. |
| [Linux release addendum](https://github.com/kaotickj/plagues-voice-studio/releases/tag/v1.0.0rc1) | Hosted native build, fresh extraction and Debian install/reinstall/remove checks; offline runtime/GUI/plugin startup; local Kokoro CPU speech on October 21. | Complete Linux optional-engine setup/inference matrix or broad desktop acceptance. |
| [Kokoro validation](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/KOKORO_VALIDATION.md) | Windows preset CPU/DirectML execution and profiling on the tested Radeon system. | Reference cloning, DirectML on Linux, other GPUs or a fresh environment installer. |
| [GPU audit](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/GPU_MODEL_AUDIT.md) | Isolated experimental model/backend results, with explicit failures and limitations. | That every probe is integrated into supported Studio menus or shipped. |

Repository records contain a chronology of builds and may contradict earlier sections because later work superseded them. The public release notes and their Linux addendum are newer than some source documentation. Use the exact artifact's checksum and provenance; never substitute a historical local-build digest.

Current remote CI was read directly during this task: [Windows run 39868121743](https://github.com/kaotickj/plagues-voice-studio/actions/runs/39868121743) completed successfully for `5b3ed5e`. In [Linux main run 39868121845](https://github.com/kaotickj/plagues-voice-studio/actions/runs/39868121845), build and Debian install/reinstall/removal succeeded, while **Fresh Linux extraction and GUI startup** was cancelled. The separate audit established that [earlier fully successful run 39558162073](https://github.com/kaotickj/plagues-voice-studio/actions/runs/39558162073), at `1b906cb`, used an identical source tree. Do not describe every current-main Linux job as passed. None of these build/lifecycle checks establishes fresh optional-model installation.

The original annotated `v1.0.0rc1` tag resolves to commit `1538be7c5c67cfadc1f970145b5cd670db7910b1`. Later Linux assets on that release incorporate the `e07bbf8` and `1b906cb` changes. Current `main` is therefore a documentation baseline for current behavior, not proof that all release assets were built from the same commit.

## Model-installation coverage and gaps

| Source tests inspected | Coverage | Remaining real acceptance |
|---|---|---|
| [test_model_downloads.py](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/tests/test_model_downloads.py) | Required nonempty files, cancellation between files, fake Hugging Face transfers, fake Qwen subprocess completion and complete/incomplete synthetic cache snapshots. | Actual network transfer, disk use, interruption/resume, service changes, permission failures and usable inference after a fresh install. |
| [test_tokenizer_assets.py](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/tests/test_tokenizer_assets.py) | Small fixture archive verification, checksum/member rejection, cancellation, local tokenizer setup and backend repair without replacing weights. | The GUI Download button is not exercised by the backend repair test; real asset retrieval and full new-user Multilingual onboarding need acceptance. |
| [test_optional_engines.py](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/tests/test_optional_engines.py) | Fake runner protocol, metadata, paths, environment isolation, validation and cancellation contracts. | Actual upstream dependency installation or compatibility; fresh IndexTTS shared-checkpoint setup; real inference. |
| [test_kokoro.py](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/tests/test_kokoro.py) | Kokoro configuration/preset/adapter contracts and runtime choices. | A fresh download+runtime setup on each target platform and hardware. |
| [test_linux_deb_packaging.py](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/tests/test_linux_deb_packaging.py) and [Linux workflow](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/.github/workflows/linux-build.yml) | Packaging identity and acceptance-job definition; release notes report actual package lifecycle checks. | A definition alone is not a passing workflow result; installer startup does not install or validate all models. |

Source-derived onboarding problems were forwarded to the separate release audit:

1. **Multilingual repair action:** [`chatterbox_status`](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/src/chatterbox_studio/model_downloads.py#L91) can return a tokenizer-repair instruction, while [`ModelManager._show_model`](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/src/chatterbox_studio/model_manager.py#L149) enables Chatterbox Download only for `Download available`. The backend test does not prove this GUI path works.
2. **Fresh IndexTTS shared checkpoints:** the [setup script](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/scripts/setup_index_windows.ps1#L15) defaults to shared model storage, while [configuration validation](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/src/chatterbox_studio/optional_engines.py#L99) expects repository-local `checkpoints/config.yaml` before the later shared fallback. This is a source-derived fresh-setup risk, not a download failure reproduced here.

The release audit also reproduced **Qwen false readiness**: the Model Manager's four-file cache heuristic omits processor/tokenizer files needed by [offline source selection](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/optional_engine_runner.py#L178). It identified asymmetric busy guards that can allow overlapping host operations, and added a missing GUI exact-script/clipboard/stale-preview gate. Local candidate repairs and fixture/Qt checks are being prepared separately. They are **not part of the pinned published source or installed application**, and are not fresh model acquisition, generation or newly shipped installer evidence. Reconcile these pages against the final reviewed candidate and its test reports before publication.

## Other limits

- [Bethesda fixtures](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/tests/conftest.py#L1) contain structural xWMA packet bytes, not real encoded audio. Conversion tests simulate external tools. Real tools and in-game voice/lip acceptance remain open.
- [GUI smoke code](https://github.com/kaotickj/plagues-voice-studio/blob/5b3ed5e7a811e7950820359a3b91ce45dcb810aa/src/chatterbox_studio/ui_smoke_test.py) exercises window/plugin/dialog lifecycle with temporary settings and no generation. It does not establish every user's window manager, focus behavior, screen-reader support or physical audio output.
- Plugin manifest presence establishes discovery eligibility, not writer/model performance. Locally installed character plugins are not evidence of host distribution contents.
- Voice startup/queue latency needs measured triage. No fix, performance target or universal render time is claimed by these pages.

## Recording a future acceptance result

Keep each result tied to the exact app artifact, checksum, source/build provenance, operating system, engine/runtime/model revisions, whether models were pre-cached, operation performed, log/report and output validation. Mark whether the test was mocked, offline with cached assets, a real fresh install, or user listening/in-game acceptance. Record failures and skipped work as explicitly as passes.

A planned installer that handles more setup needs fresh-machine dependency and model onboarding evidence before the README can describe that automation as working. Do not mark fresh model-install acceptance complete merely because a build, GUI launch or cache check passed.
