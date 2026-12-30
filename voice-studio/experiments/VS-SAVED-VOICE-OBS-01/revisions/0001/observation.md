# One saved voice across four short reads

VS-SAVED-VOICE-OBS-01 · Retrospective application observation · recovered 30 December 2026 for [ACAR #42](https://github.com/kaotickj/applied-computational-audio-research/issues/42).

**Listening decision.** Kaotick Jay, the sole listener, heard the four samples in order with the setup known. He reported differences in samples 1 and 3, including shifts in accent and register. For samples 2 and 4 he could not confidently rule out a common speaker. None met his character-fit requirement. The established fictional host was retained. An earlier built-in voice sounded more consistent to him under different conditions. That recollection is unpaired.

**What was held constant.** OpenAI [prompt-to-voice](https://developers.openai.com/api/docs/guides/custom-voices) produced an original adult synthetic voice from a description. No voice sample or impersonation was used. Four separate GPT-Live 1.2 sessions each read a different original line once with a different direction. The saved requests refer to one voice. The capture script checked the returned model and voice at session start, and all four stored confirmation flags passed. These checks establish configuration continuity only.

| Read | Direction | Trimmed seconds | Estimated median F0 (Hz) | Voiced frames |
|---|---|---:|---:|---:|
| 1 | Station welcome | 6.10 | 121.3 | 264 |
| 2 | Reassuring | 5.18 | 90.2 | 247 |
| 3 | Dry humor | 4.84 | 118.7 | 295 |
| 4 | Quiet drama | 5.99 | 95.3 | 151 |

The original estimator used 60 ms frames every 10 ms, a 60–320 Hz search and energy-normalized autocorrelation. Pitch does not establish identity or accent. The saved measurements reported zero full-scale samples, which cannot exclude other artifacts. All four server transcript strings match their requested texts. There was no independent transcription or word-level listening test.

**Evidence recovery.** This was ordinary application use without preregistration. The manifest's six checksums, eight private evidence pins, four original WAV hashes and all four sample-exact trim windows were checked against saved records. The files were mono 24 kHz PCM16. The recovered measurements were transcribed without rerunning the estimator or generating speech. Session flags come from the preserved capture records. Neither the service nor the listener judgment was independently reproduced. The original date is left unspecified because the receipt lacks an independent session date. The Voice Studio commit in the intake manifest identifies the reporting baseline only. It did not generate this audio.

**Interpretation.** Text, delivery and session changed together. One unblinded listener's practical rejection cannot isolate a cause, estimate a failure rate, establish long-form drift or rank systems. Following [ACAR #35](https://github.com/kaotickj/applied-computational-audio-research/issues/35), a prospective check should repeat identical text under matched conditions and rate speaker continuity separately from delivery, intelligibility and character fit.

OpenAI supplied the generation service. Jay supplied the listening judgment. OpenAI Codex assisted with capture, measurement, recovery checks and writing. Audio, prompts, identity and raw records remain private. No audition output is eligible for conditioning, training or distribution here. Only this account is disclosed.
