# Independent review of the prepared runner

Reviewer: `synthesis_plan_review`, read-only review. No model/audio contents were opened and no inference ran.

Two validator gaps were identified and corrected before execution:

1. A WAV with a declared frame count larger than its retained payload could pass the non-silent check. The runner now requires the exact expected PCM payload length.
2. Filtering the render plan to speech steps could hide an unwanted pause. The runner now requires the complete plan to equal the single expected neutral speech step.

The reviewer found the isolation paths, offline model selection, sequential CPU execution and interruption cleanup consistent with the requested scope. Model/hash/inference gates remain pending root resource confirmation.

Follow-up review confirmed both corrections and reported no remaining findings in those fixes. This verification also remained read-only.

## Frozen artifact extension

The reviewer identified that a boolean-only source comparison report lacked an artifact binding, and that exceptional cleanup needed to confirm group disappearance even after the bootloader parent was reaped. Both were corrected: root-confirmed provenance now binds commit/executable/path/report hash, and emergency cleanup confirms group drain or persists an explicit retained resource hold.

Root required a hard five-minute synthesis cap. The prepared watchdog now sends TERM at 295 seconds and SIGKILL at 299 seconds, leaving a one-second scheduling margin rather than extending execution beyond 300 seconds.

Thirteen software-only synthetic tests pass, using mocked process launch/signals and fake artifact/proc fixtures. Real executable/model hashing, user audio access and inference remain root-owned gated actions.
