# Absolute pause deadline · offline outcome

**16/16** scripted decisions and **6/6** dummy process cases matched the [protocol](protocol.md). Unrun process cases: 0.

| Case | Expected | Observed | Matched |
|---|---|---|---|
| resume | resume | resume | True |
| critical | critical | critical | True |
| loss | telemetry_loss | telemetry_loss | True |
| death | monitor_loss | monitor_loss | True |
| escape | containment | containment | True |
| expiry | deadline | deadline | True |

Times after the absolute 30 s deadline, in milliseconds. One real wait with simulated readings.

| Event | Delay (ms) |
|---|---:|
| wake | 0.018811 |
| decision | 0.024131 |
| kill begin | 0.024371 |
| kill return | 0.034591 |
| leader reaped | 1.326078 |
| cleanup | 16.033736 |

[All outcomes](results.json). These are user-space observations, including scheduling and instrumentation. Kill return does not timestamp the last instruction. No hard real-time guarantee, GPU kernel cancellation evidence, audio, production lease or live qualification.

Kaotick Jay, operator. OpenAI Codex assisted design, implementation and reporting.
