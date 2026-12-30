# Conditioning adapter and supervisor loss · offline engineering result

**40/40** simulated evidence decisions and **11/11** process outcomes matched the [frozen protocol](protocol.md). Unrun process cases: 0.

| Process fixture | Expected | Observed | Check | Wall seconds |
|---|---|---|---|---:|
| F-cycle | completed | completed | pass | 1.3039 |
| S-cycle | completed | completed | pass | 1.2937 |
| F-busy | gpu_lock_busy | gpu_lock_busy | pass | 0.0108 |
| S-parent-mismatch | worker_failed | worker_failed | pass | 0.2825 |
| F-monitor-active | supervisor_lost | supervisor_lost | pass | 0.2783 |
| S-monitor-paused | supervisor_lost | supervisor_lost | pass | 0.7881 |
| S-orphan | supervisor_lost | supervisor_lost | pass | 0.808 |
| F-telemetry | interrupted_or_failed | interrupted_or_failed | pass | 0.8022 |
| S-critical | thermal_hard_kill | thermal_hard_kill | pass | 0.8099 |
| F-cancel | cancelled | cancelled | pass | 0.8026 |
| S-deadline | pause_recovery_timeout | pause_recovery_timeout | pass | 30.5312 |

[Per-case details](results.json) retain injected faults and mismatches. A matched rejection is a successful safety check. Blank pause counts on monitor loss mean the monitor could not finalize its report.

Only dummy processes, temporary lock files, scripted temperatures and fabricated device records were used. This gives no live HIP placement, thermal, responsiveness, speech quality, preset integrity or time-saving result. No speech was produced. No production changes or live clearance.

Kaotick Jay, accountable operator. OpenAI Codex assisted implementation, verification and reporting.
