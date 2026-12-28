# Does control reach the direct worker?

VS-MULTI-REVIEW-01-GUARD · engineering qualification · 28 December 2026

**19 of 19 expected outcomes matched.** Attempted 19. Status executed.
All temperatures are simulated. Only the pinned Chatterbox bootstrap and a counting fixture ran. Zero model loads, voice inputs, renders, GPU observations or watermark operations.

| Case | Expected controller state | Observed | Checks | Stop / resume | Wall s |
|---|---|---|---|---:|---:|
| busy | gpu_lock_busy | gpu_lock_busy | pass | 0 / 0 | 0.0156 |
| shared | completed | completed | pass | 0 / 0 | 0.5776 |
| wrong_parent | worker_failed | worker_failed | pass | 0 / 0 | 0.287 |
| missing | interrupted_or_failed | interrupted_or_failed | pass | 0 / 0 | 0.0155 |
| changed_limit | interrupted_or_failed | interrupted_or_failed | pass | 0 / 0 | 0.0155 |
| pre_edge | critical_before_launch | critical_before_launch | pass | 0 / 0 | 0.0156 |
| pre_junction | critical_before_launch | critical_before_launch | pass | 0 / 0 | 0.0155 |
| pre_mem | critical_before_launch | critical_before_launch | pass | 0 / 0 | 0.0157 |
| cycles | completed | completed | pass | 2 / 2 | 1.7412 |
| hot_edge | thermal_hard_kill | thermal_hard_kill | pass | 1 / 0 | 0.598 |
| hot_junction | thermal_hard_kill | thermal_hard_kill | pass | 1 / 0 | 0.5911 |
| hot_mem | thermal_hard_kill | thermal_hard_kill | pass | 1 / 0 | 0.5903 |
| loss | interrupted_or_failed | interrupted_or_failed | pass | 1 / 0 | 0.5768 |
| cancel | cancelled | cancelled | pass | 1 / 0 | 0.5766 |
| wall | workload_timeout | workload_timeout | pass | 0 / 0 | 1.3341 |
| nonzero | worker_failed | worker_failed | pass | 0 / 0 | 0.5973 |
| partial | completed | completed | pass | 0 / 0 | 0.5901 |
| monitor_loss | monitor_killed | monitor_killed | pass | 1 / 0 | 0.5709 |
| expiry | pause_recovery_timeout | pause_recovery_timeout | pass | 1 / 0 | 30.6259 |

Unrun cases — none.

The fixture observed exclusion on the existing shared lease. The custodian retained it past monitor exit and through cleanup. A fresh nonblocking acquisition succeeded after closure.

Both processes stopped at each simulated 98 °C junction reading, stayed stopped at 85.01 °C and advanced their counters after each 85 °C resume.

A zero-exit leader with an unfinished descendant produced controller status completed. The wrapper rejected the missing completion marker. The group was gone before lease release.

The fault injector killed only its own monitoring process while both fixture processes were stopped. The separate custodian retained the lease, found both processes, killed and reaped them. No restart.

At a simulated 86 °C during cooling, a real 30.231 s stop ended in timeout. This includes polling and cleanup overhead.

## Scope

An expected rejection is a successful control check. Each unexpected outcome remains visible. The real installed application launcher, inference engine and any live hardware response remain unqualified by this suite. No unattended release, speech-quality, ASR or throughput conclusion follows. Simultaneous loss of the custodian, detached workers and queued device work are outside the tested scope.

No change to the application or shared controller. Keep live generation disabled. The prospective Multilingual V3 path uses CPU Perth by default. Extending the existing Original English exception to that watermark alone requires explicit owner approval. No CPU synthesis or reference encoding.

See the [frozen procedure and references](protocol.md), [case checks](results.json), [file identities](pins.json) and [reproduction entry point](run.py).

Kaotick Jay is accountable. Codex assisted design, implementation, analysis and writing. No new weights or paid services.
