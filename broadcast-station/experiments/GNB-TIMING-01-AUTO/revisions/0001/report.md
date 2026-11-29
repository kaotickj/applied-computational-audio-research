# GNB-TIMING-01-AUTO

## Scientific status

Executed; retrospective reporting recovery.
Original execution date: 2026-11-29.
Backend: CPU.
Source revision: 49869e4f3777a72e1d8962f576ade70ed1561433.
Runner: run_gnb_timing_auto.py.

## Objective

Evaluate automatic word-level timing consistency using
fixed authoritative text and CTC forced alignment.

## Experimental conditions

- Full audio mix.
- Isolated vocals.
- Full audio mix delayed by two seconds.

All three conditions returned 219 aligned words.

## Previously reported measurements

| Condition | Runtime (s) | Median CTC confidence |
|---|---:|---:|
| Full mix | 64.083 | 0.837256 |
| Isolated vocals | 78.434 | 0.814092 |
| Delayed full mix | 87.615 | 0.821148 |

| Comparison | Start p95 error (ms) | End p95 error (ms) |
|---|---:|---:|
| Mix versus isolated vocals | 42.007 | 1168.004 |
| Known displacement recovery | 20.004 | 344.023 |

## Interpretation and limitations

These measurements establish relative timing consistency
and known-displacement recovery, not absolute word-boundary
accuracy. End boundaries exhibit substantially greater
instability than start boundaries.

No independent absolute timing ground truth was established.
CTC confidence does not establish alignment accuracy.
No Qwen comparison was performed in this execution.
No manual timing annotation was required.
No production application changes were made.

## Reproducibility and evidence

Original evidence is preserved locally. The accompanying
inventory identifies all eleven original files by SHA-256.

Numeric projections preserve eligible measurements without
disclosing raw lyric text or private filesystem paths.
The original runner revision is identified above; a
rights-reviewed reproduction-script copy remains pending.

This recovery does not repeat inference or alter the
original measurements.

AI assistance: retrospective report preparation.
