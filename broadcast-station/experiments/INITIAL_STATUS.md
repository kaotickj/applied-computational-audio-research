# Provisional Broadcast Station research inventory

Historical status summary based on prior research records as reported in the project handoff. Primary reports are not yet imported here; verify against them before academic claims.

## Pipeline
Primary: Qwen3-ASR 1.7B Q8_0. Independent review/recovery: Cohere Transcribe Q8_0. Full-song tiebreaker: Canary-Qwen 2.5B Q8_0. YAMNet acoustic screening; Qwen Forced Aligner word timing.

Ordinary-English majority review reportedly achieved 95.58% normalized accuracy and reduced unsupported insertions from 13 to 4. Exact metric definition and denominator must be imported. Targeted clip review deferred.

## Instrumental classification

| Development evaluation | Instrumentals detected | Vocals retained | Total correct |
|---|---:|---:|---:|
| 32D/32E1 baseline | 95/100 | 68/70 | 163/170 |
| 32F selective veto | 94/100 | 70/70 | 164/170 |
| 32G3 temporal extension | 99/100 | 70/70 | 169/170 |

These are development-corpus results using catalog labels, not independent audio-verified generalization. 32F failed the instrumental detection gate. 32G3 passed the development gate only.

32G3 classifier: energy ratio dB < -6 OR (activity fraction < 0.75 AND NOT YAMNet vocal flag) OR (YAMNet positive-window fraction < 0.02 AND median adjacent pitch change < 0.10 semitones AND energy ratio dB < -2). Missing/invalid required evidence retains for review. Confirm exact feature implementation against frozen script.

## 32G4 holdout

Frozen protocol SHA-256: 5bf6d9fc297ba33aadc2259f4f0abacb5f9ddb735e5472c12a392254587dc18b.
200 new historical recordings acquired, 100 catalog instrumentals and 100 catalog vocals, approximately 9.852 hours; no exact duplicates reported. Independent listening labels pending. Preparation and baseline reproduction passed; full inference completion not reported. Gate: at least 98/100 instrumentals and zero suppressed vocals. No threshold adjustment on holdout. Modern-music validation pending. No production certification.

Local evidence to recover: latest Plagues_Broadcast_Station_Research_Experiments_01-32.md; 32F scored and blind reports; 32G1 feature audit, 32G2 temporal analysis, 32G3 classifier evaluation; 32G4 frozen protocol, selection plan, acquisition/readiness reports and local runner run-exp32g4.py. Preserve raw JSON and checksums; no bulk audio needed after verified reproduction and cleanup approval.

Do not treat the retrospective replay as a substitute for formal local execution or independent validation.
