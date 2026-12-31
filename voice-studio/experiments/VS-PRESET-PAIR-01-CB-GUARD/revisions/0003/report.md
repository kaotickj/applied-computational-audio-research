# Integrated one-shot guard · offline result

**20/20** contract cases and **16/16** isolated worker cases matched [the frozen plan](protocol.md). Unrun workers: 0.

| Worker | Expected | Observed | Match |
|---|---|---|---|
| probe | ok | ok | True |
| build | ok | ok | True |
| fresh | ok | ok | True |
| restore | ok | ok | True |
| cycle | ok | ok | True |
| hot | preflight hot | preflight hot | True |
| critical | critical | critical | True |
| lost | monitor_loss | monitor_loss | True |
| missing_sensor | telemetry_loss | telemetry_loss | True |
| linger | wall | wall | True |
| fail | worker rejected | worker rejected | True |
| missing | trace rejected | trace rejected | True |
| fallback | trace rejected | trace rejected | True |
| reextract | trace rejected | trace rejected | True |
| partial | not bounded | not bounded | True |
| tamper | output checksum | output checksum | True |

[Case evidence](results.json). A rejection matches only when expected. The procedure uses fabricated traces, temperatures and bytes. Real isolation syscalls and dummy workers exercise the transport and lifecycle. No neural runtime import, production lease, hardware trace, voice data or speech result. Hardware eligibility remains open.

Kaotick Jay, operator. OpenAI Codex assisted design, code and reporting.
