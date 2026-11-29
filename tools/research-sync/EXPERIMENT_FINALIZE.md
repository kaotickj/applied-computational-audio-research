# RS-FINALIZE-01 candidate

Assignment: reusable local experiment finalization for all three registered research projects. Baseline 668d4e70f69625a91fb6ca24171339ad359af929. Prior coordinator qualification and timing recovery verified. No onboarding policy edits, application edits, scientific inference, deployment or live submission in this candidate. This file documents engineering usage, not new standing policy.

## Interface

The helper is colocated with research_sync.py and calls the installed research-sync CLI. It uses schema 1 and the actual configured state_dir. Run under the authorized local operator, using a new, private evidence directory for each execution. Example spec (synthetic, replace source identity and revision with the actual verified source):

```json
{
  "project": "broadcast-station",
  "experiment_id": "EXAMPLE-01",
  "revision": 1,
  "source": {"repository_id": 1471026644, "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
  "evidence_class": "controlled-experiment",
  "application_update": {"status": "pending", "reason": "Research handoff pending"},
  "public_context": {"protocol": "example", "model": "record actual model and configuration"},
  "public_files": ["results.json", "reproduce.py"],
  "result_status_file": "status.json"
}
```

```sh
python3 tools/research-sync/experiment_finalize.py run --spec SPEC.json --evidence EVIDENCE_DIR --journals PRIVATE_JOURNAL_DIR --cwd WORKING_DIR -- python3 RUNNER.py
python3 tools/research-sync/experiment_finalize.py recover PRIVATE_JOURNAL_DIR/PROJECT--EXPERIMENT--REVISION
python3 tools/research-sync/experiment_finalize.py recover-all --journals PRIVATE_JOURNAL_DIR
```

All paths are local; use an absolute evidence directory. Explicitly curate rights-cleared public_context and public_files; the raw command, output log, registration and exception messages stay local. The optional runner-produced result_status_file contains a scientific_status of executed, failed, incomplete, blocked or unknown (e.g. inconclusive); zero process exit is not scientific validation. Use a fresh evidence directory to avoid stale status. Existing nonzero and signal exit statuses take precedence. Eligible scripts are archived as data, not run by the coordinator.

The helper journals before launching, preserves stdout/stderr, records actual exit or interruption, freezes a schema-1 package and invokes submit/run. It matches the exact receipt including manifest/source/file hashes. On network failure, local frozen evidence and finalization status survive. Recover never reruns the command. Registered recovery scans skip active and verified runs; schedule the scan through an approved local service only after qualification. A direct child inherits the journal lock; detached descendants are not guaranteed to retain it. SIGKILL/power loss cannot execute a finalizer; a later recovery records unknown exit as incomplete. Do not use this wrapper to supervise unqualified GPU workloads or bypass existing resource and application controls. No claim of end-to-end enforcement until application runners adopt the helper and recovery scheduling is verified.

## Qualification

Run the full existing unittest discovery suite; the new tests exercise local subprocess success/failure, signal exit, interruption recovery, active-run exclusion, duplicate handling, frozen evidence, script inclusion, public screening, unknown outcomes and exact receipt matching. Mock coordinator calls only in these new unit tests; existing tests exercise the real coordinator against local Git fixtures. No PR before test results are reviewed. Live runner integration remains a separate checkpoint. Source reporting candidate pending qualification; application leg not applicable; no new scientific evidence disclosed. AI assistance: ChatGPT implementation and tests.
