# Qualified shared experiment finalization

Assignment: reusable local experiment finalization for all three registered research projects. Baseline 668d4e70f69625a91fb6ca24171339ad359af929. Prior coordinator qualification and timing recovery verified. The initial candidate was integrated via PR #28 at `7e11b9ccd73b1e094d00c27350db6072761d75b0`; local deployment and live recovery were subsequently qualified. This technical guide implements the internal runtime reporting requirement in AGENTS.md and RESEARCH_WORKFLOW.md.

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

The helper journals before launching, preserves stdout/stderr, records actual exit or interruption, freezes a schema-1 package and invokes submit/run. It matches the exact receipt including manifest/source/file hashes. On network failure, local frozen evidence and finalization status survive. Recover never reruns the command. Registered recovery scans skip active and verified runs; the qualified local user timer `plague-research-finalize-recovery.timer` runs recovery five minutes after the previous service completes. A direct child inherits the journal lock; detached descendants are not guaranteed to retain it. SIGKILL/power loss cannot execute a finalizer; a later recovery records unknown exit as incomplete. Do not use this wrapper to supervise unqualified GPU workloads or bypass existing resource and application controls. Recovery scheduling is verified locally; individual runner adoption remains required.

## Installed invocation

Use `research-experiment --spec SPEC.json --evidence EVIDENCE_DIR --cwd WORKING_DIR -- python3 RUNNER.py` when the convenience launcher is installed. Otherwise use the installed helper directly with `--journals "$HOME/AgentShared/research/experiment-journals"`. The shared directory is the recovery timer's registered scope. The launcher is optional; verify availability rather than assume installation.

## Central continuity adapter

The owner has installed a local adapter at `$HOME/AgentShared/research/reconcile-central-agents.py` (2026-11-29). For subsequent authorized owner-local research runs, use it as the entry point; it invokes the existing qualified `research-experiment` launcher:

```sh
python3 "$HOME/AgentShared/research/reconcile-central-agents.py" run \
    --spec "$SPEC" --evidence "$EVIDENCE" --cwd "$WORKING_DIR" \
    -- python3 "$RUNNER"
```

Verify the adapter and central master/routing before use. It reconciles the exact journal and coordinator receipt against frozen package hashes after finalization, including failed executions with verified receipts; it serializes a guarded append, preserves prior bytes and backups, updates the expected checksum and re-verifies routing. Duplicate job markers prevent repeated append. A nonzero result may mean either the experiment failed or continuity reconciliation is pending; consult the exact registered journal's outcome and finalization record rather than rerunning. For pending or interrupted executions, use the existing recovery interface first, then reconcile the exact job:

```sh
python3 "$HOME/AgentShared/research/reconcile-central-agents.py" job "$JOB_KEY"
```

Initial local backlog reconciliation (ten revisions) and idempotence passed per the [owner-executed qualification record](https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7264379290). Live wrapper execution, power-loss recovery of the two-file continuity transaction, and automatic timer integration are not qualified. Inspect and reconcile pending transactions through the authorized local route; no blind replacement or rerun. The adapter is locally installed, not shipped by this academic guide, and the existing finalizer source and recovery timer are unchanged. No independent public contributor installation requirement; application handoff, dossier, issue reporting and coordinator accounting remain mandatory for applicable internal work.

## Qualification

Run the full existing unittest discovery suite; the new tests exercise local subprocess success/failure, signal exit, interruption recovery, active-run exclusion, duplicate handling, frozen evidence, script inclusion, public screening, unknown outcomes and exact receipt matching. Mock coordinator calls only in these new unit tests; existing tests exercise the real coordinator against local Git fixtures. No PR before test results are reviewed. The exact candidate passed the owner-executed regression suite; see supplementary-material/rs-finalize-01-20261129/qualification.md. Live engineering reports: success `398bfbee71976808379345f627f45ecb7b24008c`, failure `08706788f1c58c7f3369eba780125ca33234d5eb`, interruption `541459eea5cfd6a9443eda4d75553ef439b5fecf`, abandoned recovery `57f1bc823350d2a5b650a392633bee8aff72b041`. Application leg not applicable for these infrastructure tests; no scientific experiments or GPU workloads. AI assistance: ChatGPT implementation and tests.
