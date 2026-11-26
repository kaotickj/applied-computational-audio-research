# Architecture inventory — 2026-11-26

Decision: one canonical academic research repository, presently private. Public launch requires disclosure audit, reconciled policy and explicit owner authorization. Historical commits and qualification receipts remain in Git history; no reset, force push or evidence deletion occurred.

## Retained

- Research Sync coordinator, process lock, SQLite queue, immutable submission validation, verified receipts and index. Local reconciliation from 70ff090 to 33faf575 and later main advances is retained. 74 verified and two pre-existing quarantined jobs remain; no reruns or database replacement.
- Read-only `research-sync accounting` for academic/application status, with a legacy regression test. Existing private evidence archive, reconciliation/deployment records and test logs remain as historical facts.
- Private governance, scientific gate, protected holdout restrictions and existing application-leg records until reviewed policy reconciliation.

## Disabled or removed from active tree

- `.github/workflows/publish.yml` was removed from the active tree, so no publication job or token path is registered. `tools/publication/publish.py` refuses invocation. No separate transfer can run from these entrypoints.
- Session-created synthetic fixture, transfer manifest, pending authorization record, credential-free preflight, separate-destination receipt importer and its active tests removed from current tree. Their commit history remains for audit.
- Session-created isolated-runner and credential-installation plans marked superseded; no credential was installed by this session.
- Session-created publication disposition fields removed from live Research Sync accounting. No schema-2 publication receipt was ever ingested.

## Superseded pending policy review

- Existing separate-destination policies, `tools/publication/` documentation and `SYNCHRONIZATION.md` three-leg publication language are historical and must be reconciled before public launch. The separate private destination remains unchanged and private; disposition requires owner decision after audit.
- Earlier qualification evidence describes the former architecture and does not authorize release. No claim of public readiness follows from the old tests.

## Required before public launch

Inventory all current and historical Git objects, branches, tags, issues, PRs, Actions logs/artifacts, submission branches, private data, third-party rights, consent, protected labels/predictions, secrets and application material. Establish a reviewed policy for public contributions, branch protection, worker permissions, automated checks, retention and incident response. Reconcile GOVERNANCE.md, AGENTS.md, SYNCHRONIZATION.md, PUBLICATION_POLICY.md, README and roadmap issue #3 through owner review. Verify independent validation status and scientific claim support. Keep repository private until the owner separately authorizes visibility. No new scientific or application testing while suspended.
