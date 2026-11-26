> Superseded 2026-11-26: separate publication infrastructure is suspended. Historical design only; do not execute or install credentials.

# Controlled publication

Canonical source: private kaotickj/applied-computational-audio-research (1472274998), main.
Destination: kaotickj/applied-computational-audio (1472956382), main.
Original publisher merged in PR #2; offline tests passed at run 45795383906.
Authorization-gate extension merged in PR #6 at 15b98f0d9c28b6eea679389f9c88a329f3312c0d; Actions run 45800858109 qualification passed, release skipped; merged tree matches tested tree. Credential isolation, live private synthetic qualification, receipt ingestion and real-release enablement remain pending. No actual release authorized.
Live transfers are deliberately restricted to owner-approved private synthetic qualification until a separate reviewed change enables real transfers.

## Release procedure

1. Prepare reviewed UTF-8 text under public-release/. The current allowlist is README.md, LICENSE, CONTRIBUTING.md, RESEARCH_AGREEMENT.md, PUBLICATION_POLICY.md, ROADMAP.md, CITATION.cff, NOTICE and Markdown under methodology/ or publications/. No executable files, workflows, symlinks, submodules, datasets, raw audio, private handoff or submission directories.
2. Prepare schema-1 publication-manifests/<release-id>.json with exact per-file SHA-256, destination identity and visibility. Commit through the coordinator; record the resulting exact source commit. Review actual staged contents and applicable rights. Automated scanning is defense in depth only.
3. After source commit exists, prepare publication-authorizations/<release-id>.json using authorization schema 1 (see authorization-record-template.md and example-authorization.json). Include the exact source SHA, manifest SHA-256, destination HEAD/visibility, purpose, file-level rights and approved scope, audit evidence references, limitations and owner approval evidence. Do not embed the authorization commit's own hash in the record. Commit the record separately through the coordinator on main. The source commit must be an ancestor of that authorization commit; both must belong to checked-out main history. The record is private; never copy it to the destination.
4. Owner reviews the complete record and exact bytes, verifies source privacy and destination identity, visibility and HEAD. Compute SHA-256 of the record and manifest using sha256sum. Manually dispatch on canonical main with source_commit, release_id, manifest_sha256, authorization_commit, authorization_sha256, expected_destination and publish=false. A dry run uses no destination token and performs no remote write. Dispatch owner identity and event source privacy are checked; an editable approval field alone is not authorization.
5. After successful dry run, owner may authorize ONLY a private synthetic transfer by dispatching publish=true with the same exact values. Real private staging and public release are blocked in code pending qualification. The synthetic transfer must contain exactly one reserved path, methodology/publication-qualification.md, with the exact UTF-8 bytes of SYNTHETIC_TEXT in publish.py. A different file, extra file, or pre-existing nonidentical fixture is blocked; do not use real research or replace README.md. A scoped destination credential is required; do not configure a repository-wide secret before credential isolation is reviewed. The existing workflow reads PUBLICATION_TOKEN; isolate this credential in a trusted owner-controlled execution environment before enabling it. Never share tokens in chat, source, logs or worker environments. No source write permission is needed.
6. Publisher verifies destination identity, visibility and expected HEAD; writes only approved regular files atomically via Git objects and a non-force ref update; verifies destination bytes. No automatic deletes or rollback. On failure inspect remote before retry. Source event privacy is checked at dispatch, not continuously; owner must ensure repository remains private.
7. Archive schema-2 private receipt (source and authorization commits and digests, purpose, destination commit, status, files) via coordinator before 30-day artifact expiry. Synthetic transfer uses synthetic_transfer_verified, not published_verified. No receipt importer deployed yet.

## Authorization boundaries

Both record and manifest must pass strict validation before any destination operation. Per-file rights must cover exactly the manifest, including hashes. Audit items require documented evidence references or applicable reason; critical rights, attribution, disclosure, licensing and destination-history checks require reviewed status. Structural validation cannot establish the truth of an attestation, rights ownership, consent, scientific results or audit quality. Owner review of evidence and manual dispatch remain essential. No approval is inferred from a branch, record, dry run or private transfer.

The owner must separately authorize any public release and any visibility change. This workflow cannot change visibility, copy private history, automatically mirror files, or activate blanket licensing. Do not use untrusted workflows with publication credentials. Server-side enforcement and credential isolation remain separate pending tasks.

## Synchronization

Application and private academic legs remain mandatory. Track public disposition withheld_pending_authorization, approved_pending_publication, published_verified or blocked under SYNCHRONIZATION.md. Private staging and synthetic tests are not public release. The coordinator owns handoff.md, CHANGELOG.md and receipt archival. Automatic schema-2 receipt ingestion and real-publication qualification remain pending.

## Qualification

Offline unit tests run without credentials on pull requests and manual dispatch. The new gate requires negative tests for missing or changed record, wrong owner/source/destination, incomplete rights/audit, invalid license scope and real-transfer blocking. A private synthetic live transfer and verified receipt, secure credential isolation and coordinator integration remain prerequisites to enabling real releases.

## Local qualification checkpoint — 2026-11-26

See CREDENTIAL_ISOLATION.md. Repository-wide secret access has been removed from the workflow; publish=true now fails closed until an isolated owner execution boundary is qualified. No destination credential is installed. The formal publisher retains its owner-dispatch and separate approved-record gates. `preflight.py` checks exact committed synthetic bytes and reports pending approval without forging a GitHub event; its report is not a schema-2 publication receipt.

Research Sync now has explicit coordinator-only schema-2 artifact verification/archive intake and legacy-compatible accounting, as documented in ../research-sync/README.md. No real run receipt or live transfer is claimed by offline tests.
