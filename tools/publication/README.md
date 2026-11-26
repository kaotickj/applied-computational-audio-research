# Controlled publication

Status: merged into canonical main (PR #2, merge ef66c2160f333329af936cb62551a907debb7704). Offline qualification succeeded on tested head 4616b4b209f149ffab0fd4b1021bb7bd7e7a9e7e, Actions run 45795383906; release job skipped. Live transfer qualification, scoped credential verification and receipt ingestion remain pending. No public release authorized.
Canonical source: private kaotickj/applied-computational-audio-research (1472274998).
Destination: kaotickj/applied-computational-audio (1472956382), main.
The owner must separately authorize each release. Neither creating this workflow nor
adding a file to public-release/ authorizes disclosure. No automatic mirror, no
private history, no automatic deletion, no application changes, and no license activation.

## Release procedure

1. Prepare only disclosure-reviewed UTF-8 text under public-release/. The initial
   allowlist is root documentation (README.md, LICENSE, CONTRIBUTING.md,
   RESEARCH_AGREEMENT.md, PUBLICATION_POLICY.md, ROADMAP.md, CITATION.cff, NOTICE)
   and Markdown under methodology/ or publications/. No executable files, workflows,
   symlinks, submodules, datasets, raw audio, private handoff, or submission directories.
   A future broader allowlist requires separate review.
2. Audit the exact contents, including unpublished findings, consent, third-party rights,
   license and owner release approval. Automated scanning is limited defense in depth,
   not a substitute for human review. Do not put confidential identifiers or hashes
   in public-facing documents unless approved.
3. Create publication-manifests/<release-id>.json with schema 1, release_id,
   destination_repository, destination_id, destination_visibility and files (each
   containing path relative to public-release/ and SHA-256 of exact bytes).
   The example in this directory is not a release manifest. Compute actual hashes
   with sha256sum. Commit staged material and manifest through the coordinator's
   authorized maintenance process; do not bypass the single-writer rule.
4. Owner reviews the exact source commit and manifest hash, checks current destination
   main HEAD and visibility. The owner manually dispatches on canonical main using
   the exact values. A dry run (publish=false) validates without a destination token.
   It does not check remote destination identity or write anything there.
5. After successful dry run, owner dispatches publish=true with identical values if
   still approved. Owner ID and triggering actor are checked. A fine-grained PAT
   or equivalent supported credential with Contents read/write on ONLY the
   destination repository is required as private source Actions secret PUBLICATION_TOKEN.
   Do not share the token in chat, commit it, or expose it in workflow output.
   No source write permission is required. Initial destination must be private until
   separate owner disclosure audit and visibility authorization.
6. Publisher verifies destination identity, visibility and exact expected HEAD;
   builds an atomic Git tree/commit with only the listed files, uses non-force ref
   update and verifies destination bytes. Existing unrelated files are preserved.
   A repeated release with unchanged contents is a verified no-op if the expected
   HEAD matches. There is no deletion or rollback mechanism.
7. Download the private Actions receipt and archive it via the authorized research
   coordinator, recording source revision, manifest digest, destination commit,
   status and related milestone. Receipts expire after 30 days unless preserved.
   No direct write to private main from the workflow. Until receipt integration
   is verified, public-leg recordkeeping is pending. On failure, inspect destination
   before retrying: an API failure after a ref update can leave a completed transfer
   without a successful receipt.

## Synchronization

Application leg and private academic leg remain mandatory per SYNCHRONIZATION.md.
Each milestone must account for a public-leg disposition: withheld_pending_authorization,
approved_pending_publication, published_verified, or blocked (with reason).
Only explicitly approved release content moves through this publication mechanism.
Withholding findings is valid compliance; private sync does not trigger publication.
The coordinator retains ownership of handoff.md and CHANGELOG.md. Automatic receipt import and server-side protection remain pending. A dry run or private-to-private staging is not public release; record it separately and preserve withheld_pending_authorization until public disclosure is approved.

## Qualification and security boundaries

PR qualification runs standard-library unit tests with a read-only token and no
publication credential. Manual dispatch on main runs the tests again before validation.
No live writes until owner approval and a scoped credential are supplied. A private
synthetic end-to-end release and receipt archival are required before any public release.
Owner approval is bound to the exact manifest digest and source SHA by the manual dispatch,
not a mutable approval boolean in the manifest. This relies on trusted main workflow code,
owner account security, repository Actions permissions and destination credential scope.
GitHub repository administrators can change those controls. Restrict workflow edits and
secret access; do not run untrusted workflows with the publication secret.

## Policy-complete release authorization (required before any real release)

The current schema-1 transfer manifest validates exact bytes and destination; it does not encode every field required by PUBLICATION_POLICY.md sections 4 and 11. Preserve an additional private authorization record linked by release ID, exact source commit and manifest SHA-256. Use tools/publication/authorization-record-template.md; record owner approval of scope, license version, rights holders, contributor permissions, third-party obligations, data restrictions, destination, limitations, audit and evidence revisions. Do not add fields to schema 1 until a qualified migration. The owner must verify the authorization record and exact manifest before dispatch; the current workflow does not enforce the companion record automatically. Automated binding, audit and negative tests are required before real public release. No scientific or public release may bypass the policy gate simply because a technical dry run succeeds.
