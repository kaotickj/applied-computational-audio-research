> Superseded 2026-11-26: separate publication infrastructure is suspended. Historical design only; do not execute or install credentials.

# Owner-only credential boundary — qualification blocked

The Debian coordinator runs as the same Unix user as desktop workers. A mode-0600 file, user keyring, environment variable, user systemd credential or repository secret is **not isolation from that user**. Do not install a publication credential there. Inspection on 2026-11-26 found no repository Actions secrets or environments. No token value was requested or read.

The source workflow now contains no publication secret reference and refuses live dispatch. PR tests and dry runs have read-only source permissions. This is a fail-closed safety change, not a claim of a deployed isolated publisher. Repository administrators can change workflows; workflow conditions alone are not a credential boundary. Never add a repository-wide PUBLICATION_TOKEN.

## Required owner-only setup

Use an owner-administered execution host or OS security principal that research workers cannot access, impersonate, debug or administer (including via sudo). If workers have unrestricted sudo on the desktop, a separate Unix account on that desktop is insufficient. Use a separate owner-controlled host. Keep reviewed publisher code and configuration owner-writable only, independent of any worker checkout; pin and verify its exact reviewed commit and hashes. Do not execute submission code or automatically update it from main.

On GitHub's token settings page, the owner creates a fine-grained credential with resource owner kaotickj, **only** repository applied-computational-audio (1472956382), Contents read/write and required Metadata read; all other permissions unset, with a short expiration. Source read access must be separate and must not inherit destination write capability. The owner verifies the selected repository and permissions in the settings UI: GitHub's token value alone cannot prove this scope. Never send the credential in chat or store it in either repository, a worker-readable file, a repository-wide Actions secret, logs or CLI arguments.

The owner stores it only in that isolated environment's secret store. Before enabling execution, qualify denial from an actual worker identity, pinned-code integrity, secret redaction, no untrusted workflow access, owner-only dispatch, destination identity/privacy/HEAD checks, and failure/retry handling. Preserve non-secret access-test receipts. No service, access grant, token or live transfer has been provisioned by this change.

The existing publish.py entrypoint trusts GitHub-generated workflow identity; do not spoof those environment variables for local live execution. An isolated GitHub environment requires independently verified plan-supported reviewer/branch protections and worker inability to alter them; otherwise an owner-mediated runner needs a separately reviewed authenticated dispatch adapter. Both remain blocked. Do not weaken the gate to make a test pass.

## Exact-content preparation

The credential-free preflight helper validates exact committed fixture/manifest and pending authorization binding without claiming a successful owner-dispatched dry run. It emits a preflight report, never a schema-2 receipt. The owner must separately approve the reviewed record and dispatch the formal dry run. After isolation is qualified and the live workflow is separately reviewed, the owner may approve/dispatch the private synthetic transfer. Real publication and visibility changes remain disabled.


## Deployment choice

See ISOLATED_RUNNER.md for the owner-controlled separate-host decision and exact negative qualification/installation steps. The current desktop and GitHub environment configuration are not qualified; no credential value was inspected or installed.
