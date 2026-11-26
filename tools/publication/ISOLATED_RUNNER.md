> Superseded 2026-11-26: separate publication infrastructure is suspended. Historical design only; do not execute or install credentials.

# Isolated owner publication host

Decision (2026-11-26): use a dedicated owner-administered host, not a private-repository Actions environment or this shared desktop. GitHub documents that required reviewers for environment secrets are unavailable for private repositories on Free, Pro and Team. The account plan was not exposed by the API; zero environments were configured. Workers share the desktop Unix identity and may have sudo outside the Codex session. File modes on that desktop cannot prove isolation.

This is an installation design and qualification procedure, not a deployed credential environment. Do not install a token until the negative tests below pass on the actual host. No token is required for any negative test.

## Host boundary

Use a separate machine/VM managed exclusively by the owner. Research workers must have no login, sudo, hypervisor, backup, filesystem, process-debug, container, CI runner or secret-store administrative access to that host. Full-disk encryption and owner-controlled backups protect the token at rest. Create a dedicated `research-publisher` system account with no interactive login. Its trusted software copy, exact Git commit and configuration must be root-owned and immutable to workers. Do not mount worker checkouts, run untrusted scripts, or register this machine as a general GitHub Actions runner.

A root-owned systemd oneshot service can run the reviewed publisher under `research-publisher`, using `LoadCredential=publication-token:/etc/research-publisher/token` and `StateDirectory=research-publisher`. Keep `/etc/research-publisher` mode 0700, `token` mode 0600, owner root. `LoadCredential` supplies a private per-service file; the service reads it only during an authorized run. Never place the token in an environment variable, command argument or journal. A daemon must not accept network requests or arbitrary jobs. Owner dispatch is a local root-administered action after reviewing exact source, manifest, later approved authorization record, destination HEAD and hashes. A reviewed local adapter is needed because `publish.py` currently validates GitHub's signed workflow event context; do not forge that context.

## Required negative qualification before token installation

1. From each actual worker identity, verify login, sudo, `su`, container/hypervisor management, backup access, `/etc/research-publisher`, trusted code, service credentials, systemd start/override, and the owner dispatch queue are all denied. Record only identities and pass/fail, never secret bytes.
2. Verify the owner can inspect the trusted code hash and service unit and that only root can modify them. Verify there is no workflow, web endpoint or shared filesystem route to start publication. Run the adapter with a dummy credential against a mock destination and prove wrong owner, changed manifest/hash, wrong destination/HEAD, existing nonidentical fixture and unapproved audit all stop before any write.
3. Inspect the service's filesystem/network restrictions, logs and crash paths. Prove token text is absent from journal, process arguments, environment, crash dumps, Git history and archived receipts. Record checks without revealing the token. A fake token is sufficient for these tests.
4. Recheck actual source/destination identity and private visibility. Only then install a destination-only token. Verify its GitHub permissions in the owner settings UI and expiry; API response with the token cannot prove its repository selection or grant set.

## Exact owner installation after qualification

On the isolated host as the owner, use an interactive root shell (no token in command history): create `/etc/research-publisher` with mode 0700, open a root-owned editor on `/etc/research-publisher/token` with shell history disabled and terminal recording off, paste the token directly, save with mode 0600, and clear the clipboard. Do not transmit it to Codex or put it in GitHub Actions. Then use a non-secret permission probe from the isolated service to confirm access only to repository 1472956382; inspect the grant scope in GitHub settings. Rotate and revoke at expiry or if the host boundary fails. The exact service installation/adapter must be reviewed and qualified before these steps are performed.

The existing synthetic package at source 2cce78cddaeb1b8451009502501ed449fe27d621 and pending authorization at 215a168d0d71e8ad77f315aab114e25ae03c2b96 are not yet a valid live dispatch. Owner approval of the documents is recorded in chat, while the audit fields remain pending. A later approved authorization commit and exact hash are required. Formal GitHub dry run remains available only after the record is valid; local execution and its receipt provenance require a separate adapter and importer qualification. Real publication remains disabled.
