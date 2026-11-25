# Distributed Research Sync

## Architecture

Multiple independent research producers.
One authoritative integration coordinator.

The academic repository remains private:
kaotickj/applied-computational-audio-research
Repository ID: 1472274998.

## Mandatory submission protocol

Remote agents must not directly modify main.
Each submission uses a new branch:

    research-submit/<32 lowercase hexadecimal characters>

Create exactly one submission commit with a parent
that belongs to the history of main.

The commit may only add regular, non-executable files
beneath:

    submissions/<same identifier>/

This directory contains manifest.json and precisely
the evidence files identified by that manifest.

Use the existing Research Sync schema, including
source repository identity, verified source revision,
provenance, SHA-256 hashes, scientific status,
privacy classification and application-leg status.

Never invent a source revision.

Never upload credentials, restricted material,
protected blind predictions, unapproved labels,
bulk audio, model weights or generated caches.

Do not modify, force-push or reuse submission branches.
Corrections require a new submission and, where
applicable, a new immutable experiment revision.

## Integration

The local coordinator fetches and validates submission
objects without checking out or merging their branches.

Validated packages enter the existing SQLite queue.
The existing transactional engine serializes integration.

Commands:

    research-sync poll
    research-sync run --remote
    research-sync remote-status

The original run command retains its local-only behavior.
Remote polling makes lightweight network requests.

A submission is not complete until its queue job has
a verified academic commit and receipt.

Application synchronization remains a separate
mandatory completion criterion.

## Shared files

The coordinator owns integration-time changes to
handoff.md and the generated research index.

Agents submit milestone summaries inside their
evidence packages rather than editing shared files.

Authorized maintenance of the coordinator itself
requires the process lock, a clean checkout,
repository identity verification and a non-force push.

## Enforcement and limitations

The single-writer rule is currently an operational
policy, not a GitHub server-side permission guarantee.

Owner-level credentials can bypass the policy.
Never bypass it for routine research submissions.

The coordinator accepts at most 20 new branches per
poll and blocks if more than 1000 matching branches exist.
A future retention policy is required before that limit.

Producers must be trusted collaborators. Validation
after upload cannot prevent disclosure that has already
occurred in a submission branch.

No paid API, AI inference, GPU or new runtime dependency
is required. Submission scripts are never executed.

## Qualification

2026-11-25:
31 original tests and 12 distributed tests passed.
See supplementary-material/distributed-research-sync-20261125.

Live integration and production activation remain
pending until their own verification receipts exist.


## Deployment record

2026-11-25: Installed qualified coordinator and
verified live remote integration. Automatic remote
polling configured. The existing user timer remains
enabled and active.

See supplementary-material/distributed-research-sync-20261125/
deployment-receipt.json.
