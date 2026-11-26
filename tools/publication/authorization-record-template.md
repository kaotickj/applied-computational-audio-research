# Private release authorization record

Use schema 1 as illustrated in example-authorization.json. The example is intentionally invalid and grants no permission. Prepare the transfer manifest and staged files first; commit them to canonical main. Prepare this record at a separate later commit to avoid a self-referential Git hash. Keep it private at publication-authorizations/<release-id>.json. No secrets or protected data.

Required fields:

- schema, release_id, source_commit, manifest_sha256
- destination: repository, numeric id, visibility, expected_head, branch
- purpose: synthetic_test, private_staging or public_release; only synthetic_test to private destination with the fixed reserved harmless fixture is currently transferable
- approval: owner, owner_id, date (ISO YYYY-MM-DD), decision (approved), evidence_ref
- license: framework SRRL, version 1.0, scope (private_transfer_no_public_grant or expressly_authorized_release), terms_ref
- file_rights: one entry per manifest path and SHA-256, copyright_holders list, distribution_permission_ref, third_party_terms, data_restrictions
- evidence_revisions: nonempty documented list
- data_availability, limitations, outstanding_restrictions
- audit: each required review named in the example; status reviewed or not_applicable_documented with evidence_ref explaining the review or inapplicability. Rights/consent/ethics, attribution, disclosure, licensing and destination history must be reviewed.
- visibility_change_authorized: false (visibility change is separately authorized and performed outside the workflow)

Owner reviews evidence, exact manifest and exact record; manually dispatches canonical main using both commit SHAs, both SHA-256 digests and expected destination HEAD. The workflow verifies structural completeness, identity and binding, not the truth of the underlying evidence. No real release allowed until later qualification. Preserve receipt privately; never publish the authorization record.
