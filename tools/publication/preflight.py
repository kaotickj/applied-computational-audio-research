"""Credential-free exact-content preflight; not owner dispatch or authorization."""
import argparse
import json
import subprocess
from pathlib import Path
import publish as p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True);ap.add_argument('--release',required=True)
    ap.add_argument('--manifest-sha256',required=True)
    ap.add_argument('--authorization-commit',required=True);ap.add_argument('--authorization-sha256',required=True)
    ap.add_argument('--expected-destination',required=True);ap.add_argument('--report',required=True)
    a=ap.parse_args()
    p.require(p.HEX40.fullmatch(a.source) and p.HEX40.fullmatch(a.authorization_commit)
              and p.HEX40.fullmatch(a.expected_destination),'exact commits required')
    p.require(a.source!=a.authorization_commit,'separate authorization commit')
    p.check_ancestor(a.source,a.authorization_commit,'source ancestry')
    p.check_ancestor(a.authorization_commit,'HEAD','authorization ancestry')
    p.require(p.SLUG.fullmatch(a.release),'release id')
    m,files=p.validate_manifest(p.object_bytes(a.source,'publication-manifests/'+a.release+'.json'),
        a.manifest_sha256,a.release,lambda path:p.object_bytes(a.source,path))
    p.require(files=={p.SYNTHETIC_PATH:p.SYNTHETIC_TEXT} and m['destination_visibility']=='private','fixed private synthetic fixture only')
    raw=p.object_bytes(a.authorization_commit,'publication-authorizations/'+a.release+'.json')
    p.require(p.sha256(raw)==a.authorization_sha256,'authorization hash')
    record=p.strict_json(raw)
    p.require(record.get('source_commit')==a.source and record.get('manifest_sha256')==a.manifest_sha256
              and record.get('destination')=={'repository':p.DEST,'id':p.DEST_ID,'visibility':'private','branch':'main','expected_head':a.expected_destination},'pending record binding')
    # Never synthesize a GitHub event or owner identity. The merged owner gate is
    # called as-is and pending approval is reported as a blocker.
    try:
        p.validate_authorization(raw,a.authorization_sha256,a.source,a.manifest_sha256,m,a.expected_destination)
        auth='structurally_valid_owner_dispatch_still_required'
    except p.Rejected as exc:
        auth='blocked: '+str(exc)
    report={'report_type':'credential_free_preflight_not_publication_receipt','release_id':a.release,
            'source_commit':a.source,'manifest_sha256':a.manifest_sha256,
            'authorization_commit':a.authorization_commit,'authorization_sha256':a.authorization_sha256,
            'expected_destination_commit':a.expected_destination,'files':m['files'],
            'content_validation':'passed','authorization':auth,'remote_writes':False,
            'publication_disposition':'withheld_pending_authorization'}
    Path(a.report).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
