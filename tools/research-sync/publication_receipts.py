"""Coordinator-only schema-2 receipt archival; never triggers publication.

New ledger tables leave legacy jobs/manifests untouched. Artifact bytes are
verified against the owner-dispatched successful GitHub run before archival.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path
import research_sync as rs
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'publication'))
import publish as pub

FIELDS = {'schema','release_id','source_commit','authorization_commit',
          'authorization_sha256','purpose','owner_id','manifest_sha256',
          'destination_id','destination_visibility','expected_destination_commit',
          'files','run_id','run_attempt','status','destination_commit','changed_files'}

def require(ok, why):
    if not ok: raise rs.Reject(why)

def parse(raw):
    try:
        r = pub.strict_json(raw)
        require(isinstance(r, dict) and set(r) == FIELDS, 'receipt fields')
        require(type(r['schema']) is int and r['schema'] == 2, 'receipt schema')
        require(isinstance(r['release_id'], str) and pub.SLUG.fullmatch(r['release_id']), 'release id')
        for key in ('source_commit','authorization_commit','expected_destination_commit'):
            require(isinstance(r[key], str) and pub.HEX40.fullmatch(r[key]), 'receipt commit')
        for key in ('authorization_sha256','manifest_sha256'):
            require(isinstance(r[key], str) and pub.HEX64.fullmatch(r[key]), 'receipt digest')
        require(r['source_commit'] != r['authorization_commit'], 'separate authorization commit')
        require(type(r['destination_id']) is int and r['destination_id'] == pub.DEST_ID
                and r['owner_id'] == pub.OWNER_ID, 'receipt identity')
        require(r['purpose'] == 'synthetic_test' and r['destination_visibility'] == 'private',
                'only private synthetic qualification receipts supported')
        require(r['files'] == [{'path':pub.SYNTHETIC_PATH,'sha256':pub.sha256(pub.SYNTHETIC_TEXT.encode())}],
                'fixed synthetic file required')
        for key in ('run_id','run_attempt'):
            require(isinstance(r[key], str) and re.fullmatch('[1-9][0-9]{0,19}',r[key]), 'run identity')
        require(type(r['changed_files']) is int, 'change count')
        if r['status'] == 'validated_dry_run':
            require(r['destination_commit'] is None and r['changed_files'] == 0, 'dry run cannot transfer')
        else:
            require(r['status'] == 'synthetic_transfer_verified', 'unsupported receipt status')
            require(isinstance(r['destination_commit'], str) and pub.HEX40.fullmatch(r['destination_commit'])
                    and r['changed_files'] in (0,1), 'synthetic destination commit')
        return r
    except (pub.Rejected, TypeError, KeyError, ValueError) as exc:
        raise rs.Reject('invalid publication receipt') from exc

def api(route):
    return json.loads(rs.command(['gh','api',route]))

def verify(s, raw, r):
    s.identity()
    s.git('fetch','origin','refs/heads/main:refs/remotes/origin/main')
    source, auth = r['source_commit'], r['authorization_commit']
    s.git('merge-base','--is-ancestor',source,auth)
    s.git('merge-base','--is-ancestor',auth,'origin/main')
    def read(rev, path):
        entry = s.git('ls-tree',rev,'--',path).split('\t')
        require(len(entry)==2 and entry[1]==path and entry[0].startswith('100644 blob '), 'unsafe source entry')
        return rs.command(['git','-C',str(s.repo),'show',rev+':'+path])
    try:
        m, files = pub.validate_manifest(read(source,'publication-manifests/'+r['release_id']+'.json'),
            r['manifest_sha256'],r['release_id'],lambda p: read(source,p))
        a = pub.validate_authorization(read(auth,'publication-authorizations/'+r['release_id']+'.json'),
            r['authorization_sha256'],source,r['manifest_sha256'],m,r['expected_destination_commit'])
    except pub.Rejected as exc: raise rs.Reject('receipt authorization mismatch') from exc
    require(m['files']==r['files'] and a['purpose']==r['purpose'], 'receipt manifest mismatch')
    prefix='repos/'+pub.SOURCE
    run=api(prefix+'/actions/runs/'+r['run_id']+'/attempts/'+r['run_attempt'])
    require(run.get('event')=='workflow_dispatch' and run.get('conclusion')=='success'
            and run.get('head_branch')=='main' and run.get('path')=='.github/workflows/publish.yml'
            and run.get('actor',{}).get('id')==int(pub.OWNER_ID)
            and run.get('triggering_actor',{}).get('id')==int(pub.OWNER_ID), 'untrusted publication run')
    require(pub.HEX40.fullmatch(run.get('head_sha','')), 'run head')
    s.git('merge-base','--is-ancestor',auth,run['head_sha'])
    s.git('merge-base','--is-ancestor',run['head_sha'],'origin/main')
    artifacts=api(prefix+'/actions/runs/'+r['run_id']+'/artifacts?per_page=100')
    require(artifacts.get('total_count',101)<=100, 'artifact pagination required')
    name='publication-receipt-'+r['run_id']+'-'+r['run_attempt']
    found=[x for x in artifacts.get('artifacts',[]) if x.get('name')==name and not x.get('expired')]
    require(len(found)==1 and 0<found[0].get('size_in_bytes',0)<=1048576, 'receipt artifact unavailable')
    archive=rs.command(['gh','api',prefix+'/actions/artifacts/'+str(found[0]['id'])+'/zip'])
    require(len(archive)<=1048576, 'artifact too large')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        require(z.namelist()==['publication-receipt.json'] and z.infolist()[0].file_size<=262144, 'artifact contents')
        require(z.read('publication-receipt.json')==raw, 'receipt differs from run artifact')
    dest=api('repos/'+pub.DEST)
    require(dest.get('id')==pub.DEST_ID and dest.get('private') is True
            and dest.get('default_branch')=='main', 'destination privacy/identity')
    if r['status']=='synthetic_transfer_verified':
        commit=r['destination_commit']
        comp=api('repos/'+pub.DEST+'/compare/'+commit+'...main')
        require(comp.get('status') in ('ahead','identical'), 'destination commit not on main')
        tree=api('repos/'+pub.DEST+'/git/trees/'+commit+'?recursive=1')
        require(tree.get('truncated') is False, 'destination tree incomplete')
        entries={x['path']:x for x in tree['tree']}
        x=entries.get(pub.SYNTHETIC_PATH,{})
        require(x.get('mode')=='100644' and x.get('sha')==pub.blob_sha(pub.SYNTHETIC_TEXT), 'destination bytes mismatch')
    return {'run_id':r['run_id'],'run_attempt':r['run_attempt'],'run_head':run['head_sha'],
            'artifact_id':found[0]['id'],'verified_at':rs.now()}

def ingest(s, path, verifier=verify):
    raw=rs.read_regular(path,262144);r=parse(raw);digest=rs.sha(raw)
    s.db.execute('CREATE TABLE IF NOT EXISTS publication_receipts (digest TEXT PRIMARY KEY, release_id TEXT NOT NULL, run_id TEXT NOT NULL, run_attempt TEXT NOT NULL, status TEXT NOT NULL, receipt TEXT NOT NULL, verification TEXT NOT NULL, UNIQUE(run_id,run_attempt))')
    s.db.commit()
    old=s.db.execute('SELECT digest,verification FROM publication_receipts WHERE run_id=? AND run_attempt=?',(r['run_id'],r['run_attempt'])).fetchone()
    archive=rs.checked_path(s.root,'publication-receipts/'+digest+'.json')
    if old:
        require(old[0]==digest, 'conflicting immutable run receipt')
        # A previously verified database record permits restoring a lost archive.
        if archive.exists(): require(rs.read_regular(archive)==raw,'archive altered')
        else: rs.atomic(archive,raw)
        return {'sha256':digest,'duplicate':True,'publication_disposition':'withheld_pending_authorization'}
    evidence=verifier(s,raw,r)
    if archive.exists(): require(rs.read_regular(archive)==raw,'archive conflict')
    else: rs.atomic(archive,raw)
    # Crash after archive is recoverable by re-verifying and inserting on retry.
    s.db.execute('INSERT INTO publication_receipts VALUES(?,?,?,?,?,?,?)',
        (digest,r['release_id'],r['run_id'],r['run_attempt'],r['status'],raw.decode(),rs.canonical(evidence).decode()))
    s.db.commit()
    return {'sha256':digest,'duplicate':False,'publication_disposition':'withheld_pending_authorization'}

def accounting(s):
    return [{'key':row['key'],'academic_leg':row['state'],
             'application_leg':row['application_update'],
             'publication_disposition':'withheld_pending_authorization',
             'publication_reason':'No authorized public release; synthetic receipts are separate.'}
            for row in s.report()]
