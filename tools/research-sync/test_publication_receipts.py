import copy
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import publication_receipts as pr
import research_sync as rs

class ReceiptFixture:
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.db=sqlite3.connect(self.root/'state.sqlite3');self.addCleanup(self.db.close)
        self.s=SimpleNamespace(root=self.root,db=self.db,repo=self.root,report=lambda:[{'key':'legacy','state':'verified','application_update':{'status':'pending','reason':'existing blocker'}}])
        self.r={'schema':2,'release_id':'qualification','source_commit':'a'*40,'authorization_commit':'b'*40,
                'authorization_sha256':'c'*64,'purpose':'synthetic_test','owner_id':pr.pub.OWNER_ID,
                'manifest_sha256':'d'*64,'destination_id':pr.pub.DEST_ID,'destination_visibility':'private',
                'expected_destination_commit':'e'*40,'files':[{'path':pr.pub.SYNTHETIC_PATH,'sha256':pr.pub.sha256(pr.pub.SYNTHETIC_TEXT.encode())}],
                'run_id':'123','run_attempt':'1','status':'validated_dry_run','destination_commit':None,'changed_files':0}
        self.path=self.root/'receipt.json';self.save();self.verifier=Mock(return_value={'verified_at':'test'})
    def save(self): self.path.write_text(json.dumps(self.r))
    def ingest(self): return pr.ingest(self.s,self.path,self.verifier)
class ReceiptTests(ReceiptFixture, unittest.TestCase):
    def test_legacy_accounting_does_not_migrate_jobs(self):
        r=pr.accounting(self.s)[0];self.assertEqual(r['academic_leg'],'verified');self.assertEqual(r['application_leg']['status'],'pending');self.assertEqual(r['publication_disposition'],'withheld_pending_authorization')
        self.assertEqual(self.db.execute('select count(*) from sqlite_master').fetchone()[0],0)
    def test_archive_exact_bytes_and_deduplicate(self):
        r=self.ingest();self.assertEqual((self.root/'publication-receipts'/(r['sha256']+'.json')).read_bytes(),self.path.read_bytes())
        self.assertTrue(self.ingest()['duplicate']);self.verifier.assert_called_once()
    def test_lost_archive_recovery(self):
        r=self.ingest();(self.root/'publication-receipts'/(r['sha256']+'.json')).unlink();self.assertTrue(self.ingest()['duplicate'])
        self.assertTrue((self.root/'publication-receipts'/(r['sha256']+'.json')).exists())
    def test_archive_before_database_recovery(self):
        raw=self.path.read_bytes();rs.atomic(self.root/'publication-receipts'/(rs.sha(raw)+'.json'),raw)
        self.assertFalse(self.ingest()['duplicate']);self.verifier.assert_called_once()
    def test_altered_archive_rejected(self):
        r=self.ingest();(self.root/'publication-receipts'/(r['sha256']+'.json')).write_text('altered')
        with self.assertRaises(rs.Reject):self.ingest()
    def test_conflicting_run_rejected(self):
        self.ingest();self.r['authorization_commit']='f'*40;self.save()
        with self.assertRaises(rs.Reject):self.ingest()
    def test_verification_failure_no_receipt(self):
        self.verifier.side_effect=rs.Reject('authorization mismatch')
        with self.assertRaises(rs.Reject):self.ingest()
        self.assertFalse((self.root/'publication-receipts').exists());self.assertEqual(self.db.execute('select count(*) from publication_receipts').fetchone()[0],0)
    def test_archive_failure_retry(self):
        with patch.object(rs,'atomic',side_effect=OSError('disk full')):
            with self.assertRaises(OSError):self.ingest()
        self.assertEqual(self.db.execute('select count(*) from publication_receipts').fetchone()[0],0)
        self.assertFalse(self.ingest()['duplicate'])
    def test_synthetic_never_publication(self):
        self.r.update(status='synthetic_transfer_verified',destination_commit='f'*40,changed_files=1);self.save()
        self.assertEqual(self.ingest()['publication_disposition'],'withheld_pending_authorization')
    def test_negative_receipt_matrix(self):
        for key,value in [('schema',True),('destination_id',1),('owner_id','1'),('purpose','public_release'),
                          ('destination_visibility','public'),('status','published_verified'),('files',[]),
                          ('source_commit','bad'),('authorization_commit','a'*40),('manifest_sha256','bad'),
                          ('run_id','../1'),('run_attempt',1),('destination_commit','f'*40),('changed_files',True)]:
            with self.subTest(key=key):
                r=copy.deepcopy(self.r);r[key]=value
                with self.assertRaises(rs.Reject):pr.parse(json.dumps(r).encode())
    def test_duplicate_json_fields(self):
        with self.assertRaises(rs.Reject):pr.parse(b'{"schema":2,"schema":2}')
    def test_symlink_not_followed(self):
        target=self.root/'link.json';target.symlink_to(self.path)
        with self.assertRaises(rs.Reject):pr.ingest(self.s,target,self.verifier)

class ProvenanceTests(ReceiptFixture, unittest.TestCase):
    def verify_fixture(self, bad=None):
        p=pr.pub;m={'schema':1,'release_id':self.r['release_id'],'destination_repository':p.DEST,
                   'destination_id':p.DEST_ID,'destination_visibility':'private','files':self.r['files']}
        mr=json.dumps(m).encode();self.r['manifest_sha256']=p.sha256(mr)
        a={'schema':1,'release_id':m['release_id'],'source_commit':self.r['source_commit'],'manifest_sha256':self.r['manifest_sha256'],
           'destination':{'repository':p.DEST,'id':p.DEST_ID,'visibility':'private','expected_head':'e'*40,'branch':'main'},
           'purpose':'synthetic_test','approval':{'owner':p.OWNER,'owner_id':p.OWNER_ID,'date':'2026-01-01','decision':'approved','evidence_ref':'Synthetic offline test only'},
           'license':{'framework':'SRRL','version':'1.0','scope':'private_transfer_no_public_grant','terms_ref':'Synthetic offline terms'},
           'file_rights':[dict(m['files'][0],copyright_holders=['Test author'],distribution_permission_ref='Synthetic fixture permission',third_party_terms='No third party content',data_restrictions='No research data')],
           'evidence_revisions':['Synthetic fixture'], 'data_availability':'No real data','limitations':'Offline software test','outstanding_restrictions':'No real authorization',
           'audit':{k:{'status':'reviewed','evidence_ref':'Synthetic offline audit'} for k in p.AUDIT_FIELDS},'visibility_change_authorized':False}
        if bad=='authorization':a['approval']['decision']='pending'
        ar=json.dumps(a).encode();self.r['authorization_sha256']=p.sha256(ar);raw=json.dumps(self.r).encode()
        def git(*args):
            if args[0]=='ls-tree':return '100644 blob '+'0'*40+'\t'+args[-1]
            return ''
        self.s.git=Mock(side_effect=git);self.s.identity=Mock()
        run={'event':'workflow_dispatch','conclusion':'success','head_branch':'main','path':'.github/workflows/publish.yml','actor':{'id':int(p.OWNER_ID)},'triggering_actor':{'id':int(p.OWNER_ID)},'head_sha':'f'*40}
        if bad=='actor':run['actor']={'id':1}
        if bad=='workflow':run['path']='.github/workflows/evil.yml'
        if bad=='failed':run['conclusion']='failure'
        archive=io.BytesIO()
        with zipfile.ZipFile(archive,'w') as z:z.writestr('publication-receipt.json',b'{}' if bad=='artifact' else raw)
        def command(args,cwd=None):
            if args[0]=='gh':return archive.getvalue()
            name=args[-1]
            if 'publication-manifests/' in name:return mr
            if 'publication-authorizations/' in name:return ar
            return p.SYNTHETIC_TEXT.encode()
        def api(route):
            if '/attempts/' in route:return run
            if '/artifacts?' in route:return {'total_count':1,'artifacts':[{'id':42,'name':'publication-receipt-123-1','expired':bad=='expired','size_in_bytes':3000}]}
            return {'id':p.DEST_ID,'private':bad!='public_destination','default_branch':'main'}
        with patch.object(rs,'command',side_effect=command),patch.object(pr,'api',side_effect=api):
            return pr.verify(self.s,raw,self.r)
    def test_valid_provenance(self):self.assertEqual(self.verify_fixture()['artifact_id'],42)
    def test_invalid_provenance(self):
        for bad in ('authorization','actor','workflow','failed','artifact','expired','public_destination'):
            with self.subTest(bad=bad),self.assertRaises(rs.Reject):self.verify_fixture(bad)
if __name__=='__main__':unittest.main()
