import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
import publish

class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
        self.script=Path(__file__).with_name('preflight.py').resolve()
        self.git('init','-b','main');self.git('config','user.name','Offline Test');self.git('config','user.email','test@example.invalid')
        (self.p/'public-release/methodology').mkdir(parents=True);(self.p/'publication-manifests').mkdir()
        (self.p/'public-release'/publish.SYNTHETIC_PATH).write_text(publish.SYNTHETIC_TEXT)
        self.m={'schema':1,'release_id':'test','destination_repository':publish.DEST,'destination_id':publish.DEST_ID,'destination_visibility':'private','files':[{'path':publish.SYNTHETIC_PATH,'sha256':publish.sha256(publish.SYNTHETIC_TEXT.encode())}]}
        raw=json.dumps(self.m).encode();(self.p/'publication-manifests/test.json').write_bytes(raw);self.md=publish.sha256(raw)
        self.git('add','.');self.git('commit','-m','source');self.source=self.git('rev-parse','HEAD')
        a=json.loads(Path(__file__).with_name('example-authorization.json').read_text());a.update(release_id='test',source_commit=self.source,manifest_sha256=self.md)
        a['destination']['expected_head']='e'*40
        (self.p/'publication-authorizations').mkdir();raw=json.dumps(a).encode();(self.p/'publication-authorizations/test.json').write_bytes(raw);self.ad=publish.sha256(raw)
        self.git('add','.');self.git('commit','-m','pending record');self.auth=self.git('rev-parse','HEAD')
    def git(self,*args):return subprocess.check_output(['git',*args],cwd=self.p,stderr=subprocess.DEVNULL,text=True).strip()
    def run_preflight(self,manifest=None,auth=None):
        return subprocess.run(['python3',str(self.script),'--source',self.source,'--release','test','--manifest-sha256',manifest or self.md,'--authorization-commit',auth or self.auth,'--authorization-sha256',self.ad,'--expected-destination','e'*40,'--report',str(self.p/'report.json')],cwd=self.p,env={'PATH':os.environ['PATH'],'HOME':str(self.p)},capture_output=True)
    def test_pending_owner_approval_is_reported_honestly(self):
        r=self.run_preflight();self.assertEqual(r.returncode,0,r.stderr)
        report=json.loads((self.p/'report.json').read_text());self.assertEqual(report['content_validation'],'passed');self.assertIn('owner approval record missing',report['authorization']);self.assertNotIn('schema',report);self.assertFalse(report['remote_writes'])
    def test_changed_manifest_rejected(self):
        self.assertNotEqual(self.run_preflight(manifest='0'*64).returncode,0);self.assertFalse((self.p/'report.json').exists())
    def test_same_source_authorization_rejected(self):
        self.assertNotEqual(self.run_preflight(auth=self.source).returncode,0);self.assertFalse((self.p/'report.json').exists())
    def test_workflow_has_no_publication_credential(self):
        text=(Path(__file__).resolve().parents[2]/'.github/workflows/publish.yml').read_text()
        self.assertNotIn('secrets.PUBLICATION_TOKEN',text);self.assertIn('Live transfer blocked:',text);self.assertIn('exit 1',text)
if __name__=='__main__':unittest.main()
