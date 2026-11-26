import unittest
from unittest.mock import Mock
import research_sync as rs

class AccountingTests(unittest.TestCase):
 def test_reports_legacy_legs_without_modification(self):
  s=object.__new__(rs.Sync)
  s.report=Mock(return_value=[{'key':'old','state':'verified','application_update':{'status':'pending','reason':'existing'}}, {'key':'quarantined','state':'quarantined','application_update':{'status':'not-required','reason':'fixture'}}])
  result=s.accounting()
  self.assertEqual([x['academic_leg'] for x in result],['verified','quarantined'])
  self.assertEqual(result[0]['application_leg']['reason'],'existing')
  self.assertNotIn('publication_disposition',result[0])
if __name__=='__main__':unittest.main()
