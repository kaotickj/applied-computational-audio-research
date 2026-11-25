"""Run software regressions without unavailable sandbox multimedia devices."""
import os
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT/'development-candidate')
class SelectPure:
    def pytest_collection_modifyitems(self, config, items):
        skipped=[i for i in items if {'dialog','station'} & set(i.fixturenames)]
        items[:]=[i for i in items if i not in skipped]
        if skipped:config.hook.pytest_deselected(items=skipped)

raise SystemExit(pytest.main(['-q','--junitxml='+str(ROOT/'software-tests.xml'),
 'tests/test_alignment_contract.py','tests/test_review_assisted.py',
 'tests/test_review_quality_fixes.py','tests/test_review_timing.py',
 'tests/test_publication_gate.py','tests/test_native_timing_review.py'],plugins=[SelectPure()]))
