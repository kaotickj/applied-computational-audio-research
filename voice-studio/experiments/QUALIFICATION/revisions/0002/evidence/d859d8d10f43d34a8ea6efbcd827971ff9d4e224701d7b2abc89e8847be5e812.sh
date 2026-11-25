nice -n 10 .venv-linux-build/bin/python - <<'PY'
import os
from pathlib import Path
import tempfile
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
with tempfile.TemporaryDirectory(prefix='pvs-install-test-home-') as home:
    for name in ('HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','XDG_CACHE_HOME','PLAGUED_AI_HOME','HF_HOME','PLAGUES_VOICE_STUDIO_030_HOME','PLAGUES_VOICE_STUDIO_HOME'):
        os.environ[name] = str(Path(home) / name.lower())
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '2'
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    os.environ['QT_QPA_PLATFORM']='offscreen'
    import pytest
    raise SystemExit(pytest.main(['tests/test_optional_engines.py','tests/test_native_vulkan_acceptance.py','tests/test_time_preparation.py','tests/test_engine_model_cache.py','-q']))
PY
