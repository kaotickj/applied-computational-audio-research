nice -n 10 .venv-linux-build/bin/python - <<'PY'
import os
from pathlib import Path
import tempfile, sys, json
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
with tempfile.TemporaryDirectory(prefix='pvs-install-lifecycle-') as home:
    root = Path(home)
    for name in ('HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','XDG_CACHE_HOME','PLAGUED_AI_HOME','HF_HOME','PLAGUES_VOICE_STUDIO_030_HOME','PLAGUES_VOICE_STUDIO_HOME'):
        os.environ[name] = str(root/name.lower())
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name]='2'
    os.environ['QT_QPA_PLATFORM']='offscreen'
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    sys.path.insert(0, str(Path.cwd()/'tests'))
    import pytest
    from PyQt6.QtCore import QCoreApplication, QEvent, QThreadPool
    from PyQt6.QtWidgets import QApplication
    from test_narration_profile_ui import windows
    from chatterbox_studio import __version__
    from chatterbox_studio.ui_theme import CSS
    QThreadPool.globalInstance().setMaxThreadCount(2)
    qt=QApplication.instance() or QApplication([])
    qt.setStyle('Fusion')
    qt.setStyleSheet(CSS)
    patch=pytest.MonkeyPatch()
    fixture=windows.__wrapped__(patch, root)
    factory=next(fixture)
    window=factory()
    qt=QApplication.instance()
    references={key:root/(key+'.wav') for key in ('a','b')}
    for path in references.values(): path.touch()
    patch.setattr(type(window.voices),'list_voices',lambda self:[{'id':key,'name':'Fixture '+key,'duration':0.0} for key in references])
    patch.setattr(type(window.voices),'resolve',lambda self,key:str(references[key]) if key in references else '')
    window._refresh_voices()
    window.editor.setPlainText('Meet at 9:05am.')
    window.cfg.slider.setValue(42)
    window.resize(940,650)
    window.show()
    qt.processEvents()
    assert window.isVisible()
    window.voice.setCurrentIndex(window.voice.findData('a'))
    assert window._snapshot().voice_path==str(references['a'])
    window.voice.setCurrentIndex(window.voice.findData('b'))
    job=window._snapshot()
    assert job.voice_id=='b' and job.voice_path==str(references['b'])
    assert job.text=='Meet at 9:05am.' and job.render_text=='Meet at nine oh five a.m.'
    lab=window.engine_lab
    lab.refresh_voices()
    window.tabs.setCurrentWidget(lab)
    qt.processEvents()
    assert lab.isVisible()
    lab.engine.setCurrentIndex(lab.engine.findData('index25'))
    lab.speed.setValue(1.25)
    lab.emotion.setCurrentIndex(lab.emotion.findData('happy'))
    lab.backend.setCurrentIndex(lab.backend.findData('native_vulkan'))
    assert not lab.generate.isEnabled() and not lab.speed.isEnabled()
    lab.backend.setCurrentIndex(lab.backend.findData('python'))
    assert lab.speed.value()==1.25 and lab.emotion.currentData()=='happy'
    lab.engine.setCurrentIndex(lab.engine.findData('qwen3'))
    lab.backend.setCurrentIndex(lab.backend.findData('native_vulkan'))
    assert lab.device.currentData()=='vulkan' and not lab.device.isEnabled()
    for key,field in lab.native_fields.items():
        field.setText('0'*64 if key=='native_sha256' else str(root/('private-'+key)))
    lab.save_runtimes()
    assert window.thread is None and lab.thread is None and not window.model_manager.is_busy
    window.close()
    qt.processEvents()
    reopened=factory()
    reopened.resize(1330,880)
    reopened.show()
    qt.processEvents()
    assert reopened.isVisible() and reopened.cfg.value()==0.42
    assert reopened.voice.currentData()=='b'
    reopened.tabs.setCurrentWidget(reopened.engine_lab)
    qt.processEvents()
    assert reopened.engine_lab.isVisible()
    assert reopened.engine_lab.backend.currentData()=='native_vulkan'
    assert reopened.engine_lab.native_fields['native_executable'].text()==str(root/'private-native_executable')
    assert reopened.thread is None and reopened.engine_lab.thread is None
    reopened.close()
    try: next(fixture)
    except StopIteration: pass
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    qt.processEvents()
    assert 'torch' not in sys.modules
    patch.undo()
    print(json.dumps({'status':'passed','version':__version__,'main_windows_shown_closed':2,'engine_lab_shown':2,'settings_reference_backend_roundtrip':True,'real_audio_or_model_loads':False,'cpu_affinity':sorted(os.sched_getaffinity(0))}))
PY
