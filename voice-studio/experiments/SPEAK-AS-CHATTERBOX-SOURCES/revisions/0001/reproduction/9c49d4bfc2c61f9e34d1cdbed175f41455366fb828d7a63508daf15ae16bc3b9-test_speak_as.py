import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
from types import SimpleNamespace
from PyQt6.QtCore import QBuffer, QIODevice, QProcess
from PyQt6.QtWidgets import QApplication, QWidget
import pytest
from chatterbox_studio import speak_as

@pytest.fixture
def dialog(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 's3gen.safetensors').touch()
    reference = tmp_path / 'reference.wav'
    reference.touch()
    parent.storage = tmp_path
    parent.voices = SimpleNamespace(list_voices=lambda: [{'id':'a', 'name':'Test'}], resolve=lambda value: reference)
    parent.voice = SimpleNamespace(currentData=lambda:'a')
    parent.settings = SimpleNamespace(value=lambda key, default='': default)
    monkeypatch.setattr(speak_as, 'installed_model_directory', lambda *args: weights)
    signal = SimpleNamespace(connect=lambda cb:None)
    monkeypatch.setattr(speak_as, 'QAudioOutput', lambda *args:object())
    monkeypatch.setattr(speak_as, 'QMediaPlayer', lambda *args:SimpleNamespace(
        setAudioOutput=lambda v:None, errorOccurred=signal, stop=lambda:None,
        setSource=lambda v:None, play=lambda:None))
    d = speak_as.SpeakAsDialog(parent)
    d.initial_mode = d.mode.currentData()
    d.mode.setCurrentIndex(0)
    yield d
    d.done(0)

def capture(d, frames):
    d.source = SimpleNamespace(stop=lambda:None, deleteLater=lambda:None)
    d.buffer = QBuffer()
    d.buffer.open(QIODevice.OpenModeFlag.ReadWrite)
    d.buffer.write(b'\x10\x00' * frames)

def test_open_never_opens_microphone(dialog):
    assert dialog.source is None
    assert dialog.process.state() == QProcess.ProcessState.NotRunning
    assert dialog.record.isEnabled()

def test_short_recording_is_rejected(dialog):
    capture(dialog, 100)
    dialog.finish_recording()
    assert dialog.source is None
    assert 'too short' in dialog.status.text()
    assert dialog.process.state() == QProcess.ProcessState.NotRunning

def test_cancel_recording_cleans_capture(dialog):
    capture(dialog, 16000)
    dialog.stop()
    assert dialog.source is None and dialog.buffer is None
    assert not (Path(dialog.temp.name) / 'input.wav').exists()

def test_completed_recording_launches_offline(dialog, monkeypatch):
    import wave
    capture(dialog, 16000)
    calls=[]
    monkeypatch.setattr(dialog.warm, 'submit', lambda *args: calls.append(args))
    dialog.finish_recording()
    assert dialog.source is None and not dialog.record.isEnabled()
    assert calls and calls[0][1]['device'] == 'cpu'
    assert dialog.process.processEnvironment().value('HF_HUB_OFFLINE') == '1'
    with wave.open(str(Path(dialog.temp.name)/'input.wav')) as w:
        assert w.getnframes() == 16000
    dialog._timeout()
    assert dialog.cancelled and '120-second' in dialog.status.text()

def test_failed_process_and_cancel_never_play(dialog, monkeypatch):
    played=[]
    monkeypatch.setattr(dialog.player, 'play', lambda:played.append(True))
    dialog._finished(1, QProcess.ExitStatus.NormalExit)
    assert 'failed' in dialog.status.text()
    dialog.cancelled=True
    (Path(dialog.temp.name)/'output.wav').touch()
    dialog._finished(0, QProcess.ExitStatus.NormalExit)
    assert not played

def test_cancel_kills_running_child(dialog):
    import sys
    dialog.process.start(sys.executable, ['-c', 'import time; time.sleep(20)'])
    assert dialog.process.waitForStarted(2000)
    dialog.stop()
    assert dialog.process.waitForFinished(3000)
    assert dialog.cancelled

def test_index_missing_runtime_never_opens_mic(dialog):
    dialog.mode.setCurrentIndex(1)
    dialog.start_recording()
    assert dialog.source is None
    assert 'No microphone opened' in dialog.status.text()

def test_index_passes_mic_as_emotion_not_speaker(dialog, monkeypatch):
    import json
    (Path(dialog.temp.name)/'transcript.txt').write_text('Test words')
    calls=[]
    monkeypatch.setattr(dialog.warm, 'submit', lambda *args: calls.append(args))
    dialog._start_index()
    req=json.loads((Path(dialog.temp.name)/'index.json').read_text())
    assert req['text']=='Test words'
    assert req['voice_path'] != req['emotion_audio_path']
    assert req['emotion_audio_path'].endswith('input.wav')
    assert calls
    assert dialog.stage_timeout_ms == 300000
    dialog._timeout()
    assert '300-second' in dialog.status.text()

def test_index_adapter_emotion_audio_takes_precedence():
    import importlib.util, sys
    from unittest.mock import patch
    spec=importlib.util.spec_from_file_location('runner',Path(__file__).parents[1]/'optional_engine_runner.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    calls=[]
    fake=SimpleNamespace(IndexTTS2=lambda **kw:SimpleNamespace(infer=lambda **opts:calls.append(opts)))
    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),set_num_threads=lambda n:None,
                          get_num_threads=lambda:2,__version__='test')
    with patch.dict(sys.modules, {'torch':torch,'indextts.infer_v2_5':fake}), patch.object(runner,'windows_cpu_tensor_reader'), patch.object(runner,'_device',return_value='cpu'):
        runner.index_run(dict(repo='.',voice_path='speaker.wav',text='hello',language='en',output_path='out.wav',emotion='happy',emotion_audio_path=__file__))
    assert calls[0]['emo_audio_prompt']==__file__
    assert 'emo_vector' not in calls[0]


def test_ui_snapshot(dialog, tmp_path):
    dialog.show()
    QApplication.processEvents()
    target=tmp_path/'speak-as-ui.png'
    assert dialog.grab().save(str(target))


def test_feedback_prevention_and_missing_device(dialog, monkeypatch):
    stopped=[]
    monkeypatch.setattr(dialog.player, 'stop', lambda:stopped.append(True))
    monkeypatch.setattr(speak_as, 'QMediaDevices', SimpleNamespace(defaultAudioInput=lambda:SimpleNamespace(isNull=lambda:True)))
    dialog.start_recording()
    assert stopped and dialog.source is None
    assert 'No microphone' in dialog.status.text()


def test_microphone_error_stops_capture(dialog):
    from PyQt6.QtMultimedia import QAudio
    capture(dialog, 16000)
    dialog.source.error=lambda:QAudio.Error.OpenError
    dialog._audio_state(None)
    assert dialog.source is None
    assert 'Microphone failed' in dialog.status.text()


def test_focus_loss_cancels_recording(dialog):
    from PyQt6.QtCore import QEvent
    capture(dialog, 16000)
    dialog.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert dialog.source is None
    assert 'lost focus' in dialog.status.text()


def test_index_asr_to_warm_worker_pipeline(dialog,tmp_path,monkeypatch):
    import sys,time
    from PyQt6.QtCore import QCoreApplication
    fake_asr=tmp_path/'asr'
    fake_asr.write_text('#!/usr/bin/python3\nimport sys\nfrom pathlib import Path\np=sys.argv[sys.argv.index("-of")+1]\nPath(p+".txt").write_text("Test spoken words")\n')
    fake_asr.chmod(0o700)
    fake_worker=tmp_path/'fake_worker.py'
    fake_worker.write_text('''import sys,json,os
from pathlib import Path
n=0
for line in sys.stdin:
 r=json.loads(line); n+=1
 assert r['text']=='Test spoken words'
 assert r['voice_path']!=r['emotion_audio_path']
 assert Path(r['emotion_audio_path']).is_file()
 Path(r['output_path']).write_bytes(b'fake wave')
 print(json.dumps(dict(id=r['id'],ok=True,output_path=r['output_path'],pid=os.getpid(),warm=n>1,seconds=0)),flush=True)
''')
    dialog.mode.setCurrentIndex(1)
    for field,value in zip(dialog.index_fields,[sys.executable,str(tmp_path),str(fake_asr),'model']):
        field.setText(value)
    submit=dialog.warm.submit
    monkeypatch.setattr(dialog.warm,'submit',lambda python,req,env:submit(python,req,env,script=fake_worker))
    results=[];dialog.warm.completed.connect(results.append)
    for expected in (1,2):
        capture(dialog,16000)
        dialog.finish_recording()
        end=time.monotonic()+5
        while len(results)<expected and time.monotonic()<end:
            QCoreApplication.processEvents();time.sleep(.005)
        assert len(results)==expected, dialog.status.text()
    assert results[0]['pid']==results[1]['pid']
    assert results[1]['warm']
    dialog.stop()
    assert dialog.warm.stop(wait=True)


def test_emotion_cache_is_invalidated_even_when_filename_reused(tmp_path):
    import importlib.util,sys
    from unittest.mock import patch
    spec=importlib.util.spec_from_file_location('runner',Path(__file__).parents[1]/'optional_engine_runner.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    emotion=tmp_path/'mic.wav';emotion.touch()
    model=SimpleNamespace(cache_emo_cond='stale',cache_emo_audio_prompt=str(emotion))
    def infer(**opts):
        assert model.cache_emo_cond is None
        assert model.cache_emo_audio_prompt is None
        assert opts['emo_audio_prompt']==str(emotion)
    model.infer=infer
    torch=SimpleNamespace(get_num_threads=lambda:2,__version__='test')
    with patch.dict(sys.modules,{'torch':torch,'indextts.infer_v2_5':SimpleNamespace(IndexTTS2=lambda **kw:None)}), patch.object(runner,'windows_cpu_tensor_reader'), patch.object(runner,'_device',return_value='cpu'):
        result=runner.index_run(dict(repo='.',voice_path='speaker',text='test',language='en',output_path='out',emotion_audio_path=str(emotion)),synthesizer=model)
    assert result is model


def test_index_is_initial_default(dialog):
    assert dialog.initial_mode == 'index25'


def test_index_does_not_require_chatterbox_weights(dialog):
    (dialog.weights / 's3gen.safetensors').unlink()
    dialog.mode.setCurrentIndex(1)
    assert dialog.record.isEnabled()
    dialog.mode.setCurrentIndex(0)
    assert not dialog.record.isEnabled()
    assert 'Install English Chatterbox weights' in dialog.status.text()
    dialog.mode.setCurrentIndex(1)
    assert dialog.record.isEnabled() and dialog.status.text().startswith('Ready.')


def test_shared_only_index_checkpoints_pass_preflight(dialog, tmp_path, monkeypatch):
    import sys
    from chatterbox_studio import optional_engines
    repo = tmp_path / 'index repo'
    (repo / 'indextts').mkdir(parents=True)
    (repo / 'indextts/infer_v2_5.py').touch()
    shared = tmp_path / 'shared checkpoints'
    shared.mkdir()
    (shared / 'config.yaml').touch()
    whisper = tmp_path / 'whisper-cli'
    whisper.touch()
    model = tmp_path / 'model.bin'
    model.touch()
    monkeypatch.setattr(optional_engines, '_isolated_engine_environment',
                        lambda: {'PLAGUED_INDEX_CHECKPOINTS': str(shared)})
    # Reaching device validation proves configuration passed; never open a mic.
    checked = []
    monkeypatch.setattr(speak_as, 'QMediaDevices', SimpleNamespace(
        defaultAudioInput=lambda: checked.append(True) or SimpleNamespace(isNull=lambda: True)))
    dialog.mode.setCurrentIndex(1)
    for field, value in zip(dialog.index_fields, [sys.executable, str(repo), str(whisper), str(model)]):
        field.setText(value)
    dialog.start_recording()
    assert checked and dialog.source is None
    assert 'No microphone supporting' in dialog.status.text()


def test_legacy_gpu_lock_does_not_disable_or_block_gpu(tmp_path, monkeypatch, request):
    legacy = tmp_path / 'missing-legacy-gpu.lock'
    monkeypatch.setenv('PVS_GPU_LOCK', str(legacy))
    dialog = request.getfixturevalue('dialog')
    assert dialog.device.model().item(1).isEnabled()
    dialog.device.setCurrentIndex(1)
    checked = []
    monkeypatch.setattr(speak_as, 'QMediaDevices', SimpleNamespace(
        defaultAudioInput=lambda: checked.append(True) or SimpleNamespace(isNull=lambda: True)))
    dialog.start_recording()
    assert checked and dialog.source is None
    assert 'No microphone supporting' in dialog.status.text()
    assert not legacy.exists()


@pytest.mark.parametrize('outcome', ['error', 'timeout', 'cancel'])
def test_release_does_not_erase_terminal_status(dialog, outcome):
    dialog.model_ready = True
    if outcome == 'error':
        dialog._conversion_error('Important failure details')
    elif outcome == 'timeout':
        dialog._timeout()
    else:
        dialog.stop()
    expected = dialog.status.text()
    dialog._released()
    assert dialog.status.text() == expected


def test_successful_idle_release_updates_status(dialog):
    dialog.model_ready = True
    dialog._released()
    assert 'Model released' in dialog.status.text()
    assert not dialog.model_ready


def test_reject_cleans_temporary_audio(dialog):
    root = Path(dialog.temp.name)
    (root / 'input.wav').write_bytes(b'private fixture')
    dialog.reject()
    assert not root.exists()


@pytest.mark.parametrize('busy', ['narration', 'plugins', 'bethesda_tab', 'engine_lab', 'model_manager', None])
def test_main_window_entry_coordinates_other_operations(monkeypatch, busy):
    from chatterbox_studio import app as app_module
    events = []
    host = SimpleNamespace(thread=None, player=SimpleNamespace(stop=lambda: events.append('stop')),
        plugins=SimpleNamespace(is_busy=False), bethesda_tab=SimpleNamespace(is_busy=False),
        engine_lab=SimpleNamespace(is_busy=False), model_manager=SimpleNamespace(is_busy=False))
    if busy == 'narration':
        host.thread = object()
    elif busy:
        getattr(host, busy).is_busy = True
    else:
        host.bethesda_tab = None  # Non-Bethesda platforms must still open safely.
    monkeypatch.setattr(app_module.QMessageBox, 'information', lambda *args: events.append('busy'))
    monkeypatch.setattr(speak_as, 'SpeakAsDialog', lambda parent: SimpleNamespace(exec=lambda: events.append('open'), deleteLater=lambda: events.append('delete')))
    app_module.MainWindow._speak_as(host)
    assert events == (['busy'] if busy else ['stop', 'open', 'delete'])
