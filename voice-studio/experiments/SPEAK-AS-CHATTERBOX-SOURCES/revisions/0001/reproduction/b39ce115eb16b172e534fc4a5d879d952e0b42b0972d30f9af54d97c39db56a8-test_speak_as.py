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
    monkeypatch.setattr(dialog.process, 'start', lambda *args: calls.append(args))
    dialog.finish_recording()
    assert dialog.source is None and not dialog.record.isEnabled()
    assert calls and '--device' in calls[0][1]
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
    monkeypatch.setattr(dialog.process, 'start', lambda *args: calls.append(args))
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
