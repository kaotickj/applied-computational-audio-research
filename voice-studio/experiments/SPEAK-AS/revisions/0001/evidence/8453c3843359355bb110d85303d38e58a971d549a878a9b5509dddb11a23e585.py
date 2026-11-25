import os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, '/home/kaotickj/Documents/Codex/2026-11-09/speak-as-rc4/src')
from PyQt6.QtWidgets import QApplication, QWidget
from chatterbox_studio import speak_as
from chatterbox_studio.ui_theme import CSS
from chatterbox_studio.ui_smoke_test import _no_audio_media_types
app = QApplication([])
app.setStyle('Fusion')
app.setStyleSheet(CSS)
with tempfile.TemporaryDirectory(prefix='speak-as-visual-') as tmp:
    root = Path(tmp)
    reference = root/'preview-reference.wav'
    reference.touch()
    parent = QWidget()
    parent.storage = root
    parent.voices = SimpleNamespace(list_voices=lambda: [{'id': 'preview', 'name': 'Preview voice'}], resolve=lambda _: reference)
    parent.voice = SimpleNamespace(currentData=lambda: 'preview')
    parent.settings = SimpleNamespace(value=lambda key, default='': default)
    player = lambda *args: SimpleNamespace(setAudioOutput=lambda _: None, errorOccurred=SimpleNamespace(connect=lambda _: None), stop=lambda: None, setSource=lambda _: None, play=lambda: None)
    output = lambda *args: object()
    with patch.object(speak_as, 'QMediaPlayer', player), patch.object(speak_as, 'QAudioOutput', output), patch.object(speak_as, 'QAudioSource', side_effect=AssertionError('Microphone access forbidden')):
        for attempt in range(2):
            dialog = speak_as.SpeakAsDialog(parent)
            dialog.show()
            app.processEvents()
            assert dialog.mode.currentData() == 'index25'
            assert dialog.source is None
            if attempt == 0:
                assert dialog.grab().save('/home/kaotickj/Documents/Codex/2026-11-09/speak-as-evidence/speak-as-dialog.png')
            directory = Path(dialog.temp.name)
            dialog.reject()
            app.processEvents()
            assert not directory.exists()
            assert not dialog.isVisible()
print('PASS: Index default, two open/reject cycles, temporary data cleaned, no audio/microphone.')
