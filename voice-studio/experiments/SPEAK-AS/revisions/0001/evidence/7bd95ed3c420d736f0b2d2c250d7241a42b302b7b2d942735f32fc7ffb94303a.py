"""Run saved synthetic speech through real CPU ASR and the UI's request builder.

Microphone, playback and speech synthesis are replaced with strict test doubles.
"""
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch
import wave

from PyQt6.QtCore import QBuffer, QIODevice, QProcess
from PyQt6.QtWidgets import QApplication
from chatterbox_studio import speak_as
from chatterbox_studio.speak_as_standalone import create_dialog

base=Path(__file__).resolve().parent
task=base.parents[2]
app=QApplication([])
signal=SimpleNamespace(connect=lambda callback:None)
player=SimpleNamespace(setAudioOutput=lambda value:None,errorOccurred=signal,
    stop=lambda:None,setSource=lambda value:None,play=lambda:None)
requests=[]
with (patch.object(speak_as,'QAudioSource',side_effect=AssertionError('Microphone forbidden')),
      patch.object(speak_as,'QMediaPlayer',return_value=player),
      patch.object(speak_as,'QAudioOutput',return_value=object())):
    parent,dialog=create_dialog()
    try:
        dialog.asr_mode.setCurrentIndex(dialog.asr_mode.findData('fast_en'))
        assert dialog.asr_mode.currentData()=='fast_en'
        with wave.open(str(task/'evidence/warm-benchmark/asr-input.wav')) as wav:
            assert (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())==(1,2,16000)
            frames=wav.readframes(wav.getnframes())
        dialog.source=SimpleNamespace(stop=lambda:None,deleteLater=lambda:None)
        dialog.buffer=QBuffer();dialog.buffer.open(QIODevice.OpenModeFlag.ReadWrite)
        dialog.buffer.write(frames)
        def submitted(python,request,environment):
            requests.append(request)
        with patch.object(dialog.warm,'submit',side_effect=submitted):
            started=time.monotonic()
            dialog.finish_recording()
            while not requests and time.monotonic()-started<30:
                app.processEvents();time.sleep(.01)
            assert len(requests)==1,dialog.status.text()
            request=requests[0]
            assert request['text']=='This is a short local test.'
            assert request['device']=='cpu' and request['engine']=='index25'
            assert request['emotion_audio_path'].endswith('/input.wav')
            assert request['voice_path']!=request['emotion_audio_path']
            result={'seconds_to_synthesis_request':time.monotonic()-started,
                    'transcript':request['text'],'asr':'small.en CPU/int8',
                    'mic_opened':False,'speech_synthesis_run':False,
                    'configured_device':request['device'],'emotion_reference_forwarded':True}
            (base/'ui-asr-result.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result))
            dialog.show();app.processEvents()
            assert dialog.grab().save(str(base/'ui-fast-english.png'))
    finally:
        dialog.done(0)
