import json,os,time,tempfile,sys,wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PyQt6.QtCore import QSettings,QTimer,QBuffer,QIODevice,QProcess
from PyQt6.QtWidgets import QApplication,QPushButton
B=Path(__file__).resolve().parent
ROOT=B.parents[1]
from chatterbox_studio import app as studio,speak_as
results={'status':'running','microphone_opened':False,'runs':[]}
app=QApplication([])
signal=SimpleNamespace(connect=lambda callback:None)
player=SimpleNamespace(setAudioOutput=lambda value:None,errorOccurred=signal,
 stop=lambda:None,setSource=lambda value:None,play=lambda:None)
real_dialog=speak_as.SpeakAsDialog
with tempfile.TemporaryDirectory(prefix='pvs-integration-') as tmp:
 os.environ['PLAGUED_AI_HOME']=str(Path(tmp)/'shared')
 os.environ['PLAGUES_VOICE_STUDIO_030_HOME']=str(Path(tmp)/'studio')
 def settings(org,name):
  q=QSettings(str(Path(tmp)/(name+'.ini')),QSettings.Format.IniFormat);q.setFallbacksEnabled(False);return q
 with patch.object(studio,'QSettings',settings):
  window=studio.MainWindow()
  ref=Path('/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav')
  window.voices=SimpleNamespace(list_voices=lambda:[{'id':'test','name':'Mama Mire'}],resolve=lambda value:ref)
  def open_dialog(parent):
   dialog=real_dialog(parent)
   assert dialog.mode.currentData()=='index25'
   assert dialog.asr_mode.currentData()=='fast_en'
   assert dialog.reference_mode.currentData()==5
   dialog.device.setCurrentIndex(dialog.device.findData('cuda'))
   results['main_button_opened_dialog']=True
   phase={'value':'first'};t={'start':0};pid={}
   def fail(message):
    results.update(status='failed',error=str(message));dialog.done(0)
   def inject():
    dialog.cancelled=False
    dialog.source=SimpleNamespace(stop=lambda:None,deleteLater=lambda:None)
    dialog.buffer=QBuffer()
    dialog.buffer.open(QIODevice.OpenModeFlag.ReadWrite)
    with wave.open(str(B/'source-16k.wav')) as source: dialog.buffer.write(source.readframes(source.getnframes()))
    t['start']=time.monotonic();dialog.finish_recording()
   def completed(result):
    pid['worker']=dialog.warm.process.processId()
    result=dict(result,total_seconds=time.monotonic()-t['start'],transcript=dialog.transcript.text(),pid=pid['worker'])
    results['runs'].append(result)
    if phase['value']=='first':
     if 'short local test' not in dialog.transcript.text().lower(): return fail('Transcript differs: '+dialog.transcript.text())
     if not dialog.replay.isEnabled(): return fail('Replay disabled after result')
     phase['value']='second';QTimer.singleShot(0,inject)
    elif phase['value']=='second':
     if not result['warm'] or result['pid']!=results['runs'][0]['pid']: return fail('Warm worker was not reused')
     phase['value']='cancel';QTimer.singleShot(0,inject)
   def progress(message):
    if phase['value']=='cancel' and 'Generating IndexTTS speech' in message:
     phase['value']='cancelling'
     QTimer.singleShot(300,cancel)
   def cancel():
    t['cancel']=time.monotonic();dialog.stop();QTimer.singleShot(50,check_cancel)
   def check_cancel():
    if dialog.warm.process.state()!=QProcess.ProcessState.NotRunning: return QTimer.singleShot(50,check_cancel)
    results['cancel_seconds']=time.monotonic()-t['cancel']
    results['cancelled_output_playback']=False
    results['status']='passed';dialog.done(0)
   dialog.warm.completed.connect(completed)
   dialog.warm.failed.connect(fail)
   dialog.warm.progress.connect(progress)
   QTimer.singleShot(0,inject)
   return dialog
  with patch.object(speak_as,'QMediaPlayer',return_value=player),patch.object(speak_as,'QAudioOutput',return_value=object()),patch.object(speak_as,'QAudioSource',side_effect=AssertionError('Live microphone opened')),patch.object(speak_as,'SpeakAsDialog',side_effect=open_dialog):
   button=window.findChild(QPushButton,'speak_as_button');assert button is not None
   button.click()
  window.close()
(B/'main-app-result.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results))
raise SystemExit(0 if results['status']=='passed' else 1)
