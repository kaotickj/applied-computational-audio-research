import os,json,tempfile,time,wave,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PyQt6.QtCore import QSettings,QTimer,QBuffer,QIODevice
from PyQt6.QtWidgets import QApplication,QPushButton
from chatterbox_studio import app as studio,speak_as
B=Path(__file__).resolve().parent;root=Path('/home/kaotickj/Documents/Codex/2026-11-03/task-8')
os.environ['PVS_SPEAK_AS_CONFIG']=str(B/'speak_as.json')
app=QApplication([]);signal=SimpleNamespace(connect=lambda callback:None)
played=[]
player=SimpleNamespace(setAudioOutput=lambda value:None,errorOccurred=signal,stop=lambda:None,setSource=lambda value:None,play=lambda:played.append(True))
real=speak_as.SpeakAsDialog;report={'status':'running','microphone_accessed':False,'runs':[]};saved=[]
with tempfile.TemporaryDirectory(prefix='pvs-recording-main-') as temp:
 os.environ['PLAGUES_VOICE_STUDIO_030_HOME']=str(Path(temp)/'data')
 os.environ['PLAGUED_AI_HOME']=str(Path(temp)/'shared')
 def settings(org,name):
  q=QSettings(str(Path(temp)/(name+'.ini')),QSettings.Format.IniFormat);q.setFallbacksEnabled(False);return q
 with patch.object(studio,'QSettings',settings):
  window=studio.MainWindow();ref=Path('/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav')
  window.voices=SimpleNamespace(list_voices=lambda:[{'id':'fixture','name':'Mama Mire'}],resolve=lambda value:ref)
  def factory(parent):
   dialog=real(parent);assert dialog.mode.currentData()=='seed_v1'
   dialog.device.setCurrentIndex(dialog.device.findData('cuda'));iteration={'value':0}
   def inject():
    dialog.cancelled=False;dialog.source=SimpleNamespace(stop=lambda:None,deleteLater=lambda:None)
    dialog.buffer=QBuffer();dialog.buffer.open(QIODevice.OpenModeFlag.ReadWrite)
    with wave.open(str(root/'evidence/quality-evaluation-ready/C-approved-speech-self-conversion-control.wav')) as f:dialog.buffer.write(f.readframes(f.getnframes()))
    dialog.finish_recording()
   def completed(r):
    i=iteration['value']+1;iteration['value']=i
    original=Path(r['output_path']).read_bytes();target=B/f'main-saved-recording-{i}.wav'
    with patch.object(speak_as.QFileDialog,'getSaveFileName',return_value=(str(target),'WAV (*.wav)')):dialog.save.click()
    assert dialog.last_result['saved'] and target.read_bytes()==original
    meta=json.loads(target.with_suffix('.json').read_text());assert meta['conversion']=='direct_audio' and meta['text']=='' and meta['transcription'] is None
    assert meta['engine']=='seed_v1' and meta['auto_f0_adjust'] and meta['output_sample_rate']==44100 and meta['seed_random_seed']==1709
    assert 'voice_path' not in meta and 'emotion_audio_path' not in meta
    report['runs'].append(dict(r,saved=str(target),sha256=hashlib.sha256(original).hexdigest(),metadata=meta))
    saved.append((target,original))
    if i==1:QTimer.singleShot(0,inject)
    else:
     report['session_temp']=dialog.temp.name
     def cancel_running():
      count=len(played);started=time.monotonic();dialog.stop();assert dialog.warm.stop(wait=True)
      report['cancel_seconds']=time.monotonic()-started;report['cancel_no_playback']=len(played)==count
      report['status']='passed';dialog.done(0)
     inject();QTimer.singleShot(1500,cancel_running)
   def failure(message):report.update(status='failed',error=str(message));dialog.done(0)
   dialog.warm.completed.connect(completed);dialog.warm.failed.connect(failure)
   QTimer.singleShot(0,inject);return dialog
  with patch.object(speak_as,'QMediaPlayer',return_value=player),patch.object(speak_as,'QAudioOutput',return_value=object()),patch.object(speak_as,'QAudioSource',side_effect=AssertionError('Live microphone opened')),patch.object(speak_as,'installed_model_directory',return_value=Path('/home/kaotickj/.local/share/PlaguedAI/models/chatterbox/english')),patch.object(speak_as,'SpeakAsDialog',side_effect=factory):
   window.findChild(QPushButton,'speak_as_button').click()
  window.close()
report['save_survives_next_take_and_close']=all(path.read_bytes()==data for path,data in saved)
report['temporary_session_removed']=not Path(report['session_temp']).exists()
report['playback_requested']=len(played)
assert report['save_survives_next_take_and_close'] and report['temporary_session_removed'] and len(played)==2
(B/'main-recording-result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
