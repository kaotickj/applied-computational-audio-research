from pathlib import Path
import tempfile,sys,types,importlib.util,json,os
from PyQt6.QtWidgets import QApplication,QWidget
from PyQt6.QtCore import QSettings
OUT=Path(__file__).resolve().parent
app=QApplication([])
pkg=types.ModuleType('installed_plague_check');pkg.__path__=['/usr/lib/plagues-voice-studio/plugins/mister-plague-vulkan'];sys.modules[pkg.__name__]=pkg
spec=importlib.util.spec_from_file_location(pkg.__name__+'.panel',Path(pkg.__path__[0])/'panel.py');panel=importlib.util.module_from_spec(spec);spec.loader.exec_module(panel)
with tempfile.TemporaryDirectory(prefix='plague-plugin-settings-') as tmp:
 settings=Path(tmp)/'character.ini';panel.QSettings=lambda *_:QSettings(str(settings),QSettings.Format.IniFormat)
 parent=QWidget();context=types.SimpleNamespace(parent=parent,data_dir=Path(tmp)/'empty-native-runtime',can_generate=lambda:'')
 first=panel.PlaguePanel(context);first.deep_loud.setChecked(False);first.deep_loud.setChecked(True);first.close()
 second=panel.PlaguePanel(context)
 assert second.deep_loud.isChecked() and second.treat_button.isEnabled()
 r={'plugin_checkbox_saved_reloaded':True,'character_checkbox':second.deep_loud.text(),'core_export_treatment_button':second.treat_button.text(),'core_export_treatment_usable_without_optional_model':True}
 second.close();parent.close()
os.environ['PLAGUED_AI_HOME']='/home/kaotickj/.local/share/PlaguedAI'
sys.path.insert(0,'/usr/lib/plagues-voice-studio/_internal/rocm_source')
from chatterbox_studio.engine import local_model_path
models={}
for key in ('english','turbo','nano','multilingual-v3'):
 p=local_model_path(key);assert p is not None
 p=p.resolve();assert p.is_relative_to('/home/kaotickj/.local/share/PlaguedAI/models/chatterbox')
 models[key]=str(p)
assert 'torch' not in sys.modules
r.update(models=models,rocm_python='/opt/gnb-reading-voice/bin/python',chatterbox_overlay='/home/kaotickj/Documents/Codex/2026-10-25/task/voice-studio-rocm-probe/overlay',models_loaded=False,live_settings_changed=False)
assert Path(r['rocm_python']).is_file() and (Path(r['chatterbox_overlay'])/'chatterbox/__init__.py').is_file()
(OUT/'plugin-and-paths.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
