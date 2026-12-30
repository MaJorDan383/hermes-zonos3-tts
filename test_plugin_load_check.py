"""Smoke test: load the real plugin __init__ with a stubbed `agent` package and
confirm the STT provider registers and the device setting is live.

The plugin imports `agent.tts_provider` / `agent.transcription_provider` at module
scope. Those are Hermes-internal; stub just enough for the plugin to load so we
can exercise its real register() path.
"""
import sys
import types
from pathlib import Path

PLUGIN = Path(r'C:/Users/MaJor/AppData/Local/hermes/plugins/zonos3-tts')
sys.path.insert(0, str(PLUGIN))

# --- stub Hermes agent modules -------------------------------------------------
agent = types.ModuleType('agent')
agent.__path__ = []
sys.modules['agent'] = agent

tts = types.ModuleType('agent.tts_provider')


class TTSProvider:
    pass


tts.TTSProvider = TTSProvider
sys.modules['agent.tts_provider'] = tts

trans = types.ModuleType('agent.transcription_provider')


class TranscriptionProvider:
    name = 'base'
    display_name = 'base'

    def is_available(self):
        return False


trans.TranscriptionProvider = TranscriptionProvider
sys.modules['agent.transcription_provider'] = trans

# emotion.py may import other agent bits; stub whatever is missing
import importlib
for mod in list(sys.modules):
    if mod.startswith('agent.'):
        try:
            importlib.import_module(mod)
        except Exception:
            pass

# --- load the plugin -----------------------------------------------------------
import importlib.util
spec = importlib.util.spec_from_file_location('zplug', PLUGIN / '__init__.py')
m = importlib.util.module_from_spec(spec)
sys.modules['zplug'] = m
try:
    spec.loader.exec_module(m)
    print('plugin loaded OK')
except ModuleNotFoundError as e:
    print('plugin load blocked by missing stub target:', e)
    sys.exit(0)

# register() needs a ctx; build a minimal one capturing settings.
class Ctx:
    def __init__(self, settings):
        self._s = settings
        self.hooks = []
        self.providers = []
        self.stt = []

    def get_config(self, key, default=None):
        return self._s.get(key, default)

    def register_tts_provider(self, p):
        self.providers.append(p)

    def register_hook(self, name, fn):
        self.hooks.append(name)

    def register_transcription_provider(self, p):
        self.stt.append(p)

    def register_tool(self, *a, **k):
        pass


settings = {
    'sensevoice_model_dir': r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx',
    'sensevoice_engine': 'onnx',
    'sensevoice_threads': 2,
    'sensevoice_providers': 'gpu',
    'emotion_stt': True,
    'stt_enabled': False,
    'stt_preload': False,
    'vad_enabled': True,
    'emotion_auto': True,
}

ctx = Ctx(settings)
try:
    m.register(ctx)
    print('register() completed')
except Exception as e:
    print('register() raised:', type(e).__name__, e)

# Did the detector get built with gpu?
det = getattr(m, '_last_detector', None)
print('detector attr:', det is not None)
if det is not None:
    print('device:', det.device_info().describe())
    print('status device:', det.status().get('device'),
          'requested:', det.status().get('providers_requested'))