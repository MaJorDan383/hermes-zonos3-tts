"""Verify the plugin wires `sensevoice_providers` into the detector.

The plugin's __init__.py imports Hermes' `agent` package at module scope, which
isn't importable outside a Hermes process, so this checks the wiring by reading
the actual construction site and the sensevoice signatures.

Run:  python test_wiring_check.py
"""
import inspect
import sys
from pathlib import Path

PLUGIN = Path(r'C:/Users/MaJor/AppData/Local/hermes/plugins/zonos3-tts')
sys.path.insert(0, str(PLUGIN))

import sensevoice as sv  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    ok = bool(cond)
    RESULTS.append((name, ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ''))


plugin_src = (PLUGIN / "__init__.py").read_text(encoding='utf-8')

# The construction site, isolated so the assertions are about the real call.
start = plugin_src.index("detector = SenseVoiceEmotion(")
end = plugin_src.index("vad_speech_pad_ms", start)
call = plugin_src[start:end]

check("plugins.py passes providers= to SenseVoiceEmotion",
      "providers=" in call)
check("plugins.py reads the sensevoice_providers setting",
      'sensevoice_providers' in call)
check("plugins.py default is auto",
      '"auto"' in call.split("providers=")[1][:80])
check("plugins.py passes threads alongside (no kwarg loss)",
      "threads=" in call)

# The detector must accept the kwarg and default sanely.
sig = inspect.signature(sv.SenseVoiceEmotion.__init__)
check("SenseVoiceEmotion accepts providers kwarg", 'providers' in sig.parameters)
check("providers defaults to auto",
      sig.parameters['providers'].default == 'auto',
      str(sig.parameters['providers'].default))

be_sig = inspect.signature(sv._OnnxBackend.__init__)
check("_OnnxBackend accepts providers kwarg", 'providers' in be_sig.parameters)
check("_OnnxBackend defaults to auto",
      be_sig.parameters['providers'].default == 'auto')

check("SileroVAD accepts providers kwarg",
      'providers' in inspect.signature(sv.SileroVAD.__init__).parameters)

# The backend must thread it into the session (which forwards it to the ORT
# provider list and builds the real session).
be_src = inspect.getsource(sv._OnnxBackend.__init__)
check("_OnnxBackend passes providers to the session",
      "_resolve_providers" in be_src
      and "_build_session(ort, model_path, opts, self.info)" in be_src)
check("_OnnxBackend resolves providers into a real session",
      "_build_session(ort, model_path, opts, self.info)" in be_src
      and "providers=info.active" in inspect.getsource(sv._build_session))

# status() must expose the real device.
st = inspect.getsource(sv.SenseVoiceEmotion.status)
check("status() exposes device", '"device"' in st and 'device_info()' in st)
check("status() exposes the requested setting",
      'providers_requested' in st)

# The VAD must be constructed with the provider setting too.
vad_call = plugin_src[plugin_src.index("vad_speech_pad_ms="):]
check("detector threads providers to the VAD",
      "SileroVAD(self.vad_model_path, providers=self._providers)" in
      inspect.getsource(sv.SenseVoiceEmotion._get_vad))

print('\n' + '=' * 60)
failed = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')