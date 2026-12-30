"""End-to-end: a detector built from a settings-like dict, re-read, and checked.

Simulates what the plugin does: read config -> construct detector -> use it.
Verifies the setting is honoured across construction and that re-creating with a
different value actually changes the device (no stale singleton).
"""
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


MODEL = Path(r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx')
AUDIO = r'C:/Users/MaJor/AppData/Local/hermes/cache/zonos3_demo/neutral.wav'
has_cuda = 'CUDAExecutionProvider' in __import__('onnxruntime').get_available_providers()


def build(providers):
    """Mirror the plugin's construction exactly."""
    return sv.SenseVoiceEmotion(
        MODEL, enabled=True, engine='onnx', threads=1,
        providers=providers, vad_enabled=True)


print(f"CUDA available: {has_cuda}\n")

# First construction with cpu
d1 = build('cpu')
d1.recognise(AUDIO)
check("cpu build reports CPU", d1.device_info().device == 'CPUExecutionProvider',
      d1.device_info().device)

# A fresh instance with gpu (or CPU fallback) must NOT inherit d1's session.
d2 = build('gpu')
d2.recognise(AUDIO)
expect_dev = 'CUDAExecutionProvider' if has_cuda else 'CPUExecutionProvider'
check("second instance with gpu reports its own device",
      d2.device_info().device == expect_dev, d2.device_info().device)
check("first instance unaffected by second",
      d1.device_info().device == 'CPUExecutionProvider',
      d1.device_info().device)

# Reload simulation: release and rebuild with a different setting.
d1.unload()
d3 = build('cpu')
d3.recognise(AUDIO)
check("after unload+rebuild, device follows new setting",
      d3.device_info().device == 'CPUExecutionProvider',
      d3.device_info().device)

# status() exposes it in a stable, readable form
st = build('gpu').status()
check("status() has device + providers_requested",
      'device' in st and 'providers_requested' in st,
      f"device={st.get('device')} requested={st.get('providers_requested')}")

# And the transcript still works after all that
r = build('gpu').recognise(AUDIO)
check("transcription works after reconfiguring", r.ok and bool(r.text),
      repr(r.text[:50]))

print('\n' + '=' * 60)
failed = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')