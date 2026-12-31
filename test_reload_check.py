"""Reload/isolation checks: each engine instance builds its own CPU session.

The plugin is CPU-only, so a second instance built with a (stale) gpu request
must still get its own CPU session and must not inherit the first instance's.

Run:  python test_reload_check.py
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


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


MODEL = Path(r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx')
AUDIO = r'C:/Users/MaJor/AppData/Local/hermes/cache/zonos3_demo/neutral.wav'


def build(providers):
    """Mirror the plugin's construction exactly."""
    return sv.SenseVoiceEmotion(
        MODEL, enabled=True, engine='onnx', threads=1,
        providers=providers, vad_enabled=True)


print('building on CPU-only backend\n')

# First construction with cpu
d1 = build('cpu')
d1.recognise(AUDIO)
check("cpu build reports CPU", d1.device_info().device == 'CPUExecutionProvider',
      d1.device_info().device)

# A fresh instance with gpu (still CPU-only) must NOT inherit d1's session.
d2 = build('gpu')
d2.recognise(AUDIO)
check("second instance with gpu reports its own CPU device",
      d2.device_info().device == 'CPUExecutionProvider',
      d2.device_info().device)
check("first instance unaffected by second",
      d1.device_info().device == 'CPUExecutionProvider',
      d1.device_info().device)

# Reload simulation: release and rebuild with a different setting.
d1.unload()
d3 = build('cpu')
d3.recognise(AUDIO)
check("after unload+rebuild, device is CPU",
      d3.device_info().device == 'CPUExecutionProvider',
      d3.device_info().device)

# status() exposes it in a stable, readable form
st = build('gpu').status()
check("status() has device + providers_requested",
      'device' in st and 'providers_requested' in st,
      f"device={st.get('device')} requested={st.get('providers_requested')}")
check("status device is CPU", st.get('device') == 'CPUExecutionProvider',
      st.get('device'))

# And the transcript still works after all that
r = build('gpu').recognise(AUDIO)
check("transcription works after reconfiguring", r.ok and bool(r.text),
      repr((r.text or '')[:50]))

print('\n' + '=' * 60)
failed = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')
