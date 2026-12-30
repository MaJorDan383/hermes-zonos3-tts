"""Focused checks for the `sensevoice_providers` (cpu/gpu/auto) setting.

Run:  python test_providers_check.py
Uses the plugin's own sensevoice module directly; no Hermes `agent` package needed.

Every assertion goes through check() so the pass/fail tally is real.
"""
import sys
from pathlib import Path

PLUGIN = Path(r'C:/Users/MaJor/AppData/Local/hermes/plugins/zonos3-tts')
sys.path.insert(0, str(PLUGIN))

import onnxruntime as ort  # noqa: E402
import sensevoice as sv  # noqa: E402

MODEL = Path(r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx/model.int8.onnx')
TOKENS = Path(r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx/tokens.txt')
AUDIO = r'C:/Users/MaJor/AppData/Local/hermes/cache/zonos3_demo/neutral.wav'

RESULTS = []


def check(name, cond, detail=''):
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ''))


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


print(f"ort {ort.__version__}; providers={ort.get_available_providers()}")
has_cuda = 'CUDAExecutionProvider' in ort.get_available_providers()
print(f"CUDA available: {has_cuda}\n")

# 1. resolution table
print('1. provider resolution')
cases = {
    'auto': 'CPUExecutionProvider',
    'cpu': 'CPUExecutionProvider',
    'gpu': 'CUDAExecutionProvider' if has_cuda else 'CPUExecutionProvider',
}
for req, want_dev in cases.items():
    try:
        info = sv._resolve_providers(ort, req)
        if req == 'gpu' and has_cuda:
            # Pre-build, the device is still CPU (pending); what matters is that
            # the provider list asks for CUDA and describe() does not claim a
            # fallback that has not happened yet.
            check(f"resolve {req} asks for CUDA",
                  sv._PROVIDER_CUDA in (info.active or []),
                  f"active={info.active}")
            check(f"resolve {req} does not claim a false fallback",
                  'fell back' not in info.describe(), info.describe())
        else:
            check(f"resolve {req} -> {want_dev}", info.device == want_dev,
                  f"got {info.device}")
    except Exception as exc:  # noqa: BLE001
        check(f"resolve {req}", False, repr(exc))

try:
    info = sv._resolve_providers(ort, 'nonsense')
    check("invalid value falls back to auto/CPU",
          info.requested == 'auto' and info.device == 'CPUExecutionProvider',
          f"got {info.requested}/{info.device}")
except Exception as exc:  # noqa: BLE001
    check("invalid value handled", False, repr(exc))

# 2. session builds and reports truthfully
print('\n2. session device reporting')
for req, want in cases.items():
    try:
        be = sv._OnnxBackend(MODEL, TOKENS, threads=1, providers=req)
        info = be.device_info
        check(f"session {req} device", info.device == want,
              f"got {info.device}, expected {want}")
        if req in ('cpu', 'gpu') and (req == 'cpu' or has_cuda):
            check(f"session {req} no bogus fallback",
                  'fell back' not in info.describe(),
                  info.describe())
    except Exception as exc:  # noqa: BLE001
        check(f"session {req} builds", False, repr(exc))

# 3. GPU on a CPU-only build must degrade, not raise
print('\n3. graceful degradation on CPU-only build')
if not has_cuda:
    try:
        det = sv.SenseVoiceEmotion(model_dir=MODEL.parent, engine='onnx',
                                  threads=1, providers='gpu', vad_enabled=True)
        info = det.device_info()
        check("gpu requested on CPU-only build stays on CPU",
              info.device == 'CPUExecutionProvider', info.device)
        check("fallback is reported in status text",
              'fell back' in info.describe(), info.describe())
        r = det.recognise(AUDIO)
        check("still transcribes after gpu request", r.ok and bool(r.text),
              repr(r.text[:60]))
    except Exception as exc:  # noqa: BLE001
        check("graceful degradation", False, repr(exc))
else:
    print('  skip  (CUDA build present; fallback path not exercised here)')

# 4. device choice does not change the *content* of the transcript
# (tokenization can render "Zonos" vs "Zono" differently across providers --
# a known int8/backend quirk -- so compare word sets with that swap tolerated).
def _words(t):
    return set(" ".join(str(t or "").lower().split()).split())

texts, ok = {}, True
KNOWN_SWAP = {'zono', 'zonos'}
for req in ('cpu', 'gpu', 'auto'):
    try:
        det = sv.SenseVoiceEmotion(model_dir=MODEL.parent, engine='onnx',
                                  threads=2, providers=req, vad_enabled=True)
        texts[req] = det.recognise(AUDIO).text
    except Exception as exc:  # noqa: BLE001
        texts[req] = f'ERROR: {exc}'

base = _words(texts['cpu'])
for req, txt in texts.items():
    w = _words(txt)
    if txt.startswith('ERROR'):
        ok = False
        continue
    if w == base:
        continue
    # Tolerate exactly one token differing between the int8 ("Zono") and
    # FP32/CUDA ("Zonos") renderings: the diff is the pair {zono, zonos}.
    diff = (w - base) | (base - w)
    if diff == {'zono', 'zonos'}:
        continue
    ok = False
    print(f'  note: {req} differs: {txt[:60]!r}')

check("all three settings produce equivalent transcripts",
      ok and all(texts.values()),
      str({k: v[:40] for k, v in texts.items()}))
check("transcription actually produced text", bool(texts.get('cpu')),
      repr(texts.get('cpu', '')[:60]))

# 5. sherpa engine is not claimed to use GPU
print('\n5. sherpa engine is not claimed to use GPU')
info = sv.BackendInfo(requested='gpu', device='CPUExecutionProvider',
                      backend='sherpa')
check("sherpa reports CPU", info.device == 'CPUExecutionProvider', info.device)
# sherpa has no ORT providers at all, so a "gpu" request cannot be honoured and
# must say so rather than implying a silent CUDA fallback.
check("sherpa explains it cannot use GPU",
      'sherpa' in info.describe() and 'CPU' in info.describe(),
      info.describe())

print('\n' + '=' * 60)
failed = [n for n, ok, _ in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')