"""Focused checks that the onnx STT backend runs on the CPU only.

The plugin has no GPU path: the int8 export is latency-bound and CUDA buys
nothing on utterances this size, so ``providers`` no longer moves the session
off the CPU. These checks pin that behaviour and that transcription still
works.

Run:  python test_providers_check.py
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


print(f"ort {ort.__version__}; providers={ort.get_available_providers()}\n")

# 1. resolution: everything maps to the CPU provider, never CUDA
print('1. provider resolution always -> CPU')
cases = ('auto', 'cpu', 'gpu', 'nonsense')
for req in cases:
    try:
        info = sv._resolve_providers(ort, req)
        check(f"resolve {req!r} -> CPUExecutionProvider",
              info.device == 'CPUExecutionProvider', f"got {info.device}")
        check(f"resolve {req!r} never asks for CUDA",
              sv._PROVIDER_CPU in (info.active or [])
              and 'CUDAExecutionProvider' not in (info.active or []),
              f"active={info.active}")
    except Exception as exc:  # noqa: BLE001
        check(f"resolve {req!r}", False, repr(exc))

# 2. session builds and reports CPU
print('\n2. session device reporting')
for req in cases:
    try:
        be = sv._OnnxBackend(MODEL, TOKENS, threads=1, providers=req)
        check(f"session {req!r} device == CPUExecutionProvider",
              be.device_info.device == 'CPUExecutionProvider',
              f"got {be.device_info.device}")
        check(f"session {req!r} no GPU claim",
              'cuda' not in be.device_info.describe().lower(),
              be.device_info.describe())
    except Exception as exc:  # noqa: BLE001
        check(f"session {req!r} builds", False, repr(exc))

# 3. a stale gpu request still transcribes and reports CPU (no raise)
print('\n3. gpu request does not raise; still transcribes on CPU')
try:
    det = sv.SenseVoiceEmotion(model_dir=MODEL.parent, engine='onnx',
                              threads=1, providers='gpu', vad_enabled=True)
    info = det.device_info()
    check("gpu request reports CPU", info.device == 'CPUExecutionProvider',
          info.device)
    check("status text says CPU, not CUDA",
          'cuda' not in info.describe().lower(), info.describe())
    r = det.recognise(AUDIO)
    check("still transcribes after gpu request", r.ok and bool(r.text),
          repr((r.text or '')[:60]))
except Exception as exc:  # noqa: BLE001
    check("gpu request handled gracefully", False, repr(exc))

# 4. transcript is correct and consistent
print('\n4. transcription produces the expected text')
try:
    det = sv.SenseVoiceEmotion(model_dir=MODEL.parent, engine='onnx',
                              threads=2, providers='cpu', vad_enabled=True)
    r = det.recognise(AUDIO)
    check("transcript is non-empty", bool(r.text and r.text.strip()),
          repr((r.text or '')[:60]))
    check("transcript mentions the known phrase",
          'graphics card' in (r.text or '').lower(),
          repr((r.text or '')[:80]))
except Exception as exc:  # noqa: BLE001
    check("transcription", False, repr(exc))

# 5. sherpa engine is CPU-only and does not claim GPU
print('\n5. sherpa engine reports CPU')
info = sv.BackendInfo(requested='cpu', device='CPUExecutionProvider',
                     backend='sherpa')
check("sherpa reports CPU", info.device == 'CPUExecutionProvider', info.device)
check("sherpa describe says CPU",
      'cpuexecutionprovider' in info.describe().lower()
      and 'cuda' not in info.describe().lower(),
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
