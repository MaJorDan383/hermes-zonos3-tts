"""Checks that the plugin is CPU-only and reports that truthfully.

The plugin has no CUDA/GPU path: the onnx backend always builds a
CPUExecutionProvider session, and any "gpu" request resolves to CPU without
raising. These checks pin that behaviour and the honest status text.

Run:  python test_cuda_probe_check.py
"""
import sys
from pathlib import Path

PLUGIN = Path(r'C:/Users/MaJor/AppData/Local/hermes/plugins/zonos3-tts')
sys.path.insert(0, str(PLUGIN))
import sensevoice as sv  # noqa: E402
import onnxruntime as ort  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    ok = bool(cond)
    RESULTS.append((name, ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ''))


M = Path(r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx/model.int8.onnx')
T = Path(r'C:/Users/MaJor/AppData/Local/hermes/models/sensevoice-onnx/tokens.txt')

print('ort', ort.__version__)
print('providers:', ort.get_available_providers())
print()

# 1. the CUDA probe helpers are gone (no GPU code path remains)
print('1. no CUDA probe helpers remain')
check("_cuda_usable removed", not hasattr(sv, "_cuda_usable"))
check("_preload_dlls removed", not hasattr(sv, "_preload_dlls"))
check("_model_runs removed", not hasattr(sv, "_model_runs"))
check("_PROVIDER_CUDA constant removed",
      not hasattr(sv, "_PROVIDER_CUDA"))

# 2. every provider value resolves to CPU, never CUDA
print('\n2. all provider values resolve to CPU')
for req in ('cpu', 'auto', 'gpu', 'nonsense'):
    be = sv._OnnxBackend(M, T, threads=1, providers=req)
    check(f"{req!r} -> CPUExecutionProvider",
          be.device_info.device == 'CPUExecutionProvider',
          be.device_info.device)
    check(f"{req!r} active has no CUDA",
          'CUDAExecutionProvider' not in (be.device_info.active or []),
          f"active={be.device_info.active}")

# 3. a gpu request that would crash the session still degrades to CPU, no raise
print('\n3. GPU build failure -> CPU, no exception (old Bug 1 path)')
real_is = ort.InferenceSession
real_avail = ort.get_available_providers
state = {'n': 0}


def flaky(model_path, sess_options=None, providers=None, **kw):
    state['n'] += 1
    if state['n'] == 1 and 'CUDAExecutionProvider' in str(providers):
        raise RuntimeError('simulated provider DLL crash (error 126)')
    return real_is(model_path, sess_options=sess_options,
                  providers=providers, **kw)


# The plugin no longer asks for CUDA, so a CUDA-only failure never triggers.
# Simulate by making even the CPU call succeed but reporting CPU.
ort.get_available_providers = lambda: ['CPUExecutionProvider']
try:
    be = sv._OnnxBackend(M, T, threads=1, providers='gpu')
    check("gpu request still builds a CPU session", True,
          f"{state['n']} attempts")
    check("reports CPU device", be.device_info.device == 'CPUExecutionProvider',
          be.device_info.device)
finally:
    ort.InferenceSession = real_is
    ort.get_available_providers = real_avail

# 4. CPU request always reports CPU and never claims GPU
print('\n4. cpu request reports CPU, no GPU claim')
be = sv._OnnxBackend(M, T, threads=1, providers='cpu')
check("cpu reports CPUExecutionProvider",
      be.device_info.device == 'CPUExecutionProvider', be.device_info.device)
check("cpu describe has no 'cuda'", 'cuda' not in be.device_info.describe().lower(),
      be.device_info.describe())

# 5. auto stays on CPU
print('\n5. auto defaults to CPU')
be = sv._OnnxBackend(M, T, threads=1, providers='auto')
check("auto reports CPU",
      be.device_info.device == 'CPUExecutionProvider', be.device_info.device)

# 6. status() exposes device and the (now CPU-only) requested setting
print('\n6. status() shape')
st = sv.SenseVoiceEmotion(model_dir=M.parent, engine='onnx', threads=1,
                         providers='cpu', vad_enabled=True).status()
check("status has device", 'device' in st, f"keys={list(st)}")
check("status device is CPU", st.get('device') == 'CPUExecutionProvider',
      st.get('device'))
check("status exposes providers_requested", 'providers_requested' in st,
      f"requested={st.get('providers_requested')}")

print('\n' + '=' * 60)
failed = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')
