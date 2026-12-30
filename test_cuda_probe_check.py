"""Test the CUDA usability probe and honest device reporting.

Covers the key regression: ORT lists CUDAExecutionProvider as active even when
cuDNN/cuBLAS are missing, falling back per-node to CPU. The plugin must not
report GPU in that case, and must explain why when it falls back.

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
# "usable" means CUDA executes kernels, not just that the build lists it.
# A GPU build with missing cuDNN still lists CUDAExecutionProvider but cannot
# run a kernel, which is exactly the silent-failure case we must not misreport.
def _cuda_usable_now() -> bool:
    try:
        return sv._cuda_usable(ort, ['CUDAExecutionProvider', 'CPUExecutionProvider']) is True
    except Exception:  # noqa: BLE001
        return False


has_cuda_usable = _cuda_usable_now()
print('ort', ort.__version__)
print('providers:', ort.get_available_providers())
print('CUDA actually usable:', has_cuda_usable)
print('has onnx pkg:', end=' ')
try:
    import onnx  # noqa: F401
    print(True)
except ImportError:
    print(False)
print()

# 1. probe returns a bool (not None) when onnx is available
print('1. probe is a boolean when onnx is importable')
try:
    import onnx  # noqa: F401
    r = sv._cuda_usable(ort, ['CUDAExecutionProvider', 'CPUExecutionProvider'])
    check("probe returns bool (not None)", isinstance(r, bool), repr(r))
except ImportError:
    print('  skip  (onnx not installed; probe returns None by design)')

# 2. when CUDA is genuinely absent, gpu request must report CPU + note
print('\n2. GPU requested but unusable -> honest CPU fallback')
# Simulate broken CUDA: pass only CPU providers so the probe cannot use CUDA.
be = sv._OnnxBackend(M, T, threads=1, providers='gpu')
if has_cuda_usable:
    # If CUDA works here, this test doesn't exercise the fallback (see test 3).
    print('  skip  (this environment has working CUDA; see test 3)')
else:
    check("gpu request reports CPU when CUDA unusable",
          be.device_info.device == 'CPUExecutionProvider',
          be.device_info.device)
    check("fallback carries a reason",
          'fell back' in be.device_info.describe(),
          be.device_info.describe())

# 3. When CUDA IS usable, gpu must report GPU with no bogus fallback
print('\n3. GPU usable -> reports GPU, no false fallback')
if has_cuda_usable:
    be = sv._OnnxBackend(M, T, threads=1, providers='gpu')
    check("gpu reports CUDAExecutionProvider",
          be.device_info.device == 'CUDAExecutionProvider',
          be.device_info.device)
    check("no bogus fallback when GPU works",
          'fell back' not in be.device_info.describe(),
          be.device_info.describe())
    check("probe agrees with reported device",
          sv._cuda_usable(ort, be.info.active) is True,
          'probe=True')
else:
    print('  skip  (CUDA not usable in this environment)')

# 4. CPU request always reports CPU, never GPU
print('\n4. cpu request reports CPU even if CUDA available')
be = sv._OnnxBackend(M, T, threads=1, providers='cpu')
check("cpu reports CPUExecutionProvider",
      be.device_info.device == 'CPUExecutionProvider',
      be.device_info.device)
check("cpu does not claim GPU",
      'cuda' not in be.device_info.describe().lower(),
      be.device_info.describe())

# 5. auto stays on CPU by default (documented behaviour)
print('\n5. auto defaults to CPU')
be = sv._OnnxBackend(M, T, threads=1, providers='auto')
check("auto reports CPU",
      be.device_info.device == 'CPUExecutionProvider',
      be.device_info.device)

# 6. Bug 1 regression: when CUDA is listed but the GPU session build raises
# (crashing DLL, error 126/13), the plugin must retry CPU and report it --
# it must not propagate the exception and leave the backend unusable.
print('\n6. GPU build raises -> graceful CPU retry, no exception')
real_is = ort.InferenceSession
real_avail = ort.get_available_providers
state = {'n': 0}


def flaky(model_path, sess_options=None, providers=None, **kw):
    state['n'] += 1
    if state['n'] == 1 and 'CUDAExecutionProvider' in str(providers):
        raise RuntimeError('simulated provider DLL crash (error 126)')
    return real_is(model_path, sess_options=sess_options,
                  providers=providers, **kw)


# Pretend CUDA is offered so the plugin actually attempts it, then fails it.
ort.get_available_providers = lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider']
ort.InferenceSession = flaky
try:
    be = sv._OnnxBackend(M, T, threads=1, providers='gpu')
    check("GPU build failure does not raise",
          True, f"{state['n']} attempts")
    check("falls back to CPU after GPU build crash",
          be.device_info.device == 'CPUExecutionProvider',
          be.device_info.device)
    check("retries the session (GPU then CPU)", state['n'] == 2,
          f"{state['n']} attempts")
    check("records the crash reason",
          'could not be built' in be.device_info.describe(),
          be.device_info.describe()[:80])
except Exception as exc:  # noqa: BLE001
    check("GPU build failure does not raise", False, repr(exc))
finally:
    ort.InferenceSession = real_is
    ort.get_available_providers = real_avail

print('\n' + '=' * 60)
failed = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')