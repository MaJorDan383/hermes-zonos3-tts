"""Verify the audio.cpp GPU STT backend and its wiring.

Covers: the _AudioCppBackend class (multipart POST, control-token stripping,
language mapping), detector dispatch (audiocpp_base_url selects the remote
backend, is_available/status/preload behave), and the __init__.py wiring
(stt_device + audiocpp_url settings). Includes an offline stub-HTTP-server
test so the POST path is exercised without the real audio.cpp server; the
live-endpoint check is skipped when no server is listening.

Run:  python test_audiocpp_check.py
"""
import inspect
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PLUGIN = Path(r'C:/Users/MaJor/AppData/Local/hermes/plugins/zonos3-tts')
sys.path.insert(0, str(PLUGIN))

import sensevoice as sv  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    ok = bool(cond)
    RESULTS.append((name, ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ''))


# ---------------------------------------------------------------- unit pieces

check("_AudioCppBackend exists", hasattr(sv, "_AudioCppBackend"))
check("_strip_control_tokens exists", hasattr(sv, "_strip_control_tokens"))
check("_language_code exists", hasattr(sv, "_language_code"))

check("strip removes <|...|> tokens",
      sv._strip_control_tokens("<|HAPPY|>hello <|Speech|> world") == "hello  world")
check("strip leaves plain text",
      sv._strip_control_tokens("plain text") == "plain text")
check("language id 2 -> en", sv._language_code(2) == "en")
check("language id 0 -> auto", sv._language_code(0) == "auto")
check("language id 22 -> nospeech", sv._language_code(22) == "nospeech")
check("unknown language id -> auto", sv._language_code(999) == "auto")

# ------------------------------------------------- stub-server POST round trip

CAPTURED = {}


class _StubHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        CAPTURED["path"] = self.path
        CAPTURED["ctype"] = self.headers.get("Content-Type", "")
        CAPTURED["body"] = body
        resp = json.dumps({"text": "<|NEUTRAL|>stub transcript"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, *a):  # silence
        pass


stub = HTTPServer(("127.0.0.1", 0), _StubHandler)
stub_port = stub.server_address[1]
threading.Thread(target=stub.serve_forever, daemon=True).start()

wav_path = Path(sv.tempfile.gettempdir()) / "sv_stub_test.wav"
wav_path.write_bytes(sv._silence_wav(seconds=0.2))

backend = sv._AudioCppBackend(f"http://127.0.0.1:{stub_port}")
res = backend.recognise(wav_path, language=2, ffmpeg=None, skip_gate=False)
check("stub POST hit /v1/audio/transcriptions",
      CAPTURED.get("path") == "/v1/audio/transcriptions", CAPTURED.get("path", ""))
check("multipart content type", CAPTURED.get("ctype", "").startswith("multipart/form-data"))
check("body carries the model field", b'name="model"' in CAPTURED.get("body", b""))
check("body carries the language field", b'name="language"' in CAPTURED.get("body", b"")
      and b"en" in CAPTURED.get("body", b""))
check("body carries the wav bytes", wav_path.read_bytes() in CAPTURED.get("body", b""))
check("transcript parsed", res.ok and res.text == "stub transcript", res.text)
check("control tokens stripped from transcript", "<|" not in res.text)
check("intensity is None for remote backend", res.intensity is None)

# empty text -> no_speech envelope
class _EmptyHandler(_StubHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        resp = json.dumps({"text": ""}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

stub2 = HTTPServer(("127.0.0.1", 0), _EmptyHandler)
threading.Thread(target=stub2.serve_forever, daemon=True).start()
b2 = sv._AudioCppBackend(f"http://127.0.0.1:{stub2.server_address[1]}")
r2 = b2.recognise(wav_path)
check("empty transcript -> no_speech", r2.no_speech and r2.ok)

# dead endpoint -> error envelope, never an exception
b3 = sv._AudioCppBackend("http://127.0.0.1:1")
r3 = b3.recognise(wav_path)
check("dead endpoint -> error result (no raise)", (not r3.ok) and r3.error)

# ------------------------------------------------------------- detector wiring

det = sv.SenseVoiceEmotion(audiocpp_base_url="http://127.0.0.1:9")
check("audiocpp_base_url stored", det._audiocpp_base_url == "http://127.0.0.1:9")
check("is_available True with remote backend (no local weights needed)",
      det.is_available())
be = det._get_backend()
check("_get_backend returns _AudioCppBackend", isinstance(be, sv._AudioCppBackend))
st = det.status()
check("status backend=audiocpp", st.get("backend") == "audiocpp")
check("status exposes endpoint", st.get("audiocpp_endpoint") == "http://127.0.0.1:9")
info = det.device_info()
check("device_info reports gpu requested", info.requested == "gpu")
check("device_info backend audiocpp", info.backend == "audiocpp")

# preload must be a no-op for the remote backend (no local ORT session built)
det.preload(delay=0)
import time
time.sleep(0.3)
check("preload skipped for remote backend", det._backend is None or
      isinstance(det._backend, sv._AudioCppBackend))

# default construction stays local/onnx
det2 = sv.SenseVoiceEmotion()
check("default has no audiocpp url", det2._audiocpp_base_url is None)
check("default is_available follows local weights",
      det2.is_available() == (det2.model_path.is_file() and det2.tokens_path.is_file()))

# ------------------------------------------------------------- plugin wiring

plugin_src = (PLUGIN / "__init__.py").read_text(encoding="utf-8")
check("__init__ reads stt_device setting", '"stt_device"' in plugin_src)
check("__init__ reads audiocpp_url setting", '"audiocpp_url"' in plugin_src)
check("__init__ passes audiocpp_base_url", "audiocpp_base_url=_ac_url" in plugin_src)
check("stt_device accepts gpu and audiocpp",
      '("gpu", "audiocpp")' in plugin_src)

sig = inspect.signature(sv.SenseVoiceEmotion.__init__)
check("SenseVoiceEmotion accepts audiocpp_base_url",
      "audiocpp_base_url" in sig.parameters)

# ------------------------------------------------------------- live endpoint

import urllib.request
import urllib.error
LIVE = "http://127.0.0.1:18160"
try:
    urllib.request.urlopen(LIVE + "/health", timeout=2)
    live_ok = True
except Exception:
    live_ok = False

if live_ok:
    det_live = sv.SenseVoiceEmotion(audiocpp_base_url=LIVE)
    sample = Path(r"C:/Users/MaJor/AppData/Local/hermes/cache/scratch/neutral_16k.wav")
    if sample.is_file():
        r = det_live.recognise(sample)
        check("live endpoint transcribes", r.ok and len(r.text) > 10, r.text[:60])
    else:
        print("  SKIP  live endpoint transcribe (sample missing)")
else:
    print("  SKIP  live endpoint check (no audio.cpp server on 18160)")

print('\n' + '=' * 60)
failed = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    print('FAILED:')
    for n in failed:
        print('  -', n)
    sys.exit(1)
print('ALL CHECKS PASSED')