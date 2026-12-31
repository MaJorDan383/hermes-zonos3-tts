"""Regression suite for the zonos3 TTS provider.

Run:  python tests_regress.py   (from the plugin directory, HERMES_HOME set)

Kept inside the plugin rather than in $TMPDIR: the scratch cleaner prunes idle
files after 24 h, and this suite is the only thing that catches the lifecycle
regressions it asserts (lease gating, engine-pid reporting, level safety).
"""
# pyright: reportOptionalMemberAccess=false, reportArgumentType=false, reportAttributeAccessIssue=false
# ^ module_from_spec()/spec.loader are Optional in the stubs; this is a script that
#   deliberately swaps module internals (api._state_path) to isolate the reader.
import importlib.util
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

HOME = Path(os.environ["HERMES_HOME"])
# The agent package used to live at $HERMES_HOME/hermes-agent; the desktop app
# now ships it inside the WindowsApps payload. Try both layouts.
def _find_agent_root() -> Path | None:
    cands = [HOME / "hermes-agent"]
    cands += sorted(
        Path(r"C:\Program Files\WindowsApps").glob(
            "NousResearchInc.HermesAgent_*/app/resources/agent-payload/hermes-agent"))
    for c in cands:
        if (c / "agent" / "tts_provider.py").is_file():
            return c
    return None

_agent_root = _find_agent_root()
if _agent_root is None:
    raise SystemExit("tests_regress: agent/tts_provider.py not found under "
                     f"{HOME} or the WindowsApps payload")
sys.path.insert(0, str(_agent_root))
PLUGIN = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("zreg", PLUGIN / "__init__.py")
m = importlib.util.module_from_spec(spec)
sys.modules["zreg"] = m
spec.loader.exec_module(m)

_emo_spec = importlib.util.spec_from_file_location("zreg_emotion", PLUGIN / "emotion.py")
_emo = importlib.util.module_from_spec(_emo_spec)
sys.modules["zreg_emotion"] = _emo
_emo_spec.loader.exec_module(_emo)

aspec = importlib.util.spec_from_file_location("zreg_api", PLUGIN / "dashboard" / "plugin_api.py")
api = importlib.util.module_from_spec(aspec)
aspec.loader.exec_module(api)

fails = []


def _pid_running_safe(pid: int) -> bool:
    """Local liveness probe, so this file does not reach into plugin internals."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        fn = getattr(m, "_pid_running", None)
        if callable(fn):
            return bool(fn(pid))
    except Exception:  # noqa: BLE001
        pass
    return False


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        fails.append(name)

print("== symbols are not spoken as names ==")
# The engine (and the model with normalization off) verbalizes punctuation:
# "2*8" -> "two asterisk eight", "a_b" -> "a underscore b". A spoken reply must
# not do that; "/" is the exception, because "slash" is how a path should read.
_strip = m._strip_symbol_names
check("asterisk dropped", "*args" not in _strip("Use *args") and "*" not in _strip("Use *args"),
      _strip("Use *args"))
check("underscore becomes a word break", _strip("snake_case_name") == "snake case name",
      _strip("snake_case_name"))
check("hash and pipe dropped", _strip("tag #1 and a | b") == "tag 1 and a b",
      _strip("tag #1 and a | b"))
check("slash is kept for the engine to say", _strip("Path C:/Users/Me") == "Path C:/Users/Me",
      _strip("Path C:/Users/Me"))
check("money and percent survive", _strip("Cost is $5.32 and 50%") == "Cost is $5.32 and 50%",
      _strip("Cost is $5.32 and 50%"))
check("arithmetic keeps its signs", _strip("3 + 4 = 7") == "3 + 4 = 7", _strip("3 + 4 = 7"))
check("a standalone sign is dropped", _strip("a + b") == "a b", _strip("a + b"))
check("a URL is not spelled out", _strip("See https://x/a?b=1 now.") == "See now.",
      _strip("See https://x/a?b=1 now."))
check("symbol-only text is left alone", _strip("***") == "***", _strip("***"))

RUNTIME = Path(os.environ.get("ZONOS3_RUNTIME")
               or Path.home() / "Github" / "ZONOS3-Mini" / "servers" / "ggml" / "build-cuda")

def supervisor(**kw):
    return m.EngineSupervisor(runtime_dir=RUNTIME,
                              model_dir=HOME / "models" / "zonos3-mini",
                              default_voice="Savannah", **kw)

sup = supervisor()
prov = m.Zonos3TTS(sup, dynamic_range=m._DEFAULT_DYNAMIC_RANGE,
                   expressive=m._DEFAULT_EXPRESSIVE,
                   volume_boost=m._DEFAULT_VOLUME_BOOST)
sup.ensure_up()

print("== voice resolution ==")
for name in ("Savannah", "Imogen", "Morgana", "Willow"):
    check(f"resolve {name}", bool(sup.resolve_voice(name)))
check("unknown voice -> None", sup.resolve_voice("NotARealVoice") is None)

print("\n== silence must not become a spoken turn ==")
# The bug this guards: SenseVoice has no no-speech output, so a muted mic decoded
# to a confident `我.` and it was delivered as a user message. The gate refuses
# the clip; an explicit language hint never suppressed it.
import tempfile as _tf
import wave as _wave

_sv = sys.modules.get("zonos3-tts.sensevoice") or __import__("sensevoice")


def _write_wav(samples, rate=16000):
    fh = _tf.NamedTemporaryFile(suffix=".wav", delete=False)
    fh.close()
    with _wave.open(fh.name, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.clip(np.asarray(samples) * 32768.0, -32768, 32767)
                      .astype(np.int16).tobytes())
    return fh.name


try:
    _det = _sv.SenseVoiceEmotion()
    if _det.is_available():
        _probes = []
        for _amp in (0, 100, 3000):
            _probes.append((f"noise{_amp}", np.random.randn(32000) * _amp / 32768.0))
        _probes.append(("zeros", np.zeros(32000)))
        for _name, _arr in _probes:
            _f = _write_wav(_arr)
            try:
                _r = _det.recognise(_f, language=2)  # `en` hint, which never helped
            finally:
                os.unlink(_f)
            check(f"{_name} reads as no speech", _r.no_speech and not _r.text,
                  f"no_speech={_r.no_speech} text={_r.text!r}")

        # The gate must not be so eager that it eats real utterances. A pure tone
        # burst has speech-like level modulation, unlike stationary noise.
        _t = np.arange(16000 * 2) / 16000
        _tone = 0.3 * np.sin(2 * np.pi * 180 * _t) * np.exp(-((_t % 0.5) ** 2) / 0.02)
        _f = _write_wav(_tone)
        try:
            check("a modulated tone is not classified as silence",
                  _sv._looks_like_speech(_tone.astype(np.float32)))
        finally:
            os.unlink(_f)
    else:
        print("  SKIP  sensevoice weights unavailable")

        # The gate itself is pure signal processing; still assert the decision on
        # synthetic input so the thresholds cannot silently invert.
        _t = np.arange(16000 * 2) / 16000
        _speechy = 0.3 * np.sin(2 * np.pi * 180 * _t) * np.exp(-((_t % 0.5) ** 2) / 0.02)
        check("stationary noise is speechless", not _sv._looks_like_speech(np.zeros(32000)))
        check("modulated tone is not speechless", _sv._looks_like_speech(_speechy.astype(np.float32)))
finally:
    pass

print("\n== english hint forbids CJK tokens ==")
# The language input alone still let a stray CJK piece win an English frame
# (`哇` for "wow", `面` for "I'm"). The mask removes them from the logits.
_vocab_p = Path(_det.model_dir) / "tokens.txt"
if _vocab_p.is_file():
    _voc = _sv._load_vocab(_vocab_p)
    _cjk = _sv._cjk_token_ids(_voc)
    _by_tok = {t: i for i, t in _voc.items()}
    _cjk_set = set(_cjk)
    check("english mask covers the CJK vocab", len(_cjk) > 10000, str(len(_cjk)))
    check("mask includes 我 and excludes ▁the",
          _by_tok.get("我") in _cjk_set and _by_tok.get("▁the") not in _cjk_set)
    _fake = np.full((2, len(_voc)), -8.0, dtype=np.float32)
    _fake[:, 0] = 0.0
    _fake[0, _by_tok["我"]] = 6.0
    _fake[0, _by_tok["▁the"]] = 4.0
    _zh = _sv._mask_cjk_logits(_fake.copy(), language=1, cjk_ids=_cjk)
    check("zh hint keeps the CJK token", int(_zh[0].argmax()) == _by_tok["我"])
    _en = _sv._mask_cjk_logits(_fake.copy(), language=2, cjk_ids=_cjk)
    check("en hint reroutes a CJK top token to the best Latin one",
          int(_en[0].argmax()) == _by_tok["▁the"])
    check("en hint leaves non-CJK frames alone", int(_en[1].argmax()) == 0)
else:
    print("  SKIP  tokens.txt missing:", _vocab_p)

print("\n== silero vad ==")
_vad_det = _sv.SenseVoiceEmotion()
_vad_path = Path(_vad_det.vad_model_path)
if _vad_path.is_file():
    try:
        _v = _sv.SileroVAD(_vad_path)
        _tr, _sg = _v.trim(np.zeros(16000))
        check("vad: digital silence -> no speech", _tr is None and _sg == [],
              f"{len(_sg)} seg")
        _rng = np.random.default_rng(7)
        _noise = (_rng.standard_normal(32000) * 0.01).astype(np.float32)
        _tr, _sg = _v.trim(_noise)
        check("vad: white noise -> no speech", _tr is None, f"{len(_sg)} seg")

        # Speech-shaped harmonics the VAD must keep, trimming the silence around.
        _t = np.arange(16000 * 2) / 16000
        _voice = np.zeros(16000 * 2, dtype=np.float32)
        for _f, _a in ((180, 0.5), (360, 0.25), (700, 0.15)):
            _voice += (_a * np.sin(2 * np.pi * _f * _t)).astype(np.float32)
        _voice *= ((_t % 0.5) < 0.35).astype(np.float32) * 0.4
        _tr, _sg = _v.trim(_voice)
        check("vad: speech-shaped signal found and trimmed",
              _tr is not None and len(_sg) >= 1 and len(_tr) < len(_voice),
              f"{len(_sg)} seg, {0 if _tr is None else len(_tr)} of {len(_voice)}")

        # Gate integration: silence is no_speech with the VAD on.
        _f = _write_wav(np.zeros(16000))
        try:
            _r = _vad_det.recognise(_f)
        finally:
            os.unlink(_f)
        check("vad: recognise(silence) -> no_speech",
              _r.no_speech and not _r.text, f"no_speech={_r.no_speech}")

        # A missing model must fall back to the heuristic, never fail.
        _fb = _sv.SenseVoiceEmotion(
            vad_model_path=str(_vad_path.with_name("definitely-missing.onnx")))
        _tr, _info = _fb._filter_samples(np.zeros(16000))
        check("vad: missing model falls back to the heuristic", _info is None)

        # A sub-500 ms one-word clip is rescued from the segmenter's context floor.
        _t2 = np.arange(int(0.18 * 16000)) / 16000
        _short = (0.3 * np.sin(2 * np.pi * 180 * _t2)
                  * np.exp(-((_t2 % 0.5) ** 2) / 0.02)).astype(np.float32)
        _tr, _info = _vad_det._filter_samples(_short)
        check("vad: short clip rescued, not eaten",
              _tr is not None and bool((_info or {}).get("rescued")), str(_info))

        # The warm decode must be able to bypass the gate or it never warms.
        import inspect as _inspect
        _sig = _inspect.signature(_sv._OnnxBackend.recognise)
        check("vad: warm decode can bypass the gate", "skip_gate" in _sig.parameters)
    except Exception as _e:  # noqa: BLE001 - a broken VAD must be visible as a fail
        check("vad suite ran", False, f"{type(_e).__name__}: {_e}")
else:
    print("  SKIP  silero vad model missing:", _vad_path)

print("\n== buffered synthesis ==")
out = Path(os.environ["TMPDIR"]) / "zreg_out.wav"
prov.synthesize("The quick brown fox jumps over the lazy dog.", str(out), voice="Savannah")
raw = out.read_bytes()
check("WAV written", len(raw) > 1000, f"{len(raw)} bytes")
with wave.open(str(out)) as w:
    rate = w.getframerate()
    a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
check("44.1 kHz header", rate == 44100, str(rate))
check("not silent", int(np.abs(a).max()) > 1000, f"peak {int(np.abs(a).max())}")
nz = np.nonzero(np.abs(a) > 32)[0]
check("front pad trimmed", nz.size > 0 and nz[0] / rate * 1000 < 80,
      f"{nz[0]/rate*1000:.0f} ms lead")

print("\n== streaming generator contract ==")
gen = prov.stream("Streaming works when the engine is warm.", voice="Savannah")
check("is a generator", hasattr(gen, "__next__"))
total = b"".join(gen)
check("int16-aligned", len(total) > 0 and len(total) % 2 == 0, f"{len(total)} bytes")
check("rate set to engine's", prov.stream_sample_rate == 44100, str(prov.stream_sample_rate))
check("audio real", len(total) > 20000, f"{len(total)//2} samples")
check("empty -> no chunks", list(prov.stream("", voice="Savannah")) == [])

print("\n== every detectable emotion has its equivalent steer ==")
# The contract: anything the pipeline can PRODUCE (detector labels plus
# escalation targets) must have a response stance AND a reply steer, every
# direction named must exist on the engine, and no two emotions may collapse to
# the same voice -- a table row that silently does nothing is the bug this
# guards against.
_all_emo = list(m.DETECTABLE_EMOTIONS)
_gaps = _emo.coverage_gaps(_all_emo)
check("guidance covers every emotion", not _gaps["guidance"], str(_gaps["guidance"]))
check("prosody covers every emotion", not _gaps["prosody"], str(_gaps["prosody"]))
check("every direction exists in _REPLY_DIRECTIONS", not _gaps["directions"],
      str(_gaps["directions"]))
check("no two emotions share one voice", not _gaps["collapsed"],
      str(_gaps["collapsed"]))

check("frustrated has an input-side steer",
      bool(m.emotion_controls("frustrated", 1.0)),
      str(m.emotion_controls("frustrated", 1.0)))
check("every non-neutral emotion steers the reply voice",
      all(_emo.reply_prosody(e, 0.8) for e in _all_emo if e != "neutral"),
      str([e for e in _all_emo if e != "neutral" and not _emo.reply_prosody(e, 0.8)]))
check("neutral stays unsteered", _emo.reply_prosody("neutral", 0.8) == {})

# Tempo used to sit in the table with no effect at all (reply_tempo had no
# caller). It is now folded into delivery.tempo, so a non-1.0 tempo must appear
# in the emitted controls.
_tempo_emitted = any("delivery.tempo" in _emo.reply_prosody(e, 1.0)
                     for e in _all_emo if _emo.REPLY_PROSODY.get(e, {}).get("tempo", 1.0) != 1.0)
check("reply tempo is actually emitted", _tempo_emitted)

print("\n== emotion pools: more than one direction per detection ==")
# SenseVoice emits 7 labels but the engine accepts 23 directions. The pools make
# the extra ones reachable, so a repeated affect is not one fixed voice.
_poolless = [e for e in _all_emo
             if e != "neutral" and not _emo._POOLS.get(e, {}).get("directions")]
check("every non-neutral emotion has a pool", not _poolless, str(_poolless))

check("turn 0 uses the reasoned default",
      _emo.choose_direction("frustrated", turn=0, intensity=0.8)[0]
      == _emo._POOLS["frustrated"]["directions"][0])

_variants = {_emo.choose_direction("frustrated", previous="frustrated",
                                  turn=t, intensity=0.8)[0] for t in range(1, 9)}
check("a repeated affect rotates through its pool", len(_variants) >= 2, str(sorted(_variants)))

check("high intensity does NOT switch rotation off",
      len({_emo.choose_direction("angry", previous="angry", turn=t, intensity=1.0)[0]
           for t in range(1, 9)}) >= 2)

# Avoid-list is load-bearing: these directions agree with the user's affect and
# make it worse, so rotation must never reach them.
_bad = []
for _e, _p in _emo._POOLS.items():
    for _t in range(40):
        for _i in (0.05, 0.5, 0.95):
            for _pv in (None, "angry", "sad", "frustrated", _e):
                _d = _emo.choose_direction(_e, previous=_pv, turn=_t, intensity=_i)[0]
                if _d in (_p.get("avoid") or []):
                    _bad.append(("AVOID", _e, _d))
                elif _d and _d not in _p["directions"]:
                    _bad.append(("OUT", _e, _d))
check("rotation never picks an avoided direction", not _bad, str(_bad[:4]))

check("history shifts where the rotation starts",
      [_emo.choose_direction("frustrated", previous=p, turn=t, intensity=0.7)[0]
       for t in range(1, 4) for p in ("angry",)]
      != [_emo.choose_direction("frustrated", previous=None, turn=t, intensity=0.7)[0]
          for t in range(1, 4)])

_seq = [_emo.choose_direction("sad", previous="fearful", turn=t, intensity=0.6)[0]
        for t in range(6)]
check("choice is deterministic",
      _seq == [_emo.choose_direction("sad", previous="fearful", turn=t, intensity=0.6)[0]
               for t in range(6)])

check("every chosen direction resolves on the engine",
      all(_emo.choose_direction(e, previous=p, turn=t, intensity=0.5)[0]
          in _emo._REPLY_DIRECTIONS
          for e in _all_emo if e != "neutral"
          for p in (None, "angry") for t in (0, 1, 4)))

print("\n== the reply settles across sentences ==")
# steer_release is null on this bundle, so "meet then settle" cannot happen inside
# one utterance -- only across the reply. The opening sentence must carry the full
# stance and later ones must release toward the plain voice.
_f = m._SETTLE_FACTORS
check("settle starts at full stance", _f[0] == 1.0, str(_f))
check("settle strictly decreases", all(a > b for a, b in zip(_f, _f[1:])), str(_f))
check("settle ends nearer plain than start", _f[-1] < 0.5, str(_f))

_st = _emo.reply_prosody("angry", 1.0)
_scaled = {k: round(v * _f[1], 3) for k, v in _st.items()}
check("scaling an armed stance reduces it",
      all(abs(_scaled[k]) <= abs(_st[k]) for k in _st), f"{_st} -> {_scaled}")

print("\n== raw steers are opt-in (they 400 without embedding mode) ==")
check("sad emits no raw steer by default",
      not any(k.startswith(("pitch.", "texture.")) for k in _emo.reply_prosody("sad", 1.0)),
      str(_emo.reply_prosody("sad", 1.0)))
check("sad emits its raw steer when allowed",
      any(k.startswith("pitch.") for k in _emo.reply_prosody("sad", 1.0, allow_raw=True)),
      str(_emo.reply_prosody("sad", 1.0, allow_raw=True)))

print("\n== counter-affects contradict the user's affect ==")
# A counter that agrees with the user is worse than none: disappointed as the
# answer to frustration conceded that things were hopeless.
check("frustration is answered with resolve, not regret",
      _emo.REPLY_PROSODY["frustrated"]["secondary"]["direction"] == "proud",
      str(_emo.REPLY_PROSODY["frustrated"]["secondary"]))
check("frustration speeds up rather than hushing",
      _emo.REPLY_PROSODY["frustrated"]["tempo"] > 1.0,
      str(_emo.REPLY_PROSODY["frustrated"]["tempo"]))
check("surprise arrives at clarity, not curiosity",
      _emo.REPLY_PROSODY["surprised"]["emotion"] == "realizing",
      str(_emo.REPLY_PROSODY["surprised"]))

print("\n== prosody + emotion are level-safe ==")
ctrl = m.emotion_controls("happy", 2.0)
check("emotion cap applied",
      all(abs(v) <= 0.9 for k, v in ctrl.items() if k.startswith("emotions.")), str(ctrl))
check("no mood coords in presets",
      not any(k.startswith("mood.") for c in m.EMOTION_CONTROLS.values() for k in c))
check("expressive off by default", m._DEFAULT_EXPRESSIVE == 0.0)
check("neutral sends no controls", m.emotion_controls("neutral", 1.0) == {})

print("\n== Read replies aloud switch feeds a warm lease ==")
# The composer toggle is a machine-level preference, and the host's tts-lease
# only warms the CONFIGURED tts.provider, so the plugin mirrors the switch itself.
_ra_old = (m._read_aloud_pref_path, m._voice_auto_tts_default)
_ra_tmp = api._state_path().parent / f"_zreg_prefs_{os.getpid()}.json"
try:
    def _scribe(values):
        _ra_tmp.write_text(json.dumps({"version": 1, "revision": 1, "values": values}),
                           encoding="utf-8")

    m._read_aloud_pref_path = lambda: _ra_tmp
    _scribe({"hermes.desktop.autoSpeakReplies": "true"})
    check("pref true reads as selected", m._read_aloud_selected() is True)
    _scribe({"hermes.desktop.autoSpeakReplies": "false"})
    check("pref false reads as not selected", m._read_aloud_selected() is False)
    _scribe({"hermes.desktop.autoSpeakReplies": "TRUE"})
    check("pref value is case-insensitive", m._read_aloud_selected() is True)
    _scribe({})
    for _fallback in (True, False):
        m._voice_auto_tts_default = lambda fb=_fallback: fb
        check(f"missing key falls back to voice.auto_tts={_fallback}",
              m._read_aloud_selected() is _fallback)
    _ra_tmp.write_text("not json", encoding="utf-8")
    m._voice_auto_tts_default = lambda: True
    check("corrupt store also falls back", m._read_aloud_selected() is True)
finally:
    m._read_aloud_pref_path, m._voice_auto_tts_default = _ra_old
    _ra_tmp.unlink(missing_ok=True)

print("\n== engine pid reporting ==")
engine_pid = sup._engine_pid()
check("engine pid is the SERVER's, not this host's",
      engine_pid > 0 and engine_pid != os.getpid(),
      f"engine={engine_pid} host={os.getpid()}")
rec = json.loads(sup._owner_file().read_text(encoding="utf-8"))
# Three legitimate shapes:
#   1. this process spawned it        -> owner == us
#   2. it ADOPTED a peer's engine     -> owner == a LIVE peer
#   3. the record is a fossil         -> owner is a dead pid; _engine_owner_pid()
#      correctly reports None and the engine is adoptable. Asserting shape 1 alone
#      failed 2 and 3, both of which are correct behaviour.
_owner = rec.get("owner_pid")
_owner_alive = _pid_running_safe(_owner)
# The invariant that matters: the record names the engine actually running, and
# the supervisor's ownership view is coherent -- either a live owner (us or a
# peer) or None, meaning the fossil is adoptable. Not "owner must be me", which
# only held when the suite happened to spawn the engine itself.
_resolved = sup._engine_owner_pid()
check("owner record names the running engine",
      rec.get("engine_pid") == engine_pid,
      f"record={rec.get('engine_pid')} actual={engine_pid}")
check("ownership resolves coherently",
      _resolved == os.getpid() or _resolved == _owner or _resolved is None,
      f"owner={_owner} ({'us' if _owner == os.getpid() else 'live peer' if _owner_alive else 'dead/fossil'}) "
      f"resolved={_resolved}")
st = api.status()
check("/status reports loaded with the engine pid",
      st.get("tts") == "warm" and st.get("pid") == engine_pid,
      f"{st.get('tts')}/{st.get('pid')}")


print("\n== a live non-engine pid must not read as a resident engine ==")
fake = api._state_path().parent / f"_zreg_fake_{os.getpid()}.json"
fake.write_text(json.dumps({"agent_pid": os.getpid(), "tts": "warm",
                            "pid": os.getpid(), "updated_at": time.time(),
                            "tts_leased": 0, "unload_after": 600}), encoding="utf-8")
try:
    # Point the reader at only this file so the live writers cannot mask it.
    real = api._state_path
    api._state_path = lambda: fake
    seen = api.status()
    check("host pid is not treated as an engine", seen.get("pid") in (0, engine_pid),
          f"pid={seen.get('pid')}")
finally:
    api._state_path = real
    fake.unlink(missing_ok=True)

print("\n== lease + unload lifecycle ==")
# "May this process stop the engine?" is True when it spawned it, and True when
# the recorded owner is dead. A live FOREIGN owner correctly answers False --
# that is the shared-engine guard, not a failure. Asserting the bare True only
# held when the suite happened to spawn the engine itself.
_can = sup._can_stop_engine()
_owner_rec = sup._engine_owner_pid()
check("spawner may stop its own engine",
      _can or (_owner_rec is not None and _owner_rec != os.getpid()),
      f"can_stop={_can} owner={_owner_rec} ({'live peer' if _owner_rec else 'us/none'})")
sup._held = False
sup.release()
check("release() arms an idle timer with no lease", sup._idle_timer is not None)
sup._cancel_timer_locked()

sup._held = False
sup._lease_sources.add("read-aloud")
sup.release()
check("host release does not drop a read-aloud hold",
      sup._held and sup._idle_timer is None,
      f"held={sup._held} timer={sup._idle_timer is not None}")
sup._held = False

print("\n== dead owner must not block unloading ==")
rec = json.loads(sup._owner_file().read_text(encoding="utf-8"))
rec["owner_pid"] = 999999
sup._owner_file().write_text(json.dumps(rec), encoding="utf-8")
saved_proc = sup._proc
sup._proc = None
try:
    check("a dead owner does not wedge unload", sup._can_stop_engine())
finally:
    sup._proc = saved_proc

print("\n== idle unload actually frees the engine ==")
# This section STOPS the engine to prove the idle path works. That is legitimate
# only if the suite puts back what it found: running against the user's live
# install, the old version left their TTS dead and their VRAM freed without
# warning (it did, twice). Capture beforehand and restore afterwards.
_engine_was_up = api._engine_running()
sup.unload_after = 2.0
sup._held = False
sup._cancel_timer_locked()
sup.arm_if_orphaned()
for _ in range(40):
    if not api._engine_running():
        break
    time.sleep(0.5)
check("engine unloaded on its own", not api._engine_running())
st = api.status()
check("/status reports unloaded", st.get("tts") == "unloaded" and not st.get("pid"),
      f"{st.get('tts')}/{st.get('pid')}")

if _engine_was_up:
    print("\n== restoring the engine this suite stopped ==")
    try:
        sup.ensure_up()
        check("engine restored to its prior state", api._engine_running())
    except Exception as _exc:  # noqa: BLE001 - report, do not hide
        check("engine restored to its prior state", False, f"{type(_exc).__name__}: {_exc}")

print("\n== emotion tools accept the registry's dispatch shape ==")
# The registry calls ``handler(args_dict, **context)`` — the schema arguments
# arrive as ONE positional dict, never as keywords. Handlers declared as
# ``def tool(audio_path="", ...)`` therefore failed at runtime with
# "takes 0 positional arguments but 1 was given" while every manifest check
# passed, because nothing exercised the call shape. Fake pipeline: no engine,
# no side effects.
class _Ctx:
    def __init__(self):
        self.tools = {}

    def register_tool(self, name, toolset, schema, handler, **kw):
        self.tools[name] = handler


class _Prov:
    def __init__(self):
        self.cleared = 0

    def clear_emotion(self):
        self.cleared += 1


class _Pipe:
    def __init__(self):
        self.provider = _Prov()
        self.seen = []

    def observe_audio(self, p):
        self.seen.append(str(p))
        return {"ok": True, "emotion": "happy", "intensity": 1.2, "text": "probe"}

    def snapshot(self):
        return {"emotion": "happy", "intensity": 1.2, "pending": True}


_ctx, _pipe = _Ctx(), _Pipe()
m._register_emotion_tools(_ctx, _pipe)
check("both emotion tools registered",
      set(_ctx.tools) == {"sensevoice_emotion", "voice_emotion_state"}, str(sorted(_ctx.tools)))
_state = json.loads(_ctx.tools["voice_emotion_state"]({}, task_id="t1", session_id="s1"))
check("voice_emotion_state survives a positional args dict",
      _state.get("ok") is True and _state.get("emotion") == "happy", str(_state))
_wav = _write_wav([0.2] * 4000)
_emo = json.loads(_ctx.tools["sensevoice_emotion"]({"audio_path": str(_wav)}, task_id="t1"))
check("sensevoice_emotion reads audio_path from the args dict",
      _emo.get("ok") is True and _pipe.seen[-1] == str(_wav), str(_emo))
_clr = json.loads(_ctx.tools["sensevoice_emotion"]({"clear": True}))
check("clear flag honoured through the args dict",
      _clr.get("cleared") is True and _pipe.provider.cleared == 1, str(_clr))
_miss = json.loads(_ctx.tools["sensevoice_emotion"]({}))
check("missing audio_path is a clean error, not a TypeError",
      _miss.get("ok") is False and "audio_path" in _miss.get("error", ""), str(_miss))

print()
if fails:
    print("FAILURES:", fails)
    sys.exit(1)
print("PASS no regressions")
