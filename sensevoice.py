"""SenseVoice-small speech recognition for the ZONOS3 voice loop.

Runs the **int8 ONNX export** of SenseVoice-small (``model.int8.onnx`` +
``tokens.txt``, ~239 MB) on CPU through ``onnxruntime``, so no PyTorch checkpoint
is loaded and no second runtime is needed. The weights are looked up in

* an explicit ``model_dir`` / ``sensevoice_model_dir`` setting,
* ``$SENSEVOICE_ONNX_DIR``,
* ``$HERMES_HOME/models/sensevoice-onnx`` (what ``scripts/setup_sensevoice.py``
  fills — the standalone install, next to the ZONOS3 GGUF weights),
* the legacy ``~/.dsh/speech-to-text/sensevoice/models/sensevoice-onnx`` copy,

first match wins. Two backends drive the same two files:

``onnx`` (default)
    A bare ``onnxruntime`` session plus the Kaldi-style frontend reproduced in
    NumPy below (80 mel, LFR 7/6). No extra dependency at all — ``onnxruntime``
    is already a Hermes dependency — and it is the only backend that exposes the
    CTC **posteriors**, i.e. the margin-based ``intensity`` dial. Measured
    end-to-end here (decode + infer): 354 ms for a 3 s clip, 537 ms for 5 s.

``sherpa``
    sherpa-onnx, a small C++ runtime with the SenseVoice CTC frontend built in
    (``pip install sherpa-onnx``, 28 MB, CPU only). Its feature extractor, thread
    pool and CTC collapse are native, which made it ~3x faster on *inference
    alone* (105 ms vs 414 ms for a 3 s clip); once audio decoding and process
    overhead are included the two engines measure the same, so it is opt-in. It
    reports the emotion label but not the posteriors, so no ``intensity``.

Both backends emit the same :class:`EmotionResult`.

Execution device
----------------
The ``onnx`` backend always runs on the CPU (``CPUExecutionProvider``). The
int8 export is latency-bound — GPU buys nothing on utterances this size and
building a CUDA context costs seconds — so it has no GPU path. The GPU route
is the separate ``audiocpp`` backend (``stt_device=gpu``): SenseVoice in an
audio.cpp server process on Vulkan/CUDA, reached over HTTP. If the requested
device cannot be used the session reports the truth through
:class:`BackendInfo.device`, so status and logs never claim a device that is
not running the inference. (The ``onnxruntime`` build Hermes ships is
CPU-only; ``onnxruntime-gpu`` is not used anywhere.)

Why this needs no tokenizer
--------------------------
SenseVoice-small is a FunASR SAN-M encoder with a CTC head. The emotion is not a
separate classifier: the model emits **control tokens** inside its own CTC
output — ``<|HAPPY|>``, ``<|SAD|>``, ``<|ANGRY|>``, ``<|NEUTRAL|>``,
``<|FEARFUL|>``, ``<|DISGUSTED|>``, ``<|SURPRISED|>``, ``<|EMO_UNKNOWN|>`` — plus
audio-event tags (``<|Speech|>``, ``<|Laughter|>``, ``<|Applause|>``, ``<|Cry|>``,
``<|Cough|>`` …). They live in the last ~170 rows of ``tokens.txt``. So one
forward pass yields transcript *and* affect: no second model, no extra VRAM.

``text_norm`` is a token id, not a flag
---------------------------------------
The exported graph takes ``language`` and ``text_norm`` as **int32 token ids**
resolved through an embedding table, not booleans. ``text_norm`` must be the id
of ``<|withitn|>`` (14 in this vocabulary) to get inverse text normalisation —
digits, punctuation, capitalisation. The obvious-looking ``1`` selects
``<|woitn|>``, which strips all of that: it returns ``fifty pieces of code``
instead of ``50 pieces of code.``, and drops the sentence-final period in CJK.
Out-of-range values crash inside the graph's Gather (e.g. 16).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import urllib.request
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

SR = 16000

# Execution provider, as onnxruntime names it. The plugin runs the int8 export
# on the CPU only: it is latency-bound and GPU buys nothing on utterances this
# size, so there is no CUDA path to validate or degrade from.
_PROVIDER_CPU = "CPUExecutionProvider"


@dataclass
class BackendInfo:
    """What the live session is actually running on.

    ``device`` is the ORT execution provider the session is running on. The
    ``onnx`` backend is CPU-only by design, so this is always
    ``CPUExecutionProvider``; the field is kept (rather than removed) so callers
    and status output keep a stable shape and can show the truth if a backend
    ever reports something else. ``active`` lists the providers handed to ORT.
    """

    requested: str = "cpu"
    device: str = _PROVIDER_CPU
    backend: str = "onnx"
    note: str = ""
    # Providers handed to ORT. The plugin always builds a CPU-only session, so
    # this is the CPU provider; kept for introspection/status.
    active: list[str] = field(default_factory=lambda: [_PROVIDER_CPU])

    def describe(self) -> str:
        """One-line, truthful description for logs and status.

        ``device`` is only authoritative once a session has been built (the
        backend calls :meth:`_build_session` for that). Before that it is the
        default CPU provider, which is accurate here because the plugin has no
        GPU path to fall back from.
        """
        return f"{self.backend} on {self.device.lower()}"


class AudioDecodeError(RuntimeError):
    """Audio could not be turned into samples (empty, truncated, not audio).

    Distinct from a generic RuntimeError so the STT envelope can report a message
    the caller can act on instead of ffmpeg's internal diagnostics.
    """


def _silence_wav(seconds: float = 0.5, rate: int = SR) -> bytes:
    """A minimal mono 16-bit PCM WAV of silence, for warming a backend.

    Built in-process rather than shelled out to ffmpeg, so a preload has no
    external dependency and cannot fail on a host without ffmpeg on PATH.
    """
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * max(0.05, float(seconds))))
    return buf.getvalue()
N_MELS = 80
FRAME_LEN = 0.025
FRAME_SHIFT = 0.010
N_FFT = 512
PREEMPH = 0.97
LFR_M, LFR_N = 7, 6

# Where the SenseVoice weights come from. The plugin owns a directory under
# $HERMES_HOME/models (beside the ZONOS3 GGUF weights) that
# scripts/setup_sensevoice.py fills; a copy left over from another speech
# frontend under ~/.dsh is still picked up so an existing install keeps working.
# Order: explicit argument -> SENSEVOICE_ONNX_DIR -> owned dir -> legacy dir;
# the first directory that actually holds both files wins, else the owned path
# is returned so the error message names where setup would put them.
SENSEVOICE_SUBDIR = "sensevoice-onnx"
LEGACY_MODEL_DIRS = (
    Path.home() / ".dsh" / "speech-to-text" / "sensevoice" / "models" / "sensevoice-onnx",
)


def models_root() -> Path:
    """``$HERMES_HOME/models`` — the same place the ZONOS3 GGUF weights live."""
    return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "models"


def _has_weights(folder: Path) -> bool:
    return (folder / "model.int8.onnx").is_file() and (folder / "tokens.txt").is_file()


def default_model_dir() -> Path:
    """Standalone install directory, or an existing (legacy) copy if present."""
    owned = models_root() / SENSEVOICE_SUBDIR
    if _has_weights(owned):
        return owned
    for legacy in LEGACY_MODEL_DIRS:
        if _has_weights(legacy):
            return legacy
    return owned


def default_vad_model() -> Path:
    """Silero VAD model location, resolved the same way as the SenseVoice weights."""
    return default_model_dir().parent / "silero" / "silero_vad.onnx"


# Kept as a module constant for callers/tests that imported it. It is the
# plugin-owned path, not a snapshot of what is on disk now.
DEFAULT_MODEL_DIR = models_root() / SENSEVOICE_SUBDIR

# `<|withitn|>` in this vocabulary (see module docstring): inverse text
# normalisation on. `<|woitn|>` is 1 and silently strips all punctuation/digits.
TEXT_NORM_ON = 14

# SenseVoice language ids for the `language` input. 0 is auto-detect, which is
# what every caller gets unless it passes an explicit hint. The order is the
# FunASR canonical one (zh, en, yue, ja, ko, ...) — `_language_code` below uses
# the same numbering, extended to the full 23-entry list, so the two tables
# cannot drift apart.
_LANG_IDS = {"auto": 0, "zh": 1, "en": 2, "yue": 3, "ja": 4, "ko": 5}

# Script gate for an explicit English hint. The language input alone is not a
# guarantee: with ``language=en`` the CTC head still occasionally picks a CJK
# piece for an English sound (`哇` for "wow", `面` for "I'm") because 15k of the
# 25k vocab entries are CJK. Those pieces are all script-pure (no mixed
# Latin+CJK token exists in the vocab), so an English-hinted decode can forbid
# them outright and let the next-best Latin token win instead.
_CJK_RANGES = (
    (0x2E80, 0x2FDF),   # CJK radicals supplement, Kangxi radicals
    (0x3000, 0x30FF),   # CJK symbols & punctuation, Hiragana, Katakana
    (0x31F0, 0x31FF),   # Katakana phonetic extensions
    (0x3400, 0x4DBF),   # CJK extension A
    (0x4E00, 0x9FFF),   # CJK unified ideographs
    (0xAC00, 0xD7AF),   # Hangul syllables
    (0xF900, 0xFAFF),   # CJK compatibility ideographs
    (0xFE30, 0xFE4F),   # CJK compatibility forms
    (0xFF00, 0xFFEF),   # Halfwidth and fullwidth forms
)


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _cjk_token_ids(vocab: dict[int, str]) -> list[int]:
    """Ids of vocab pieces made only of CJK-script characters.

    A piece counts when every character (ignoring the SentencePiece word-start
    marker) is CJK. Control tokens like ``<|en|>`` and mixed pieces are never
    included; the shipped vocab has no mixed pieces.
    """
    ids: list[int] = []
    for idx, token in vocab.items():
        if token.startswith("<|"):
            continue
        core = token.replace("▁", "").strip()
        if core and all(_is_cjk_char(c) for c in core):
            ids.append(idx)
    return sorted(ids)


def _mask_cjk_logits(logits, language: int, cjk_ids: list[int]):
    """Forbid CJK pieces in the logits when the caller asked for English.

    Returns the logits unchanged unless *language* is the explicit ``en`` id.
    Mutates in place (the array is a fresh session output) and also returns it.
    """
    import numpy as np
    if language == _LANG_IDS["en"] and len(cjk_ids):
        logits[:, np.asarray(cjk_ids, dtype=np.int64)] = -np.inf
    return logits

# SenseVoice emotion labels -> the vocabulary this plugin maps onto ZONOS3.
_EMOTIONS = ("NEUTRAL", "HAPPY", "SAD", "ANGRY", "FEARFUL", "DISGUSTED", "SURPRISED")
_AUDIO_EVENTS = ("Speech", "BGM", "Laughter", "Applause", "Cry", "Sneeze",
                 "Breath", "Cough", "Speech_Noise", "Event_UNK")

# Short alpha control tokens that are normalisation hints, not language tags.
_NON_LANGUAGE_TAGS = {"woitn", "withitn"}

# -- speech-presence gate ---------------------------------------------------
# SenseVoice is a CTC model with no "no speech" output. Fed near-silence or
# noise it emits one confident token — measured here, digital silence decodes to
# ``我.`` and white noise to ``그.`` — and an explicit language id does not stop
# it (``language=en`` still returned ``我.``), so the hint is not the fix. Without
# a gate that ghost token becomes a user turn.
#
# A VAD model would mean another download; these two statistics over the raw
# samples separate the populations with no extra dependency because speech
# modulates level over time while noise does not. Measured on this host:
#
#   real speech   p95-p10 frame level 1.7..226 dB, active-frame flatness 0.05..0.72
#   silence/noise p95-p10 frame level 0.0..1.3 dB, active-frame flatness 0.84..1.00
#
# Both statistics must call the clip speechless before it is dropped, so a quiet
# or very short real utterance cannot be lost to a single bad number; the levels
# above are unchanged by attenuation (a real clip 60 dB down keeps its range).
#
# Flatness is measured over *active* frames (within ACTIVE_LEVEL_DB of the
# loudest). Over the whole clip it is useless: 3 s of trailing silence makes a
# real recording read 1.000, and 2 s of leading silence drags it to 0.67 — the
# padding, not the speech, dominating the median. Restricting to loud frames is
# what makes one number describe the speech itself.
_SPEECH_MIN_RANGE_DB = 3.0
_SPEECH_MAX_FLATNESS = 0.78
ACTIVE_LEVEL_DB = 30.0

# Decoding threads. Measured on this host (i7-12700K, 12C/20T, int8 ONNX): 2
# threads is the sweet spot — a 3 s clip in 414 ms vs 1028 ms at 1 thread and
# 867 ms at 4. More threads oversubscribe the P/E split and lose badly.
DEFAULT_THREADS = 2


@dataclass
class EmotionResult:
    """One recognition pass: transcript plus affect."""

    text: str = ""
    emotion: str = "neutral"
    # None when the active backend cannot measure it: sherpa reports the label
    # only, while the onnxruntime backend exposes the CTC posteriors behind it.
    intensity: Optional[float] = None
    events: list[str] = field(default_factory=list)
    language: str = ""
    raw_tokens: list[str] = field(default_factory=list)
    error: str = ""
    # False when the model declined to name an affect (`<|EMO_UNKNOWN|>`) or
    # emitted none. FunASR's guidance is not to fold that into NEUTRAL: "no
    # opinion" and "calm" are different evidence, and only the second should
    # steer a reply. `emotion` stays "neutral" so lookups still resolve.
    detected: bool = True
    # True when the audio carries no speech at all, so ``text`` is empty because
    # there was nothing to hear — not because recognition failed. Distinguishing
    # it matters: callers re-listen quietly on no-speech but surface a real error.
    no_speech: bool = False

    @property
    def ok(self) -> bool:
        return not self.error

    def annotation(self) -> str:
        """Compact tag for the model, e.g. ``[voice: emotion=angry intensity=0.8 events=cry]``.

        Deliberately terse and machine-shaped: it rides inside the user turn, so
        every token spent here is one the user's own words do not get. Intensity
        is omitted when the backend did not measure it, rather than printing a
        number it does not have.
        """
        if not self.ok or self.emotion in ("neutral", "unknown", ""):
            return ""
        parts = [f"emotion={self.emotion}"]
        if self.intensity is not None:
            parts.append(f"intensity={self.intensity:.1f}")
        if self.events:
            parts.append("events=" + ",".join(self.events))
        return "[voice: " + " ".join(parts) + "]"


# --------------------------------------------------------------------------- frontend


def _mel_filterbank(n_mels: int = N_MELS, n_fft: int = N_FFT, sr: int = SR,
                    low: float = 20.0, high: Optional[float] = None):
    import numpy as np
    high = high if high is not None else sr / 2

    def hz2mel(f):
        return 1127.0 * np.log1p(np.asarray(f) / 700.0)

    def mel2hz(m):
        return 700.0 * (np.exp(np.asarray(m) / 1127.0) - 1.0)

    mels = np.linspace(hz2mel(low), hz2mel(high), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, centre, right = bins[i], bins[i + 1], bins[i + 2]
        if centre > left:
            fb[i, left:centre] = (np.arange(left, centre) - left) / (centre - left)
        if right > centre:
            fb[i, centre:right] = (right - np.arange(centre, right)) / (right - centre)
    return fb


_MEL_FB_CACHE = None


def _get_mel_filterbank():
    """The mel filterbank, built once per process.

    The matrix depends only on module constants (80 mels, 512-point FFT,
    16 kHz), so rebuilding it on every utterance is pure waste — the build
    loops over all 80 bands in Python.
    """
    global _MEL_FB_CACHE
    if _MEL_FB_CACHE is None:
        _MEL_FB_CACHE = _mel_filterbank()
    return _MEL_FB_CACHE


def _looks_like_speech(samples) -> bool:
    """True when *samples* carry something speech-shaped; False for silence/noise.

    The alternative — trusting the decode — is what produced ``我.`` from a muted
    mic, because SenseVoice has no no-speech token and its CTC head puts a whole
    softmax on one arbitrary token per blank frame. Two cheap statistics over the
    raw signal decide instead, and the clip is only called speechless when BOTH
    agree, so a single quirky measurement cannot eat a real utterance:

    * **Frame-level range** (p95-p10 of 25 ms RMS): speech opens and closes the
      vocal tract, so level swings by tens of dB. Stationary noise, including
      digital silence, is flat within ~1.4 dB.
    * **Spectral flatness** (geometric/arithmetic mean per frame, medianed over
      the active frames): voiced speech concentrates energy into formants
      (0.05..0.72 measured), while noise spreads it evenly across bins
      (0.84..1.00).

    Length is not a gate: the level statistics are computed over whatever frames
    exist, and a short real utterance keeps a wide range.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).ravel()
    frame_len = int(FRAME_LEN * SR)
    shift = int(FRAME_SHIFT * SR)
    if x.size < frame_len:
        return False  # too short to hold a 25 ms frame, let alone a word
    n_frames = 1 + (x.size - frame_len) // shift
    idx = np.arange(frame_len)[None, :] + shift * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hamming(frame_len)[None, :]

    level_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
    level_range = float(np.percentile(level_db, 95) - np.percentile(level_db, 10))

    spectrum = np.abs(np.fft.rfft(frames, axis=1)) + 1e-12
    flatness = np.exp(np.mean(np.log(spectrum), axis=1)) / np.mean(spectrum, axis=1)
    active = level_db >= level_db.max() - ACTIVE_LEVEL_DB
    median_flatness = float(np.median(flatness[active])) if active.any() else 1.0

    return level_range >= _SPEECH_MIN_RANGE_DB and median_flatness <= _SPEECH_MAX_FLATNESS


def _fbank(x):
    """Kaldi-compatible 80-dim log-mel fbank (25 ms / 10 ms, pre-emphasis, Hamming)."""
    import numpy as np
    x = np.append(x[0], x[1:] - PREEMPH * x[:-1])
    frame_len = int(FRAME_LEN * SR)
    shift = int(FRAME_SHIFT * SR)
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n_frames = 1 + (len(x) - frame_len) // shift
    window = np.hamming(frame_len)
    fb = _get_mel_filterbank()
    # Frame the whole signal once, then one batched FFT instead of a Python loop
    # over frames: identical output, far cheaper on longer clips.
    idx = np.arange(frame_len)[None, :] + shift * np.arange(n_frames)[:, None]
    frames = x[idx] * window
    spec = np.fft.rfft(frames, N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    return np.log(power @ fb.T + 1e-10)


def _apply_lfr(feat, m: int = LFR_M, n: int = LFR_N):
    """Low Frame Rate stacking + subsampling, the FunASR default."""
    import numpy as np
    pad = (m - 1) // 2
    feat = np.pad(feat, ((pad, pad), (0, 0)), mode="edge")
    starts = list(range(0, feat.shape[0] - m + 1, n))
    out = np.concatenate([feat[i:i + m].reshape(-1) for i in starts])
    return out.reshape(len(starts), m * feat.shape[1])


def _trim_silent_tail(feat):
    """Drop trailing LFR frames that are entirely at the log floor.

    The exported int8 graph returns NaN for *every* frame when the tail of the
    input is all-zero energy: measured on this host, a clip whose last LFR
    frames are pure silence decodes to nothing, while the same clip with a tone
    tail decodes fine and a silent *head* never breaks it. A frame counts as
    silent only when every one of its 80 mel values sits at the log(1e-10)
    floor, so quiet speech is never trimmed. Keeps at least one frame.
    """
    import numpy as np
    if feat.shape[0] <= 1:
        return feat
    silent = feat.max(axis=1) <= -23.0
    if not silent.any():
        return feat
    live = np.nonzero(~silent)[0]
    return feat[: int(live[-1]) + 1] if live.size else feat[:1]


# --------------------------------------------------------------------------- audio


_FFMPEG_CACHE: list[Optional[str]] = []


def _find_ffmpeg() -> Optional[str]:
    """Resolve ffmpeg once per process.

    ``shutil.which`` walks 679 PATH entries here (~216 ms), so the answer is
    memoised: the binary cannot move between two utterances in the same session,
    and a first call that found nothing is not retried on the next turn (which
    keeps a missing-ffmpeg deployment failing fast instead of stalling).
    """
    if _FFMPEG_CACHE:
        return _FFMPEG_CACHE[0]
    found = None
    try:
        from tools.transcription_audio import _find_ffmpeg_binary
        found = _find_ffmpeg_binary()
    except Exception:  # noqa: BLE001 - host helper is a convenience only
        found = None
    if not found:
        found = shutil.which("ffmpeg")
    _FFMPEG_CACHE.append(found)
    return found


def load_audio(path: Path, ffmpeg: Optional[str] = None):
    """``(16000, float32 mono samples)`` for *path*.

    Fast paths first, in cost order:

    1. a mono 16-bit **16 kHz** WAV is read directly (~0.3 ms) — that is what the
       host's own recorder produces;
    2. any WAV **at any rate/channels** is read with ``soundfile`` and resampled in
       NumPy (~3 ms measured vs ~65 ms for an ffmpeg subprocess);
    3. everything else (mp3/ogg/webm/3gp…) goes through ffmpeg.

    About (2): the resample is linear interpolation, which is *not* band-limited
    and would alias a music signal. For 16 kHz speech recognition it measured
    word-identical to ffmpeg across every line tested (numbers, questions, long
    sentences) — the only differences were commas and question marks. It is used
    only for WAV sources, where libsndfile's decoder is exact; compressed
    containers still go to ffmpeg, and ``resample="ffmpeg"`` forces the old path.

    ffmpeg is resolved *after* the fast paths, on purpose: ``shutil.which`` here
    walks 679 PATH entries (~216 ms measured) and would otherwise be paid on
    every utterance that never needs it.
    """
    import numpy as np

    mode = (os.environ.get("ZONOS3_STT_RESAMPLE") or "auto").strip().lower()
    if mode != "ffmpeg":
        try:
            with wave.open(str(path), "rb") as w:
                ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
                if ch == 1 and width == 2 and rate == SR:
                    raw = w.readframes(w.getnframes())
                    if raw:
                        return SR, np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        except (wave.Error, EOFError, OSError):
            pass  # not a PCM wav: try soundfile, then ffmpeg

        try:
            import soundfile as sf

            data = None
            src_rate = 0
            with sf.SoundFile(str(path)) as handle:
                if (handle.format or "").upper() in {"WAV", "WAVEX", "W64"}:
                    data = handle.read(dtype="float32", always_2d=True)
                    src_rate = int(handle.samplerate)
        except Exception:  # noqa: BLE001 - any libsndfile problem -> ffmpeg
            data = None
            src_rate = 0
        if data is not None and len(data) and src_rate > 0:
            mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
            if src_rate == SR:
                return SR, mono.astype(np.float32)
            target = int(round(len(mono) * SR / src_rate))
            if target > 0:
                resampled = np.interp(
                    np.linspace(0.0, len(mono) - 1, target),
                    np.arange(len(mono)), mono).astype(np.float32)
                return SR, resampled

    ffmpeg = ffmpeg or _find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found; SenseVoice needs it to decode this audio")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "sv16k.wav"
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(path),
             "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out)],
            capture_output=True, text=True, timeout=120,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
        if proc.returncode != 0 or not out.is_file():
            # A bad upload (empty, truncated, or not audio at all) reaches here as
            # an ffmpeg decode failure, and ffmpeg's stderr names a temp file the
            # caller has never heard of. Surface a sentence a person can act on,
            # and keep the raw text in the log for debugging.
            size = path.stat().st_size if path.exists() else 0
            if size == 0:
                raise AudioDecodeError("the recording was empty (0 bytes)")
            if size < 128:
                raise AudioDecodeError(
                    f"the recording was too short to contain audio ({size} bytes)")
            detail = (proc.stderr or "").strip().splitlines()
            first = detail[0] if detail else "unknown decoder error"
            logger.info("sensevoice: ffmpeg could not decode %s (%d bytes): %s",
                        path.name, size, " | ".join(detail[:3]))
            raise AudioDecodeError(
                "the upload could not be decoded as audio — it was empty, "
                f"truncated, or not an audio file ({size} bytes)")
        with wave.open(str(out), "rb") as w:
            raw = w.readframes(w.getnframes())
    if not raw:
        raise AudioDecodeError("the recording decoded to silence (no samples)")
    return SR, np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


# --------------------------------------------------------------------------- VAD


# Silero VAD v6 — the streaming ONNX export that ships beside the SenseVoice
# weights (``<model_dir>/../silero/silero_vad.onnx``). It is fed fixed
# 512-sample chunks (32 ms at 16 kHz) with an LSTM state carried between them.
#
# This is a real VAD, not the level/flatness heuristic in ``_looks_like_speech``:
# it decides *where* speech is, so the recogniser is fed only speech instead of
# silence plus one hallucinated token. Measured here on this export: digital
# silence and two noise floors peak at 0.04-0.20, tone bursts at 0.04, and real
# Zonos speech at 0.999 with pauses correctly split.
VAD_WINDOW = 512
DEFAULT_VAD_MODEL = "silero/silero_vad.onnx"


def _resolve_providers(ort, requested: str, *, threads: int = DEFAULT_THREADS) -> BackendInfo:
    """The ``onnx`` backend is CPU-only: report the CPU provider.

    Kept as a separate resolver so the call sites stay uniform and so the
    device/note plumbing has one place to live. There is no GPU path to select:
    the int8 export is latency-bound and CUDA buys nothing on utterances this
    size, so ``providers`` no longer moves the session off the CPU. Any value
    (including ``gpu``, if a caller still passes it) resolves to the CPU
    provider rather than failing, so STT keeps working and the reported device
    stays truthful.
    """
    requested = (requested or "cpu").strip().lower()
    if requested not in ("cpu", "auto", "gpu"):
        logger.warning("sensevoice: unknown providers %r; using cpu", requested)
        requested = "cpu"
    # The session is always built CPU-only; note that a stale "gpu" request does
    # not error, it simply is not honoured, and status reports the CPU truth.
    note = ""
    if requested == "gpu":
        note = ("gpu is not available in this build (the onnx backend is "
                "CPU-only); using CPU")
    return BackendInfo(requested=requested, device=_PROVIDER_CPU,
                       backend="onnx", active=[_PROVIDER_CPU], note=note)


def _build_session(ort, model_path: Path, opts, info: BackendInfo):
    """Create the CPU-only ORT session and record the device it runs on.

    The plugin has no GPU provider path, so this is a plain CPU session: there
    is no CUDA-to-CPU retry to reason about, and if the build genuinely cannot
    load the model the exception propagates (a CPU-only model that fails to load
    is a real error worth surfacing). ``info.active`` is set from the live
    session so status reports what actually ran.
    """
    session = ort.InferenceSession(str(model_path), sess_options=opts,
                                  providers=list(info.active))
    info.active = list(session.get_providers())
    # The plugin is CPU-only by design; if a future backend ever adds a provider
    # here, status would show it via this list rather than assume.
    info.device = _PROVIDER_CPU
    return session


class SileroVAD:
    """Silero VAD over its ONNX export, plus the canonical segmenter.

    :meth:`probabilities` runs the whole clip in one pass (state is reset per
    call — an utterance is independent of the one before it). :meth:`segments`
    applies the hysteresis rules from snakers4/silero-vad: a segment opens at
    ``threshold`` and only closes after ``min_silence_ms`` below
    ``neg_threshold``, so a short pause inside a sentence does not split it and
    a one-chunk spike does not become an utterance.
    """

    name = "silero"

    def __init__(self, model_path: Path, *, threads: int = 1, providers: str = "cpu"):
        import numpy as np
        import onnxruntime as ort

        opts = ort.SessionOptions()
        # 1.8 MB model, ~2 ms for a 3 s clip: more threads only contend with the
        # recogniser, which is the stage that actually costs time.
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 4
        # The VAD is a tiny streaming LSTM; the default stays on CPU because the
        # recogniser is the expensive stage and sharing a GPU context buys nothing.
        self.info = _resolve_providers(ort, providers)
        self._session = _build_session(ort, model_path, opts, self.info)
        self._sr = np.array(SR, dtype=np.int64)
        self._lock = threading.Lock()

    def probabilities(self, samples) -> "np.ndarray":
        """Speech probability per 32 ms chunk, one pass over *samples*."""
        import numpy as np

        x = np.asarray(samples, dtype=np.float32).ravel()
        pad = (-x.size) % VAD_WINDOW
        if pad:
            x = np.concatenate([x, np.zeros(pad, dtype=np.float32)])
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        out = np.empty(x.size // VAD_WINDOW, dtype=np.float32)
        with self._lock:  # the LSTM state is shared; one clip at a time
            for j, i in enumerate(range(0, x.size, VAD_WINDOW)):
                prob, h, c = self._session.run(
                    None,
                    {"input": x[i:i + VAD_WINDOW][None, :], "sr": self._sr,
                     "h": h, "c": c},
                )
                out[j] = prob[0, 0]
        return out

    def segments(self, samples, *, threshold: float = 0.5,
                 neg_threshold: Optional[float] = None,
                 min_speech_ms: int = 100, min_silence_ms: int = 300,
                 speech_pad_ms: int = 100) -> list[dict[str, int]]:
        """Speech regions as sample ranges: ``[{"start": i, "end": j}, ...]``."""
        import numpy as np

        x = np.asarray(samples, dtype=np.float32).ravel()
        probs = self.probabilities(x)
        if probs.size == 0:
            return []
        threshold = float(threshold)
        neg = (float(neg_threshold) if neg_threshold is not None
               else max(threshold - 0.15, 0.01))
        min_speech = SR * max(0, int(min_speech_ms)) / 1000.0
        min_silence = SR * max(0, int(min_silence_ms)) / 1000.0
        pad = SR * max(0, int(speech_pad_ms)) / 1000.0
        audio_len = x.size

        triggered = False
        current: dict[str, int] = {}
        temp_end = 0
        found: list[dict[str, int]] = []
        for i in range(probs.size):
            prob = float(probs[i])
            sample = i * VAD_WINDOW
            if prob >= threshold and temp_end:
                temp_end = 0  # speech resumed inside the tolerated pause
            if prob >= threshold and not triggered:
                triggered = True
                current = {"start": sample}
                continue
            if prob < neg and triggered:
                if not temp_end:
                    temp_end = sample
                if sample - temp_end < min_silence:
                    continue  # a pause, not the end of speech
                current["end"] = temp_end
                if current["end"] - current["start"] > min_speech:
                    found.append(current)
                current = {}
                temp_end = 0
                triggered = False

        if current and audio_len - current["start"] > min_speech:
            current["end"] = audio_len
            found.append(current)

        for seg in found:
            seg["start"] = max(0, int(seg["start"] - pad))
            seg["end"] = min(audio_len, int(seg["end"] + pad))

        merged: list[dict[str, int]] = []
        for seg in found:
            if merged and seg["start"] <= merged[-1]["end"]:
                merged[-1]["end"] = max(merged[-1]["end"], seg["end"])
            else:
                merged.append(dict(seg))
        return merged

    def trim(self, samples, **opts):
        """``(trimmed_samples | None, segments)`` — concatenated speech only."""
        import numpy as np

        x = np.asarray(samples, dtype=np.float32).ravel()
        segs = self.segments(x, **opts)
        if not segs:
            return None, segs
        trimmed = np.concatenate([x[s["start"]:s["end"]] for s in segs])
        return trimmed, segs


def _gate_audio(samples, vad_filter):
    """Decide whether *samples* hold speech, trimming silence with the VAD.

    Returned as ``(samples | None, via)``:

    * ``(None, "vad" | "heuristic")`` — no speech, skip the decode.
    * ``(trimmed, "vad")`` — the VAD found speech; ``trimmed`` is speech only.
    * ``(samples, "heuristic")`` — the VAD is disabled/missing/failed, so the
      cheap two-statistic gate decided instead.

    Kept module-level so both backends share exactly one gate decision.
    """
    if vad_filter is not None:
        trimmed, info = vad_filter(samples)
        if trimmed is None:
            return None, "vad"
        if info is not None:
            return trimmed, "vad"
        # info is None -> VAD off/unavailable/errored: fall through to heuristic.
    if not _looks_like_speech(samples):
        return None, "heuristic"
    return samples, "heuristic"


# --------------------------------------------------------------------------- token parsing


def _load_vocab(tokens_path: Path) -> dict[int, str]:
    vocab: dict[int, str] = {}
    for line in tokens_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        token, _, idx = line.rpartition(" ")
        if token and idx.lstrip("-").isdigit():
            vocab[int(idx)] = token
    return vocab


def _is_control(token: str) -> bool:
    return token.startswith("<|") and token.endswith("|>")


def _clean_tag(tag: str) -> str:
    """``<|NEUTRAL|>`` -> ``NEUTRAL``; anything malformed -> ``""``."""
    tag = (tag or "").strip()
    return tag[2:-2] if _is_control(tag) else ""


def _result_from_tokens(text: str, *, emotion: str = "", event: str = "", language: str = "",
                        intensity: Optional[float] = None,
                        raw_tokens: Optional[list[str]] = None) -> EmotionResult:
    """Assemble an :class:`EmotionResult` from raw CTC tokens or sherpa's parsed fields.

    Shared by both backends so the label mapping is written once: sherpa hands
    over already-split ``emotion``/``event``/``lang``, while the onnxruntime path
    only has *raw_tokens* and this has to pull the control tokens out of them.
    """
    events: list[str] = []
    lang = language if language in _LANG_IDS and language != "auto" else ""
    emo = emotion.lower() if emotion else ""

    def take(name: str) -> None:
        nonlocal emo, lang
        if name in _EMOTIONS:
            if not emo:
                emo = name.lower()
        elif name in _AUDIO_EVENTS:
            if name.lower() not in {e.lower() for e in events}:
                events.append(name)
        elif len(name) <= 6 and name.isalpha() and name not in _NON_LANGUAGE_TAGS:
            if not lang:
                lang = name

    if event:
        take(event)
    for tok in (raw_tokens or []):
        if _is_control(tok):
            take(tok[2:-2])

    # SentencePiece marks word starts with "▁"; a joiner is what human-facing
    # text wants in every language this model covers.
    cleaned = (text or "").replace("▁", " ").strip()
    # EMO_UNKNOWN is the model declining to name an affect — it is NOT neutral and
    # NOT a low-confidence neutral. FunASR's own guidance is explicit: "Send
    # unknown or unparseable results for inspection instead of silently turning
    # them into NEUTRAL", and it warns that `ban_emo_unk=True` only masks the
    # token's decoding score without providing new evidence. Collapsing it to
    # `neutral` here made "the model has no opinion" indistinguishable from "the
    # model says calm", so a caller could not tell a firm neutral from a shrug.
    # `detected=False` carries that distinction; `emotion` stays "neutral" so the
    # prosody table still has an entry.
    unknown = emo == "emo_unknown" or not emo
    return EmotionResult(
        text=cleaned,
        emotion="neutral" if unknown else emo,
        intensity=intensity,
        events=events,
        language=lang,
        raw_tokens=list(raw_tokens or []),
        detected=not unknown,
    )


# --------------------------------------------------------------------------- backends


class _SherpaBackend:
    """sherpa-onnx SenseVoice recogniser — native frontend, fastest path."""

    name = "sherpa"

    def __init__(self, model_path: Path, tokens_path: Path, *, threads: int = DEFAULT_THREADS,
                 use_itn: bool = True, vad_filter=None):
        import sherpa_onnx
        self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path), tokens=str(tokens_path),
            num_threads=max(1, int(threads)), use_itn=bool(use_itn),
            debug=False, language="auto")
        self._vad_filter = vad_filter
        self._lock = threading.Lock()

    def recognise(self, path: Path, *, language: int = 0, ffmpeg: Optional[str] = None,
                  skip_gate: bool = False) -> EmotionResult:
        rate, samples = load_audio(path, ffmpeg)
        total = samples.size
        if not skip_gate:
            samples, via = _gate_audio(samples, self._vad_filter)
            if samples is None:
                logger.debug("sensevoice: no speech (%s) in %.2fs of audio; "
                             "skipping decode", via, total / SR)
                return EmotionResult(no_speech=True)
            if via == "vad" and samples.size < total:
                logger.debug("sensevoice: VAD kept %.2fs of %.2fs before decode",
                             samples.size / SR, total / SR)
        with self._lock:  # one recognizer, one utterance at a time
            stream = self._rec.create_stream()
            stream.accept_waveform(rate, samples)
            self._rec.decode_stream(stream)
            result = stream.result
        return _result_from_tokens(
            getattr(result, "text", "") or "",
            emotion=_clean_tag(getattr(result, "emotion", "")),
            event=_clean_tag(getattr(result, "event", "")),
            language=_clean_tag(getattr(result, "lang", "")),
            intensity=None,  # sherpa does not surface the CTC posteriors
            raw_tokens=list(getattr(result, "tokens", []) or []),
        )


class _OnnxBackend:
    """Bare onnxruntime session + the NumPy frontend. Exposes CTC posteriors."""

    name = "onnx"

    def __init__(self, model_path: Path, tokens_path: Path, *, threads: int = DEFAULT_THREADS,
                 use_itn: bool = True, vad_filter=None, providers: str = "cpu"):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        # Utterances are short and arrive serially; a wide pool both steals cores
        # from the ZONOS3 backbone and, measured, decodes slower anyway.
        opts.intra_op_num_threads = max(1, int(threads))
        self.info = _resolve_providers(ort, providers, threads=int(threads))
        # _build_session creates the session and records the provider it
        # actually runs on, so status reports what ran rather than what was
        # requested.
        self._session = _build_session(ort, model_path, opts, self.info)
        self.text_norm = TEXT_NORM_ON if use_itn else 1
        self._vocab = _load_vocab(tokens_path)
        self._token_to_id = {token: idx for idx, token in self._vocab.items()}
        self._cjk_ids = _cjk_token_ids(self._vocab)
        self._vad_filter = vad_filter
        self._lock = threading.Lock()

    @property
    def device_info(self) -> BackendInfo:
        return self.info

    def recognise(self, path: Path, *, language: int = 0, ffmpeg: Optional[str] = None,
                  skip_gate: bool = False) -> EmotionResult:
        import numpy as np
        rate, samples = load_audio(path, ffmpeg)
        if rate != SR:  # the ORT graph is fixed at 16 kHz
            raise RuntimeError(f"expected {SR} Hz audio, got {rate} Hz")
        if samples.size == 0:
            raise RuntimeError("audio decoded to zero samples")
        total = samples.size
        if not skip_gate:
            # SenseVoice has no no-speech output: on silence its CTC head emits
            # one arbitrary but confident token. The VAD (or, failing that, the
            # cheap heuristic) refuses such a clip before it can become a user
            # turn — the ghost token would otherwise read as something the
            # speaker said (`我.` from a muted mic) — and trims dead air so the
            # decode is faster and the transcript cleaner.
            samples, via = _gate_audio(samples, self._vad_filter)
            if samples is None:
                logger.debug("sensevoice: no speech (%s) in %.2fs of audio; "
                             "skipping decode", via, total / SR)
                return EmotionResult(no_speech=True)
            if via == "vad" and samples.size < total:
                logger.debug("sensevoice: VAD kept %.2fs of %.2fs before decode",
                             samples.size / SR, total / SR)
        feat = _trim_silent_tail(_apply_lfr(_fbank(samples)))
        with self._lock:
            def _run(feat_in):
                return self._session.run(None, {
                    "x": feat_in[None].astype(np.float32),
                    "x_length": np.array([feat_in.shape[0]], dtype=np.int32),
                    "language": np.array([int(language)], dtype=np.int32),
                    "text_norm": np.array([self.text_norm], dtype=np.int32),
                })[0][0]
            logits = _run(feat)
            if not np.isfinite(logits).all():
                # The int8 export occasionally emits NaN on an edge the tail
                # trim does not cover; dropping one LFR frame (60 ms) and
                # retrying recovers it. A still-NaN second pass is left to the
                # collapse below, which treats NaN argmax as a blank.
                if feat.shape[0] > 1:
                    logger.debug("sensevoice: non-finite logits; retrying "
                                 "without the last LFR frame")
                    logits = _run(feat[:-1])

        # An explicit English hint must not decode CJK: the language input alone
        # still lets a stray CJK piece win a frame (see _CJK_RANGES).
        _mask_cjk_logits(logits, int(language), self._cjk_ids)

        vocab = self._vocab
        # Greedy CTC collapse. Id 0 is ``<unk>`` and doubles as the blank this
        # export was trained with; the 25055-wide logits have no extra blank row.
        # (The previous version compared against max(vocab)+1 = 25055, i.e. one
        # past the end, so it could never have skipped a real blank id.)
        prev, ids = -1, []
        for row in logits.argmax(-1):
            i = int(row)
            if i != prev and i != 0:
                ids.append(i)
            prev = i
        tokens = [vocab.get(i, "") for i in ids]

        parsed = _result_from_tokens(
            "".join(t for t in tokens if not _is_control(t)),
            intensity=None, raw_tokens=tokens)

        if parsed.emotion not in ("neutral", "unknown"):
            idx = self._token_to_id.get(f"<|{parsed.emotion.upper()}|>")
            if idx is not None:
                probs = _row_softmax(logits, idx)
                if probs:
                    # Calibrate against measured posteriors rather than guessing
                    # a divisor. On this host the winning emotion token's
                    # probability ran 0.49-0.93 across real voice samples, so a
                    # fixed /0.35 pinned everything at 1.0 and the dial was
                    # useless. Map 0.45..0.95 onto 0..1 instead: below 0.45 is a
                    # marginal call, at/above 0.95 a decisive one.
                    parsed.intensity = round(min(1.0, max(0.0, (probs[0] - 0.45) / 0.50)), 2)
        return parsed


def _is_plain_pcm16_wav(data: bytes) -> bool:
    """True only for a RIFF WAV whose fmt chunk is PCM (tag 1), 16-bit.

    The audio.cpp server sniffs the container and 500s on anything else
    (OGG/WebM/MP3/float WAV: "convert it first"), so this gates the
    pass-through in ``_AudioCppBackend._prepare_upload``. WAVE_FORMAT_EXTENSIBLE
    (0xFFFE) reports False here and is transcoded, which is safe.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False
    pos = 12
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos + 4:pos + 8], "little")
        if data[pos:pos + 4] == b"fmt " and size >= 16:
            fmt = data[pos + 8:pos + 8 + size]
            return (int.from_bytes(fmt[0:2], "little") == 1
                    and int.from_bytes(fmt[14:16], "little") == 16)
        pos += 8 + size + (size & 1)
    return False


class _AudioCppBackend:
    """SenseVoice running in an audio.cpp server process (Vulkan/CUDA, "gpu").

    Deliberately NOT a free-standing engine choice: it is the remote endpoint
    path used when ``stt_device=gpu``. audio.cpp's official SenseVoice runtime
    (Vulkan on the 4090: encoder and Silero VAD both on GPU) transcribes a 7.5 s
    clip in ~0.25-0.35 s warm, vs ~0.55 s on the local CPU backend. Requests use
    ``audio_chunk_mode=none`` (whole clip as one window) -- the default ``auto``
    runs the bundled Silero VAD over the audio first, which measured ~1.6x
    slower on short clips for identical text; ITN stays on (docs default). It reports the transcript but NOT the
    CTC posteriors, so ``intensity`` is ``None`` — same as sherpa, so downstream
    code already treats that as "no dial" rather than a calibration.

    The audio is sent as a WAV multipart body to the server's OpenAI-compatible
    ``/v1/audio/transcriptions`` endpoint and the JSON ``text`` is parsed. Any
    transport error surfaces as ``EmotionResult(error=...)`` so the caller keeps
    working; the host never silently substitutes a different engine.
    """

    def __init__(self, base_url: str, *, model: str = "sense_asr",
                 language: Optional[int] = None, timeout: float = 120.0,
                 server_exe: Optional[str] = None,
                 server_config: Optional[str] = None,
                 start_timeout: float = 90.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._language = language
        self.timeout = timeout
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None
        # Optional autostart: when the endpoint is down and these are set, the
        # backend spawns the audio.cpp server itself (same child-process pattern
        # the TTS side of this plugin uses) and waits for /health.
        self._server_exe = server_exe
        self._server_config = server_config
        self._start_timeout = start_timeout
        self._server_proc: Optional[subprocess.Popen] = None

    @property
    def device_info(self) -> BackendInfo:
        # The real device lives in the audio.cpp process, not here. Report what
        # the plugin asked for; the caller can read the endpoint for the GPU name.
        return BackendInfo(requested="gpu",
                           device="Vulkan/CUDA (audio.cpp server)",
                           backend="audiocpp")

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=3) as resp:
                return resp.status == 200
        except Exception:  # noqa: BLE001 - any failure means "not up yet"
            return False

    def ensure_server(self) -> bool:
        """True when the endpoint is serving; starts the server when it can.

        The server is a child of this process (CREATE_NO_WINDOW, never a window
        or focus steal): it dies with the gateway, and a gateway restart simply
        finds the old one still healthy and reuses it. Model load takes ~15-20 s,
        so callers on the request path should treat a False as "retry next
        utterance", not a hard failure.
        """
        if self._healthy():
            return True
        exe, cfg = self._server_exe, self._server_config
        if not exe or not Path(exe).is_file():
            return False
        cmd = [exe]
        if cfg:
            cmd += ["--config", cfg]
        else:
            # No config file: bind the port from the base URL and load the
            # SenseVoice GGUF from beside the binary, so a bare start is
            # still a working server rather than a model-less listener.
            cmd += ["--backend", "vulkan"]
            try:
                from urllib.parse import urlparse
                port = urlparse(self.base_url).port
            except Exception:  # noqa: BLE001
                port = None
            if port:
                cmd += ["--port", str(port)]
            ggufs = [p for p in Path(exe).parent.glob("*.gguf")
                     if "sensevoice" in p.name.lower()]
            if ggufs:
                cmd += ["--model", str(sorted(ggufs)[0]), "--family", "sense_asr",
                        "--task", "asr"]
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            # cwd = the install dir: the server resolves its bundled assets
            # (assets/framework/models/silero_vad) relative to the working dir.
            self._server_proc = subprocess.Popen(
                cmd, cwd=str(Path(exe).parent),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL, **kwargs)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"audio.cpp autostart failed: {exc}"
            logger.warning("sensevoice: %s", self.last_error)
            return False
        deadline = time.time() + self._start_timeout
        while time.time() < deadline:
            if self._server_proc.poll() is not None:
                self.last_error = "audio.cpp server exited during startup"
                logger.warning("sensevoice: %s", self.last_error)
                return False
            if self._healthy():
                logger.info("sensevoice: audio.cpp server started (%s)", exe)
                return True
            time.sleep(1.0)
        self.last_error = "audio.cpp server did not become healthy in time"
        logger.warning("sensevoice: %s", self.last_error)
        return False

    def stop_server(self) -> bool:
        """Stop the audio.cpp server this backend spawned; True when one was stopped.

        Only a process this backend started is ours to stop. A server that was
        already healthy (started externally) is left alone: it is not this
        process's child, and the next `ensure_server` reuses it.
        """
        proc = self._server_proc
        if proc is None or proc.poll() is not None:
            self._server_proc = None
            return False
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 - terminate may be ignored; force it
            try:
                proc.kill()
            except Exception:  # noqa: BLE001 - already gone
                pass
        self._server_proc = None
        logger.info("sensevoice: audio.cpp server stopped")
        return True

    def _prepare_upload(self, path: Path, ffmpeg: Optional[str] = None) -> bytes:
        """WAV bytes for the upload, transcoding anything else first.

        The server sniffs the container and 500s on anything that is not a
        plain PCM16 WAV (OGG/WebM/MP3/float WAV all return "convert it
        first"), while this backend labels every upload ``audio.wav``
        regardless of the real container — so a voice note or a
        browser-recorder WebM used to fail every time. A PCM16 WAV passes
        through untouched; anything else goes through ffmpeg into a temp
        mono 16 kHz pcm_s16le WAV. If ffmpeg is missing or the transcode
        fails, fall back to the original bytes rather than breaking the
        turn (the old pass-through behaviour).
        """
        data = Path(path).read_bytes()
        if _is_plain_pcm16_wav(data):
            return data
        ff = ffmpeg or _find_ffmpeg()
        if not ff:
            return data
        tmp: Optional[str] = None
        try:
            fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="zonos3-audiocpp-")
            os.close(fd)
            kwargs: dict[str, Any] = {}
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                [ff, "-v", "error", "-y", "-i", str(path),
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", tmp],
                capture_output=True, timeout=120, **kwargs)
            converted = Path(tmp).read_bytes()
            if _is_plain_pcm16_wav(converted):
                return converted
        except Exception:  # noqa: BLE001 - keep the old pass-through behaviour
            pass
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        return data

    def recognise(self, path: Path, *, language: int = 0,
                 text_norm: bool = True, ffmpeg: Optional[str] = None,
                 skip_gate: bool = False) -> EmotionResult:
        url = f"{self.base_url}/v1/audio/transcriptions"
        wav = self._prepare_upload(Path(path), ffmpeg)
        boundary = "----zonos3audiocpp" + str(time.time_ns())
        body = b"".join([
            (f"--{boundary}\r\nContent-Disposition: form-data; "
             f"name=\"model\"\r\n\r\n{self.model}\r\n").encode(),
            (f"--{boundary}\r\nContent-Disposition: form-data; "
             f"name=\"language\"\r\n\r\n"
             f"{_language_code(language) if language else 'auto'}\r\n").encode(),
            # Decode the whole clip as one window. The default `auto` runs the
            # bundled Silero VAD over the audio first, which measured ~1.6x
            # slower on short clips and ~10% slower on 22 s ones for identical
            # text; `none` skips the VAD pass. ITN stays on (docs default,
            # no measurable cost) and keep_tags stays off — tags are stripped
            # client-side below.
            (f"--{boundary}\r\nContent-Disposition: form-data; "
             f"name=\"audio_chunk_mode\"\r\n\r\nnone\r\n").encode(),
            (f"--{boundary}\r\nContent-Disposition: form-data; "
             f"name=\"file\"; filename=\"audio.wav\"\r\n"
             f"Content-Type: audio/wav\r\n\r\n").encode(),
            wav,
            f"\r\n--{boundary}--\r\n".encode(),
        ])
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}

        def _post() -> dict:
            req = urllib.request.Request(url, data=body, headers=headers,
                                         method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8", "replace"))

        try:
            if not self._healthy():
                # Endpoint down: try to start the server once, then proceed.
                # A failure here is not fatal — the request below surfaces the
                # real error if the server never came up.
                self.ensure_server()
            payload = _post()
            text = (payload.get("text") or "").strip()
            if not text:
                # Empty transcript is silence, not an error — same envelope the
                # local backends use for a no-speech clip.
                return EmotionResult(no_speech=True)
            # audio.cpp emits <|...|> control/emotion tokens; keep the words.
            parsed = _result_from_tokens(_strip_control_tokens(text),
                                         intensity=None)
            parsed.raw_tokens = [text]
            return parsed
        except Exception as exc:  # noqa: BLE001 - never break the turn
            self.last_error = str(exc)
            logger.warning("sensevoice: audio.cpp endpoint failed: %s", exc)
            return EmotionResult(error=str(exc))


def _strip_control_tokens(text: str) -> str:
    """Remove <|...|> control/emotion tokens, keeping spoken text."""
    import re
    return re.sub(r"<\|[^|]*\|>", "", text).strip()


def _language_code(language: int) -> str:
    """SenseVoice language id -> a BCP-47 tag the endpoint understands."""
    code = {0: "auto", 1: "zh", 2: "en", 3: "yue", 4: "ja", 5: "ko",
            6: "pt", 7: "ru", 8: "es", 9: "it", 10: "fr", 11: "de",
            12: "nl", 13: "pl", 14: "tr", 15: "ar", 16: "hi", 17: "vi",
            18: "th", 19: "id", 20: "ms", 21: "fa", 22: "no_speech"}.get(
                int(language), "auto")
    return "nospeech" if code == "no_speech" else code


def _row_softmax(logits, token_id: int) -> list[float]:
    """Probability of *token_id* at each frame where it was the argmax, desc.

    Reading the model's own confidence is the only intensity signal the export
    exposes; a separate regressor would mean another model on disk, which is the
    thing this integration exists to avoid.
    """
    import numpy as np
    out = []
    for row in logits:
        if int(row.argmax()) != token_id:
            continue
        z = row - row.max()
        e = np.exp(z)
        out.append(float(e[token_id] / e.sum()))
    out.sort(reverse=True)
    return out


_BACKENDS = {"sherpa": _SherpaBackend, "onnx": _OnnxBackend}


# --------------------------------------------------------------------------- facade


class SenseVoiceEmotion:
    """Lazy-loaded SenseVoice recogniser that returns transcript + emotion.

    One backend instance, created on first use and reused. CPU-only and
    int8-quantised, so it neither competes with ZONOS3 for VRAM nor keeps the GPU
    busy between utterances; a short clip transcribes in ~0.1-0.2 s here.

    ``engine`` picks the runtime:

    * ``onnx`` (default) — bare onnxruntime. Zero extra dependencies, and the
      only backend that reports the CTC posteriors behind the emotion label, so
      it is the one that can drive ``intensity``. Measured end-to-end (ffmpeg
      decode + infer) on this host: 354 ms for a 3 s clip, 537 ms for 5 s — the
      same as sherpa within noise.
    * ``sherpa`` — sherpa-onnx, if it is installed (``pip install sherpa-onnx``,
      28 MB). Its frontend, thread pool and CTC collapse are native, which made
      it ~3x faster than ORT on *inference alone* (105 ms vs 414 ms for a 3 s
      clip); once decoding and process overhead are included the two are equal,
      so it is opt-in and it cannot supply ``intensity``.
    * ``auto`` — sherpa when importable, else onnx.

    ``providers`` selects the execution device for the ``onnx`` backend, but
    the session is always built CPU-only: the int8 export is latency-bound and
    CUDA buys nothing on utterances this size, so ``auto``/``gpu`` resolve to
    the CPU provider and the reported device stays truthful. The GPU route is
    the separate ``audiocpp_base_url`` path (``stt_device=gpu``), not a provider
    switch. sherpa-onnx is a C++ runtime without an ORT provider switch, so with
    ``sherpa`` the reported device also stays CPU.
    """

    def __init__(self, model_dir: Optional[Path] = None, *, enabled: bool = True,
                 ffmpeg: Optional[str] = None, engine: str = "onnx",
                 threads: int = DEFAULT_THREADS, use_itn: bool = True,
                 providers: str = "cpu",
                 vad_enabled: bool = True, vad_model_path: Optional[str] = None,
                 vad_threshold: float = 0.5, vad_neg_threshold: Optional[float] = None,
                 vad_min_speech_ms: int = 100, vad_min_silence_ms: int = 300,
                 vad_speech_pad_ms: int = 100,
                 audiocpp_base_url: Optional[str] = None,
                 audiocpp_server_exe: Optional[str] = None,
                 audiocpp_server_config: Optional[str] = None):
        if model_dir:
            self.model_dir = Path(model_dir)
        elif os.environ.get("SENSEVOICE_ONNX_DIR"):
            self.model_dir = Path(os.environ["SENSEVOICE_ONNX_DIR"])
        else:
            self.model_dir = default_model_dir()
        self.enabled = enabled
        self._ffmpeg = ffmpeg
        self._engine = (engine or "onnx").strip().lower()
        self._threads = max(1, int(threads))
        self._use_itn = bool(use_itn)
        self._providers = (providers or "cpu").strip().lower()
        if self._providers not in ("cpu", "auto", "gpu"):
            logger.warning("sensevoice: unknown providers %r; using cpu", providers)
            self._providers = "cpu"
        # -- VAD (see SileroVAD) ------------------------------------------
        # The filter trims silence before the recogniser sees it. It is
        # fail-open: a missing/broken model falls back to _looks_like_speech, so
        # enabling it can never make transcription stop working.
        self.vad_enabled = bool(vad_enabled)
        self._vad_model_path = Path(vad_model_path) if vad_model_path else None
        self._vad_threshold = float(vad_threshold)
        self._vad_neg_threshold = (None if vad_neg_threshold is None
                                   else float(vad_neg_threshold))
        self._vad_min_speech_ms = max(0, int(vad_min_speech_ms))
        self._vad_min_silence_ms = max(0, int(vad_min_silence_ms))
        self._vad_speech_pad_ms = max(0, int(vad_speech_pad_ms))
        self._vad = None
        self._vad_error = ""
        self._vad_lock = threading.Lock()
        self._backend = None
        # Remote audio.cpp server (gpu). When set, recognise() posts audio to it
        # instead of running the local int8 ONNX session.
        self._audiocpp_base_url = (audiocpp_base_url or "").strip().rstrip("/") or None
        # Optional autostart: explicit server binary/config, else auto-detected
        # from $HERMES_HOME/models/audio_cpp_vulkan/ when present.
        self._audiocpp_server_exe = (audiocpp_server_exe or "").strip() or None
        self._audiocpp_server_config = (audiocpp_server_config or "").strip() or None

        # True once a successful warm decode has run (distinguishes "session
        # built" from "kernels warmed"; only the latter makes the next real call
        # fast).
        self._warm_decoded = False
        # Guards the background preload so two racing calls cannot build two
        # sessions (the loser's ORT object would be leaked).
        self._preloading = False
        self._preload_lock = threading.Lock()
        self._lock = threading.Lock()
        self.last_error = ""

    def _audiocpp_server_paths(self) -> tuple[Optional[str], Optional[str]]:
        """(exe, config) for autostart: explicit settings win, then the stable
        deploy under $HERMES_HOME/models/audio_cpp_vulkan/."""
        exe, cfg = self._audiocpp_server_exe, self._audiocpp_server_config
        if exe:
            if not cfg:
                # A config sitting beside the binary is the natural pairing;
                # without it ensure_server falls back to bare CLI flags.
                beside = Path(exe).parent / "server.json"
                if beside.is_file():
                    cfg = str(beside)
            return exe, cfg
        default_dir = models_root() / "audio_cpp_vulkan"
        auto_exe = default_dir / "audiocpp_server.exe"
        if auto_exe.is_file():
            auto_cfg = default_dir / "server.json"
            return str(auto_exe), (str(auto_cfg) if auto_cfg.is_file() else None)
        return None, None

    # -- paths ------------------------------------------------------------
    @property
    def model_path(self) -> Path:
        return self.model_dir / "model.int8.onnx"

    @property
    def tokens_path(self) -> Path:
        return self.model_dir / "tokens.txt"

    @property
    def vad_model_path(self) -> Path:
        """Silero VAD export: explicit override, else beside the SenseVoice weights.

        Falls back to the plugin-owned ``$HERMES_HOME/models/silero/`` copy when
        the chosen model directory (e.g. a custom one) has no ``silero/``
        sibling, so setting only ``sensevoice_model_dir`` never loses the VAD.
        """
        if self._vad_model_path is not None:
            return self._vad_model_path
        beside = self.model_dir.parent / DEFAULT_VAD_MODEL
        if beside.is_file():
            return beside
        owned = models_root() / DEFAULT_VAD_MODEL
        if owned.is_file():
            return owned
        return beside

    def vad_available(self) -> bool:
        """True when the filter is enabled and its model file is present."""
        return bool(self.vad_enabled) and self.vad_model_path.is_file()


    @property
    def engine(self) -> str:
        """Engine that will be used (resolved without building a session)."""
        if self._engine in _BACKENDS:
            return self._engine
        try:
            import sherpa_onnx  # noqa: F401
            return "sherpa"
        except Exception:  # noqa: BLE001
            return "onnx"

    def is_available(self) -> bool:
        """Cheap presence check: no network, no session creation."""
        if not self.enabled:
            return False
        # The remote GPU path is always "available" as a target; the server's
        # real readiness is probed on first use (and reported as an error if it
        # is down) rather than here, so this stays a cheap local check.
        if self._audiocpp_base_url:
            return True
        module = "sherpa_onnx" if self.engine == "sherpa" else "onnxruntime"
        try:
            __import__(module)
        except Exception:  # noqa: BLE001
            return False
        return self.model_path.is_file() and self.tokens_path.is_file()

    # -- backend ----------------------------------------------------------
    def device_info(self) -> BackendInfo:
        """The device the live session is on.

        Cheap when the backend exists (it is built at first use); when nothing
        has been loaded yet this reports the requested setting, because the
        real device is only known once a session exists.
        """
        backend = self._backend
        if backend is not None:
            info = getattr(backend, "info", None)
            if info is not None:
                return info
            info = getattr(backend, "device_info", None)
            if info is not None:
                return info
        if self._audiocpp_base_url:
            # Remote GPU path: the device lives in the audio.cpp process. Report
            # the requested target; status() shows the endpoint for the truth.
            return BackendInfo(requested="gpu", device="Vulkan/CUDA (audio.cpp)",
                               backend="audiocpp")
        return BackendInfo(requested=self._providers, device=_PROVIDER_CPU,
                           backend=self.engine)

    def _get_backend(self):
        if self._backend is not None:
            return self._backend
        with self._lock:
            if self._backend is not None:
                return self._backend
            # Remote audio.cpp server (gpu) takes precedence when configured; it
            # runs SenseVoice in an external process on the requested GPU.
            if self._audiocpp_base_url:
                exe, cfg = self._audiocpp_server_paths()
                self._backend = _AudioCppBackend(self._audiocpp_base_url,
                                                 model="sense_asr",
                                                 server_exe=exe,
                                                 server_config=cfg)
                return self._backend
            name = self.engine
            cls = _BACKENDS.get(name)
            if cls is None:
                raise RuntimeError(f"unknown SenseVoice engine {name!r}")
            # sherpa-onnx is a C++ runtime with no ORT provider switch, so it
            # cannot honour a GPU request. Say so once at startup instead of
            # silently running on CPU and leaving the user thinking it applied.
            if name == "sherpa" and self._providers == "gpu":
                logger.warning(
                    "sensevoice: providers=gpu has no effect with engine=sherpa "
                    "(sherpa-onnx has no CUDA provider switch); using CPU")
            try:
                # _SherpaBackend has no provider switch (C++ runtime); only the
                # onnx backend takes `providers`.
                build_kwargs: dict[str, Any] = {
                    "threads": self._threads, "use_itn": self._use_itn,
                    "vad_filter": self._filter_samples}
                if name == "onnx":
                    build_kwargs["providers"] = self._providers
                self._backend = cls(self.model_path, self.tokens_path,
                                    **build_kwargs)
            except Exception:
                if name != "sherpa":
                    raise
                # An unusable sherpa build is still better served by a working
                # recogniser than by no recogniser.
                logger.warning("sensevoice: sherpa backend failed; using onnxruntime",
                               exc_info=True)
                self._backend = _OnnxBackend(self.model_path, self.tokens_path,
                                             threads=self._threads, use_itn=self._use_itn,
                                             providers=self._providers,
                                             vad_filter=self._filter_samples)
        return self._backend

    # -- VAD --------------------------------------------------------------
    def _get_vad(self):
        """Lazily build the Silero session; ``None`` when it cannot be used."""
        if not self.vad_available():
            return None
        if self._vad is not None:
            return self._vad
        with self._vad_lock:
            if self._vad is not None:
                return self._vad
            try:
                self._vad = SileroVAD(self.vad_model_path, providers=self._providers)
            except Exception as exc:  # noqa: BLE001 - fall back, never break STT
                self._vad_error = str(exc)
                logger.warning(
                    "sensevoice: VAD model failed to load (%s); using the speech gate",
                    exc)
                return None
        return self._vad

    def _filter_samples(self, samples):
        """Trim *samples* to the speech the VAD found.

        Returns ``(samples, info)``:

        * ``samples`` is ``None`` when the clip holds no speech — the caller
          returns ``no_speech`` without paying for a decode.
        * ``info`` is ``None`` when VAD is disabled, missing or errored, which
          tells the caller to fall through to the cheap heuristic gate. Any VAD
          failure therefore costs accuracy, never the utterance.
        * otherwise ``info`` is a small dict for logging/telemetry.
        """
        vad = self._get_vad()
        if vad is None:
            return samples, None
        try:
            trimmed, segs = vad.trim(
                samples, threshold=self._vad_threshold,
                neg_threshold=self._vad_neg_threshold,
                min_speech_ms=self._vad_min_speech_ms,
                min_silence_ms=self._vad_min_silence_ms,
                speech_pad_ms=self._vad_speech_pad_ms)
        except Exception as exc:  # noqa: BLE001 - a VAD bug must not eat a turn
            self._vad_error = str(exc)
            logger.warning("sensevoice: VAD inference failed (%s); using the speech gate",
                           exc)
            return samples, None
        total = len(samples)
        if trimmed is None:
            # The VAD segmenter needs a little context, so a sub-500 ms one-word
            # clip can slip under it (measured: a 120 ms "no" peaks at 0.05, a
            # 180 ms one at 0.52). Let the cheap heuristic rescue those instead
            # of eating a real utterance; on a normal-length clip, trust the VAD
            # and drop the silence.
            if total < int(0.5 * SR) and _looks_like_speech(samples):
                return samples, {"segments": 0, "rescued": True,
                                 "total_seconds": round(total / SR, 3)}
            return None, {"segments": 0, "total_seconds": round(total / SR, 3)}
        kept = sum(s["end"] - s["start"] for s in segs)
        return trimmed, {"segments": len(segs),
                         "kept_seconds": round(kept / SR, 3),
                         "total_seconds": round(total / SR, 3)}

    # -- lifecycle --------------------------------------------------------
    def unload(self) -> bool:
        """Release the inference backend, returning its ~323 MB of RAM.

        SenseVoice holds no VRAM (CPU execution provider only), so this is a RAM
        trade, not a GPU one: dropping the session frees ~323 MB and costs ~1.5 s
        to rebuild on the next utterance. `release()` schedules it on the idle
        timer; this is the manual lever for someone who wants the memory back now.

        Also clears `_warm_decoded`. Leaving it set was a real bug: a later
        `preload()` then saw "already warmed" and returned without rebuilding, so
        the recogniser stayed gone while the flags claimed it was ready.
        """
        with self._lock:
            backend = self._backend
            had = backend is not None
            self._backend = None
            self._warm_decoded = False
        with self._vad_lock:
            had = had or self._vad is not None
            self._vad = None
            self._vad_error = ""
        if isinstance(backend, _AudioCppBackend):
            # The wrapper alone is not the model: the audio.cpp server keeps it
            # resident until its process stops. Free it too, or the next call
            # just reuses a healthy server and "unload" frees nothing.
            had = backend.stop_server() or had
        if had:
            logger.info("sensevoice: backend released (~323 MB, 0 VRAM)")
        return had

    def refresh_device(self, device: str, audiocpp_url: Optional[str] = None) -> bool:
        """Apply a live ``stt_device`` change without a restart.

        The detector used to capture its backend target once at register(), so a
        chip switch only rewrote config.yaml and the running host kept reporting
        (and using) the old backend forever. Switching drops the cached backend
        so the next utterance builds the new one — CPU builds the local ONNX
        session, GPU/audio.cpp starts the server on first use — and stops a
        spawned audio.cpp server when leaving the GPU path, or it keeps the
        model resident under the new CPU backend. Returns True when the target
        actually changed.
        """
        want = str(device or "cpu").strip().lower()
        url = ((str(audiocpp_url or "").strip().rstrip("/") or None)
               if want in ("gpu", "audiocpp") else None)
        if url == self._audiocpp_base_url:
            return False
        with self._lock:
            old = self._backend
            self._backend = None
            self._warm_decoded = False
            self._audiocpp_base_url = url
        if isinstance(old, _AudioCppBackend):
            try:
                old.stop_server()
            except Exception:  # noqa: BLE001 - a stopped server is the point
                pass
        logger.info("sensevoice: device switched to %s", want)
        return True

    def is_loaded(self) -> bool:
        return self._backend is not None

    # -- inference --------------------------------------------------------
    def preload(self, *, delay: float = 0.0) -> None:
        """Build the inference backend in the background.

        Measured on this host: building the onnxruntime session takes ~3.0 s, and
        the first decode after it costs another ~3 s (ORT kernel warm-up), so the
        first utterance in a fresh process takes ~6 s against ~0.65 s warm — a 9x
        penalty that only the FIRST caller pays.

        That is what makes STT look intermittent on the relay. The relay posts
        straight to `/voice/transcribe` and nothing on that path warms the engine:
        the host's own `warm_stt_provider` returns `action: "noop"` for every
        provider outside `{local, local_command}`, so a plugin STT is never
        pre-loaded, and the relay never calls the `audio/stt-lease` endpoint at
        all. A client that gives up after a few seconds reports "STT didn't work"
        on exactly the first utterance after the gateway has been idle.

        So warm it here, unprompted. Daemon thread, best-effort, never raises: a
        failed preload must not affect a later real request.
        """
        def _go() -> None:
            if delay:
                time.sleep(delay)
            if not self.is_available():
                return
            # Remote GPU backend: warm the audio.cpp server itself (model load
            # ~15-20 s) so the first utterance is fast. Nothing local to build —
            # the server runs its own VAD and stays resident between calls.
            if self._audiocpp_base_url:
                # One warm at a time, same guard as the local path below: two
                # racing preloads would both spawn a server and the second
                # would fail to bind the port.
                with self._preload_lock:
                    if self._preloading:
                        return
                    self._preloading = True
                try:
                    self._get_backend().ensure_server()
                except Exception:  # noqa: BLE001 - warming is an optimisation
                    logger.debug("sensevoice: audio.cpp server warm failed",
                                 exc_info=True)
                finally:
                    with self._preload_lock:
                        self._preloading = False
                return
            # One load at a time: a second preload racing the first would build a
            # second ORT session, and the loser's object is leaked.
            with self._preload_lock:
                if self._preloading:
                    return
                if self._backend is not None and self._warm_decoded:
                    return
                self._preloading = True
            try:
                backend = self._get_backend()
                # Warm the VAD session too; it is only ~1.8 MB but a cold ORT
                # build still costs ~100 ms on the first utterance.
                self._get_vad()
                # If an unload landed while the session was being built, do not
                # warm-decode into a backend that no longer belongs to us: drop
                # the reference and let the next call rebuild cleanly.
                if self._backend is not backend:
                    logger.debug("sensevoice: preload superseded by an unload")
                    return
                # Session creation alone leaves the first real decode slow (ORT
                # builds kernels per input shape on first run), so run one silent
                # decode through the same frontend. 0.5 s of zeros is enough to
                # take the shape path without producing a transcript.
                #
                # `skip_gate=True` matters: both the VAD and the heuristic would
                # correctly call this all-zero clip speechless and return before
                # touching the graph, which is what a warm decode must NOT do.
                warm_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                        warm_path = fh.name
                        fh.write(_silence_wav(seconds=0.5))
                    backend.recognise(Path(warm_path), language=0, ffmpeg=None,
                                      skip_gate=True)
                    self._warm_decoded = True
                    logger.debug("sensevoice: backend preloaded (%s)",
                                 type(backend).__name__)
                except Exception:  # noqa: BLE001 - a partial warm still helps
                    logger.debug("sensevoice: warm decode skipped", exc_info=True)
                finally:
                    if warm_path:
                        try:
                            os.unlink(warm_path)
                        except OSError:
                            pass
            except Exception:  # noqa: BLE001 - warming is an optimisation
                logger.debug("sensevoice: preload failed", exc_info=True)
            finally:
                with self._preload_lock:
                    self._preloading = False

        thread = threading.Thread(target=_go, name="sensevoice-preload", daemon=True)
        thread.start()

    def recognise(self, audio_path: str | Path, *, language: int = 0,
                  text_norm: bool = True) -> EmotionResult:
        """Transcribe and detect the speaker's emotion in one pass.

        ``intensity`` is populated only by the ``onnx`` engine, where it is a
        heuristic in ``0..1`` derived from how decisively the CTC head picked the
        emotion token (softmax margin at the frames where that token won). It is
        a useful ordering — clearly emotional speech scores higher than flat
        speech — but it is not a calibrated annotation, so downstream code treats
        it as a dial, not a measurement.
        """
        if not self.is_available():
            return EmotionResult(error="SenseVoice ONNX model or runtime unavailable")
        try:
            backend = self._get_backend()
            if isinstance(backend, _OnnxBackend):
                backend.text_norm = TEXT_NORM_ON if text_norm else 1
            return backend.recognise(Path(audio_path), language=language, ffmpeg=self._ffmpeg)
        except Exception as exc:  # noqa: BLE001 - never break the turn
            self.last_error = str(exc)
            logger.warning("sensevoice: recognition failed: %s", exc)
            return EmotionResult(error=str(exc))

    # -- introspection ----------------------------------------------------
    def status(self) -> dict[str, Any]:
        info = self.device_info()
        return {"engine": self.engine, "available": self.is_available(),
                "model_dir": str(self.model_dir), "threads": self._threads,
                "itn": self._use_itn,
                "device": info.device, "providers_requested": info.requested,
                "device_describe": info.describe(),
                "backend": info.backend,
                "audiocpp_endpoint": self._audiocpp_base_url,
                "last_error": self.last_error,
                "vad": {"enabled": self.vad_enabled,
                        "available": self.vad_available(),
                        "model": str(self.vad_model_path),
                        "loaded": self._vad is not None,
                        "threshold": self._vad_threshold,
                        "last_error": self._vad_error}}


# --------------------------------------------------------------------------- STT provider


def _language_id(language: Optional[str]) -> int:
    """BCP-47 / informal hint -> SenseVoice language id (0 = auto)."""
    if not language:
        return 0
    key = str(language).strip().lower().replace("_", "-").split("-")[0]
    return _LANG_IDS.get(key, 0)


def make_stt_provider(detector: SenseVoiceEmotion, *, on_result=None,
                      display_name: str = "SenseVoice"):
    """Build a host ``TranscriptionProvider`` around an existing detector.

    Imported lazily so this module stays importable outside a Hermes process
    (tests, benchmarks, dashboards) where ``agent`` is not on the path.
    """
    from agent.transcription_provider import TranscriptionProvider

    label = display_name

    class SenseVoiceSTT(TranscriptionProvider):
        """Hermes speech-to-text backed by the local SenseVoice int8 ONNX model.

        One pass produces both the transcript the user sees and the affect the
        reply voice uses, which is why selecting this provider makes the
        ``pre_transcription`` hook's own decode redundant: :meth:`transcribe`
        reports straight to the pipeline via *on_result*.
        """

        name = "sensevoice"

        @property
        def display_name(self) -> str:
            return label

        def __init__(self, det: SenseVoiceEmotion):
            self._det = det
            # Names of surfaces currently holding the recogniser. A SET, mirroring
            # the host (which adds on every warm and calls release only when the
            # last holder leaves), so a re-acquire cannot leak a count.
            self._lease_held: set[str] = set()
            self._stt_timer: Optional[threading.Timer] = None

        def is_available(self) -> bool:
            try:
                return bool(self._det.is_available())
            except Exception:  # noqa: BLE001
                return False

        def warm(self) -> None:
            """Mic opened — warm the backend so the first utterance is fast.

            Uses the detector THIS provider was built with, not a fresh instance:
            measured here, warming a separate `SenseVoiceEmotion` had zero effect
            because the provider holds its own object and re-built the ORT
            session anyway (6.9 s cold vs 7.1 s "preloaded").

            Hermes runs warm() on EVERY acquire but release() only when the last
            holder leaves, so the lease is tracked as a set of names here too —
            a counter would leak one per re-acquire.

            Cancels any armed unload timer first. Without that, a lease taken
            during the idle window would be torn down moments later by the timer
            the previous release set — the recogniser would vanish mid-recording.
            """
            self._lease_held.add("surface")
            self._cancel_stt_timer()
            self._det.preload()

        def release(self) -> None:
            """Last STT lease dropped — arm the idle unload, unless pinned resident.

            Independent of TTS: the recogniser is CPU/RAM, the voice engine is
            GPU/VRAM, and a user may well want one resident without the other.

            ``unload_after_seconds`` semantics — the SAME window the chip's
            Idle unload picker sets for the TTS engine, so both models idle
            out together and there is one window to remember:

            * ``< 0`` — **always loaded**. ``release()`` drops the lease and does
              nothing else: the recogniser stays resident until the user unloads
              it from the chip (``unload_now()``).
            * ``0`` — unload immediately on the last release.
            * ``> 0`` — arm a one-shot timer that the next ``warm()`` cancels.

            Note desktop dictation acquires on mic-open and releases on
            mic-close, so a positive window arms a timer after **every**
            utterance; ``< 0`` is what stops that. Loading is lease-only on
            GPU (mic / convo / wake-word acquire via ``warm()``) and preloaded
            on CPU; neither path auto-unloads outside this window.
            """
            self._lease_held.clear()
            self._cancel_stt_timer()
            self._arm_idle()

        def _cancel_stt_timer(self) -> None:
            cancel = getattr(self, "_stt_timer", None)
            if cancel is not None:
                cancel.cancel()
                self._stt_timer = None

        def _arm_idle(self) -> None:
            """Arm the shared idle-unload timer (used by release() and load_now()).

            ``< 0`` pins resident, ``0`` unloads immediately, ``> 0`` arms a
            one-shot timer the next ``warm()`` cancels — so a manual load is
            never pinned by a lease, and a lease taken during the window is
            never torn down by a timer a previous load/release set.
            """
            window = self._stt_window()
            if window < 0:
                # Pinned: never schedule anything. The chip is the only unload.
                return
            if window == 0:
                self._det.unload()
                return
            timer = threading.Timer(window, self._det.unload)
            timer.daemon = True
            self._stt_timer = timer
            timer.start()

        def load_now(self) -> bool:
            """Load the recogniser now (chip action), without taking a lease.

            Preloads the backend and arms the same idle-unload timer
            ``release()`` uses, so a manual load respects the chip's
            ``unload_after_seconds`` and still unloads when idle. No lease is
            recorded: a mic / convo / wake-word lease arriving afterwards
            cancels the timer via ``warm()`` and ``release()`` re-arms it when
            the surface lets go, exactly as if the load had been lease-only.
            Returns True when a load was started or the backend is resident.
            """
            self._cancel_stt_timer()
            try:
                self._det.preload()
            except Exception:  # noqa: BLE001 - warming is an optimisation
                logger.debug("sensevoice: manual load failed", exc_info=True)
                return False
            self._arm_idle()
            return True

        def _stt_window(self) -> float:
            # The chip's Idle unload window, shared with the TTS engine — not a
            # separate STT setting. Default 600 (10m) matches the chip default.
            try:
                from hermes_cli.config import load_config_readonly
                entry = ((load_config_readonly() or {}).get("plugins", {})
                         .get("entries", {}).get("zonos3-tts", {})
                         .get("settings", {}) or {})
                return float(entry.get("unload_after_seconds", 600.0) or 0.0)
            except Exception:  # noqa: BLE001 - a settings read must not break STT
                return 600.0

        def unload_now(self) -> bool:
            """Drop the backend immediately (chip action). True when one was held."""
            return self._det.unload()

        def status(self) -> dict[str, Any]:
            return {"loaded": self._det.is_loaded(),
                    "engine": self._det.engine,
                    "available": self._det.is_available(),
                    "backend": self._det.device_info().backend,
                    "audiocpp_endpoint": self._det._audiocpp_base_url,
                    "vad": self._det.status().get("vad", {})}

        def transcribe(self, file_path: str, *, model: Optional[str] = None,
                       language: Optional[str] = None, **extra: Any) -> dict[str, Any]:
            result = self._det.recognise(file_path, language=_language_id(language))
            if not result.ok:
                return {"success": False, "transcript": "", "provider": self.name,
                        "error": result.error}
            if result.no_speech:
                # Heard nothing, which is not a failure: the host re-listens quietly
                # instead of showing "Transcription failed". Same envelope the
                # built-in providers use for silence.
                return {"success": True, "transcript": "", "provider": self.name,
                        "no_speech": True}
            if on_result is not None:
                try:
                    on_result(result)
                except Exception:  # noqa: BLE001 - affect must never break STT
                    logger.debug("sensevoice: reporting affect failed", exc_info=True)
            return {"success": True, "transcript": result.text, "provider": self.name,
                    "emotion": result.emotion, "events": list(result.events),
                    "language": result.language,
                    # `emotion` is "neutral" both for a confident neutral and for
                    # "the model declined" — this is the only way a consumer can
                    # tell them apart without re-parsing raw tokens.
                    "emotion_detected": result.detected}

    return SenseVoiceSTT(detector)
