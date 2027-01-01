"""ZONOS3-Mini TTS for Hermes — native Zyphra ggml server, lease-driven, idle-unloading.

Engine choice, measured on this host (RTX 4090, 2026-11-15):

====================  ======================  =====================  ==============
                      Zyphra `servers/ggml`   `audio.cpp` port       winner
====================  ======================  =====================  ==============
silent-output rate    0/12                    4/10 (needs retry)     Zyphra
backbone throughput   376 frames/s            ~120 frames/s          Zyphra
emotion steering      yes (steering bundle)   not implemented        Zyphra
named voices          `/v2/speakers`          request_options        Zyphra
model unload          none (process only)     `--idle-unload-ms`     audio.cpp
====================  ======================  =====================  ==============

Zyphra wins on correctness and capability. The one thing it lacks — an idle
unload — is exactly what this plugin supplies: it owns the server as a child
process and stops it after the idle window. That reclaims *all* the VRAM (the
0.58 GiB of weights plus KV cache, decoder, and CUDA context), which is strictly
more than audio.cpp's model-only unload.

Emotion: SenseVoice reports an emotion per utterance; ZONOS3 turns it into
prosody through its *steering bundle* (`emotions.*`, `mood.*`, `delivery.*`
directions served by `GET /v2/controls`). This plugin maps SenseVoice's labels
onto those directions and sends them as request `controls`. Verified to change
the audio: `emotions.happy` raised zero-crossing rate ~20% and RMS ~12% vs
baseline; `emotions.sad` lowered them ~15%/~21%.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import array
from pathlib import Path
from typing import Any, Optional

from agent.tts_provider import TTSProvider

logger = logging.getLogger(__name__)

# Sibling modules. Loaded defensively: a broken emotion half must never stop the
# TTS provider from registering — losing the voice would be far worse than losing
# the affect.
try:  # pragma: no cover - import plumbing
    from . import emotion as emotion_mod
except Exception:  # noqa: BLE001
    try:
        import emotion as emotion_mod          # type: ignore[no-redef]
    except Exception:  # noqa: BLE001
        emotion_mod = None                     # type: ignore[assignment]

try:  # pragma: no cover - import plumbing
    from .sensevoice import SenseVoiceEmotion
    from . import sensevoice as sensevoice_mod
except Exception:  # noqa: BLE001
    try:
        from sensevoice import SenseVoiceEmotion  # type: ignore[no-redef]
        import sensevoice as sensevoice_mod      # type: ignore[no-redef]
    except Exception:  # noqa: BLE001
        SenseVoiceEmotion = None               # type: ignore[assignment]
        sensevoice_mod = None                  # type: ignore[assignment]

try:  # pragma: no cover - import plumbing
    from .ducking import AudioDucker
except Exception:  # noqa: BLE001
    try:
        from ducking import AudioDucker  # type: ignore[no-redef]
    except Exception:  # noqa: BLE001
        AudioDucker = None  # type: ignore[assignment]

# --------------------------------------------------------------------------- defaults

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 1919

# Measured: the server binds in ~2 s (weights load before the listener opens), so
# stopping the process on an idle window costs little and returns every byte of
# VRAM. 5 minutes keeps a conversation warm across pauses without holding the GPU
# through a long away period.
_DEFAULT_UNLOAD_AFTER = 300.0
_DEFAULT_START_TIMEOUT = 120.0
_DEFAULT_REQUEST_TIMEOUT = 300.0
_DEFAULT_RETRY_ATTEMPTS = 3

# The desktop composer's "Read replies aloud" switch. It is a machine-level UI
# preference (a "true"/"false" string, shared across profiles), NOT a per-provider
# lease: the host's /api/audio/tts-lease warms only the CONFIGURED tts.provider, so
# when another provider (gemini, ...) serves read-aloud this local engine never got
# the lease and stayed cold for the first reply after the toggle. The plugin mirrors
# the switch itself: selected -> warm_read_aloud(), deselected -> release_read_aloud()
# which unloads immediately unless another lease source or a peer host holds it.
_READ_ALOUD_PREF_KEY = "hermes.desktop.autoSpeakReplies"
_READ_ALOUD_POLL_SECONDS = 2.0

# How long a "may I collect this adopted engine?" verdict is trusted. It runs on
# the 1s heartbeat and asks the OS for the engine's parent, so it is cached; the
# window is short enough that a peer dying or starting up is still noticed.
_COLLECTOR_CACHE_SECONDS = 5.0

# Socket read sizes for streamed PCM. The first read is deliberately small: it
# bounds time-to-first-audio, because resp.read(n) blocks until n bytes arrive.
# After that the pipe is warm and a larger block only saves syscalls.
_FIRST_READ_BYTES = 4096
_READ_BYTES = 65536

# Amplitude (int16) below which a sample counts as silence when trimming the
# engine's edge padding. ~-60 dBFS. Named rather than a bare 32 so the two trim
# paths (_trim_edges and the incremental stream trim) cannot drift apart.
_PAD_FLOOR = 32

# "Meet, then settle" -- the only form of it this bundle allows.
#
# The module docstring describes the voice meeting the user's affect and then
# settling toward calm. One utterance cannot do that: the bundle publishes
# `steer_release: null`, and the server answers `steer_hold` below 1 with a 400
# ("steer_hold below 1 needs a steering bundle with steer_release"). A dose is
# therefore constant for the whole take -- there is no in-sentence decay.
#
# So the settle happens ACROSS the reply instead: the first sentence is spoken at
# full dose (the "I heard you" beat), and each later sentence is scaled further
# toward the plain voice. By the third sentence the reply is mostly itself, which
# is the point -- a whole reply steeped in performed sympathy is worse than one
# that acknowledges and then simply works.
#
# Index beyond the tuple holds at the last value.
_SETTLE_FACTORS = (1.0, 0.75, 0.55, 0.45)

# How much audio to hold back from a streamed sentence's tail so it can still be
# trimmed. The engine pads ~240 ms at the end of a take; this must exceed that or
# the trailing silence is emitted before the trim ever sees it.
_TAIL_HOLD_MS = 400

# -- prosody defaults -------------------------------------------------------
# The docs' own advice (guide.md, "Expressiveness in hidden space"):
#
#   "Livelier readings are also higher and slower ... and the direction keeps
#    that; the speaker-embedding `pitch_range` axis widens the spread at a
#    constant F0 level, so it is the cleaner control of the two."
#
# Measured here on a 200-char neutral sentence, 3 seeds each, octave-corrected
# F0 (P10-P90 span). "More dynamic" means spread up with the level flat:
#
#   control             F0 spread        RMS      peak
#   (neutral)         7.6 +/-0.4 st    -24.6     -5.0
#   pitch_range 1.0  11.8 +/-1.3 st    -24.8     -3.6
#   pitch_range 1.5  12.9 +/-2.7 st    -23.7     -2.7
#   pitch_range 2.0  12.5 +/-0.5 st    -26.9     -2.3
#   pitch_range 2.5  14.8 +/-0.6 st    -26.8     -5.2
#   expressive 4.0    9.8 st          -23.7*    -5.3   (+3 dB, little spread)
#   delivery.loud 2   9.3 +/-0.4 st   -19.0     -2.2   (+5.6 dB: gain, not dynamics)
#
# pitch_range is the only lever that widens the contour without pushing the level
# — 2.0 takes the spread from 7.6 to 12.5 st (+65%) with RMS flat. `expressive`
# and `delivery.loud` mostly buy loudness, which is what made neutral replies
# sound emphatic, so `expressive` is off and the boost stays modest.
_DEFAULT_DYNAMIC_RANGE = 2.0     # pitch.pitch_range: "a bit more dynamic", not theatrical
_DEFAULT_EXPRESSIVE = 0.0        # expressive.expressive — loudness, not dynamics; opt-in only
_DEFAULT_VOLUME_BOOST = 2.0      # delivery.loud, safe band 0-4; the engine's only real gain

# Ceiling on how far an emotion may push, whatever intensity arrives. Detection
# over-fires and the emotions stack on top of the always-on prosody, so this is a
# safety rail, not a taste setting: at 1.0 a happy turn peaked at -0.5 dBFS (the
# limiter); at 0.7 it centres near -2.2 dBFS and stays a colouring rather than a
# shout. See emotion_controls().
# Raised from 0.7 after measuring the actual limiter headroom rather than
# trusting the old comment. The 0.7 ceiling was set when a happy turn peaked at
# -0.5 dBFS -- but that measurement predates the always-on prosody stack, and the
# cause was the STACK, not the dose: with volume_boost 2.0 the UNSTEERED baseline
# already peaks at 0.00 dBFS, so no dose value can add emphasis because there is
# no headroom left to express it. That is why emotion needed "more emphasis" and
# raising the cap would not have delivered it.
#
# 0.9 keeps a little protection for mis-detections (SenseVoice calls plenty of
# ordinary speech "happy") without clamping the directions that need to read
# clearly.
_EMOTION_MAX_DOSE = 0.9

# Steer-then-hold. A constant hidden-space push integrates over a long line: the
# model copies the style of speech it has already produced, so stacked liveliness
# + valence + arousal climb in pitch and loudness towards shouting. Zyphra measured
# a stacked voice design climbing in 19 of 24 takes with the push held constant,
# and chose onset 4 s / ramp 1 s / hold 0.35 as the largest hold that stayed
# neutral. Their numbers: hold 1.0 = +7.2 st and +7.0 dB after the first 5 s;
# hold 0.35 = +0.6 st / +5.2 dB. We follow their default because our shipped
# expressive 4 + pitch_range 1.5 are exactly the "stacked" case they warn about.
# Only sent when the live bundle advertises `steer_release` — a `steer_hold` below
# 1 without it is a 400.
_DEFAULT_STEER_HOLD = 0.35
_DEFAULT_STEER_ONSET = 4.0
_DEFAULT_STEER_RAMP = 1.0
_UNSET = object()

# Every field `POST /v2/generate` (GenerateRequest) accepts. The object is CLOSED:
# any other key is a 422 ("instance invalid as per false-schema"), measured even
# for a no-op value like `speed: 1.0`. Taken from docs/api.md + the OpenAPI schema,
# so unknown caller kwargs are dropped instead of failing the utterance.
_ENGINE_FIELDS = frozenset({
    "text", "language", "text_normalization", "stream", "stream_decode",
    "stream_codebooks", "stream_codebooks_scope", "format", "seed",
    "temperature", "topk", "top_p", "min_p",
    "repetition_window", "repetition_penalty", "repetition_codebooks",
    "max_tokens", "speaker_audio_base64", "speaker_embedding_base64",
    "speaker_embedding_id", "speaker_reference_codes", "speaker_mode",
    "speaker_blend_embedding_id_a", "speaker_blend_embedding_id_b",
    "speaker_blend_t", "speaker_cfg_scale", "condition_buckets",
    "condition_values", "silence_prefill_frames", "start_immediately",
    "accent", "accent_strength", "controls", "control_spans",
    "control_span_rate", "control_span_follow", "control_span_lead",
    "control_span_lag", "controls_cfg_scale",
    "steer_hold", "steer_onset_seconds", "steer_ramp_seconds",
    "laci", "short_text", "decoder", "headroom_db", "fade_out_ms",
    "decode_context",
})

# --------------------------------------------------------------------------- emotion

# SenseVoice emotion labels -> ZONOS3 steering directions, verified against
# GET /v2/controls on a live server (bundle `studio_mect60k_x10`).
#
# `emotions.*` and `delivery.*` take a dose (1.0 = the bundle's nominal step,
# negative reverses).
#
# DELIBERATELY NO `mood.valence` / `mood.arousal` HERE. Those are the loudest
# thing in the bundle and they stack super-additively with each other. Measured
# on a neutral 95-char sentence, three seeds each:
#
#   control                     RMS      peak(max)
#   (neutral)                 -21.4 dB    -2.2
#   mood.arousal 5.5 alone    -21.7 dB    -1.6
#   mood.arousal 6.5 alone    -18.2 dB    -1.2
#   mood.valence 6.5 alone    -20.9 dB    -2.6
#   BOTH 6.5 / 5.5            -14.8 dB    -0.4   <- +6.6 dB, pinned to the limiter
#
# Neither axis alone moves the level, but together they do — which is what the
# guide means by "the directions share one large 'emotional reading vs neutral'
# component". At the old presets a happy or excited turn rendered 12-13 dB hot
# against a neutral baseline with its peak on 0 dBFS, and that is the "random
# yelling / dramatic exclamation" coming out of sentences that had nothing
# dramatic in them: a mis-detected emotion was switching those coordinates on.
#
# `emotions.*` alone carries the affect (it costs ~1-2 dB, not 13) so the
# expression survives without the shout. If you want the full mood-pad
# behaviour back, add the coordinates explicitly via `controls` — but expect it
# to be loud.
EMOTION_CONTROLS: dict[str, dict[str, float]] = {
    "neutral":   {},
    "happy":     {"emotions.happy": 1.0},
    "excited":   {"emotions.happy": 1.2, "emotions.ecstatic": 0.6, "delivery.tempo": 1.0},
    "sad":       {"emotions.sad": 1.2},
    "angry":     {"emotions.angry": 1.2},
    # Frustration is anger plus duration. It needs its own entry or the label
    # returned an EMPTY steer and the reply fell back to the engine default --
    # the one affect that most needs a deliberate voice got no voice at all.
    # Slightly lower than angry because a frustrated user is worn down rather
    # than activated, and a hotter read is the last thing they want.
    "frustrated": {"emotions.angry": 1.0, "emotions.disappointed": 0.5},
    "fearful":   {"emotions.fearful": 1.0},
    "surprised": {"emotions.surprised": 1.0},
    "disgusted": {"emotions.disgusted": 1.0},
}

# Every label the detector can emit, or that escalation can produce. Both
# control tables must cover this set: a label with no entry silently falls back
# to the engine default, which is the failure this constant exists to prevent.
DETECTABLE_EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful",
                       "disgusted", "surprised", "frustrated", "excited")

_MOOD_KEYS = frozenset({"mood.valence", "mood.arousal", "mood.dominance",
                        "mood.loudness", "mood.tempo", "mood.clarity",
                        "mood.articulation"})
# The bundle's neutral mood vector (GET /v2/controls -> sets.mood.calibration).
_MOOD_DEFAULT = {"valence": 4.0, "arousal": 4.0, "dominance": 4.0,
                 "loudness": 2.0, "tempo": 4.0, "clarity": 2.0, "articulation": 4.0}


def emotion_controls(emotion: Optional[str], intensity: float = 1.0) -> dict[str, float]:
    """Map a SenseVoice emotion label to ZONOS3 request `controls`.

    *intensity* (0-2) blends between neutral and full expression. Unknown labels
    return ``{}`` — an unrecognised emotion must never break speech, and neutral
    sends no controls at all so the engine uses its own defaults.

    The result is capped at ``_EMOTION_MAX_DOSE``. Note the cap is NOT the lever
    for "more emphasis": measured with the live stack, the unsteered baseline
    already sits at the limiter, so a higher dose clamps instead of expressing.
    Emphasis comes from leaving headroom in the always-on gain (volume_boost),
    which is why that is the setting to lower if emotion sounds flat. Full dose on
    top of the always-on prosody stack drove the peak to -0.5 dBFS on a happy turn
    against -1.5 for neutral — i.e. into the engine's limiter, which is heard as
    a shout. At 0.7 the
    same turn centres around -2.2 dBFS: still audibly different from neutral, with
    headroom left for the realisation peaks that actually carry emotion. Detection
    also over-fires (SenseVoice calls plenty of ordinary speech "happy"), so a dose
    that stays pleasant when it is WRONG matters more than maximum expression when
    it is right.
    """
    key = (emotion or "neutral").strip().lower()
    spec = EMOTION_CONTROLS.get(key) or {}
    t = max(0.0, min(2.0, float(intensity)))
    if not spec or t <= 0:
        return {}
    t = min(t, _EMOTION_MAX_DOSE)
    out: dict[str, float] = {}
    for name, value in spec.items():
        if name in _MOOD_KEYS:
            neutral = _MOOD_DEFAULT.get(name.split(".", 1)[1], 4.0)
            out[name] = round(neutral + (value - neutral) * t, 2)
        else:
            out[name] = round(value * t, 2)
    return out


# --------------------------------------------------------------------------- client


class EngineClient:
    """Minimal HTTP client for the ZONOS3 server (stdlib only).

    The server is local and speaks plain JSON, so keeping ``pip_dependencies``
    empty is worth more than shaving milliseconds: a plugin that cannot fail to
    install.
    """

    def __init__(self, base_url: str, timeout: float = _DEFAULT_REQUEST_TIMEOUT,
                 token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token = token
        self.last_error = ""

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _request(self, path: str, payload: Optional[dict] = None,
                 timeout: Optional[float] = None) -> tuple[int, bytes]:
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=body, headers=self._headers(),
            method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            return resp.status, resp.read()

    def close(self) -> None:
        """Kept for symmetry with the pooled clients; nothing is held open here."""

    def health(self, timeout: float = 2.0) -> bool:
        try:
            status, body = self._request("/v2/health", timeout=timeout)
            return status == 200 and b"ok" in body
        except Exception:  # noqa: BLE001
            return False

    def speakers(self, timeout: float = 8.0) -> list[dict]:
        try:
            status, body = self._request("/v2/speakers", timeout=timeout)
            return json.loads(body).get("speakers", []) if status == 200 else []
        except Exception:  # noqa: BLE001
            return []

    def generate_wav(self, payload: dict, timeout: Optional[float] = None) -> bytes:
        """Buffered WAV synthesis via /v2/generate (stream=false, format=wav)."""
        body = {**payload, "stream": False, "format": "wav"}
        status, raw = self._request("/v2/generate", body,
                                    timeout=timeout or self.timeout)
        if status != 200:
            raise RuntimeError(f"ZONOS3 server returned HTTP {status}")
        if not raw:
            raise RuntimeError("ZONOS3 server returned no audio")
        if raw[:4] != b"RIFF":
            raise RuntimeError(f"ZONOS3 server returned a non-WAV body ({raw[:16]!r})")
        return raw

    def generate_pcm(self, payload: dict, timeout: Optional[float] = None):
        """Streaming synthesis via /v2/generate (stream=true, format=pcm).

        Returns ``(sample_rate, chunks)`` where *chunks* yields **int16 mono**
        blocks. The engine streams **float32** (``X-Audio-Format: float32`` on
        the chunked response) at the decoder's own rate — measured 44100 Hz, not
        the 24000 Hz Hermes assumes — so both the width and the rate are read
        from the response headers and the float32 samples are converted here.
        Handing raw float32 bytes to a consumer that expects int16 produces
        white noise at the wrong speed, not silence, so the conversion is not
        optional.
        """
        body = {**payload, "stream": True, "format": "pcm"}
        req = urllib.request.Request(
            f"{self.base_url}/v2/generate", data=json.dumps(body).encode(),
            headers=self._headers(), method="POST")
        import struct

        resp = urllib.request.urlopen(req, timeout=timeout or self.timeout)
        try:
            if resp.status != 200:
                raise RuntimeError(f"ZONOS3 server returned HTTP {resp.status}")
            try:
                rate = int(resp.headers.get("X-Audio-Sample-Rate") or 0)
            except (TypeError, ValueError):
                rate = 0
            if rate <= 0:
                raise RuntimeError(
                    "ZONOS3 streamed audio without X-Audio-Sample-Rate; "
                    "playback rate would be a guess")
            fmt = str(resp.headers.get("X-Audio-Format") or "float32").strip().lower()
            channels = int(resp.headers.get("X-Audio-Channels") or 1)

            def _convert(raw: bytes) -> bytes:
                """float32 (or already-int16) little-endian -> int16 LE."""
                if fmt == "pcm16":
                    usable = len(raw) - (len(raw) % 2)
                    return raw[:usable]
                usable = len(raw) - (len(raw) % 4)
                if usable <= 0:
                    return b""
                # struct is ~2x faster than a Python loop and keeps this stdlib-only.
                samples = struct.unpack("<%df" % (usable // 4), raw[:usable])
                out = array.array("h", (
                    -32768 if v <= -1.0 else 32767 if v >= 1.0 else int(v * 32767.0)
                    for v in samples
                ))
                if sys.byteorder == "big":
                    out.byteswap()
                return out.tobytes()

            def _chunks():
                carry = b""
                frame = 4 if fmt != "pcm16" else 2
                # First read small, then fill the pipe.
                #
                # ``resp.read(n)`` blocks until the socket has n bytes (or EOF),
                # so a 64 KB request withholds audio until the engine has produced
                # 64 KB. At 44.1 kHz mono int16 that is 743 ms of audio sitting in
                # a buffer before the caller sees its first sample — measured here
                # as a 1.94 s time-to-first-chunk on a long utterance, while every
                # subsequent chunk arrived in 0.0 ms because it was already queued.
                #
                # A 4 KB first read returns at the same wall-clock moment (122 ms
                # avg vs 225 ms even) but hands over only 46 ms of audio, so
                # playback starts while the rest is still being generated. After
                # the first block the socket is warm and latency stops mattering,
                # so the larger size is used to cut syscall overhead.
                block_size = _FIRST_READ_BYTES
                try:
                    while True:
                        block = resp.read(block_size)
                        block_size = _READ_BYTES
                        if not block:
                            break
                        block = carry + block
                        usable = len(block) - (len(block) % frame)
                        carry = block[usable:]
                        if usable:
                            pcm = _convert(block[:usable])
                            if pcm:
                                yield pcm
                    # a trailing partial sample is dropped, never misaligned
                finally:
                    # Barge-in departs by breaking out of the consumer's for-loop,
                    # which abandons this generator mid-iteration. Without this the
                    # socket stays open, the engine's writer keeps succeeding, and
                    # it decodes the rest of the utterance into a buffer nobody
                    # reads — burning the GPU exactly when the user is talking.
                    # The engine cancels on a gone response (generate.cpp: "the
                    # response is gone ... stop generating"), so closing here is
                    # what actually stops the work.
                    try:
                        resp.close()
                    except Exception:  # noqa: BLE001 - teardown must not raise
                        pass

            return rate, channels, _chunks()
        except Exception:
            resp.close()
            raise



# --------------------------------------------------------------------------- audio


def _samples(raw: bytes):
    """int16 samples of a 16-bit mono WAV body."""
    import array
    samples = array.array("h")
    body = raw[44:]
    samples.frombytes(body[: len(body) - (len(body) % 2)])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def wav_is_silent(raw: bytes) -> bool:
    """True when a WAV body carries no audible samples.

    The native engine measured 0/12 silent, but a silent result is a *successful*
    HTTP response with a well-formed header, so samples are the only signal that
    distinguishes it from speech. Checking costs one pass over a few hundred KB
    and turns the failure users report as "read-aloud does nothing" into a retry.
    """
    if len(raw) < 44 or raw[:4] != b"RIFF":
        return True
    return not any(_samples(raw))


def wav_peak(raw: bytes) -> int:
    return max((abs(x) for x in _samples(raw)), default=0)


# ── spoken-form cleanup ────────────────────────────────────────────────
# The engine's text normalizer (zyphra-textnorm, `text_normalization: true` by
# default) verbalizes a lone symbol as its name: "2*8" is spoken "two asterisk
# eight", "report_v2" as "report underscore v two", "a | b" as "a vertical bar
# b". Assistant output is full of those characters as markdown and code residue,
# so a reply that should read as prose spells punctuation instead.
#
# Characters below are replaced with a SPACE (not dropped) so `snake_case` reads
# as two words rather than one fused token. "/" is deliberately absent: it is the
# one symbol whose name is worth hearing, because a path or a slash command reads
# naturally as "slash".
_SYMBOL_NAMES = frozenset("*#@&_|~^`\\\u00a7\u2122\u00ae\u00a9")
# Signs that still mean something next to a number: "$5.32", "50%", "3 + 4".
# Kept only when the nearest non-space neighbour on either side is a digit —
# standalone ("a + b", "x = y") they are noise and would be spoken as names.
_NUMERIC_SIGNS = frozenset("$£€¥₩%+=")


def _neighbour(text: str, index: int, step: int) -> str:
    """The nearest non-space character in *step* direction, or "" at an edge."""
    i = index + step
    while 0 <= i < len(text) and text[i] in " \t":
        i += step
    return text[i] if 0 <= i < len(text) else ""


def _strip_symbol_names(text: str) -> str:
    """Replace symbols the engine would speak as names with a space.

    Pure function. URLs are dropped whole: ``https://x/a?b=1`` is otherwise read
    as "h t t p s colon slash slash ... question mark ... equal sign", and no
    listener wants that. "/" elsewhere is preserved (spoken "slash"); numeric
    signs survive only when they sit beside a digit, so amounts and percentages
    keep their spoken form. Text consisting of nothing but symbols is returned
    unchanged: an empty request is a 400, and one stray word beats a failed
    utterance.
    """
    import re

    if not text:
        return text
    cleaned_text = re.sub(r"(?:https?://|www\.)\S+", " ", text, flags=re.IGNORECASE)
    out: list[str] = []
    for index, ch in enumerate(cleaned_text):
        if ch in _SYMBOL_NAMES or (
                ch in _NUMERIC_SIGNS
                and not (_neighbour(cleaned_text, index, -1).isdigit()
                         or _neighbour(cleaned_text, index, +1).isdigit())):
            out.append(" ")
        else:
            out.append(ch)
    cleaned = "".join(out)
    if not cleaned.strip():
        return text
    if cleaned == text:
        return text
    return re.sub(r"[ \t]{2,}", " ", cleaned)



def _split_for_engine(text: str, budget: int) -> list[str]:
    """Split *text* into engine-sized pieces at sentence, then clause, boundaries.

    The engine's generation cap is per request and it does not report hitting it,
    so a long line is either spoken in full as several takes or silently cut. The
    split prefers ``.!?`` followed by whitespace, falls back to ``,;:`` and then to
    a hard cut on whitespace, so a piece never lands mid-word. Nothing is dropped:
    the join of the pieces is the original text apart from collapsed spacing.

    Marker-safe: the start marker (U+E002) and the pause markers (U+E003-U+E006)
    are only legal on a checkpoint that has them, and only as the first character
    (start) or after a word and its glued punctuation (pause). A naive split can
    leave one of those private-use characters at the head of a later piece, which
    the engine answers with a 400. So any orphaned marker in a non-first piece is
    stripped, and a first-piece start marker is preserved.
    """
    import re

    # Private-use markers the checkpoint may tokenize. Everything else in this
    # range is left alone: a caller's own text may legitimately contain it.
    _MARKERS = "\ue002\ue003\ue004\ue005\ue006"

    text = text.strip()
    if len(text) <= budget:
        return [text]

    boundaries = [r'(?<=[.!?])\s+', r'(?<=[,;:])\s+', r'\s+']
    pieces: list[str] = []
    rest = text
    while len(rest) > budget:
        cut = -1
        for pattern in boundaries:
            candidates = [m.start() for m in re.finditer(pattern, rest[:budget])]
            if candidates:
                cut = candidates[-1]
                break
        if cut <= 0:
            cut = budget            # one gigantic token; nothing sane to split on
        piece = rest[:cut].strip()
        if piece:
            pieces.append(piece)
        rest = rest[cut:].lstrip()
    if rest.strip():
        pieces.append(rest.strip())

    # Keep a start marker only at the very beginning; drop markers that a cut
    # stranded at the head of a later piece (they would be a 400 there).
    return [
        piece if index == 0 else piece.lstrip(_MARKERS).lstrip()
        for index, piece in enumerate(pieces)
    ]


def _wav_pcm(wav: bytes) -> tuple["np.ndarray", int, int] | tuple[None, int, int]:
    """Decode a WAV to (int16 samples, channels, rate). Never raises."""
    import io
    import wave

    import numpy as np

    try:
        with wave.open(io.BytesIO(wav)) as src:
            channels = src.getnchannels()
            width = src.getsampwidth()
            rate = src.getframerate()
            raw = src.readframes(src.getnframes())
    except Exception:  # noqa: BLE001 - a bad part is skipped, not fatal
        return None, 0, 0
    if width != 2 or not raw:
        return None, channels, rate
    return np.frombuffer(raw, dtype="<i2").astype(np.float64), channels, rate


def _trim_edges(samples: "np.ndarray", rate: int, *, lead_ms: int = 40,
                tail_ms: int = 20, floor: int = 32) -> "np.ndarray":
    """Cut the leading and trailing silence, keeping a short natural margin.

    Every request renders in isolation, and the engine pads both ends (measured:
    202-256 ms of leading silence, 0-49 ms trailing). Concatenating those parts
    adds a quarter second of dead air AT EVERY SEAM, which is heard as the voice
    gapping between sentences. Keeping `lead_ms` / `tail_ms` of real margin stops
    the splice from sounding clipped while removing the bulk of the pause.
    """
    import numpy as np

    if samples is None or samples.size == 0:
        return samples
    loud = np.nonzero(np.abs(samples) > floor)[0]
    if loud.size == 0:
        return samples
    lead = int(rate * lead_ms / 1000)
    tail = int(rate * tail_ms / 1000)
    start = max(0, int(loud[0]) - lead)
    end = min(samples.size, int(loud[-1]) + 1 + tail)
    return samples[start:end]


def _match_levels(parts: list["np.ndarray"], rate: int,
                  *, enabled: bool = True,
                  cap_db: float = 8.0) -> tuple[list["np.ndarray"], list[float]]:
    """Bring each part to the reply's median RMS, so the seams do not step.

    The engine's own level wanders between takes — measured **6.1 dB** across takes
    ranging from a 55-character sentence to a one-word "Alright." — and replies
    routinely END on a short sentence, which is a different take shape altogether.
    Because each sentence is its own request, that variance lands directly on the
    seam: the voice steps mid-reply and the last line lands at its own level.

    The target is the MEDIAN, not the loudest part. Matching everything up to the
    loudest would push the whole reply louder on the strength of one outlier (often
    the short final sentence), risking the limiter; the median leaves the majority
    of the reply untouched and pulls the outlier toward them, which is what "even"
    should mean.

    Corrections are capped at ±8 dB: a part that looks 15 dB quiet is a failed take
    or a whisper the text asked for, and flattening that would erase intended
    dynamics.

    Returns the adjusted parts and the gain applied to each (dB, for logging).
    """
    import numpy as np

    if not enabled or len(parts) < 2:
        return parts, [0.0] * len(parts)
    levels: list[float] = []
    for part in parts:
        if part is None or part.size == 0:
            levels.append(float("-inf"))
            continue
        rms = float(np.sqrt((part ** 2).mean()))
        levels.append(20 * np.log10(rms) if rms > 0 else float("-inf"))
    speech = [v for v in levels if v > float("-inf")]
    if len(speech) < 2:
        return parts, [0.0] * len(parts)
    target = float(np.median(speech))
    gains: list[float] = []
    out: list[np.ndarray] = []
    for part, level in zip(parts, levels):
        if part is None or level == float("-inf"):
            gains.append(0.0)
            out.append(part)
            continue
        gain = max(-cap_db, min(cap_db, target - level))
        gains.append(gain)
        out.append(part * (10 ** (gain / 20.0)) if abs(gain) > 0.05 else part)
    return out, gains


def _parts_to_wav(parts: list["np.ndarray"], channels: int, rate: int) -> bytes:
    """Build one honest WAV from adjusted sample arrays."""
    import io
    import wave

    import numpy as np

    pcm = np.concatenate([p for p in parts if p is not None and p.size])
    clipped = np.clip(np.rint(pcm), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as dst:
        dst.setnchannels(channels or 1)
        dst.setsampwidth(2)
        dst.setframerate(rate or 44100)
        dst.writeframes(clipped.tobytes())
    return buffer.getvalue()


def _trim_raw_pcm(pcm: bytes, rate: int, *, lead_ms: int = 40,
                  tail_ms: int = 20, floor: int = 32,
                  ref_db: Optional[float] = None,
                  level_match: bool = True,
                  cap_db: float = 8.0) -> tuple[bytes, Optional[float]]:
    """Trim edge silence from raw int16 mono PCM and match it to a reference level.

    The streaming path receives bare samples rather than a WAV container, so this
    wraps :func:`_trim_edges` for it. Returns the new PCM and the level to use as
    the reference next time.

    The reference is a RUNNING MEDIAN, not the first sentence's level. Callers
    cannot see the whole reply (the host streams sentence by sentence as tokens
    arrive), so an anchor set by sentence one would be arbitrary — and if that
    sentence happened to be short, every later sentence would be matched to an
    unrepresentative target. A median over what has been heard so far converges on
    the reply's own norm without needing to see the end of it.
    """
    import math

    import numpy as np

    if not pcm:
        return pcm, ref_db
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    if samples.size == 0:
        return pcm, ref_db
    rms = float(np.sqrt((samples ** 2).mean()))
    level = 20 * math.log10(rms) if rms > 0 else None
    if ref_db is None and level is not None:
        ref_db = level
    trimmed = _trim_edges(samples, rate, lead_ms=lead_ms, tail_ms=tail_ms,
                          floor=floor)
    if trimmed is None or trimmed.size == 0:
        return pcm, level
    if level_match and ref_db is not None:
        rms = float(np.sqrt((trimmed ** 2).mean()))
        if rms > 0:
            gain = max(-cap_db, min(cap_db, ref_db - 20 * math.log10(rms)))
            if abs(gain) > 0.05:
                trimmed = trimmed * (10 ** (gain / 20.0))
    clipped = np.clip(np.rint(trimmed), -32768, 32767).astype("<i2")
    # Return the sentence's OWN level (measured before trimming, pad included —
    # every sentence carries the same pad, so the comparison is fair), not the
    # reference used for the gain: the caller keeps a running median of what was
    # heard, and feeding it the previous median would collapse the window into
    # repeated copies of one number.
    return clipped.tobytes(), level


def _merge_wav(parts: list[bytes]) -> bytes:
    """Concatenate WAV bodies into one WAV, keeping the first header's format.

    Concatenating whole files would leave a 44-byte header mid-stream that a
    player treats as audio (audible click, and the duration lies). Splicing only
    the PCM data and rewriting the size fields produces one honest container.
    """
    if not parts:
        return b""
    if len(parts) == 1:
        return parts[0]
    import struct
    first = parts[0]
    if len(first) < 44 or first[:4] != b"RIFF":
        return first
    pcm = bytearray()
    for part in parts:
        # Walk to the data chunk rather than assuming 44 bytes: some encoders
        # emit a LIST/INFO chunk before it.
        if len(part) < 44 or part[:4] != b"RIFF":
            continue
        offset = 12
        while offset + 8 <= len(part):
            chunk_id = part[offset:offset + 4]
            chunk_size = struct.unpack("<I", part[offset + 4:offset + 8])[0]
            if chunk_id == b"data":
                pcm += part[offset + 8: offset + 8 + chunk_size]
                break
            offset += 8 + chunk_size + (chunk_size & 1)
    header = bytearray(first[:first.find(b"data") + 8])
    struct.pack_into("<I", header, 4, 36 + len(pcm))
    struct.pack_into("<I", header, len(header) - 4, len(pcm))
    return bytes(header) + bytes(pcm)


# --------------------------------------------------------------------------- engine


def _trim_stack(text: str) -> str:
    """Keep only the frames that say WHO started the engine.

    A full stack is 12 frames of importlib and plugin plumbing; the decision is
    always within the last few. Dropping the harness noise is what makes the
    difference between a logged trace nobody reads and a named call site.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    interesting = [ln for ln in lines
                   if "zonos3" in ln or "tts" in ln.lower()
                   or "voice" in ln.lower() or "gateway" in ln.lower()]
    return "\n".join(interesting[-8:] or lines[-6:])


def _engine_processes(image: str = "zonos3-server.exe" if os.name == "nt" else "zonos3-server") -> list[tuple[int, int]]:
    """``[(pid, parent_pid)]`` for every running process matching *image*.

    Native, for the same reason ``_pid_running`` is: the alternatives are
    subprocesses. Measured on this host, ``tasklist /FI IMAGENAME`` takes ~370 ms
    and a PowerShell/CIM query ~900 ms, while ``CreateToolhelp32Snapshot`` reads
    the whole process table in ~20 ms with no process spawn. Two of these call
    sites are on user-visible paths (the chip's status route and the 1s
    heartbeat), where a quarter-second stall per poll is the whole cost.

    POSIX falls back to ``pgrep`` (no toolhelp equivalent in stdlib).
    """
    target = (image or "").lower()
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            TH32CS_SNAPPROCESS = 0x00000002
            INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

            class PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260),
                ]

            k32 = ctypes.windll.kernel32
            k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
            snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
            if not snap or snap == INVALID_HANDLE_VALUE:
                return []
            found: list[tuple[int, int]] = []
            try:
                entry = PROCESSENTRY32W()
                entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
                ok = k32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(entry))
                while ok:
                    if (entry.szExeFile or "").lower() == target:
                        found.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID)))
                    ok = k32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(entry))
            finally:
                k32.CloseHandle(ctypes.c_void_p(snap))
            return found
        out = subprocess.run(["pgrep", "-f", Path(target).stem],
                             capture_output=True, text=True, timeout=10).stdout or ""
        return [(int(t), 0) for t in out.split() if t.strip().isdigit()]
    except Exception:  # noqa: BLE001 - a failed probe reports "none running"
        return []


def _engine_parent_pid(image: str = "zonos3-server.exe" if os.name == "nt" else "zonos3-server") -> Optional[int]:
    """Pid of the process that actually parented the engine, or None.

    Used to test whether an owner *record* is telling the truth. The engine can
    outlive its spawner, and a peer that merely adopted it can rewrite the record
    without holding the child handle -- so a live `owner_pid` alone is not proof.
    The OS parent is measured, not remembered.
    """
    found = _engine_processes(image)
    return found[0][1] if found else None


def _pcm_has_audio(pcm: bytes, floor: int = _PAD_FLOOR) -> bool:
    """True when *pcm* contains at least one sample above the silence floor.

    Used to tell a real take from an all-zero one before handing anything to the
    speaker. Cheap: a max over the buffer, and it stops at the first loud sample
    in the common case because callers pass the growing prefix.
    """
    if not pcm:
        return False
    try:
        import numpy as np

        samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2")
        if samples.size == 0:
            return False
        return bool(np.abs(samples.astype(np.int32)).max() > floor)
    except Exception:  # noqa: BLE001 - a failed probe must not drop audio
        return True


def _pid_running(pid: int) -> bool:
    """True when *pid* names a live process.

    On Windows ``os.kill(pid, 0)`` is not a probe — it calls TerminateProcess — so
    liveness comes from OpenProcess/GetExitCodeProcess instead.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(
                    handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class EngineSupervisor:
    """Owns the ZONOS3 server process and the lease/idle state machine.

    Residency state follows evidence, never intent:

    * a successful synthesis proves the model is resident -> ``warm``;
    * a lease alone means at most ``loading``;
    * ``unloaded`` only after the process is verifiably gone.

    Hermes treats TTS leases as a *set*: ``acquire`` re-warms on every call and
    ``release`` fires once, when the last holder leaves. Counting acquire calls
    leaks a reference per re-acquire and the unload never arms, so the held flag
    is a boolean and ``release`` is authoritative.
    """

    def __init__(self, *, runtime_dir: Path, model_dir: Path,
                 host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT,
                 base_url: str = "", gpu: bool = True,
                 unload_after: float = _DEFAULT_UNLOAD_AFTER,
                 start_timeout: float = _DEFAULT_START_TIMEOUT,
                 request_timeout: float = _DEFAULT_REQUEST_TIMEOUT,
                 retry_attempts: int = _DEFAULT_RETRY_ATTEMPTS,
                 default_voice: str = "", settings_fn=None,
                 server_exe: Optional[Path] = None):
        self.runtime_dir = runtime_dir
        self.model_dir = model_dir
        self.host = host
        self.port = port
        self.gpu = gpu
        self.unload_after = unload_after
        self.start_timeout = start_timeout
        self.request_timeout = request_timeout
        self.retry_attempts = max(1, int(retry_attempts))
        self.default_voice = default_voice
        # Live reader set by register() so a chip selection applies to the next
        # utterance without a restart. Falls back to the captured default.
        self._voice_fn = None
        self._settings_fn = settings_fn
        self._server_exe = server_exe
        self._log_path = runtime_dir / "engine.log"

        self.client = EngineClient(base_url or f"http://{host}:{port}",
                                   timeout=request_timeout)
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._starting = False
        self._idle_timer: Optional[threading.Timer] = None

        self.state = "idle"   # idle | starting | loading | warm | unloaded | error
        self.last_error = ""
        self.last_use = 0.0
        self.loaded_at = 0.0
        # Named lease sources: "host" (the host's TTS lease hooks) and
        # "read-aloud" (our own hold for the composer's Read replies aloud
        # switch). `_held` is derived from this set so one source releasing
        # cannot drop another source's lease.
        self._lease_sources: set[str] = set()
        self._held = False
        self._publisher = None
        self._voices: list[dict] = []
        # Unix time before which a failed catalogue probe is not retried, so a
        # repainting picker cannot pay the 2 s connect timeout per call.
        self._down_until = 0.0
        # (checked_at, may_collect) for can_collect_orphan's TTL
        self._collector_cache: Optional[tuple[float, bool]] = None
        # speaker id -> controls the server reports as inert for it
        self._disabled_cache: dict[str, frozenset[str]] = {}

    # -- settings ---------------------------------------------------------
    def effective_voice(self) -> str:
        """The voice a request should use right now.

        A live read (chip selection -> next utterance) with the value captured at
        register() as the fallback, so a host without a settings reader still
        behaves as before.
        """
        fn = getattr(self, "_voice_fn", None)
        if fn is not None:
            try:
                live = str(fn() or "").strip()
                if live:
                    return live
            except Exception:  # noqa: BLE001 - settings must never break speech
                pass
        return str(self.default_voice or "")

    def _live(self, key: str, fallback: float) -> float:
        fn = self._settings_fn
        if fn is None:
            return fallback
        try:
            return max(0.0, float(fn(key, fallback)))
        except Exception:  # noqa: BLE001 - settings must never break speech
            return fallback

    def _notify(self) -> None:
        if self._publisher is not None:
            try:
                self._publisher(self)
            except Exception:  # noqa: BLE001 - telemetry only
                pass

    # -- process ----------------------------------------------------------
    @property
    def exe(self) -> Path:
        if self._server_exe is not None:
            return self._server_exe
        name = "zonos3-server.exe" if os.name == "nt" else "zonos3-server"
        return self.runtime_dir / name

    def is_up(self) -> bool:
        return self.client.health()

    def _log_tail(self, lines: int = 10) -> str:
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
            return " | ".join(text.strip().splitlines()[-lines:])
        except Exception:  # noqa: BLE001
            return "(no log)"

    def _argv(self) -> list[str]:
        """Server arguments.

        ``--reference-idle-unload`` governs only the raw-reference encoder; the
        backbone is loaded at startup and never released. Process lifetime is
        therefore ours to manage — that is what :meth:`stop_process` does.
        """
        gguf = self.model_dir
        args = [
            str(self.exe),
            str(gguf / "backbone-ptq.gguf"),
            "--port", str(self.port),
            "--host", self.host,
            "--spk-encoder", str(gguf / "spk-encoder.gguf"),
            "--tts-default-voices-dir", str(gguf / "voices"),
        ]
        if self.gpu:
            args.append("--gpu")
        steer = gguf / "steer.gguf"
        if steer.is_file():
            # Enables GET /v2/controls and request `controls` — the emotion path.
            args += ["--steer", str(steer)]
        # Raw-reference cloning companions. The release backbone is conditioned on
        # a raw reference prefix (capabilities: speaker_conditioning_type =
        # "raw_reference_prefix"), so it rejects speaker-embedding files entirely;
        # these two GGUFs are what make `speaker_mode: reference` — real cloning
        # from an arbitrary clip — possible. They are optional: without them the
        # server still answers with bundled voices and we simply do not advertise
        # cloning.
        zac_enc = gguf / "zac-encoder.gguf"
        teacher = gguf / "ssl-teacher.gguf"
        if zac_enc.is_file() and teacher.is_file():
            args += ["--zac-encoder", str(zac_enc), "--ssl-teacher", str(teacher)]
        # The raw-reference encoder is ~3.4 GiB when resident, so let it decay a
        # minute after the last clone rather than holding it for the session.
        args += ["--reference-idle-unload", "60"]
        return args

    @property
    def cloning_supported(self) -> bool:
        """True when the raw-reference encoder companions are present.

        Checked on disk rather than by probing the server: the server only learns
        about them at launch, and a flag that disagrees with the spawned process
        would let the plugin offer cloning the engine cannot perform.
        """
        gguf = self.model_dir
        return (gguf / "zac-encoder.gguf").is_file() and (gguf / "ssl-teacher.gguf").is_file()

    def _spawn(self) -> None:
        """Start the server process. Slow and lock-free; caller owns ``_starting``.

        Split out of the old ``_spawn_locked``: process creation is the slow half
        of a cold start, and holding the supervisor lock across it blocked every
        reader (``snapshot()``, ``is_ready()``, lease acquires). The caller sets
        ``_starting`` under the lock first, so two threads cannot both get here.
        """
        if not self.exe.is_file():
            raise RuntimeError(
                f"zonos3-tts: server binary missing at {self.exe}. Build it from "
                "servers/ggml (plugin README) or set settings.server_exe.")
        # Record who asked. "The engine loaded at a random time" is unanswerable
        # from the outside: every surface (read-aloud, conversation, a picker
        # repaint, a status probe) funnels into this one method, and the state file
        # only shows the RESULT. The initiating stack turns the next unexplained
        # start into a named call site instead of a guess.
        caller = "".join(traceback.format_stack(limit=12)[:-1])
        logger.info("zonos3-tts: spawning engine; requested by:\n%s",
                    _trim_stack(caller))
        args = self._argv()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self._log_path, "ab")
        self._proc = subprocess.Popen(
            args, cwd=str(self.runtime_dir), stdout=log,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if os.name == "nt" else 0)
        logger.info("zonos3-tts: server started pid=%s port=%s",
                    getattr(self._proc, "pid", "?"), self.port)
        # Claim it: this process spawned the engine, so it — and only it — may
        # stop it. Peers that adopted the same port must not kill it.
        self._record_owner()

    def _wait_up(self, deadline: float) -> bool:
        while time.time() < deadline:
            if self.is_up():
                return True
            # Snapshot the handle before calling into it. `stop_process` clears
            # self._proc, and now that ensure_up runs unlocked a concurrent stop
            # can null it between the None check and the .poll() -- an
            # AttributeError on None that would mask the real reason the server
            # never came up.
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"zonos3-server exited during startup: {self._log_tail()}")
            time.sleep(0.2)
        return False

    def ensure_up(self) -> None:
        """Bring the engine up, holding the lock only for the decisions.

        The spawn and the health poll are slow (a cold start measures ~14 s, and
        ``_wait_up`` may block for ``start_timeout`` = 120 s). Doing them under
        ``self._lock`` — which this used to — made every other thread that needs
        that lock wait behind the whole load: ``snapshot()`` (the state
        publisher's heartbeat), ``is_ready()``, a lease acquire. Measured:
        ``snapshot()`` blocked 5.9 s behind a 6.1 s ``ensure_up()``.

        So the lock now covers only the decision — is it up, is a stop in flight,
        is someone already starting it — and the slow work happens outside it.
        Concurrent callers serialise on ``_starting``: the first becomes the
        starter, and a second waits for it instead of spawning a second server
        that would race for the port and orphan one of them.
        """
        should_start = False
        with self._lock:
            if self.is_up():
                # Already serving — an adopted engine or a peer's. Record it so
                # state-based checks (and the idle-timer guards) know it is live.
                if self.state != "warm":
                    self.state = "warm"
                    self.loaded_at = self.loaded_at or time.time()
                return
            # A concurrent stop is mid-flight; starting a second server now would
            # race it for the port and could leave one orphaned. Wait it out
            # (bounded) before spawning.
            deadline = time.time() + 15.0
            while self.state == "unloading" and time.time() < deadline:
                self._lock.release()
                try:
                    time.sleep(0.1)
                finally:
                    self._lock.acquire()
            if self.is_up():
                return
            if self._starting:
                # Another thread is loading the engine. Do not spawn a second
                # one; fall through to wait for it below.
                waiter = True
            else:
                waiter = False
                self._starting = True
                self.state = "starting"
                should_start = True

        if waiter:
            # Somebody else owns the load: wait for their engine instead of
            # duplicating it. Bounded by the same start timeout.
            if not self._wait_up(time.time() + self.start_timeout):
                raise RuntimeError(
                    f"zonos3-tts: server not healthy on port {self.port}: {self._log_tail()}")
            with self._lock:
                if self.state in ("starting", "idle", "unloaded", "error"):
                    self.state = "warm"
                    self.loaded_at = time.time()
            return

        assert should_start
        # One engine per home, but several hosts run this plugin (gateway, relay,
        # dashboard) and every one of them now watches the Read-aloud switch, so
        # they can all decide to warm at the same instant. `_starting` only
        # serialises threads inside one process; an exclusive lock file elects a
        # single spawner and the losers wait for its port instead of racing for
        # the port and orphaning a server.
        lock_path = self._request_dir() / "_spawn.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        have_lock = False
        wait_until = time.time() + self.start_timeout + 5.0
        while not have_lock:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, str(os.getpid()).encode("ascii"))
                finally:
                    os.close(fd)
                have_lock = True
            except FileExistsError:
                if self.is_up():
                    # A peer finished the load while we waited: adopt it.
                    with self._lock:
                        self._starting = False
                        if self.state in ("starting", "idle", "unloaded", "error"):
                            self.state = "warm"
                            self.loaded_at = self.loaded_at or time.time()
                    return
                try:
                    stale = time.time() - lock_path.stat().st_mtime > self.start_timeout + 10.0
                except OSError:
                    continue
                if stale:
                    # The holder died mid-load; break its lock and try again.
                    try:
                        lock_path.unlink()
                    except OSError:
                        pass
                    continue
                if time.time() > wait_until:
                    raise RuntimeError(
                        f"zonos3-tts: timed out waiting for another host to start "
                        f"the server on port {self.port}")
                time.sleep(0.2)
        try:
            if self.is_up():
                with self._lock:
                    self._starting = False
                    if self.state in ("starting", "idle", "unloaded", "error"):
                        self.state = "warm"
                        self.loaded_at = self.loaded_at or time.time()
                return
            self._spawn()          # slow: process create + log; no lock held
            if not self._wait_up(time.time() + self.start_timeout):
                raise RuntimeError(
                    f"zonos3-tts: server not healthy on port {self.port}: {self._log_tail()}")
        finally:
            if have_lock:
                try:
                    lock_path.unlink()
                except OSError:
                    pass
            with self._lock:
                self._starting = False

        # Listening and healthy means the backbone is resident, so record it.
        # Leaving the state at "idle" here was a real defect: every later check
        # that asks "is something running?" believed nothing was, so an engine
        # brought up by a synthesis restart reported idle while holding 3.3 GB
        # of VRAM — and the idle-timer guards (which look for warm/starting)
        # skipped it, leaving it resident forever.
        with self._lock:
            if self.state in ("starting", "idle", "unloaded", "error"):
                self.state = "warm"
                self.loaded_at = time.time()

    # -- leases -----------------------------------------------------------
    @property
    def _held(self) -> bool:
        """True while any lease source holds the engine."""
        return bool(self._lease_sources)

    @_held.setter
    def _held(self, value: bool) -> None:
        # Legacy direct writes (tests, diagnostics) mean "no lease" / "host lease".
        if value:
            self._lease_sources.add("host")
        else:
            self._lease_sources.clear()

    def warm(self) -> None:
        """Host lease hook: a surface took a lease; cancel the pending stop and warm."""
        self._warm_source("host")

    def warm_read_aloud(self) -> None:
        """The composer's Read replies aloud switch went on: hold a lease of our own."""
        self._warm_source("read-aloud")

    def _warm_source(self, source: str) -> None:
        """Add *source* to the lease set and bring the server up.

        Startup is ~2 s because the backbone loads before the listener binds, so
        when this returns the model genuinely is ready — the first sentence does
        not pay for the load.
        """
        with self._lock:
            self._cancel_timer_locked()
            self._lease_sources.add(source)
            if self.state in ("idle", "unloaded", "error"):
                self.state = "starting"
        self._notify()
        try:
            self.ensure_up()
            with self._lock:
                if self.state in ("starting", "idle", "unloaded", "error"):
                    # Listening and serving implies the backbone is resident, so
                    # "warm" is evidence here rather than optimism.
                    self.state = "warm"
                    self.loaded_at = time.time()
        except Exception as exc:  # noqa: BLE001 - reported, never raised into the hook
            with self._lock:
                self.state = "error"
                self.last_error = str(exc)
            logger.warning("zonos3-tts: warm failed: %s", exc)
        self._notify()

    def release(self) -> None:
        """The host's last lease went away: arm the idle stop.

        Drops only the "host" source, so a read-aloud hold (or any other source)
        keeps the engine and prevents an idle timer from being armed. Also arms
        when there was never a host lease to release. An engine can come up
        without one — a synthesis path that found the server down restarts it, and
        the host may then never take a lease (a one-shot read-aloud, a tool call) —
        so `release()` with no lease is the only notification this supervisor
        gets that nothing is using the engine. Returning early there (which this
        used to do) left such an engine resident with no timer at all: it loaded,
        and never unloaded. Confirmed by test: `_held=False` after `release()` left
        `_idle_timer` unarmed.
        """
        stop_now = False
        with self._lock:
            was_held = "host" in self._lease_sources
            self._lease_sources.discard("host")
            if self._lease_sources:
                # Another source still holds the engine; no idle window yet.
                return
            window = self._live("unload_after_seconds", self.unload_after)
            if not was_held:
                # No lease to drop — but if something IS running with no holder,
                # this is the moment to start the idle window.
                if self.state not in ("warm", "starting") or self._idle_timer is not None:
                    return
                logger.debug("zonos3-tts: release() with no lease and a running "
                             "engine; arming the idle timer (%ss)", window)
            if window <= 0:
                stop_now = True
            else:
                self._cancel_timer_locked()
                t = threading.Timer(window, self._stop_after_idle)
                t.daemon = True
                self._idle_timer = t
                t.start()
        if stop_now:
            self.stop_process()
        else:
            self._notify()

    def release_read_aloud(self) -> bool:
        """The composer's Read replies aloud switch went off: unload right now.

        The toggle is an explicit on/off request, not a timed lease whose end
        should leave the engine warm for the idle window. Guards keep that safe:

        * another source in this lease set (e.g. a host conversation lease) keeps
          the engine;
        * the host's own copy of this toggle can still sit in its keep-warm
          window ("host" source with no other live lease); that is the same
          toggle, so it does not keep the engine;
        * a peer host reporting ``tts_leased`` keeps the engine (stop_process
          re-checks peers on the owned process too).

        Returns True when the engine was actually stopped.
        """
        with self._lock:
            was_held = "read-aloud" in self._lease_sources
            self._lease_sources.discard("read-aloud")
            if not was_held:
                return False
            if self._lease_sources:
                if self._lease_sources - {"host"}:
                    # Another source besides the host holds it; stay warm.
                    return False
                other_host_lease = self._host_has_other_lease()
                if other_host_lease is not False:
                    # True: another host lease is active. None: cannot tell —
                    # keep it warm (the ordinary idle timer will still apply).
                    return False
                # Only the host's lagging copy of this same toggle remains.
                self._lease_sources.discard("host")
            self._cancel_timer_locked()
        return self.stop_process()

    @staticmethod
    def _host_has_other_lease() -> Optional[bool]:
        """Whether the host currently holds any TTS lease besides read-aloud.

        In-process view (`tts_lease_holders` lives in the host process that
        signals us). True = some other lease; False = none (so a "host" source
        is just the read-aloud lease lingering in the host's keep-warm window);
        None = unavailable, caller must stay conservative.
        """
        try:
            from speech.synthesis.lifecycle import tts_lease_holders
            holders = tts_lease_holders() or []
        except Exception:  # noqa: BLE001 - not in a host process; be conservative
            return None
        return any(str(name) != "desktop:read-aloud" for name in holders)

    def _cancel_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def arm_if_orphaned(self) -> bool:
        """Arm the idle timer for an engine that is running with no lease.

        The last line of defence against "it loaded and stayed loaded". A lease
        release is the normal trigger for the idle window, but an engine can reach
        a resident state through a path that never notifies this object: a peer
        process left it listening, a status/picker read adopted it, or a synthesis
        restarted it inside a request whose surface then went away without calling
        release. Whatever the route, the invariant is the same — a resident engine
        with no holder must be on a timer.

        Called from the heartbeat, so it costs a lock check per tick and only acts
        in the broken case. Returns True when it armed something.
        """
        with self._lock:
            if self._held or self._idle_timer is not None:
                return False
            # An adopted engine is resident without a ``_proc``, so its state
            # string may still read "idle"/"unloaded" even though it is holding
            # VRAM. Treat "an engine is running" as the trigger, not the label.
            adopted = self._engine_adopted()
            if self.state not in ("warm", "starting") and not adopted:
                return False
            if adopted and not self.can_collect_orphan():
                # A live peer owns it: it will collect its own engine.
                return False
            window = self._live("unload_after_seconds", self.unload_after)
            if window <= 0:
                window = 0.001
            logger.info("zonos3-tts: engine is resident with no lease and no timer; "
                        "arming the idle stop (%ss)%s", round(window, 1),
                        " [adopted engine]" if adopted else "")
            t = threading.Timer(window, self._stop_after_idle)
            t.daemon = True
            self._idle_timer = t
            if adopted:
                self.state = "warm"
                self.loaded_at = self.loaded_at or time.time()
        if adopted:
            # Claim AFTER releasing the lock: this writes the owner file that a
            # peer's ``can_collect_orphan`` reads, so exactly one process wins
            # and arms a stop for a given engine.
            self._claim_ownership()
        t.start()
        self._notify()
        return True

    def _stop_after_idle(self) -> None:
        """Idle timer fired: stop the engine, unless a lease protects it.

        One lock acquisition for the whole decision. Clearing ``_idle_timer`` in a
        separate critical section left a window where the timer was unset but the
        stop had not begun, so ``arm_if_orphaned`` (on its own 1s thread) could
        arm a *second* timer for an engine that was already stopping — two
        pending stops for one engine.

        ``stop_process`` re-checks ``_held`` under the same lock, so a lease taken
        after this point is still honoured; the check here is only to avoid
        starting a teardown we already know is unwanted.
        """
        with self._lock:
            if self._held:
                self._idle_timer = None
                return
            self._idle_timer = None
        self.stop_process()

    def mark_error(self, message: str) -> None:
        """Record a synthesis failure as the engine's state. Never raises.

        The provider used to reach into ``self._sup._lock`` to set ``state`` and
        ``last_error`` directly. That works, but it makes the supervisor's
        locking discipline a contract the provider has to know about — and it
        already has a public ``mark_warm`` for the success path. Same idea, so
        the error path gets the same seam.
        """
        with self._lock:
            self.state = "error"
            self.last_error = str(message or "")
        self._notify()

    def mark_error_quiet(self, message: str) -> None:
        """Record ``last_error`` without forcing the state to ``error``.

        For "the engine is fine, this take was bad" (silent audio retries) — the
        residency state must not flip away from ``warm`` because one take failed.
        """
        with self._lock:
            self.last_error = str(message or "")

    # -- evidence ---------------------------------------------------------
    def mark_warm(self) -> None:
        with self._lock:
            self.state = "warm"
            self.last_use = time.time()
            self.loaded_at = self.loaded_at or time.time()
            self.last_error = ""
        self._notify()

    def is_ready(self) -> bool:
        with self._lock:
            return self.state == "warm"

    # -- lifecycle --------------------------------------------------------
    # Cross-process manual unload. The dashboard backend (`plugin_api.py`) and
    # this supervisor often live in *different* processes: the route is served by
    # the host that mounted it, while the engine is owned by whichever process
    # registered the plugin. A route cannot call `stop_process()` across that
    # boundary (and must never try — a forked supervisor would spawn a second
    # engine), so a request is handed over as a small JSON file the supervisor's
    # own poll loop consumes.
    _UNLOAD_REQUEST = "_unload_request.json"

    def _request_dir(self) -> Path:
        home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        return home / "cache" / "zonos3-tts"

    def request_unload(self, reason: str = "manual") -> bool:
        """Ask the owning process to unload. Safe to call from any process."""
        try:
            d = self._request_dir()
            d.mkdir(parents=True, exist_ok=True)
            target = d / self._UNLOAD_REQUEST
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"reason": reason, "requested_at": time.time()}),
                           encoding="utf-8")
            os.replace(tmp, target)
            return True
        except Exception as exc:  # noqa: BLE001 - a UI request must not raise
            logger.warning("zonos3-tts: could not write unload request: %s", exc)
            return False

    def _take_unload_request(self) -> bool:
        """Consume a pending request. True when one was waiting.

        Rename-then-delete so two readers cannot both act on one request.

        Every process hosting this plugin runs the heartbeat, and any of them can
        claim the file — including hosts that adopted the engine and cannot stop
        it. When such a host wins the race it deleted the request and did nothing,
        so the button silently did nothing and the chip showed the state a moment
        later. The request now carries no owner, and the claimer either acts or
        puts it back for a host that can.
        """
        path = self._request_dir() / self._UNLOAD_REQUEST
        try:
            claim = path.with_suffix(".claimed")
            os.replace(path, claim)
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.debug("zonos3-tts: unload request unreadable: %s", exc)
            return False
        if not self._can_stop_engine():
            # Cannot honour it here: restore the request for a host that can,
            # rather than swallowing the user's click.
            logger.debug("zonos3-tts: unload request left for the engine's owner")
            try:
                os.replace(claim, path)
            except OSError:
                pass
            return False
        try:
            claim.unlink()
        except OSError:
            pass
        return True

    def _can_stop_engine(self) -> bool:
        """Whether this object may actually terminate the running engine.

        True when it spawned the engine (a child handle it can signal), or when the
        ownership record names this process, or when the recorded owner is DEAD.

        The dead-owner case is the one that matters in practice: the engine
        outlives the process that spawned it — that is deliberate, so a restart
        does not pay a cold start — and after such a restart the record names a pid
        that no longer exists. Refusing there left the engine permanently
        un-unloadable, since the only process entitled to stop it was gone. A
        live peer is still respected; an absent one is not.
        """
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return True
        owner = self._engine_owner_pid()
        if owner is None:
            # No usable record (unreadable, stale, or engine down). Fall back to
            # "may stop" when the engine is genuinely up, so an orphan is fixable.
            return self.is_up()
        return owner == os.getpid()

    def poll_unload_request(self) -> bool:
        """Act on a pending manual unload. Returns True when one was honoured."""
        if not self._take_unload_request():
            return False
        with self._lock:
            held = self._held
        if held:
            # A surface still holds the engine. Unloading now would leave a live
            # lease pointing at a dead process, and the next utterance would pay
            # a cold start mid-sentence. Refuse and say so.
            logger.info("zonos3-tts: manual unload refused while %s holds a lease", held)
            return False
        logger.info("zonos3-tts: manual unload requested (pid %s)", os.getpid())
        return self.stop_process()

    _LOAD_REQUEST = "_load_request.json"

    def request_load(self, reason: str = "manual") -> bool:
        """Ask a host to load the engine. Safe to call from any process."""
        try:
            d = self._request_dir()
            d.mkdir(parents=True, exist_ok=True)
            target = d / self._LOAD_REQUEST
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"reason": reason, "requested_at": time.time()}),
                           encoding="utf-8")
            os.replace(tmp, target)
            return True
        except Exception as exc:  # noqa: BLE001 - a UI request must not raise
            logger.warning("zonos3-tts: could not write load request: %s", exc)
            return False

    def _take_load_request(self) -> bool:
        path = self._request_dir() / self._LOAD_REQUEST
        try:
            claim = path.with_suffix(".claimed")
            os.replace(path, claim)
        except FileNotFoundError:
            return False
        except OSError:
            return False
        try:
            claim.unlink()
        except OSError:
            pass
        return True

    def poll_load_request(self) -> bool:
        """Act on a pending manual load. Returns True when one was honoured.

        No lease is taken: the load is a plain warm-up, so the idle timer still
        applies once the engine is resident and unheld (arm_if_orphaned).
        """
        if not self._take_load_request():
            return False
        if self.is_up():
            return True
        logger.info("zonos3-tts: manual load requested (pid %s)", os.getpid())
        try:
            self.ensure_up()
        except Exception as exc:  # noqa: BLE001 - reported via state, never raised
            with self._lock:
                self.state = "error"
                self.last_error = str(exc)
            logger.warning("zonos3-tts: manual load failed: %s", exc)
            return False
        return True

    def _owner_file(self) -> Path:
        """Where the engine's owning pid is recorded (one engine per home)."""
        home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        folder = home / "cache" / "zonos3-tts"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / "_engine_owner.json"

    def _engine_owner_pid(self) -> Optional[int]:
        """Pid of the process that spawned the running engine, or None if unknown.

        Deliberately conservative: an unreadable, stale or malformed file returns
        None, which restores the old "whoever asks may stop it" behaviour. Guessing
        ownership from a fossil would wedge unload instead of fixing it.

        A dead owner must read as None. The engine outlives the process that
        started it (that is the whole point of adopting a listening server), so a
        record left by an exited host would otherwise block every unload forever —
        the engine would be permanently unkillable, which is worse than the
        cross-process kill this guard exists to prevent.
        """
        try:
            data = json.loads(self._owner_file().read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - no record is a valid state
            return None
        pid = data.get("owner_pid")
        if not isinstance(pid, int) or pid <= 0:
            return None
        # A live pid is not proof of ownership: the engine can outlive the process
        # that spawned it, and a peer that merely ADOPTED the engine rewrites this
        # record without ever acquiring the child handle. Observed live: the record
        # named the dashboard (alive) while the engine's real parent was a dead
        # relay (119248), so every surface believed a live peer owned it and
        # nothing ever collected it -- the "unload does nothing" symptom.
        #
        # Ask the OS who actually parented the engine. If the recorded owner is not
        # that parent, the record is a false claim and the engine is adoptable.
        if pid != os.getpid():
            if not _pid_running(pid):
                logger.debug("zonos3-tts: owner pid %d is gone; engine is adoptable", pid)
                return None
            parent = _engine_parent_pid()
            if parent is not None and parent != pid:
                logger.debug(
                    "zonos3-tts: owner record claims %d but the engine's parent is %d; "
                    "record is a false claim, engine is adoptable", pid, parent)
                return None
        return pid

    def _engine_adopted(self) -> bool:
        """True when a live engine is running that this object did not spawn.

        A supervisor adopts a server it finds already listening: one left behind
        by an exited host (the engine deliberately outlives its spawner), or one
        started by hand. Adoption sets no ``_proc``, which is what makes it
        invisible to the usual "is a child running?" checks — and that
        invisibility was a real VRAM leak: the engine stayed resident with no
        lease and no idle timer because every surface that looked at it decided
        it had nothing to stop.

        Read-only and never blocking: no socket probe, so it is safe under the
        supervisor lock.
        """
        own = getattr(self._proc, "pid", 0) or 0
        if own and _pid_running(own):
            return False  # we have the child handle; not adopted
        return self._engine_pid() > 0

    def can_collect_orphan(self) -> bool:
        """True when this process may arm an idle stop for an adopted engine.

        The rule that keeps this safe against the shared-engine race: the owner
        is dead, so nobody would ever collect it. While the recorded owner is
        *alive and foreign*, this stays False — a peer that is mid-sentence must
        not have its engine yanked. Whoever notices first becomes the collector
        by rewriting the owner record, so two peers cannot both arm a stop for
        the same engine.

        Cached for a few seconds: this runs on the heartbeat, and the parent
        query walks the process table. The cache is dropped the moment the
        outcome flips, so a real change is never masked for longer than the TTL.
        """
        if not self._engine_adopted():
            self._collector_cache = None
            return False
        now = time.time()
        cached = self._collector_cache
        if cached is not None and now - cached[0] < _COLLECTOR_CACHE_SECONDS:
            return cached[1]
        owner = self._engine_owner_pid()
        verdict = owner is None or owner == os.getpid()
        self._collector_cache = (now, verdict)
        return verdict

    def _peer_holds_engine(self, pid: int) -> bool:
        """True when another live process has a lease on the running engine.

        Each host publishes ``_engine_state.<pid>.json`` with its own lease count.
        A peer reporting ``tts_leased >= 1`` is mid-sentence, so an idle-stop here
        must not pull the engine out from under it. Our own record is ignored --
        this method is called *by* that process, and its own lease is precisely the
        state where stopping is correct.
        """
        import glob

        me = os.getpid()
        for path in glob.glob(str(self._request_dir() / "_engine_state.*.json")):
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - a torn file is not evidence
                continue
            holder = data.get("agent_pid")
            if not isinstance(holder, int) or holder == me:
                continue
            try:
                leased = int(data.get("tts_leased") or 0)
            except (TypeError, ValueError):
                continue
            if leased > 0 and _pid_running(holder) and data.get("pid") == pid:
                return True
        return False

    def _claim_ownership(self) -> None:
        """Take over collection of an adopted engine this process can stop."""
        try:
            data = json.loads(self._owner_file().read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a missing record is fine
            data = {}
        data.update(
            owner_pid=os.getpid(),
            engine_pid=self._engine_pid(),
            port=self.port,
            at=time.time(),
        )
        tmp = self._owner_file().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self._owner_file())
        logger.info(
            "zonos3-tts: adopted the running engine (pid %s); this process now "
            "owns its idle stop", data.get("engine_pid"),
        )

    def _record_owner(self) -> None:
        """Claim the running engine for this process, and record which process it IS.

        Two different pids, and conflating them was a real bug: ``owner_pid`` is
        who may stop the engine (the spawner), while ``engine_pid`` is the server
        process itself. ``_record_owner`` used to write only the former, and
        ``snapshot()`` fell back to it for the published ``pid`` — so every peer
        that adopted the engine published the GATEWAY's pid as though the engine
        were running at that pid. The chip then judged liveness against the
        gateway (always alive) instead of the engine, which is how an unloaded
        engine kept being reported as loaded and vice versa.
        """
        engine_pid = getattr(self._proc, "pid", 0) or 0
        try:
            target = self._owner_file()
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"owner_pid": os.getpid(),
                                       "engine_pid": engine_pid,
                                       "port": self.port,
                                       "at": time.time()}), encoding="utf-8")
            os.replace(tmp, target)
        except Exception as exc:  # noqa: BLE001 - a missing record is survivable
            logger.debug("zonos3-tts: could not record engine ownership: %s", exc)

    def _engine_pid(self) -> int:
        """Pid of the running server process, or 0 when it is not running.

        Read from the owner record when this object did not spawn the engine (it
        adopted a peer's or a leftover one). Verified against actual liveness, so
        a fossil record cannot make a dead engine look resident.
        """
        own = getattr(self._proc, "pid", 0) or 0
        if own and _pid_running(own):
            return own
        try:
            data = json.loads(self._owner_file().read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return 0
        pid = data.get("engine_pid")
        if isinstance(pid, int) and pid > 0 and _pid_running(pid):
            return pid
        # The owner record is a fossil once the engine is restarted by hand
        # (or adopted by another host): trust the process table over it, or a
        # live engine reads as pid 0 and every liveness check lies. The table
        # is proof on its own — _pid_running can miss an elevated engine
        # from a restricted host token.
        for cand, _parent in _engine_processes():
            return cand
        return 0

    def _stop_orphan_engine(self) -> bool:
        """Stop an engine this object did not spawn. True when a process was stopped.

        The supervisor normally owns its child, but it also *adopts* a server that
        is already listening (a previous agent process leaving a child behind, or
        one started by hand). Adoption records no ``_proc``, so an unload that
        only terminates the child leaves the engine resident and the state stuck
        at "warm" forever.

        **Only when this object may own it.** Several hosts can run this plugin at
        once — the gateway serves read-aloud, the dashboard serves the chip, the
        relay serves voice — and they all talk to the same port. The engine is one
        shared resource, so the process that started it is the only one entitled
        to kill it; a peer unloading its own lease must not yank the engine out
        from under a host that is mid-sentence. Ownership is recorded in a small
        owner file when the engine is spawned, and adoption reads it.
        """
        stem_owner = self._engine_owner_pid()
        if stem_owner is not None and stem_owner != os.getpid():
            logger.info(
                "zonos3-tts: engine is owned by pid %d; leaving it running "
                "(this process only drops its own lease)", stem_owner)
            return False
        name = self.exe.name if getattr(self, "exe", None) else "zonos3-server.exe"
        binary_path = str(self.exe) if getattr(self, "exe", None) else name
        stopped = False
        try:
            if os.name == "nt":
                # Native process table (~20 ms) instead of `tasklist` (~370 ms).
                pids = [pid for pid, _parent in _engine_processes(name)]
                for pid in pids:
                    if pid == os.getpid():
                        continue
                    # A peer can adopt this engine between the ownership read
                    # above and this kill (observed: A adopted pid 27828 at
                    # 22:54:01, B killed it as "orphan" at 22:54:06, leaving the
                    # chip reporting "unloaded" with no engine at all).
                    #
                    # Re-reading the owner FILE cannot arbitrate that: an adopted
                    # engine's recorded owner is never its OS parent, so
                    # _engine_owner_pid() reports every adoption as a stale claim
                    # and returns None -- the re-check would always pass.
                    #
                    # A listening port alone is NOT a refusal either: this method
                    # exists to stop an idle engine, and an idle engine still
                    # answers /v2/health. Gating on health disabled the whole
                    # idle-unload feature (caught by the suite's "engine unloaded
                    # on its own").
                    #
                    # The real discriminator is whether another process is using
                    # it. Our own lease means we want it gone; a PEER's lease means
                    # killing it would cut someone's sentence mid-air.
                    if self._peer_holds_engine(pid):
                        logger.info(
                            "zonos3-tts: not stopping engine pid %d — a peer is "
                            "using it", pid)
                        continue
                    killed = False
                    try:
                        res = subprocess.run(
                            ["taskkill", "/F", "/PID", str(pid)],
                            capture_output=True, text=True, timeout=20,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            stdin=subprocess.DEVNULL)
                        killed = res.returncode == 0
                    except Exception:  # noqa: BLE001
                        pass
                    if not killed:
                        # The engine can be elevated (started by an admin host)
                        # while this process is not: taskkill then exits with
                        # "Access is denied" but the log still claimed success
                        # and the engine stayed resident. Escalate via runas
                        # (one UAC prompt, hidden window) and trust the
                        # returncode, not the attempt.
                        try:
                            import ctypes
                            r = ctypes.windll.shell32.ShellExecuteW(
                                None, "runas", "taskkill",
                                f"/F /PID {pid}", None, 0)
                            killed = r > 32
                        except Exception:  # noqa: BLE001
                            pass
                    if killed:
                        # ShellExecuteW only proves the elevated taskkill
                        # LAUNCHED (UAC prompt may still be pending); verify
                        # the pid actually exited before claiming success.
                        # Ground truth is the process table (Toolhelp32,
                        # session/integrity independent) plus the health
                        # probe — _pid_running alone misses an elevated
                        # engine from a restricted host token.
                        deadline = time.time() + 10.0
                        while time.time() < deadline:
                            if (not any(p == pid for p, _ in _engine_processes(name))
                                    and not self.is_up()):
                                break
                            time.sleep(0.3)
                        killed = (not any(p == pid for p, _ in _engine_processes(name))
                                  and not self.is_up())
                    if killed:
                        logger.info("zonos3-tts: stopped orphan engine pid %d", pid)
                        stopped = True
                    else:
                        logger.warning(
                            "zonos3-tts: could not stop orphan pid %d (still resident)", pid)
            else:
                # POSIX: anchor the escaped executable path at argv[0]. A bare
                # basename can match unrelated shells, build tools, or another
                # ZONOS3 installation and terminate the wrong process.
                pattern = "^" + re.escape(binary_path) + "([[:space:]]|$)"
                out = subprocess.run(["pgrep", "-f", pattern], capture_output=True,
                                     text=True, timeout=20).stdout or ""
                for raw in out.split():
                    try:
                        pid = int(raw)
                    except ValueError:
                        continue
                    if pid == os.getpid():
                        continue
                    # Match the Windows path: a shared engine must survive while
                    # any peer host is actively holding a lease.
                    if self._peer_holds_engine(pid):
                        logger.info(
                            "zonos3-tts: not stopping engine pid %d — a peer is using it",
                            pid)
                        continue
                    try:
                        os.kill(pid, 15)
                        stopped = True
                    except OSError:
                        pass
        except Exception as exc:  # noqa: BLE001 - unload must report, not raise
            logger.warning("zonos3-tts: orphan engine stop failed: %s", exc)
        return stopped

    def stop_process(self, *, honour_lease: bool = True) -> bool:
        """Stop the server, returning every byte of VRAM it held.

        The server has no route to release its backbone (only the reference
        encoder has an idle reaper), so the process is the unit of unload.
        Stopping it reclaims the weights *and* the KV cache, decoder and CUDA
        context — strictly more than a model-only unload would.

        ``honour_lease`` refuses while a surface holds the engine. The decision
        is made HERE, under the lock, rather than left to callers: the idle timer
        checks ``_held`` and then calls this, and a lease taken in the gap between
        those two steps would previously have been destroyed mid-utterance. The
        caller-side check is an optimisation; this is the invariant. Pass
        ``honour_lease=False`` only for a deliberate override (plugin unload).
        """
        with self._lock:
            if honour_lease and self._held:
                logger.info(
                    "zonos3-tts: refusing to stop the engine; a lease is held "
                    "(would kill speech mid-utterance)")
                self._cancel_timer_locked()
                return False
            if honour_lease and self._proc is not None and self._proc.poll() is None:
                if self._peer_holds_engine(self._proc.pid):
                    logger.info(
                        "zonos3-tts: not stopping engine pid %d — a peer is using it",
                        self._proc.pid)
                    self._cancel_timer_locked()
                    return False
            proc, self._proc = self._proc, None
            self._cancel_timer_locked()
            # Mark the transition explicitly. Terminating, waiting on the child
            # and polling the socket all take time, and an observer (a status
            # chip, a lease acquire) must never see "warm" for a server that is
            # already dead — that reads as a loaded model with no process behind
            # it, which nothing would ever correct.
            self.state = "unloading"
        self._notify()
        child_live = proc is not None and proc.poll() is None
        exited = not child_live
        if child_live:
            try:
                proc.terminate()
                proc.wait(timeout=15)
                exited = True
            except Exception:  # noqa: BLE001 - escalate
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                    exited = True
                except Exception:  # noqa: BLE001
                    pass
        if not child_live:
            # No live child handle (never spawned, or the handle is stale):
            # the running engine is adopted/orphaned and only an image-name
            # kill reaches it. A dead handle used to skip this entirely, so a
            # manual unload marked 'unloading' and then read warm again with
            # the engine still resident.
            exited = self._stop_orphan_engine() or exited
            if exited:
                time.sleep(0.3)
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if not self.is_up() and not self._engine_pid():
                break
            time.sleep(0.2)
        still_up = self.is_up() or bool(self._engine_pid())
        # The child's own exit is the strongest evidence; the probe covers the
        # orphan case only. Reading the probe alone left a window where the
        # socket had closed but the state still said "warm".
        down = exited and not still_up
        with self._lock:
            self.state = "unloaded" if down else "warm"
            if down:
                self.loaded_at = 0.0
        self._notify()
        return down

    def synthesize(self, payload: dict, timeout: Optional[float] = None) -> bytes:
        """Synthesise WAV bytes, restarting the server if the idle policy stopped it."""
        try:
            return self.client.generate_wav(payload, timeout=timeout or self.request_timeout)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            logger.info("zonos3-tts: engine was down (%s); restarting", exc)
            self.ensure_up()
            return self.client.generate_wav(payload, timeout=timeout or self.request_timeout)

    # -- voices -----------------------------------------------------------
    def voices(self, refresh: bool = False) -> list[dict]:
        """The server's voice catalogue, cached once known.

        A READ path: it must never start the engine. When the engine is down this
        returns whatever was cached (often nothing) instead of paying a failed
        probe, and the caller degrades — a picker with no entries beats a picker
        that silently loads 3.3 GB of VRAM because it was repainted.
        """
        if self._voices and not refresh:
            return self._voices
        # Skip a doomed probe for a moment after one failed: paints and per-turn
        # lookups would otherwise each pay the 2 s connect timeout.
        if not refresh and time.time() < self._down_until:
            return self._voices
        people = self.client.speakers()
        if people:
            self._voices = people
            self._down_until = 0.0
        else:
            self._down_until = time.time() + 3.0
        return self._voices

    def disabled_controls(self, speaker_id: Optional[str]) -> frozenset[str]:
        """Controls the server says do nothing for *speaker_id*.

        `GET /v2/speakers` reports each voice's `disabled_controls` — the control
        ids whose calibrated dose is 0 for that voice. Sending one is not an
        error, but it spends dose budget on a direction that cannot move.
        Cached per id: the list is static for a loaded checkpoint.
        """
        if not speaker_id:
            return frozenset()
        cached = self._disabled_cache.get(speaker_id)
        if cached is not None:
            return cached
        found: frozenset[str] = frozenset()
        try:
            people = self.voices(refresh=True)
            for person in people:
                if person.get("id") == speaker_id:
                    found = frozenset(
                        str(c) for c in (person.get("disabled_controls") or []))
                    break
        except Exception:  # noqa: BLE001 - a probe must not break speech
            found = frozenset()
        self._disabled_cache[speaker_id] = found
        return found

    def resolve_voice(self, voice: Optional[str], *, spawn: bool = True) -> Optional[str]:
        """Map a name (``"Savannah"``) or an id to a speaker id the server accepts.

        Server ids are opaque hashes (``default_de4d191...``), so a readable name
        has to be matched against the labels the server reports. The list lives on
        the server, so a cold start can only resolve once one is up.

        ``spawn`` decides who may start the engine. Synthesis paths pass True —
        they are about to need it, so paying ~2 s here instead of in the audio is
        correct. Read paths (``default_voice``, a picker paint) MUST pass False:
        spawning there loads ~3.3 GB of VRAM because some UI asked what the voice
        is *called*, which is exactly the "engine loads for no reason" behaviour.
        With False an engine that is down yields None and the caller falls back.
        """
        want = (voice or self.effective_voice() or "").strip()
        if not want:
            return None
        people = self.voices()
        if not people and spawn:
            # Cold engine: no catalogue to match against yet. Bring it up (the
            # caller is about to synthesize anyway) and re-read.
            try:
                self.ensure_up()
                people = self.voices(refresh=True)
            except Exception as exc:  # noqa: BLE001 - a probe failure is not fatal
                logger.debug("zonos3-tts: could not load the voice list: %s", exc)
        for p in people:
            if p.get("id") == want:
                return want
        needle = want.lower()
        for p in people:
            label = str(p.get("label") or "").lower()
            name = str(p.get("original_name") or "").lower()
            if needle == label or needle in label or needle in name:
                return p.get("id")
        for p in people:
            if str(p.get("original_name") or "").lower().startswith(needle):
                return p.get("id")
        logger.warning("zonos3-tts: voice %r not among %d server voices; using default",
                       want, len(people))
        return None

    def snapshot(self) -> dict:
        with self._lock:
            state = self.state
            # `self._proc` is only set when THIS object spawned the engine; an
            # adopted engine (started by a peer, or by hand) has no child handle.
            # `_engine_pid()` resolves both cases and verifies liveness, so the
            # published pid is the SERVER's, never the spawning process's.
            pid = self._engine_pid()
            if not pid and state == "warm":
                # Nothing is actually running, so claiming "warm" would be a lie
                # and would freeze the chip on a stale state.
                state = "unloaded"
            elif pid and state in ("idle", "unloaded"):
                # Something IS running, so report that rather than the opinion.
                state = "warm"
            return {
                "tts": state,
                "tts_leased": 1 if self._held else 0,
                "unload_after": self._live("unload_after_seconds", self.unload_after),
                "pid": pid,
                "last_error": self.last_error,
                "endpoint": self.client.base_url,
                "voice": self.effective_voice(),
                "voices": len(self._voices),
                "retry_attempts": self.retry_attempts,
            }


# --------------------------------------------------------------------------- provider


class Zonos3TTS(TTSProvider):
    """Hermes TTS provider backed by a supervised ZONOS3 server."""

    name = "zonos3"
    display_name = "ZONOS3-Mini"

    def __init__(self, supervisor: EngineSupervisor, *, options: Optional[dict] = None,
                 emotion_aware: bool = True, language: str = "en_us",
                 dynamic_range: float = 0.0, expressive: float = 0.0,
                 volume_boost: float = 0.0, streams_pcm: bool = False,
                 steer_hold: Optional[float] = None,
                 steer_onset: Optional[float] = None,
                 steer_ramp: Optional[float] = None,
                 headroom_db: Optional[float] = None,
                 seam_smoothing: Optional[bool] = None,
                 stream_trim: bool = True,
                 level_match: bool = True,
                 seam_lead_ms: int = 40,
                 seam_tail_ms: int = 20,
                 fade_out_ms: Optional[int] = None):
        self._sup = supervisor
        self._base_options = dict(options or {})
        self._emotion_aware = emotion_aware
        self._language = language
        self._emotion: Optional[str] = None
        self._emotion_intensity = 1.0
        self._explicit_controls: dict[str, float] = {}
        self._emotion_lock = threading.Lock()
        # The voice the most recent request spoke as; see speaker_embedding_available.
        self._last_voice: Optional[str] = None
        # How many utterances of the current reply have been spoken. Reset when a
        # new turn arms a new reply; drives _SETTLE_FACTORS.
        self._reply_uttered = 0
        # Always-on prosody shaping. These are not "emotions" — they set how
        # lively and how loud every utterance is, independent of affect.
        # pitch.pitch_range needs speaker_mode=embedding (a reference-clip voice
        # cannot be re-projected), so it is only emitted for bundled voices.
        self._dynamic_range = float(dynamic_range or 0.0)
        self._expressive = float(expressive or 0.0)
        self._volume_boost = float(volume_boost or 0.0)
        # Steer-then-hold window. `steer_hold >= 1` means "constant push", which
        # is the old behaviour and never needs the bundle's block.
        self._steer_hold = float(steer_hold if steer_hold is not None else _DEFAULT_STEER_HOLD)
        self._steer_onset = float(steer_onset if steer_onset is not None else _DEFAULT_STEER_ONSET)
        self._steer_ramp = float(steer_ramp if steer_ramp is not None else _DEFAULT_STEER_RAMP)
        self._steer_release: Any = _UNSET
        self._max_frames: Optional[int] = None
        # 0 recovers the engine's default 3 dB attenuation for free; None leaves
        # the server default alone rather than assuming it.
        self._headroom_db = None if headroom_db is None else max(0.0, float(headroom_db))
        # Seam smoothing: trim the per-request edge padding and match chunk levels
        # before splicing. Off disables both, restoring the raw concatenation.
        # Streaming pipeline, three separable behaviours (v1.17.2).
        #
        # They used to be one `seam_smoothing` switch, which forced all-or-nothing:
        # trimming the engine's ~240 ms front pad and matching levels across a
        # reply BOTH required buffering the whole sentence, so turning smoothing
        # off to get low latency also reintroduced the dead air it existed to
        # remove. They are not the same cost:
        #
        #   stream_trim  removes the front/back pad       -> needs only a PREFIX
        #   level_match  evens volume across the reply    -> needs the whole buffer
        #
        # So trimming now runs incrementally (audio starts as soon as the first
        # non-silent sample is seen, ~70 ms) and level matching stays opt-in.
        #
        # `seam_smoothing` is retained as a deprecated alias: True maps to both
        # behaviours on (the old default), False to both off, so an existing
        # config keeps meaning what it meant.
        if seam_smoothing is False:
            stream_trim = False
            level_match = False
        self._stream_trim = bool(stream_trim)
        self._level_match = bool(level_match)
        self._seam_lead_ms = max(0, int(seam_lead_ms))
        self._seam_tail_ms = max(0, int(seam_tail_ms))
        # Engine tail fade in ms; None leaves the server default (40, which
        # measurably droops the end of every take).
        self._fade_out_ms = None if fade_out_ms is None else max(0, int(fade_out_ms))
        # Reference level for streamed sentences: the first one seeds it, then a
        # running median over the reply's sentences takes over.
        #
        # Guarded by `_stream_lock`: the host's TTSProvider contract says
        # ``stream()`` "may run concurrently for consecutive sentences of one
        # reply (the speaker prefetches up to 3), so it must be thread-safe".
        # Without the lock, two prefetched sentences could both read None as the
        # reference and both write, so the running median is computed from a
        # torn list — and `del self._stream_levels[0]` could race an append.
        self._stream_ref_db: Optional[float] = None
        self._stream_levels: list[float] = []
        self._stream_lock = threading.Lock()
        # Hermes only takes the raw-PCM path when this is true AND
        # stream_sample_rate is valid; the rate is read from the engine's own
        # X-Audio-Sample-Rate header at stream time, so this is just the opt-in.
        self.streams_pcm = bool(streams_pcm)
        self.stream_sample_rate = 44100  # provisional; the stream overwrites it

    def prosody_controls(self, has_clip_voice: bool = False,
                         scale: float = 1.0,
                         has_embedding: bool = True) -> dict[str, float]:
        """Always-on shaping applied on top of emotion controls.

        Measured on this host (baseline F0 spread 3.17 st):
          pitch.pitch_range +2 -> 5.93 st, expressive +16 -> 4.25 st,
          delivery.loud 4 -> +4.7 dB peak / +6.8 dB RMS.
        ``delivery.loud`` is the engine's only real gain; mood.loudness
        measured no gain (-2.2 dB peak) and is deliberately not used.

        *scale* damps the whole set for a long utterance. See
        :meth:`steer_scale` for why.
        """
        s = max(0.0, min(1.0, float(scale)))
        out: dict[str, float] = {}
        if self._expressive:
            out["expressive.expressive"] = round(self._expressive * s, 3)
        if self._volume_boost:
            out["delivery.loud"] = round(self._volume_boost * s, 3)
        # A reference-clip voice is conditioned on raw audio codes, so moving the
        # embedding cannot apply; the engine 400s instead of ignoring it. The same
        # is true when no voice resolves at all: with no speaker_embedding_id the
        # payload carries no speaker_mode, and pitch.pitch_range is then a hard
        # 400 that takes the whole utterance down. Measured: voice=None with
        # dynamic_range=2.0 failed outright, so the guard has to cover it.
        # `has_embedding` is what the REQUEST will carry, not what is configured.
        # Those differ: without a per-call voice the payload resolves nothing, so
        # no speaker_embedding_id and no speaker_mode are sent -- and a raw
        # control is then a hard 400 that kills the utterance. Gating on config
        # instead let the guard pass while the payload had nothing to steer,
        # which is exactly how voice=None + dynamic_range failed.
        if self._dynamic_range and not has_clip_voice and has_embedding:
            out["pitch.pitch_range"] = round(self._dynamic_range * s, 3)
        return out

    def steer_scale(self, text: str, hold: Optional[float] = None) -> float:
        """Client-side stand-in for the bundle's `steer_release` (steer-then-hold).

        The guide measured what a constant hidden push does over a long line: the
        model copies the style of the speech it has already generated, so stacked
        liveliness + valence + arousal climb in pitch and loudness — a stacked
        design went +7.2 st and +7.0 dB after the first 5 s in 19 of 24 takes.
        The engine fixes that with `steer_release` (full dose for an onset, ramp,
        then hold), but **this bundle does not ship it** (`/v2/capabilities`
        `steer_release: null`), so we cannot ask for the ramp.

        So the same curve is applied here, per request: estimate how long the text
        will take, and damp the controls to `hold` once past onset + ramp. Short
        utterances are unaffected (they finish before the onset); a long one stops
        accumulating. The estimate is deliberately conservative — speech runs about
        14 characters per second at this voice, measured across this plugin's
        renders.
        """
        h = self._steer_hold if hold is None else float(hold)
        if not (0.0 <= h < 1.0):
            return 1.0
        seconds = max(0.0, len(text) / 14.0)
        onset, ramp = self._steer_onset, max(1e-3, self._steer_ramp)
        if seconds <= onset:
            return 1.0
        if seconds >= onset + ramp:
            return h
        return 1.0 - (1.0 - h) * ((seconds - onset) / ramp)



    # -- lease hooks ------------------------------------------------------
    def warm(self) -> None:
        self._sup.warm()

    def warm_read_aloud(self) -> None:
        """The composer's Read replies aloud switch went on (plugin-side lease)."""
        self._sup.warm_read_aloud()

    def release(self) -> None:
        self._sup.release()
        # A new reply starts a new level reference; carrying the old one across
        # turns would match this reply to a louder/quieter previous one. Done
        # under the lock so a stream still draining the previous reply cannot
        # write into the fresh window.
        self._reset_stream_levels()

    def release_read_aloud(self) -> bool:
        """The composer's Read replies aloud switch went off: unload now if unheld."""
        stopped = self._sup.release_read_aloud()
        self._reset_stream_levels()
        return stopped

    def _reset_stream_levels(self) -> None:
        with self._stream_lock:
            self._stream_ref_db = None
            self._stream_levels = []

    def is_ready(self) -> bool:
        return self._sup.is_ready()

    def is_available(self) -> bool:
        """No network call — the picker paints this on every render."""
        return self._sup.exe.is_file() and (self._sup.model_dir / "backbone-ptq.gguf").is_file()

    @property
    def voice_compatible(self) -> bool:
        return True

    def list_voices(self) -> list[dict]:
        return [{"id": p.get("id"),
                 "display": p.get("label") or p.get("original_name") or p.get("id"),
                 "language": "", "preview_url": ""}
                for p in self._sup.voices() if p.get("id")]

    def default_voice(self) -> Optional[str]:
        """The configured voice id, resolved without starting the engine.

        A read path: it is called to paint a picker and to fill in a provider's
        defaults. Resolving a readable name needs the server's catalogue, but
        ANSWERING that question must never cost a ~2 s start and ~3.3 GB of VRAM
        — that is how the engine ended up loading when nobody had asked it to
        speak. With the engine down this returns None and the host falls back to
        its configured value; synthesis resolves it properly on its own path.
        """
        if self._sup.default_voice:
            return self._sup.resolve_voice(self._sup.default_voice, spawn=False)
        people = self._sup.voices()
        return people[0].get("id") if people else None

    # -- emotion bridge ---------------------------------------------------
    def set_emotion(self, emotion: Optional[str], intensity: float = 1.0) -> None:
        """Set the affect for subsequent utterances — the SenseVoice feed point.

        The STT side of a voice pipeline calls this with SenseVoice's detected
        emotion so the spoken reply matches the user's affect. Thread-safe; clear
        it with :meth:`clear_emotion`.

        Note the direction: this steers the *reply* toward the user's emotion. For
        a sympathetic-but-steady reply use :meth:`set_emotion_controls` with
        ``emotion.reply_prosody``, which is what the built-in pipeline does —
        echoing a user's anger back at them escalates rather than soothes.
        """
        with self._emotion_lock:
            self._emotion = emotion
            self._emotion_intensity = intensity
            self._explicit_controls = {}

    def set_emotion_controls(self, controls: dict[str, float]) -> None:
        """Steer the reply with pre-resolved ZONOS3 controls.

        Used by :class:`EmotionPipeline` so the reply's vocal stance is decided
        once, in :mod:`emotion`, rather than re-derived per utterance.
        """
        with self._emotion_lock:
            self._explicit_controls = dict(controls or {})
            self._reply_uttered = 0          # a new reply starts unsettled
            if not controls:
                self._emotion = None
                self._emotion_intensity = 1.0

    def clear_emotion(self) -> None:
        with self._emotion_lock:
            self._emotion = None
            self._emotion_intensity = 1.0
            self._explicit_controls = {}
            self._reply_uttered = 0

    def speaker_embedding_available(self, voice: Optional[str] = None) -> bool:
        """True when a raw control (pitch.*, texture.*) would be accepted.

        The server refuses raw controls with 400 unless the request runs
        speaker_mode=embedding, and embedding mode is only requested when a
        bundled voice resolves -- a cloning clip goes down the reference path,
        which cannot re-project an embedding. This asks the same question the
        payload builder asks, so the two cannot disagree.

        *voice* is the effective voice for THIS request: the host passes it per
        call, so the configured default is only a fallback. resolve_voice(None)
        returns None, and treating that as "unavailable" would disable raw
        controls for every install that relies on the server default -- which is
        exactly the case that must not 400.
        """
        if not self.steering_supported:
            return False
        try:
            effective = (voice
                         or self._base_options.get("voice")
                         or self._base_options.get("speaker"))
            return bool(self._sup.resolve_voice(effective))
        except Exception:  # noqa: BLE001 - a probe must not break speech
            return False

    def current_emotion(self) -> Optional[str]:
        with self._emotion_lock:
            return self._emotion

    @property
    def steering_supported(self) -> bool:
        """True when the running server actually serves a steering bundle.

        Checked against the live server rather than the filesystem: a bundle on
        disk that the server was *not* started with (before it existed, or with a
        different model dir) would otherwise be claimed as available and every
        `controls` request would 400.
        """
        if not (self._sup.model_dir / "steer.gguf").is_file():
            return False
        try:
            status, body = self._sup.client._request("/v2/controls", timeout=3.0)
            return status == 200 and b"directions" in body
        except Exception:  # noqa: BLE001 - no bundle, or the server is down
            return False

    def steering_release(self) -> Optional[dict]:
        """The bundle's `steer_release` defaults, or None when it has no block.

        Sending `steer_hold` below 1 to a server whose bundle lacks this block is
        a 400, so the value has to be read from the live server rather than
        assumed. Cached: the bundle cannot change without an engine restart.
        """
        if self._steer_release is not _UNSET:
            return self._steer_release
        found = None
        try:
            status, body = self._sup.client._request("/v2/controls", timeout=3.0)
            if status == 200:
                block = json.loads(body).get("steer_release")
                if isinstance(block, dict) and block:
                    found = block
        except Exception:  # noqa: BLE001 - treat as absent
            found = None
        self._steer_release = found
        return found

    @property
    def max_frames(self) -> int:
        """The server's generation cap in codec frames (15 fps), cached."""
        if self._max_frames is None:
            frames = 0
            try:
                status, body = self._sup.client._request("/v2/capabilities", timeout=3.0)
                if status == 200:
                    frames = int(json.loads(body).get("max_tokens") or 0)
            except Exception:  # noqa: BLE001
                frames = 0
            self._max_frames = frames
        return self._max_frames

    # -- request ----------------------------------------------------------
    @staticmethod
    def _encode_clip(path: Path, max_seconds: int = 30) -> str:
        """base64 of a 16 kHz mono PCM WAV for `speaker_audio_base64`.

        The engine wants WAV and says so for reference audio; a caller's mp3/flac
        would otherwise fail deep inside the decoder. ffmpeg is resolved through
        the host's own helper first (a bundled ffmpeg is invisible to `which`).
        """
        import base64
        import shutil
        import subprocess
        import tempfile

        if not path.is_file():
            raise RuntimeError(f"zonos3-tts: voice clip not found: {path}")
        ffmpeg = shutil.which("ffmpeg")
        try:
            from tools.transcription_audio import _find_ffmpeg_binary
            ffmpeg = _find_ffmpeg_binary() or ffmpeg
        except Exception:  # noqa: BLE001 - host helper is a convenience
            pass
        if not ffmpeg:
            raise RuntimeError("zonos3-tts: ffmpeg is required to prepare a voice clip")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ref.wav"
            proc = subprocess.run(
                [ffmpeg, "-v", "error", "-y", "-i", str(path), "-t", str(max_seconds),
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
                capture_output=True, text=True, timeout=120,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(
                    f"zonos3-tts: could not decode {path.name}: {proc.stderr[:200]}")
            return base64.b64encode(out.read_bytes()).decode()

    def _payload(self, text: str, voice: Optional[str], speed: Optional[float],
                 extra: dict, speaker: Optional[str] = None,
                 clip_b64: Optional[str] = None) -> dict:
        """Build a GenerateRequest.

        *speaker* / *clip_b64* let a caller that renders several chunks resolve and
        encode the voice ONCE. Without them each chunk re-resolves the voice (a
        speaker-list round trip) and, for a cloned clip, re-runs ffmpeg — minutes
        of wasted work on a long reply.
        """
        payload: dict[str, Any] = {
            "text": _strip_symbol_names(text),
            "language": self._language,
            "stream": False,
            "format": "wav",
        }
        # A voice may be a bundled name/id, OR a path to an audio clip to clone.
        # Cloning is only offered when the raw-reference encoders are present:
        # this checkpoint rejects embedding files outright, so silently accepting
        # a clip and falling back to the default voice would be a lie the user
        # would hear as "it ignored my sample".
        clip_voice = (voice or "").strip()
        if clip_b64 is not None:
            payload["speaker_audio_base64"] = clip_b64
            payload["speaker_mode"] = "reference"
        elif clip_voice and Path(clip_voice).suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            if not self._sup.cloning_supported:
                raise RuntimeError(
                    "zonos3-tts: cloning from an audio clip needs zac-encoder.gguf and "
                    "ssl-teacher.gguf in the model directory (see the README); this "
                    "checkpoint cannot take speaker embeddings instead")
            payload["speaker_audio_base64"] = self._encode_clip(Path(clip_voice))
            payload["speaker_mode"] = "reference"
        else:
            resolved = speaker if speaker else self._sup.resolve_voice(voice)
            # Remember what this request will actually speak as, so a caller
            # that needs to know whether raw controls are accepted (the emotion
            # pipeline arming the reply voice) asks about the real voice rather
            # than the configured default.
            self._last_voice = voice or resolved
            if resolved:
                payload["speaker_embedding_id"] = resolved
                # `pitch.pitch_range` re-projects the speaker embedding, so the
                # server refuses it (400) unless the mode is `embedding`. The
                # default mode for a bundled voice id is `reference`, which is
                # conditioned on cached raw codes and cannot be re-projected.
                # Requesting embedding mode keeps dynamic range working for
                # every bundled voice without touching the cloning path.
                if any(k.startswith("pitch.") for k in
                       (self.prosody_controls(False, has_embedding=True)
                        if self.steering_supported else {})):
                    payload["speaker_mode"] = "embedding"

        with self._emotion_lock:
            emotion = self._emotion
            intensity = self._emotion_intensity
            explicit = dict(self._explicit_controls)
            uttered = self._reply_uttered
            # Count this utterance as part of the current reply. Done here, in the
            # one place every synthesis path funnels through, so the counter can
            # never drift from what was actually spoken.
            self._reply_uttered = uttered + 1
        controls: dict[str, float] = {}
        if explicit:
            # Pre-resolved reply prosody from EmotionPipeline wins: it already
            # encoded the stance, which a raw emotion label cannot.
            #
            # Settle across the reply: full stance on the opening sentence, then
            # progressively closer to the plain voice. This is the only form of
            # "meet, then settle" the bundle permits -- see _SETTLE_FACTORS.
            factor = _SETTLE_FACTORS[min(uttered, len(_SETTLE_FACTORS) - 1)]
            if factor != 1.0:
                explicit = {k: round(v * factor, 3) for k, v in explicit.items()}
                logger.debug("zonos3-tts: reply sentence %d settled to %.0f%%",
                             uttered + 1, factor * 100)
            controls.update(explicit)
        elif self._emotion_aware and emotion:
            wanted = emotion_controls(emotion, intensity)
            if wanted:
                # Sending `controls` to a server without a steering bundle is a
                # hard 400 ("This server has no steering bundle"), which would
                # take the whole utterance down. Check the live capability first.
                if self.steering_supported:
                    controls.update(wanted)
                else:
                    logger.debug(
                        "zonos3-tts: emotion %r not applied — no steering bundle served",
                        emotion)
        # An explicit request beats the ambient mood.
        if isinstance(extra.get("controls"), dict) and self.steering_supported:
            controls.update({k: float(v) for k, v in extra["controls"].items()})
        if speed is not None and abs(float(speed) - 1.0) > 1e-3 and self.steering_supported:
            # ZONOS3 exposes rate as a steering direction, not a sampler knob.
            controls["delivery.tempo"] = round((float(speed) - 1.0) * 4.0, 3)
        # Always-on prosody last, so a configured baseline cannot be silently
        # dropped by an emotion preset that happens to name the same direction.
        if self.steering_supported:
            # Damp the shaping for a long line: this bundle has no `steer_release`,
            # so the engine cannot ramp it and a constant push accumulates.
            scale = self.steer_scale(text)
            for key, value in self.prosody_controls(
                    bool(payload.get("speaker_audio_base64")), scale,
                    has_embedding=bool(payload.get("speaker_embedding_id"))).items():
                controls.setdefault(key, value)
        if controls:
            # A speaker may declare controls that do nothing for it
            # (`disabled_controls` from GET /v2/speakers — the calibrated dose is 0).
            # Sending them is not an error, but it wastes the dose budget and, when
            # several share a source, dilutes the ones that do work. Drop them.
            disabled = self._sup.disabled_controls(payload.get("speaker_embedding_id"))
            if disabled:
                dropped = [k for k in controls if k in disabled]
                if dropped:
                    logger.debug("zonos3-tts: dropping %d disabled control(s) for this "
                                 "voice: %s", len(dropped), dropped)
                    controls = {k: v for k, v in controls.items() if k not in disabled}
            if controls:
                payload["controls"] = controls
            else:
                payload.pop("controls", None)
            # Steer-then-hold: only meaningful when something is actually being
            # steered, and only sendable when the bundle advertises the block.
            # Without it, `steer_hold < 1` is a hard 400, so the capability is
            # read from the live server rather than assumed from the docs.
            if 0.0 <= self._steer_hold < 1.0 and self.steering_release():
                payload.setdefault("steer_hold", round(self._steer_hold, 3))
                payload.setdefault("steer_onset_seconds", round(self._steer_onset, 2))
                payload.setdefault("steer_ramp_seconds", round(self._steer_ramp, 2))

        # The engine attenuates every request by `headroom_db: 3` (the default) and
        # then runs a soft limiter above -1 dBFS. Passing 0 recovers that 3 dB for
        # free, with no post-processing — measured +3.0 dB peak and +3.0 dB RMS on
        # this host. Values below 0 are a 422, so the floor is 0.
        if self._headroom_db is not None:
            payload.setdefault("headroom_db", float(self._headroom_db))

        # Tail fade. The engine's default is 40 ms, which costs ~15.6 dB at the
        # very end of every take against the body level (measured; 0 ms gives
        # 9.6 dB, which is just normal sentence-final decrescendo). That is the
        # dip heard at the end of each sentence and of the reply. A short fade
        # still declicks the splice, so 15 ms keeps the anti-click intent without
        # the audible droop. 0 disables it entirely.
        if self._fade_out_ms is not None:
            payload.setdefault("fade_out_ms", int(self._fade_out_ms))

        # Pass through engine request fields (seed, temperature, guidance_scale,
        # accent, condition_values, …). Every request object on this server is
        # CLOSED: an unknown field is a 422, not a no-op — measured, even
        # `speed: 1.0` and `tag_cfg_scale: 1.0` are rejected. So anything the host
        # hands us that the engine does not accept must be dropped here, or one
        # caller kwarg (the host's own `speed`, `voice_compatible`, …) would take
        # the whole utterance down with a validation error.
        for key, value in extra.items():
            if value is None or key in payload or key.startswith("_"):
                continue
            if _ENGINE_FIELDS and key not in _ENGINE_FIELDS:
                logger.debug("zonos3-tts: dropping non-engine field %r", key)
                continue
            payload[key] = value
        for key, value in self._base_options.items():
            if _ENGINE_FIELDS and key not in _ENGINE_FIELDS:
                logger.debug("zonos3-tts: dropping non-engine request_option %r", key)
                continue
            payload.setdefault(key, value)
        return payload

    def stream(self, text: str, *, voice: Optional[str] = None,
               model: Optional[str] = None, speed: Optional[float] = None,
               format: str = "pcm", **extra: Any):
        """Yield int16 mono PCM chunks for *text* (Hermes streaming contract).

        A generator on purpose: nothing runs until the first chunk is pulled, so
        the engine is only woken when a consumer actually exists, and
        ``self.stream_sample_rate`` can be updated from the response headers
        before the caller opens its output device at a guessed rate.

        The engine streams float32 at its decoder's rate (44100 Hz measured);
        ``EngineClient.generate_pcm`` converts to int16 and reports the real
        rate, so no resampling happens in this plugin.
        """
        if not text or not text.strip():
            return
        payload = self._payload(text, voice, speed, extra)

        # The engine renders silence for some seeds. Measured on this host: 8 of
        # 14 unseeded takes were all-zero PCM, and a fixed seed is deterministic
        # (seed=999 silent every time, seed=12345 clean every time). synthesize()
        # already retries with a NEW seed; stream() did not, so a silent take
        # reached the speaker as nothing at all -- the reply simply did not speak.
        #
        # The take is buffered until it proves non-silent, so a retry happens
        # before any audio has been handed to the host.
        attempts = max(1, int(self._sup.retry_attempts))
        chunks = None
        rate = 0
        buffered = b""
        last_error = ""
        found_audio = False
        try:
            for attempt in range(attempts):
                if attempt:
                    payload = {**payload,
                               "seed": (int(time.time() * 1000) + attempt * 7919) % 2147483647}
                    logger.warning(
                        "zonos3-tts: silent streamed take (%s); retrying (%d/%d)",
                        last_error or "empty", attempt + 1, attempts)
                try:
                    rate, _channels, chunks = self._sup.client.generate_pcm(
                        payload, timeout=self._sup.request_timeout)
                except (urllib.error.URLError, ConnectionError, OSError) as exc:
                    # A stopped engine must not look like a broken stream: restart
                    # and retry once, mirroring synthesize(). This also covers the
                    # socket reset a previous attempt's close can leave behind.
                    logger.info("zonos3-tts: streaming engine was down (%s); restarting", exc)
                    time.sleep(0.1)
                    self._sup.ensure_up()
                    rate, _channels, chunks = self._sup.client.generate_pcm(
                        payload, timeout=self._sup.request_timeout)

                # Pull only enough to know whether this take is worth speaking. The
                # front trim needs a prefix anyway, so this is the same prefix,
                # examined before we commit to the attempt.
                buffered = b""
                found_audio = False
                while True:
                    try:
                        buffered += next(chunks)
                    except StopIteration:
                        break
                    if _pcm_has_audio(buffered):
                        found_audio = True
                        break
                if found_audio:
                    break
                last_error = "all-zero PCM"
                try:
                    chunks.close()          # cancels the rest of this take
                except Exception:  # noqa: BLE001 - teardown must not raise
                    pass
                chunks = None
                # Closing a streamed response mid-take makes the engine reset that
                # socket; a fresh request issued immediately after occasionally
                # inherits the reset (ConnectionResetError: 10054). A short settle
                # lets the engine finish tearing the take down.
                time.sleep(0.1)

            if not found_audio:
                self._sup.mark_error_quiet(last_error)
                raise RuntimeError(
                    f"ZONOS3-Mini returned silent audio after {attempts} attempts")

            # Record the engine's own rate before yielding, so the host opens the
            # device at 44100 rather than its 24000 default.
            self.stream_sample_rate = int(rate)

            # Iterate explicitly rather than `yield from`: the host barges in by
            # breaking out of its loop, which never calls close() on us. An
            # explicit loop means that break propagates as GeneratorExit HERE, so
            # the `finally` below closes the HTTP response -- and a closed response
            # is what makes the engine stop decoding.
            started = False
            for chunk in chunks:
                if not self._stream_trim and not self._level_match:
                    yield chunk
                    continue
                buffered += chunk
                if self._level_match:
                    continue
                if not started:
                    emitted = self._emit_trimmed_from(buffered, int(rate), started)
                    if emitted:
                        started = True
                        buffered = b""
                        yield emitted
                elif len(buffered) > self._tail_hold_bytes(int(rate)):
                    keep = self._tail_hold_bytes(int(rate))
                    yield buffered[:-keep]
                    buffered = buffered[-keep:]

            if self._level_match:
                final = self._stream_ready(buffered, int(rate))
            elif started:
                final = self._stream_tail(buffered, int(rate)) if buffered else b""
            else:
                final = b""
            for offset in range(0, len(final), self._stream_out_size):
                yield final[offset:offset + self._stream_out_size]
        finally:
            if chunks is not None:
                try:
                    chunks.close()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    pass
            self._sup.mark_warm()

    def synthesize(self, text: str, output_path: str, *, voice: Optional[str] = None,
                   model: Optional[str] = None, speed: Optional[float] = None,
                   format: str = "mp3", **extra: Any) -> str:
        if not text or not text.strip():
            raise ValueError("zonos3-tts: text is required")
        out = Path(output_path).with_suffix(".wav")
        out.parent.mkdir(parents=True, exist_ok=True)

        # The engine caps generation at max_tokens frames (2000 on this release,
        # 15 fps => ~133 s) and does NOT report hitting it: at 522+ words the
        # returned WAV simply stops, and past ~750 words the server RESETS the
        # connection and dies. Both measured. So long text is split at sentence
        # boundaries and concatenated — every second the caller asked for is
        # spoken, one cold engine start, and no crash.
        pieces = _split_for_engine(text, self._char_budget())
        if len(pieces) > 1:
            logger.info("zonos3-tts: %d chars exceeds one engine take; speaking "
                        "%d chunks", len(text), len(pieces))

        # Resolve the voice ONCE for the whole utterance. Each chunk otherwise
        # re-resolves the id (a speakers round trip) and, for a clone, re-runs
        # ffmpeg — which for a 5-chunk reply is 5 clip encodes for identical bytes.
        speaker = None
        clip_b64 = None
        clip_voice = (voice or "").strip()
        if clip_voice and Path(clip_voice).suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            if not self._sup.cloning_supported:
                raise RuntimeError(
                    "zonos3-tts: cloning from an audio clip needs zac-encoder.gguf and "
                    "ssl-teacher.gguf in the model directory (see the README)")
            clip_b64 = self._encode_clip(Path(clip_voice))
        else:
            speaker = self._sup.resolve_voice(voice)

        parts_raw = [
            self._synthesize_one(piece, voice, speed, extra,
                                 speaker=speaker, clip_b64=clip_b64)
            for piece in pieces
        ]
        audio = self._assemble(parts_raw)
        out.write_bytes(audio)
        logger.info("zonos3-tts: %d bytes (peak %d) -> %s",
                    len(audio), wav_peak(audio), out)
        return str(out)

    def _assemble(self, parts: list[bytes]) -> bytes:
        """Join per-sentence engine takes into one smooth reply.

        A long reply is several isolated requests, and the engine treats each as a
        standalone utterance: it pads the front (measured 202-256 ms of silence),
        fades its own tail, and lands at whatever level that take happened to
        choose (measured 3.7 dB spread across five consecutive sentences, with the
        last **+2.6 dB** above the mean). Spliced naively — which is what this used
        to do — those three effects are exactly the reported symptom: the voice
        gaps between sentences and steps in volume, and the final sentence jumps
        loud just as the reply ends.

        So each part is edge-trimmed to a short natural margin and level-matched
        to the reply's median level before the splice. Single-part replies skip
        all of it
        (nothing to match, and trimming would only risk clipping a deliberate
        leading pause).
        """
        if not parts:
            return b""
        if not self._stream_trim and not self._level_match:
            return _merge_wav(parts)

        decoded = [_wav_pcm(part) for part in parts]
        samples = [d[0] for d in decoded if d[0] is not None]
        if len(samples) != len(parts):
            # An unreadable part means we cannot match levels honestly; fall back
            # to the plain splice rather than silently dropping audio.
            logger.debug("zonos3-tts: seam smoothing skipped (undecodable part)")
            return _merge_wav(parts)
        channels = decoded[0][1] or 1
        rate = decoded[0][2] or 44100
        if any(d[1] != channels or d[2] != rate for d in decoded):
            logger.debug("zonos3-tts: seam smoothing skipped (mixed formats)")
            return _merge_wav(parts)

        trimmed = [_trim_edges(part, rate, lead_ms=self._seam_lead_ms,
                               tail_ms=self._seam_tail_ms) for part in samples]
        if channels > 1:
            # Level matching is a per-sample gain, so interleaved channels work
            # as one array; trim operates on sample indices, which for stereo
            # lands mid-frame. Keep stereo untouched rather than de-interleave
            # for a cosmetic gain — the engine is mono (measured) anyway.
            return _merge_wav(parts)
        if len(trimmed) == 1:
            # A single-request reply has no seam, so nothing to level-match — but
            # it still opens with the engine's ~220 ms pad, which is dead air
            # before the first word. Trim it.
            return _parts_to_wav(trimmed, channels, rate)
        matched, gains = _match_levels(trimmed, rate, enabled=self._level_match)
        if self._level_match and any(abs(g) > 0.05 for g in gains):
            logger.info("zonos3-tts: matched %d chunks to the reply median "
                        "(gains %s dB)", len(gains),
                        ", ".join(f"{g:+.1f}" for g in gains))
        return _parts_to_wav(matched, channels, rate)

    _stream_out_size = 32 * 1024  # one PortAudio-friendly write (int16 bytes)

    def _tail_hold_bytes(self, rate: int) -> int:
        """Bytes to hold back from the stream tail so it can still be trimmed.

        Must cover the engine's actual trailing pad, not just the trim margin. The
        pad measures ~240 ms at the end of a take (the mirror of the front pad),
        so holding only ``seam_tail_ms + 40`` left ~400 ms of silence in the
        streamed output — measured: the incremental path ran 404 ms longer than
        the whole-sentence path on the same sentence.
        """
        ms = int(self._seam_tail_ms) + _TAIL_HOLD_MS
        return max(2, int(rate * ms / 1000) * 2)

    def _emit_trimmed_from(self, pcm: bytes, rate: int, started: bool) -> bytes:
        """Return the part of *pcm* past the engine's front pad, or b"".

        Incremental form of the lead trim in :func:`_trim_edges`. It needs only a
        PREFIX: once a non-silent sample appears, everything from
        ``first_voiced - lead`` onward is real audio and can go out immediately.
        Returns ``b""`` while the whole buffer is still pad, so the caller keeps
        accumulating.

        Keeping `lead_ms` of margin means the attack transient is not clipped --
        the same margin :func:`_trim_edges` keeps -- so the incremental and
        whole-sentence paths sound identical.
        """
        import numpy as np

        if started:
            return pcm
        samples = np.frombuffer(pcm, dtype="<i2")
        if samples.size == 0:
            return b""
        loud = np.nonzero(np.abs(samples.astype(np.int32)) > _PAD_FLOOR)[0]
        if loud.size == 0:
            return b""                      # still pad; keep buffering
        lead = int(rate * self._seam_lead_ms / 1000)
        begin = max(0, int(loud[0]) - lead)
        return samples[begin:].tobytes()

    def _stream_tail(self, pcm: bytes, rate: int) -> bytes:
        """Trim tail silence from the remainder of an incrementally-trimmed
        sentence. The front was already emitted, so only the end is trimmed."""
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2")
        if samples.size == 0:
            return b""
        loud = np.nonzero(np.abs(samples.astype(np.int32)) > _PAD_FLOOR)[0]
        if loud.size == 0:
            return b""                      # trailing pad only; drop it
        tail = int(rate * self._seam_tail_ms / 1000)
        end = min(samples.size, int(loud[-1]) + 1 + tail)
        return samples[:end].tobytes()

    def _stream_ready(self, pcm: bytes, rate: int) -> bytes:
        """Trim and level-match one streamed sentence for playback.

        The engine renders each harness sentence as a standalone utterance, so a
        stream carries the same front padding a WAV does (~240 ms measured). The
        host feeds PortAudio directly, so nothing downstream removes it — it is
        heard as a gap before every sentence.

        Level matching runs against a running median of the reply's sentences
        (``_stream_levels``). The whole reply is not visible here — sentences
        arrive as the model writes them — so an anchor from sentence one would be
        arbitrary, and matching everything to the loudest would leave the last
        line at whatever level it happened to render.
        """
        if not pcm:
            return pcm
        import numpy as np

        # Read the reference under the lock so a concurrent prefetched sentence
        # cannot hand us a half-updated anchor.
        with self._stream_lock:
            ref_db = self._stream_ref_db
        out, level = _trim_raw_pcm(
            pcm, rate, lead_ms=self._seam_lead_ms, tail_ms=self._seam_tail_ms,
            ref_db=ref_db, level_match=self._level_match)
        if level is not None:
            with self._stream_lock:
                self._stream_levels.append(level)
                # Keep the window bounded: a long reply should not let its first
                # sentences weigh as much as its last.
                if len(self._stream_levels) > 9:
                    del self._stream_levels[0]
                self._stream_ref_db = float(np.median(self._stream_levels))
        return out

    def _char_budget(self) -> int:
        """Characters that safely fit one engine take.

        Derived from the measured cap rather than guessed: the engine stops at
        2000 frames (133 s) and crashes a few hundred words past that. Speech runs
        ~14 characters per second at this voice's rate, so 110 s of headroom is
        ~1540 chars; the floor keeps a small cap from producing one-word chunks.
        """
        frames = self.max_frames
        if frames and frames > 0:
            seconds = (frames / 15.0) * 0.82   # 18% headroom under the hard stop
            return max(200, int(seconds * 14))
        return 1400

    def _synthesize_one(self, text: str, voice: Optional[str],
                        speed: Optional[float], extra: dict,
                        speaker: Optional[str] = None,
                        clip_b64: Optional[str] = None) -> bytes:
        """One engine request, with the silent-WAV retry ladder."""
        payload = self._payload(text, voice, speed, extra,
                                speaker=speaker, clip_b64=clip_b64)
        # A first clone makes the engine encode the reference (measured ~6.6 s on
        # GPU, minutes on CPU), so it gets the load ceiling rather than the
        # ordinary request timeout — otherwise the very first cloned utterance
        # dies at the socket and reads as a broken integration. Detected from the
        # payload rather than a sentinel key: the engine's request objects are
        # closed and reject unknown fields with a 422.
        first_clone = payload.get("speaker_mode") == "reference"
        op_timeout = self._sup.start_timeout if first_clone else self._sup.request_timeout

        # A silent WAV is a successful response with a valid header, so it has to
        # be caught from the samples and re-sampled with a fresh seed. The native
        # engine measured 0/12 silent, but "read-aloud plays nothing" is exactly
        # the symptom this guards and a retry costs far less than dead air.
        attempts = self._sup.retry_attempts
        audio = b""
        last_error = ""
        for attempt in range(attempts):
            attempt_payload = payload
            if attempt:
                attempt_payload = {**payload,
                                   "seed": (int(time.time() * 1000) + attempt * 7919) % 2147483647}
            try:
                audio = self._sup.synthesize(attempt_payload,
                                             timeout=op_timeout)
            except Exception as exc:  # noqa: BLE001 - dispatcher builds the envelope
                last_error = str(exc)
                if attempt + 1 >= attempts:
                    self._sup.mark_error(last_error)
                    raise RuntimeError(
                        f"ZONOS3-Mini synthesis failed: {last_error}") from exc
                time.sleep(0.15 * (attempt + 1))
                continue
            if not wav_is_silent(audio):
                break
            last_error = "engine returned silent audio"
            logger.warning("zonos3-tts: silent audio on attempt %d/%d; retrying",
                           attempt + 1, attempts)
        else:
            self._sup.mark_error_quiet(last_error)
            raise RuntimeError(
                f"ZONOS3-Mini returned silent audio after {attempts} attempts")

        self._sup.mark_warm()
        return audio


# --------------------------------------------------------------------------- settings


def _setting(ctx, key: str, default: Any = None) -> Any:
    try:
        value = ctx.get_config(key, default)
    except Exception:  # noqa: BLE001 - older hosts / missing key
        value = default
    return default if value is None else value


def _live_voice_fn(ctx):
    """Re-read ``voice`` with a short cache.

    The voice is a USER ACTION, not a startup constant: picking one in the chip
    must apply to the next utterance. It used to be captured once in
    ``register()`` (``default_voice=str(_setting(ctx, "voice", ""))``), so the
    write landed in config.yaml and the running provider never saw it -- the
    selection appeared to do nothing, forever.

    Short TTL (1 s) because a human is waiting on this one; the same memo trick as
    the windows, so a burst of sentence requests does not re-parse config.yaml per
    sentence.
    """
    cache: dict[str, tuple[str, float]] = {}
    lock = threading.Lock()
    ttl = 1.0

    def _read() -> str:
        now = time.time()
        with lock:
            hit = cache.get("v")
            if hit and (now - hit[1]) < ttl:
                return hit[0]
        try:
            value = str(_setting(ctx, "voice", "") or "")
        except Exception:  # noqa: BLE001 - settings must never break speech
            value = ""
        with lock:
            cache["v"] = (value, now)
        return value
    return _read


def _float_setting(ctx, key: str, default: float) -> float:
    try:
        return float(_setting(ctx, key, default))
    except (TypeError, ValueError):
        return default


def _bool_setting(ctx, key: str, default: bool) -> bool:
    value = _setting(ctx, key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _optional_bool_setting(ctx, key: str) -> Optional[bool]:
    """Bool setting that distinguishes "absent" (None) from an explicit value.

    Used for deprecated aliases: when the key is not set the caller must fall back
    to its new defaults, not to ``False``. A plain ``_bool_setting`` with a default
    would make an unset alias silently mean "off".
    """
    raw = _setting(ctx, key, None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _read_aloud_pref_path() -> Path:
    """Path of the machine-level UI-preferences store holding the Read-aloud switch.

    Uses the host's own resolver when importable, so a profile home maps to its
    root exactly the way the desktop writes it; the fallback repeats that rule.
    """
    try:
        from hermes_cli.ui_preferences import store_path
        return store_path()
    except Exception:  # noqa: BLE001 - older hosts: resolve the same root by hand
        home = Path(os.path.abspath(os.environ.get("HERMES_HOME")
                                    or (Path.home() / ".hermes")))
        root = home.parent.parent if home.parent.name.lower() == "profiles" else home
        return root / "ui-preferences.json"


def _voice_auto_tts_default() -> bool:
    """The fallback the desktop shows before the preference exists: ``voice.auto_tts``."""
    cfg: Any = None
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
    except Exception:  # noqa: BLE001 - import/read failure falls through to YAML
        try:
            import yaml
            home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
            with open(home / "config.yaml", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
        except Exception:  # noqa: BLE001 - an unreadable config means "off"
            return False
    voice = cfg.get("voice") if isinstance(cfg, dict) else None
    value = voice.get("auto_tts", False) if isinstance(voice, dict) else False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _read_aloud_selected() -> bool:
    """Whether the composer's **Read replies aloud** switch is on right now.

    The live switch is the desktop preference ``hermes.desktop.autoSpeakReplies``
    (a "true"/"false" string) in the machine-level UI-preferences store. A key
    never stored falls back to ``voice.auto_tts``, which is the value the desktop
    itself seeds the switch from when the preference is absent.
    """
    values: Any = None
    try:
        doc = json.loads(_read_aloud_pref_path().read_text(encoding="utf-8-sig"))
        values = doc.get("values") if isinstance(doc, dict) else None
    except Exception:  # noqa: BLE001 - absent/corrupt store = preference not set
        values = None
    if isinstance(values, dict) and _READ_ALOUD_PREF_KEY in values:
        raw = values[_READ_ALOUD_PREF_KEY]
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    return _voice_auto_tts_default()


def _live_setting_fn(ctx):
    """Re-read settings with a short cache.

    ``ctx.get_config`` re-parses the whole config.yaml per call (~12 ms on a
    large file) and a release reads two settings, so a 2 s memo collapses one
    release's reads while still letting a chip change land promptly.
    """
    cache: dict[str, tuple[float, float]] = {}
    lock = threading.Lock()
    ttl = 2.0

    def _read(key: str, fallback: float) -> float:
        now = time.time()
        with lock:
            hit = cache.get(key)
            if hit and (now - hit[1]) < ttl:
                return hit[0]
        value = _float_setting(ctx, key, float(fallback))
        with lock:
            cache[key] = (value, now)
        return value
    return _read


def _live_stt_device_fn(ctx):
    """Re-read ``(stt_device, audiocpp_url)`` with a 1 s cache.

    Same rationale as the voice reader: the chip switch is a user action and
    must apply to the next utterance, not to the next restart. The heartbeat
    calls this each second and hands a change to ``detector.refresh_device``.
    """
    cache: dict[str, tuple[tuple[str, Optional[str]], float]] = {}
    lock = threading.Lock()
    ttl = 1.0

    def _read() -> tuple[str, Optional[str]]:
        now = time.time()
        with lock:
            hit = cache.get("v")
            if hit and (now - hit[1]) < ttl:
                return hit[0]
        try:
            device = str(_setting(ctx, "stt_device", "cpu") or "cpu").strip().lower()
            url = str(_setting(ctx, "audiocpp_url", "") or "").strip().rstrip("/") or None
        except Exception:  # noqa: BLE001 - settings must never break STT
            device, url = "cpu", None
        with lock:
            cache["v"] = ((device, url), now)
        return device, url
    return _read


# --------------------------------------------------------------------------- registration


def _plugin_root() -> Path:
    return Path(__file__).resolve().parent


def _default_runtime_dir() -> Path:
    """Where the built zonos3-server lives: the plugin's own runtime/, else the checkout.

    Discovered by glob rather than guessed build-dir names: any ``build*/``
    under the ggml checkout and anything under ``~/.local/share/zonos3``.
    """
    name = "zonos3-server.exe" if os.name == "nt" else "zonos3-server"
    plugin_runtime = _plugin_root() / "runtime"
    if (plugin_runtime / name).is_file():
        return plugin_runtime
    ggml = Path.home() / "Github" / "ZONOS3-Mini" / "servers" / "ggml"
    builds = sorted(ggml.glob(f"build*/{name}"))
    if builds:
        return builds[0].parent
    installed = sorted((Path.home() / ".local" / "share" / "zonos3").rglob(name))
    if installed:
        return installed[0].parent
    return plugin_runtime


def _warm_plugin_discovery() -> None:
    """Run the host's plugin-discovery pass early, off the request path.

    `tools.transcription_command._dispatch_to_plugin_provider` calls
    `hermes_cli.plugins._ensure_plugins_discovered()` before resolving a plugin
    STT provider. The FIRST call imports every enabled plugin and measured
    2.86-3.00 s here — which is why the first relay utterance after a gateway
    start is the slow (and sometimes failing) one.

    Calling the same public function at registration moves that cost to startup.
    The call is idempotent and memoised, so the dispatch path later finds it
    already done. Nothing in the host is patched; a failure is logged and
    ignored, because discovery happening later is merely the old behaviour.
    """
    try:
        from hermes_cli.plugins import _ensure_plugins_discovered
        t0 = time.time()
        _ensure_plugins_discovered()
        logger.info("zonos3-tts: plugin discovery warmed in %.2f s", time.time() - t0)
    except Exception as exc:  # noqa: BLE001 - purely an optimisation
        logger.debug("zonos3-tts: discovery warm failed: %s", exc)


def register(ctx) -> None:  # noqa: ANN001 - host-provided plugin context
    runtime_dir = Path(str(_setting(ctx, "runtime_dir", "") or _default_runtime_dir()))
    model_dir = Path(str(_setting(ctx, "model_dir", "") or
                        (Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
                         / "models" / "zonos3-mini")))
    server_exe = _setting(ctx, "server_exe", "") or None
    options = _setting(ctx, "request_options", None)
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except json.JSONDecodeError:
            logger.warning("zonos3-tts: settings.request_options is not valid JSON; ignoring")
            options = None

    sup = EngineSupervisor(
        runtime_dir=runtime_dir,
        model_dir=model_dir,
        host=str(_setting(ctx, "host", _DEFAULT_HOST) or _DEFAULT_HOST),
        port=int(_setting(ctx, "port", _DEFAULT_PORT) or _DEFAULT_PORT),
        base_url=str(_setting(ctx, "base_url", "") or ""),
        gpu=_bool_setting(ctx, "gpu", True),
        unload_after=_float_setting(ctx, "unload_after_seconds", _DEFAULT_UNLOAD_AFTER),
        start_timeout=_float_setting(ctx, "start_timeout_seconds", _DEFAULT_START_TIMEOUT),
        request_timeout=_float_setting(ctx, "request_timeout_seconds", _DEFAULT_REQUEST_TIMEOUT),
        retry_attempts=int(_setting(ctx, "retry_attempts", _DEFAULT_RETRY_ATTEMPTS) or 3),
        default_voice=str(_setting(ctx, "voice", "") or ""),
        settings_fn=_live_setting_fn(ctx),
        server_exe=Path(str(server_exe)) if server_exe else None,
    )
    # A chip voice selection must apply to the NEXT utterance, so the voice is
    # read live rather than captured once at register().
    sup._voice_fn = _live_voice_fn(ctx)

    provider = Zonos3TTS(
        sup,
        options=options if isinstance(options, dict) else None,
        emotion_aware=_bool_setting(ctx, "emotion_aware", True),
        language=str(_setting(ctx, "language", "en_us") or "en_us"),
        dynamic_range=_float_setting(ctx, "dynamic_range", _DEFAULT_DYNAMIC_RANGE),
        expressive=_float_setting(ctx, "expressive", _DEFAULT_EXPRESSIVE),
        volume_boost=_float_setting(ctx, "volume_boost", _DEFAULT_VOLUME_BOOST),
        streams_pcm=_bool_setting(ctx, "streaming", True),
        steer_hold=_float_setting(ctx, "steer_hold", _DEFAULT_STEER_HOLD),
        steer_onset=_float_setting(ctx, "steer_onset_seconds", _DEFAULT_STEER_ONSET),
        steer_ramp=_float_setting(ctx, "steer_ramp_seconds", _DEFAULT_STEER_RAMP),
        headroom_db=(_float_setting(ctx, "headroom_db", -1.0)
                     if _setting(ctx, "headroom_db", None) is not None else None),
        # `seam_smoothing` is a deprecated alias handled inside the provider; the
        # two behaviours it used to bundle are now independent settings.
        seam_smoothing=_optional_bool_setting(ctx, "seam_smoothing"),
        stream_trim=_bool_setting(ctx, "stream_trim", True),
        level_match=_bool_setting(ctx, "level_match", True),
        seam_lead_ms=int(_setting(ctx, "seam_lead_ms", 40) or 0),
        seam_tail_ms=int(_setting(ctx, "seam_tail_ms", 20) or 0),
        fade_out_ms=(None if _setting(ctx, "fade_out_ms", None) is None
                     else int(_setting(ctx, "fade_out_ms", 15) or 0)),
    )
    ctx.register_tts_provider(provider)

    try:
        ctx._zonos3_state = sup
        ctx._zonos3_provider = provider
    except Exception:  # noqa: BLE001 - host context may be slotted
        pass

    # -- emotion pipeline --------------------------------------------------
    # Registered before the publisher so the state file can report it.
    pipeline = None
    detector = None
    if SenseVoiceEmotion is not None and emotion_mod is not None:
        try:
            configured_dir = str(_setting(ctx, "sensevoice_model_dir", "")
                                 or os.environ.get("SENSEVOICE_ONNX_DIR", "") or "")
            _stt_device = str(_setting(ctx, "stt_device", "cpu") or "cpu").strip().lower()
            _audiocpp_url = (str(_setting(ctx, "audiocpp_url", "") or "").strip().rstrip("/")
                             or None)
            # stt_device=cpu (default) uses the local int8 ONNX session (GPU buys
            # nothing on utterances this size). stt_device=gpu (alias
            # "audiocpp") posts to a running audio.cpp server (Vulkan/CUDA).
            _ac_url = _audiocpp_url if _stt_device in ("gpu", "audiocpp") else None
            detector = SenseVoiceEmotion(
                Path(configured_dir) if configured_dir else None,
                enabled=_bool_setting(ctx, "emotion_stt", True),
                engine=str(_setting(ctx, "sensevoice_engine", "onnx") or "onnx"),
                threads=int(_setting(ctx, "sensevoice_threads", 2) or 2),
                providers=str(_setting(ctx, "sensevoice_providers", "cpu") or "cpu"),
                # Silero VAD filter: trims silence before recognition and gates
                # out clips with no speech. On by default; any failure falls back
                # to the built-in heuristic so it can never stop transcription.
                vad_enabled=_bool_setting(ctx, "vad_enabled", True),
                vad_model_path=(str(_setting(ctx, "vad_model_path", "") or "") or None),
                vad_threshold=_float_setting(ctx, "vad_threshold", 0.5),
                vad_min_speech_ms=int(_setting(ctx, "vad_min_speech_ms", 100) or 0),
                vad_min_silence_ms=int(_setting(ctx, "vad_min_silence_ms", 300) or 0),
                vad_speech_pad_ms=int(_setting(ctx, "vad_speech_pad_ms", 100) or 0),
                audiocpp_base_url=_ac_url,
                # Optional explicit server binary/config for autostart; empty
                # means auto-detect $HERMES_HOME/models/audio_cpp_vulkan/.
                audiocpp_server_exe=(str(_setting(ctx, "audiocpp_server_exe", "") or "")
                                    or None),
                audiocpp_server_config=(str(_setting(ctx, "audiocpp_server_config", "") or "")
                                        or None),
            )
            # Preload the recogniser now, in the background. Nothing on the
            # relay's `/voice/transcribe` path warms a plugin STT provider — the
            # host's `warm_stt_provider` is a noop for anything outside
            # {local, local_command}, and the relay never calls the
            # `audio/stt-lease` endpoint — so without this the FIRST utterance
            # after the gateway starts pays ~6 s (3 s session + 3 s kernel
            # warm-up) against ~0.65 s warm. A client that times out reports
            # "STT didn't work" and the next one succeeds, which reads as
            # intermittent. Delay a little so plugin registration itself is not
            # competing with the gateway's startup work.
            if _bool_setting(ctx, "stt_preload", True):
                # CPU/ONNX only: the audio.cpp (GPU) server must not autoload
                # at registration -- it starts on first use instead, so an idle
                # gateway holds no VRAM for the recogniser.
                if not _ac_url:
                    detector.preload(delay=1.5)
                # Also force plugin discovery in the background. The host's STT
                # dispatch calls `_ensure_plugins_discovered()` on the first
                # transcription, and that pass costs 2.9-3.0 s measured — the
                # single largest piece of the first-utterance latency (it imports
                # every enabled plugin). Doing it here moves that cost to
                # registration, while the user is not waiting on a transcript.
                # Nothing in the host is modified: this is the same function the
                # dispatch path would call, just called earlier.
                threading.Thread(target=_warm_plugin_discovery,
                                 name="zonos3-discovery-warm", daemon=True).start()
            pipeline = EmotionPipeline(
                detector, provider,
                enabled=_bool_setting(ctx, "emotion_stt", True),
                annotate=_bool_setting(ctx, "emotion_annotate", True),
                prosody=_bool_setting(ctx, "emotion_reply_prosody", True),
                auto=_bool_setting(ctx, "emotion_auto", True),
            )
            ctx.register_hook("pre_llm_call", pipeline.on_pre_llm_call)
            # pre_transcription fires with the recorded file BEFORE any STT
            # backend runs, which is the one hook that reaches every voice
            # surface (desktop mic, CLI voice mode, gateway) without patching a
            # host call site. It analyses the same audio in parallel and stores
            # the affect; the hook's own return value is ignored here because
            # SenseVoice already produced the transcript we report.
            if _bool_setting(ctx, "emotion_auto", True):
                ctx.register_hook("pre_transcription", pipeline.on_pre_transcription)
            try:
                ctx._zonos3_emotion = pipeline
            except Exception:  # noqa: BLE001
                pass
            _register_emotion_tools(ctx, pipeline)
            state = ("available" if detector.is_available() else
                     f"weights missing at {detector.model_dir} — run scripts/setup_sensevoice.py")
            logger.info("zonos3-tts: emotion pipeline on (SenseVoice %s, auto=%s)",
                        state, _bool_setting(ctx, "emotion_auto", True))
        except Exception as exc:  # noqa: BLE001 - voice still works without affect
            logger.warning("zonos3-tts: emotion pipeline unavailable: %s", exc)

    # -- SenseVoice as the STT provider ------------------------------------
    # Optional, and off by default: the host may already be pointed at another
    # provider (local whisper, a cloud API, …). Turning this on makes one
    # SenseVoice pass produce the transcript *and* the affect, so the emotion
    # hook does not have to decode the same audio a second time.
    stt_provider = None
    if detector is not None and _bool_setting(ctx, "stt_enabled", False):
        try:
            stt_provider = sensevoice_mod.make_stt_provider(
                detector,
                on_result=(pipeline.observe_result if pipeline is not None else None),
                display_name="SenseVoice (local)",
            )
            ctx.register_transcription_provider(stt_provider)
            logger.info("zonos3-tts: sensevoice STT provider registered (engine=%s)",
                        detector.engine)
        except Exception as exc:  # noqa: BLE001 - TTS must still work
            logger.warning("zonos3-tts: could not register the sensevoice STT provider: %s", exc)
            stt_provider = None
    try:
        ctx._zonos3_stt = stt_provider
    except Exception:  # noqa: BLE001
        pass

    # -- audio ducking -----------------------------------------------------
    # Registered before the publisher so the state file can report it.
    # Triggered by watching Hermes' own WASAPI session state, not a Python hook:
    # the desktop app plays TTS in its Electron renderer, so the host's
    # playback helpers never run there.
    ducker = None
    if AudioDucker is not None and _bool_setting(ctx, "ducking_enabled", True):
        try:
            ducker = AudioDucker(
                factor=_float_setting(ctx, "ducking_factor", 0.20),
                watch=tuple(
                    w.strip().lower()
                    for w in str(_setting(ctx, "ducking_watch", "hermes.exe") or "hermes.exe").split(",")
                    if w.strip()),
                hold_off=_float_setting(ctx, "ducking_hold_off_seconds", 1.2),
                enabled=True,
            )
            if not ducker.start():
                ducker = None
        except Exception as exc:  # noqa: BLE001 - ducking is optional polish
            logger.warning("zonos3-tts: audio ducking unavailable: %s", exc)
            ducker = None
    try:
        ctx._zonos3_ducker = ducker
    except Exception:  # noqa: BLE001
        pass

    publisher = _StatePublisher(sup, provider, pipeline, ducker, stt_provider)
    sup._publisher = publisher.publish
    publisher.publish(sup)

    stop = threading.Event()

    def _heartbeat() -> None:
        # Two cadences: a fast tick that only looks for a manual-unload request
        # (cheap — one stat/rename), and the slower full republish. A chip
        # button that takes 20 s to act reads as broken, so the fast tick keeps
        # the visible latency around a second without re-serialising state.
        tick = 0
        while not stop.wait(1.0):
            tick += 1
            try:
                # A chip GPU/CPU switch only rewrites config.yaml; apply it to
                # the live detector (and republish) instead of waiting for a
                # restart. refresh_device no-ops when nothing changed.
                device_changed = False
                if detector is not None:
                    try:
                        device_changed = detector.refresh_device(
                            *_live_stt_device_fn(ctx)())
                    except Exception:  # noqa: BLE001 - a bad switch must not kill the tick
                        pass
                stt_req = any((Path(os.environ.get("HERMES_HOME")
                                or (Path.home() / ".hermes"))
                           / "cache" / "zonos3-tts" / name).is_file()
                              for name in ("_stt_unload_request.json",
                                           "_stt_load_request.json"))
                if device_changed or sup.poll_unload_request() \
                        or sup.poll_load_request() or stt_req:
                    publisher.publish(sup)
                    tick = 0
                # Self-heal: a resident engine with no lease and no timer would
                # never unload. One lock check per tick; acts only when broken.
                sup.arm_if_orphaned()
            except Exception:  # noqa: BLE001 - telemetry loop must never die
                logger.debug("zonos3-tts: unload poll failed", exc_info=True)
            if tick >= 20:
                tick = 0
                publisher.publish(sup)

    threading.Thread(target=_heartbeat, name="zonos3-state-heartbeat", daemon=True).start()

    def _read_aloud_watch() -> None:
        """Hold the engine warm while the composer's Read replies aloud switch is on.

        The host's /api/audio/tts-lease only reaches the configured tts.provider,
        so with any other provider serving speech this plugin gets no lease from
        the toggle and used to stay cold until the first synthesis. Following the
        switch here turns it into the plugin's own lease: on -> warm_read_aloud()
        (a lease of its own), off -> release_read_aloud() which unloads right away
        unless another lease source or a peer host is using the engine.
        """
        selected: Optional[bool] = None
        while True:
            now_on = _read_aloud_selected()
            if now_on != selected:
                selected = now_on
                try:
                    if now_on:
                        logger.info("zonos3-tts: Read replies aloud on — warming engine")
                        provider.warm_read_aloud()
                    else:
                        logger.info("zonos3-tts: Read replies aloud off — unloading engine")
                        provider.release_read_aloud()
                    publisher.publish(sup)
                except Exception:  # noqa: BLE001 - a watch must never hurt the host
                    logger.warning("zonos3-tts: read-aloud lease update failed",
                                   exc_info=True)
            if stop.wait(_READ_ALOUD_POLL_SECONDS):
                return

    if _bool_setting(ctx, "warm_on_read_aloud", True):
        threading.Thread(target=_read_aloud_watch, name="zonos3-read-aloud-watch",
                         daemon=True).start()

    def _shutdown() -> None:
        stop.set()
        sup.client.close()
        # Ducking is a global side effect on other applications; never leave it
        # applied because a plugin unloaded mid-utterance.
        try:
            if ducker is not None:
                ducker.stop()
        except Exception:  # noqa: BLE001
            pass
        # Plugin unload is an explicit teardown, not an idle policy: free the
        # engine even if a lease is somehow still recorded, or the hook returns
        # leaving 3.3 GB of VRAM behind with no owner left to stop it.
        sup.stop_process(honour_lease=False)

    try:
        ctx.on_unload(_shutdown)
    except Exception:  # noqa: BLE001 - older hosts may not expose the hook
        pass

    if not provider.is_available():
        logger.warning(
            "zonos3-tts: server binary or weights missing (exe=%s model=%s). "
            "See the plugin README.", sup.exe, model_dir)


def _stt_status(stt: Optional[object]) -> Optional[dict]:
    """Residency of the STT provider, or None when none is registered.

    Kept as a module function so the publisher does not have to know the STT
    provider's interface — a plugin that registers a different recogniser simply
    reports whatever its ``status()`` returns, and one without the method reports
    presence only instead of raising during telemetry.
    """
    if stt is None:
        return None
    report = getattr(stt, "status", None)
    if callable(report):
        try:
            value = report()
            return value if isinstance(value, dict) else {"loaded": None}
        except Exception:  # noqa: BLE001 - telemetry must never break publishing
            return {"loaded": None}
    return {"loaded": None}


class _StatePublisher:
    """Publish residency facts to a JSON file the dashboard chip reads.

    Three guards keep a dead agent from rendering as live: a heartbeat rewrite,
    write-then-rename so a poll never reads half a file, and a pid stamp the
    reader can prove against.
    """

    def __init__(self, sup: EngineSupervisor, provider: Zonos3TTS,
                 pipeline: Optional["EmotionPipeline"] = None,
                 ducker: Optional[object] = None,
                 stt: Optional[object] = None):
        self.sup = sup
        self.provider = provider
        self.pipeline = pipeline
        self.ducker = ducker
        # The STT provider, so the chip can report and unload it independently of
        # the voice engine: the recogniser is CPU/RAM, the engine is GPU/VRAM.
        self.stt = stt

    def _take_stt_load(self, out_dir: Path) -> None:
        """Honour a queued STT-load request, if one is waiting.

        Mirror of :meth:`_take_stt_unload`: claim-by-rename, then
        ``load_now()`` — preload plus the shared idle timer, no lease taken.
        """
        if self.stt is None:
            return
        path = out_dir / "_stt_load_request.json"
        try:
            claim = path.with_suffix(".claimed")
            os.replace(path, claim)
        except FileNotFoundError:
            return
        except OSError:
            return
        try:
            claim.unlink()
        except OSError:
            pass
        load = getattr(self.stt, "load_now", None)
        if callable(load):
            try:
                logger.info("zonos3-tts: STT load request honoured (started=%s)",
                            bool(load()))
            except Exception as exc:  # noqa: BLE001 - telemetry path
                logger.warning("zonos3-tts: STT load failed: %s", exc)

    def _take_stt_unload(self, out_dir: Path) -> None:
        """Honour a queued STT-unload request, if one is waiting.

        Claim-by-rename so two publishers cannot both act on it, and skip it
        entirely when no recogniser is registered (nothing to free).
        """
        if self.stt is None:
            return
        path = out_dir / "_stt_unload_request.json"
        try:
            claim = path.with_suffix(".claimed")
            os.replace(path, claim)
        except FileNotFoundError:
            return
        except OSError:
            return
        try:
            claim.unlink()
        except OSError:
            pass
        unload = getattr(self.stt, "unload_now", None)
        if callable(unload):
            try:
                released = unload()
                logger.info("zonos3-tts: STT unload request honoured (released=%s)",
                            bool(released))
            except Exception as exc:  # noqa: BLE001 - telemetry path
                logger.warning("zonos3-tts: STT unload failed: %s", exc)

    def publish(self, _sup: EngineSupervisor) -> None:
        try:
            home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
            out_dir = home / "cache" / "zonos3-tts"
            out_dir.mkdir(parents=True, exist_ok=True)
            # Consume queued STT load/unload requests before snapshotting, so
            # the published `stt.loaded` already reflects the result of a chip
            # click. Load first: an unload queued after it wins.
            self._take_stt_load(out_dir)
            self._take_stt_unload(out_dir)
            payload = {
                **self.sup.snapshot(),
                "steering_supported": self.provider.steering_supported,
                "emotion_aware": self.provider._emotion_aware,
                "emotion": self.provider.current_emotion(),
                "emotion_pipeline": self.pipeline.snapshot() if self.pipeline else None,
                "ducking": self.ducker.snapshot() if self.ducker else None,
                # Streaming is decided by the provider, not the engine, so it is
                # stamped here. Without it, "is the raw-PCM path live?" is
                # unanswerable from outside the process that owns the object.
                "streams_pcm": bool(getattr(self.provider, "streams_pcm", False)),
                "stream_sample_rate": int(getattr(self.provider, "stream_sample_rate", 0) or 0),
                # The recogniser is CPU/RAM while the voice engine is GPU/VRAM,
                # so the chip reports (and unloads) them independently.
                "stt": _stt_status(self.stt),
                # True while a recording surface holds an STT lease. The unload
                # route refuses then, because dropping the backend mid-recording
                # would force a ~1.5 s rebuild inside the user's next utterance.
                "stt_leased": bool(getattr(self.stt, "_lease_held", 0)) if self.stt else False,
                "updated_at": time.time(),
                "agent_pid": os.getpid(),
            }
            target = out_dir / f"_engine_state.{os.getpid()}.json"
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, target)
            # Also refresh the unsuffixed file so an older reader (a dashboard
            # process started before this change) sees fresh data instead of a
            # fossil. Two writers collide here, which is exactly why the reader
            # prefers the per-pid files.
            legacy = out_dir / "_engine_state.json"
            try:
                legacy_tmp = legacy.with_suffix(".json.tmp")
                legacy_tmp.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(legacy_tmp, legacy)
            except Exception:  # noqa: BLE001 - the per-pid file is authoritative
                pass
            # Prune publishers whose process is gone. Nothing ever removed these,
            # so the directory reached 57 files on this host — and the reader has
            # to parse every one of them on each status poll. Cheap: one liveness
            # check per file, and only for files this process did not just write.
            self._prune_dead_state_files(out_dir)
        except Exception as exc:  # noqa: BLE001 - telemetry only
            logger.debug("zonos3-tts: could not publish state: %s", exc)

    @staticmethod
    def _prune_dead_state_files(out_dir: Path) -> None:
        """Delete ``_engine_state.<pid>.json`` files whose process has exited."""
        try:
            for path in out_dir.glob("_engine_state.*.json"):
                parts = path.name.split(".")
                if len(parts) < 3 or not parts[1].isdigit():
                    continue
                pid = int(parts[1])
                if pid == os.getpid() or _pid_running(pid):
                    continue
                try:
                    path.unlink()
                except OSError:
                    pass
        except Exception:  # noqa: BLE001 - housekeeping must never break publish
            pass


def _register_emotion_tools(ctx, pipeline: "EmotionPipeline") -> None:  # noqa: ANN001
    """Expose the emotion pipeline as callable tools.

    Two tools, because the pipeline has two halves a caller may want separately:

    * ``sensevoice_emotion`` — transcribe an audio file and report the affect, so
      a voice surface (or the agent itself) can feed a recording in;
    * ``voice_emotion_state`` — read/clear the pending affect, for debugging and
      for surfaces that prefer to compose their own annotation.

    Both are read-mostly and cheap: the detector is CPU/int8 and keeps one
    session.
    """

    def _emotion_tool(args: dict | None = None, *, audio_path: str = "", clear: bool = False,
                      **_ignored) -> str:
        import json as _json
        # The registry dispatches ``handler(args_dict, **context)`` — the schema
        # arguments arrive positionally as a dict, never as keywords. Accept both
        # shapes so the tool stays callable from the dashboard and tests too.
        given = args if isinstance(args, dict) else {}
        audio_path = str(given.get("audio_path") or audio_path or "")
        clear = bool(given.get("clear", clear))
        if clear:
            pipeline.provider.clear_emotion()
            return _json.dumps({"ok": True, "cleared": True})
        if not audio_path:
            return _json.dumps({"ok": False, "error": "audio_path is required"})
        p = Path(audio_path).expanduser()
        if not p.is_file():
            return _json.dumps({"ok": False, "error": f"no such file: {audio_path}"})
        return _json.dumps(pipeline.observe_audio(p))

    def _state_tool(args: dict | None = None, **_ignored) -> str:
        import json as _json
        # Same dispatch contract as ``_emotion_tool``: one positional args dict.
        return _json.dumps({"ok": True, **pipeline.snapshot()})

    try:
        ctx.register_tool(
            "sensevoice_emotion", "voice",
            {
                "name": "sensevoice_emotion",
                "description": (
                    "Transcribe an audio file with SenseVoice and report the "
                    "speaker's emotion and any audio events. Also arms the reply "
                    "voice so the next spoken answer matches the mood. Pass "
                    "clear=true to reset the affect."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "audio_path": {"type": "string",
                                       "description": "Path to an audio file."},
                        "clear": {"type": "boolean",
                                  "description": "Reset the stored affect instead of analysing."},
                    },
                },
            },
            _emotion_tool, description="SenseVoice emotion + transcript",
            emoji="🎭",
        )
        ctx.register_tool(
            "voice_emotion_state", "voice",
            {"name": "voice_emotion_state",
             "description": "Report the currently pending voice emotion (or none).",
             "parameters": {"type": "object", "properties": {}}},
            _state_tool, description="Pending voice emotion state", emoji="🎭",
        )
    except Exception as exc:  # noqa: BLE001 - tools are a convenience, not the core
        logger.debug("zonos3-tts: could not register emotion tools: %s", exc)


def engine_state(ctx) -> Optional[EngineSupervisor]:  # noqa: ANN001 - dashboard half
    return getattr(ctx, "_zonos3_state", None)


# --------------------------------------------------------------------------- emotion wiring


class EmotionPipeline:
    """Bridges STT affect -> model stance -> reply prosody.

    The two halves of this plugin meet here:

    * :class:`sensevoice.SenseVoiceEmotion` produces ``(text, emotion,
      intensity)`` from an audio file;
    * :class:`Zonos3TTS` consumes the *reply* prosody through ``set_emotion``.

    Between them sits the model's turn, which is where "sympathetic, rational,
    productive" actually happens — that is a prompt problem, so this class
    registers a ``pre_llm_call`` hook that appends a stance instruction to the
    user turn. Doing it as a hook rather than by patching a host call site keeps
    the integration supported across Hermes updates.

    State is per-process and deliberately tiny: the most recent detected emotion,
    decayed by age. Voice turns are seconds apart, so a stale emotion from an
    earlier turn would colour an unrelated typed message — hence the TTL.
    """

    # A detected emotion older than this is not applied to a new turn. Speech and
    # the reply it provokes are seconds apart; anything older is a different
    # interaction.
    TTL_SECONDS = 120.0

    def __init__(self, detector: "object", provider: Zonos3TTS, *, enabled: bool = True,
                 annotate: bool = True, prosody: bool = True, auto: bool = True):
        self.detector = detector
        self.provider = provider
        self.enabled = enabled
        self.annotate = annotate
        self.prosody = prosody
        # auto = run detection from the pre_transcription hook (no manual call)
        self.auto = auto
        self._lock = threading.Lock()
        self._emotion = "neutral"
        self._intensity = 0.0
        self._events: list[str] = []
        self._at = 0.0
        self._turn_consumed = True   # nothing pending until real speech arrives
        # History for emotion-pool selection: the affect heard last turn, and how
        # many turns of the current run. The pool chooser uses both, so a repeated
        # affect walks through its alternatives instead of repeating itself.
        self._prev_emotion: Optional[str] = None
        self._turn_index = 0
        # Remembers a run of the same affect so sustained irritation can escalate
        # to "frustrated" and sustained enthusiasm to "excited" -- distinctions
        # SenseVoice cannot make per-utterance but a conversation can.
        self._affect_run = (emotion_mod.AffectTracker()
                            if emotion_mod is not None
                            and hasattr(emotion_mod, "AffectTracker") else None)

    # -- STT side ---------------------------------------------------------
    def observe_audio(self, audio_path: str | Path) -> dict:
        """Recognise affect in a just-recorded utterance and arm the reply voice.

        Returns a small dict for logging/dashboard; never raises — a broken
        detector must not fail the turn.
        """
        if not self.enabled or not getattr(self.detector, "is_available", lambda: False)():
            return {"ok": False, "reason": "sensevoice unavailable"}
        return self.observe_result(self.detector.recognise(audio_path))

    def observe_result(self, result) -> dict:
        """Accept an already-computed :class:`EmotionResult`.

        The ``sensevoice`` STT provider transcribes with the same detector, so
        when it is the active provider the affect has *already* been recognised
        by the time the transcript exists. Re-running the model here would be a
        second full decode of the same audio for no new information, so the
        provider hands its result straight to this method instead.
        """
        if not self.enabled:
            return {"ok": False, "reason": "emotion pipeline disabled"}
        if not getattr(result, "ok", False):
            return {"ok": False, "reason": getattr(result, "error", "recognition failed")}
        # Reconcile the per-segment emotion tag with the audio events before
        # anything acts on it: a crying speaker often reads as NEUTRAL, while
        # `<|Cry|>` is unambiguous. See emotion.infer_affect.
        events = list(result.events)
        raw_intensity = result.intensity if result.intensity is not None else 0.0
        detected = getattr(result, "detected", True)
        if emotion_mod is not None and hasattr(emotion_mod, "infer_affect"):
            if detected:
                emotion, intensity, why = emotion_mod.infer_affect(
                    result.emotion, events, raw_intensity)
            else:
                # The model declined to name an affect. Only an event can supply
                # one; a bare EMO_UNKNOWN must not steer the reply either way.
                emotion, intensity, why = emotion_mod.infer_affect(
                    "neutral", events, raw_intensity)
                if emotion == "neutral":
                    why = "no affect detected"
        else:
            # Emotion module unavailable: keep the raw label, don't invent one.
            emotion = result.emotion or "neutral"
            intensity, why = raw_intensity, "emotion only"
        if why != "emotion only" and why != "no affect detected":
            logger.debug("zonos3-tts: affect %s -> %s (%.2f): %s",
                         result.emotion, emotion, intensity, why)
        # A single angry turn is an event; a run of them is a pattern, and the
        # answer that helps differs. Escalation happens here so both the reply
        # stance and the reply voice see the same value.
        run_length = 0
        if self._affect_run is not None:
            base = emotion
            emotion, run_length = self._affect_run.observe(emotion, intensity)
            if emotion != base:
                why = f"{why}; run of {run_length} -> {emotion}"
                logger.info("zonos3-tts: %s sustained for %d turns -> %s",
                            base, run_length, emotion)
        with self._lock:
            # Advance history only when the affect actually changes, so a run of
            # the same emotion counts up (and rotates) while a new affect resets.
            if emotion != self._emotion or not self._turn_consumed:
                self._turn_index += 1
            self._prev_emotion = self._emotion if self._turn_consumed else emotion
            self._emotion = emotion
            self._intensity = intensity
            self._events = events
            self._at = time.time()
            self._turn_consumed = False
        # Arm the reply voice now, so the synthesis that follows this turn
        # already sounds right.
        if self.prosody:
            self._apply_reply_voice(emotion, intensity)
        return {"ok": True, "emotion": emotion, "intensity": intensity or None,
                "events": events, "text": result.text, "affect_source": why}

    def _apply_reply_voice(self, emotion: Optional[str] = None,
                           intensity: Optional[float] = None) -> None:
        """Steer the reply voice to the given affect (default: current state).

        Called from observe_result *outside* the lock that just set _emotion, so
        reading the fields here was an unsynchronised read of state another
        thread (a second utterance) could be replacing. Passing the values the
        caller already holds makes that explicit and removes the race.
        """
        if emotion is None:
            emotion = self._emotion
        if intensity is None:
            intensity = self._intensity
        # `raw` steers (pitch.*, texture.*) move the speaker embedding and are a
        # hard 400 unless the request runs speaker_mode=embedding. The provider
        # only asks for that mode when a bundled voice resolved AND a pitch
        # control is in play, so mirror that exactly rather than assume.
        allow_raw = bool(self.provider.speaker_embedding_available(
            self.provider._last_voice))
        # History drives BOTH which direction is chosen and how far the stance
        # rotates: the same detected affect on turn 3 should not sound identical
        # to turn 1, and two different sequences that share a label (angry ->
        # frustrated vs sad -> frustrated) should not be answered the same way.
        controls = emotion_mod.reply_prosody(
            emotion, intensity, enabled=self.prosody, allow_raw=allow_raw,
            previous=self._prev_emotion, turn=max(0, self._turn_index - 1))
        if controls:
            self.provider.set_emotion_controls(controls)
        else:
            self.provider.clear_emotion()

    def _stt_provider_selected(self) -> bool:
        """True when ``stt.provider`` is this plugin's own ``sensevoice`` provider.

        Read from the host config on every call (it is a dict lookup on an already
        parsed config), so switching providers takes effect on the next turn
        instead of only after a restart. Any failure reads as "not selected",
        which falls back to the hook doing its own decode — the safe default.
        """
        try:
            from tools.transcription_tools import _load_stt_config, _get_provider
            return str(_get_provider(_load_stt_config()) or "").strip().lower() == "sensevoice"
        except Exception:  # noqa: BLE001 - host internals, fail open
            return False

    # -- LLM side ---------------------------------------------------------
    def on_pre_transcription(self, **kwargs) -> Optional[dict]:
        """``pre_transcription`` hook: analyse the recorded audio for affect.

        This is what makes emotion automatic. The hook fires before any STT
        backend runs, so it sees the exact file that will be transcribed — no
        extra service in the loop, no patched host call site, and it works for
        the desktop mic, CLI voice mode and the gateway alike.

        Returns ``None`` deliberately: this hook exists to *observe*, and the
        configured STT provider still produces the transcript the user reads.
        Returning a dict here would only override prompt/language/model.

        The analysis runs on a daemon thread. It takes a few hundred ms, and the
        user is waiting on their transcript — blocking the STT dispatch to detect
        a mood would be the wrong trade. The trade-off is that a reply could in
        principle be requested before the analysis lands; the window is small
        (detection ~0.3 s for several seconds of audio) and the failure mode is
        merely "this turn had no affect tag", never a broken turn.
        """
        if not self.enabled or not self.auto:
            return None
        # When the sensevoice STT provider is the *configured* provider it has
        # already recognised this exact file (transcript *and* affect) and
        # reported through observe_result, so decoding it again here would
        # double the CPU for the same answer. Checked live rather than latched at
        # registration: merely registering the provider while `stt.provider`
        # still names something else must keep this hook working, or the emotion
        # feature would silently stop the moment the provider was enabled.
        if self._stt_provider_selected():
            return None
        file_path = kwargs.get("file_path")
        if not file_path:
            return None
        path = Path(str(file_path))
        if not path.is_file():
            return None

        def _run() -> None:
            try:
                self.observe_audio(path)
            except Exception as exc:  # noqa: BLE001 - affect must never break STT
                logger.debug("zonos3-tts: automatic emotion pass failed: %s", exc)

        threading.Thread(target=_run, name="zonos3-emotion-auto", daemon=True).start()
        return None

    def on_pre_llm_call(self, **kwargs) -> Optional[dict]:
        """``pre_llm_call`` hook: append the response stance for this turn.

        Returns ``{"context": ...}`` which the host appends to the *user message*
        (never the system prompt), so it is turn-local and cannot leak into later
        turns through the system prompt.
        """
        if not self.annotate or not self.enabled:
            return None
        with self._lock:
            emotion, intensity = self._emotion, self._intensity
            events = list(self._events)
            age = time.time() - self._at
            pending = not self._turn_consumed
            self._turn_consumed = True
        if not pending or age > self.TTL_SECONDS:
            return None
        guidance = emotion_mod.response_guidance(emotion, intensity)
        if not guidance:
            return None
        # intensity is Optional (a backend without CTC posteriors reports None);
        # formatting it directly raised TypeError and silently killed the
        # annotation, so the model never learned how the user sounded.
        heard_intensity = 0.0 if intensity is None else float(intensity)
        line = f"[heard: {emotion} {heard_intensity:.1f}"
        if events:
            interesting = [e for e in events
                           if e.lower() not in {"speech", "speech_noise", "event_unk", "bgm"}]
            if interesting:
                line += " " + ",".join(interesting)
        line += f"] {guidance}"
        return {"context": line}

    # -- introspection ----------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {"emotion": self._emotion, "intensity": self._intensity,
                    "events": list(self._events),
                    "age_seconds": round(time.time() - self._at, 1) if self._at else None,
                    "pending": not self._turn_consumed,
                    "detector_available": bool(getattr(
                        self.detector, "is_available", lambda: False)())}
