# zonos3-tts — ZONOS3-Mini for Hermes

Local text-to-speech from Zyphra's **ZONOS3-Mini** (886M total / 100M active
parameters, Apache-2.0), served by the native ggml/CUDA runtime and registered
as a Hermes TTS provider named `zonos3`.

- 44.1 kHz mono, 43 languages, zero-shot voice cloning
- **~0.8 s** per spoken sentence on an RTX 4090 (RTF ≈ 0.19); backbone at 376 frames/s
- Lease-driven: warms on the Read-aloud/mic lease or the composer's **Read replies aloud** switch (selected), **unloads immediately when that switch goes off** unless another lease or peer host still holds the engine; ordinary leases still use the idle window
- **Emotion steering** wired for SenseVoice: `set_emotion("happy")` applies real prosody

## Why this engine

Two ZONOS3 runtimes exist. Both were built and measured on this host
(Windows 11, RTX 4090, CUDA 13.5):

| | Zyphra `servers/ggml` | `audio.cpp` port |
|---|---|---|
| Silent-output rate | **0/12** | 4/10 |
| Backbone throughput | **376 frames/s** | ~120 frames/s |
| Emotion / steering bundle | **yes** (`emotions.*`, `mood.*`, `delivery.*`) | not implemented |
| Named default voices | **yes** (`/v2/speakers`) | request options only |
| Model unload | none — process only | `--idle-unload-ms` |

Zyphra's runtime wins on correctness and capability. The only thing it lacks is an
idle unload, which this plugin supplies by owning the server as a child process:
`stop_process()` terminates it, returning **all** VRAM (weights + KV cache +
decoder + CUDA context). That is *more* than audio.cpp's model-only unload.

`servers/sgl` (Mini-SGLang) and `servers/mlx` are not options here — SGL is
Linux-only (TileLang kernels) and MLX is Apple Silicon only.

## Install

**1. Engine binary.** Build once from Zyphra's repo (needs VS 2022 C++ tools,
CUDA toolkit, CMake, and a working Rust toolchain for the text normalizer):

```bash
git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini
cd ZONOS3-Mini
git submodule update --init servers/ggml/ggml third_party/zyphra-textnorm \
    third_party/fusealign-multilingual
cd servers/ggml
cmake -B build-cuda -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
cmake --build build-cuda -j 16
```

`CMAKE_CUDA_ARCHITECTURES=89` is sm_89 (RTX 4090). Use `86` for Ampere, `90` for
Hopper, or omit it to inherit the default (which targets sm_90 only — wrong for a
consumer card).

If the build fails with
`the 'cargo.exe' binary ... is not applicable to the 'stable-...' toolchain`, the
Rust toolchain is corrupt (its directory holds only clippy). Repair it:

```bash
rustup toolchain uninstall stable-x86_64-pc-windows-msvc
rustup toolchain install stable-x86_64-pc-windows-msvc --profile minimal \
       --component cargo,rustc
```

**2. Weights** (~1.2 GB, into `$HERMES_HOME/models/zonos3-mini/`):

```bash
hf download Zyphra/ZONOS3-Mini \
   gguf/backbone-ptq.gguf gguf/zac-keep2.gguf gguf/spk-encoder.gguf gguf/steer.gguf \
   --local-dir "$HERMES_HOME/models/zonos3-mini"
hf download Zyphra/ZONOS3-Mini --include 'gguf/voices/*' \
   --local-dir "$HERMES_HOME/models/zonos3-mini/tmp" \
   && mv "$HERMES_HOME/models/zonos3-mini/tmp/gguf/voices" \
         "$HERMES_HOME/models/zonos3-mini/" && rm -rf "$HERMES_HOME/models/zonos3-mini/tmp"
```

`hf download` mirrors the repo layout, so files land under a nested `gguf/`
directory — flatten them. `steer.gguf` is optional but **required for emotion
steering**; without it the server returns
`400 ... this server has no steering bundle` for any `controls` request.

The default voices are precomputed embeddings, so cloning them needs **no
ffmpeg and no speaker encoder** at runtime.

**3. Register.**

```bash
hermes plugins enable zonos3-tts
hermes config set tts.provider zonos3
hermes config set plugins.entries.zonos3-tts.settings.voice Savannah
hermes config set plugins.entries.zonos3-tts.settings.unload_after_seconds 300
```

**4. SenseVoice — speech recognition + emotion (optional).** One 239 MB int8
ONNX model, CPU-only through `onnxruntime` (already a Hermes dependency):

```bash
python scripts/setup_sensevoice.py
hermes config set plugins.entries.zonos3-tts.settings.stt_enabled true
hermes config set stt.provider sensevoice
```

The script fetches `model.int8.onnx`, `tokens.txt` and the Silero VAD export
into `$HERMES_HOME/models/` (each file checked against a pinned SHA-256) — no
PyTorch, no `funasr`, no separate STT server. Skip this step and the plugin still
does TTS; emotion detection and the `sensevoice` STT provider simply report "weights missing".

**5. Voice sidecars (optional but recommended).** Every clip in
`$HERMES_HOME/models/zonos3-mini/voices` can carry two sidecars,
`<stem>.embedding.npy` (float32 `[192]`) and `<stem>.codes.npy` (int32
`[N,10]`). Bundled voices ship them; clips you drop in later do not. Without
them a voice still speaks through emotion controls only — it misses
`pitch.pitch_range` dynamic-range shaping. Run the auto-generator:

```bash
python scripts/gen_voice_sidecars.py          # sidecars for every clip without them
python scripts/gen_voice_sidecars.py --check  # report only; change nothing
python scripts/gen_voice_sidecars.py --force  # regenerate all sidecars
```

It runs the engine's own encoders (`spk-encoder-cli`, `zac-encoder-cli` with
`zac-encoder.gguf` + `ssl-teacher.gguf`) locally — nothing downloaded at
runtime, nothing goes through pip. Sidecars are picked up by the running
server on the next voice lookup, so no restart is needed.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `voice` | — | Default voice: a name (`Savannah`, matched against `label`/filename), or a `default_…` id |
| `unload_after_seconds` | `300` | Idle window before the server process is stopped. `0` = stop as soon as the last lease releases |
| `warm_on_read_aloud` | `true` | Follow the composer's **Read replies aloud** switch (`hermes.desktop.autoSpeakReplies`): selected holds the engine warm; deselected unloads it immediately unless another lease source or peer host is using it. Works even when another `tts.provider` serves the speech (the host's tts-lease only reaches the configured provider) |
| `emotion_aware` | `true` | Apply a `set_emotion()` value to requests |
| `language` | `en_us` | Text-normalization grammar (`en_us`, `en_gb`, `fr_fr`, `de`, `es`, `it`, `pt_br`, `ja`, `cmn`, `ko`) |
| `retry_attempts` | `3` | Attempts before giving up on silent audio |
| `runtime_dir` | auto | Directory holding `zonos3-server`; auto-detects the plugin's `runtime/` then the build checkout |
| `model_dir` | `$HERMES_HOME/models/zonos3-mini` | GGUF directory |
| `server_exe` | — | Explicit path to the server binary |
| `host` / `port` / `base_url` | `127.0.0.1` / `1919` | Where the server listens |
| `gpu` | `true` | Pass `--gpu` (CUDA). Set `false` for the CPU backend |
| `start_timeout_seconds` | `120` | Startup ceiling |
| `request_timeout_seconds` | `300` | Per-request ceiling |
| `dynamic_range` | `2.0` | `pitch.pitch_range` — **the dynamics lever**: widens F0 spread at constant level (+2 ≈ +65% spread). Safe band ±2 |
| `expressive` | `0.0` | `expressive.expressive` — buys loudness more than dynamics (+3 dB, contour ~flat). Opt-in |
| `volume_boost` | `2.0` | `delivery.loud` — the engine's only real gain (+5.6 dB at 2). Safe band 0–4 |
| `streaming` | `true` | Opt into Hermes' raw-PCM streaming path (native 44100 Hz, float32→int16 in the client) |
| `steer_hold` | `0.35` | Steer-then-hold: dose multiplier after the onset. `1` = constant push (old behaviour). **Only sent when the live bundle advertises `steer_release`** |
| `steer_onset_seconds` | `4.0` | Seconds at full dose before the ramp begins |
| `steer_ramp_seconds` | `1.0` | Linear ramp length from full dose to `steer_hold` |
| `headroom_db` | unset | Engine output gain. Unset keeps the server default (3 dB attenuation); `0` recovers that 3 dB for free, measured +3.0 dB peak and RMS. Below 0 is a 422 |

**Every request object is CLOSED.** An unknown field is a **422**, not a no-op —
measured, even `speed: 1.0` and `tag_cfg_scale: 1.0` are rejected. The plugin
therefore drops any field the engine schema does not list (`_ENGINE_FIELDS`)
instead of passing caller kwargs straight through.

Every setting except the ones read once at `register()` is re-read live, so a
status-chip change applies on the next release without restarting Hermes.
`dynamic_range`, `expressive`, `volume_boost` and `streaming` **are** read once at
`register()` — change those with `hermes config set` and restart Hermes.

## Residency model

Hermes holds TTS *leases* (`desktop:read-aloud`, `cli:voice`, the desktop mic).
This plugin reacts to them; it does not invent its own policy:

| Event | Effect |
|---|---|
| first `warm()` (a surface turns speech on) | start the server, wait for `/v2/health` (~2 s) |
| `release()` from the last holder | arm a timer for `unload_after_seconds` |
| timer fires with no holder | `stop_process()` — terminate, verify down, report `unloaded` |
| a lease arrives while stopped | start again; the next request just works |
| synthesis succeeds | `state = warm` (evidence, not intent) |

`warm()` is called on **every** lease acquire but `release()` only fires once, when
the last holder leaves — Hermes treats leases as a set. The plugin therefore keeps
a boolean, not a counter; a counter would leak one reference per re-acquire and the
unload would never fire.

States: `idle` → `starting` → `warm` → `unloading` → `unloaded`, plus `error`.

## Emotion: SenseVoice → stance → reply voice

Three stages, and they are deliberately different mechanisms because they solve
different problems.

```
 mic audio
    │
    ▼
 SenseVoice (int8 ONNX, CPU)  ──►  emotion + intensity + audio events
    │
    ├─►  pre_llm_call hook  ──►  "how to answer this person"  (text/prompt)
    │
    └─►  ZONOS3 controls    ──►  "how the answer sounds"      (prosody)
```

### 1. Detection — SenseVoice ONNX, CPU-only

The plugin runs the **int8 ONNX export of SenseVoice-small** itself:

```
$HERMES_HOME/models/sensevoice-onnx/
    model.int8.onnx   (239 MB)
    tokens.txt
$HERMES_HOME/models/silero/silero_vad.onnx   (1.8 MB, VAD)
```

`scripts/setup_sensevoice.py` fills those (SHA-256 pinned). The ONNX export
takes the raw 560-dim fbank features directly, and `onnxruntime` is already a
Hermes dependency, so `pip_dependencies` stays empty: no PyTorch checkpoint, no
`funasr` / `torchaudio` stack, no separate speech-recognition server.

If you already have the two files elsewhere, they are **referenced, not copied** —
point `sensevoice_model_dir` (or `SENSEVOICE_ONNX_DIR`) at the folder, and a copy
left in the legacy `~/.dsh/speech-to-text/sensevoice/models/sensevoice-onnx`
location is picked up automatically.

#### Speech recognition without a separate STT server

Set `stt_enabled: true` and `stt.provider: sensevoice` and this plugin is the
speech-recognition engine too: one SenseVoice pass returns the transcript *and*
the affect, so no other STT backend is needed for voice input. Measured on a
3 s clip (RTX 4090 host, warm):

| engine | warm latency | notes |
|---|---|---|
| `sensevoice_engine: onnx` (default) | ~100–180 ms | no extra dependency, reports intensity |
| `sensevoice_engine: sherpa` | ~105 ms infer | needs `pip install sherpa-onnx` (28 MB) |

Accuracy is the same or better in places: the ONNX path returns
`开饭时间早上9点至下午5点。` on a Chinese sample the fp32 PyTorch run transcribed as
`开放9至5.` (truncated, non-deterministic across runs). Both engines miss the same
word on one English clip (`gold` → `code`), which is int8 quantization, not the
frontend.

> **`text_norm` is a token id, not a flag.** The exported graph resolves
> `language` and `text_norm` through an embedding table. It must be `14`
> (`<|withitn|>`) for digits, punctuation and capitalisation; `1` selects
> `<|woitn|>` and silently returns `fifty pieces of code` instead of
> `50 pieces of code.`, and out-of-range values crash inside the graph's Gather.
> The old code passed `1`, which is why punctuation was missing.

Emotion is not a second model. SenseVoice emits **control tokens inside its own
CTC output** — `<|HAPPY|>`, `<|SAD|>`, `<|ANGRY|>`, `<|NEUTRAL|>`,
`<|FEARFUL|>`, `<|DISGUSTED|>`, `<|SURPRISED|>` — plus audio events
(`<|Laughter|>`, `<|Cry|>`, `<|Applause|>`, `<|Cough|>` …). One forward pass gives
transcript *and* affect.

**Intensity** is the CTC posterior on the winning emotion token, mapped from the
measured 0.45–0.95 band onto 0–1. It is a heuristic, not a calibrated score: a
decisive token reads as a strongly expressed feeling. Measured posteriors across
real clips ran 0.49–0.93, and an earlier fixed divisor pinned everything at 1.0 —
which is why the band is explicit in the code.

### 2. Response stance — the model's turn

This is where *sympathetic, rational, productive* is actually implemented, and
it is a prompt problem, not an audio one. `pre_llm_call` appends one line to the
user turn:

```
[heard: angry 0.8 events=Cry] The user's speech sounded strongly angry. Name the
frustration plainly and briefly, without matching its heat; do not be defensive,
do not over-apologise, do not explain at length before fixing; lead with the
concrete fix or the one decision that unblocks it.
```

Every emotion has an `acknowledge` / `avoid` / `do` triple in
`emotion.RESPONSE_GUIDANCE` — sympathy without the action is hollow, action
without the acknowledgement reads as cold. The hook returns `{"context": ...}`,
which the host appends to the **user message**, never the system prompt, so it
is turn-local and cannot leak into later turns. Neutral emits nothing at all: an
instruction for a flat delivery just makes the model perform feelings the user
did not express.

The stance fires **once per utterance** — a second `pre_llm_call` in the same
turn returns `None`, so a multi-step turn is not re-primed from a stale reading.
A detection older than 120 s is ignored, so a typed message ten minutes later is
not coloured by an old voice turn.

### 3. Reply voice — ZONOS3's turn

The reply is *not* steered to mirror the user. Mirroring anger escalates and
mirroring sadness drags the conversation down, so the mapping is **meet, then
settle** — start near their affect, land on composure:

| user | reply steered toward | dose | tempo |
|---|---|---|---|
| angry | `emotions.serene` | 0.7 | 0.95 |
| frustrated | `emotions.content` | 0.5 | 1.00 |
| sad | `emotions.content` | 0.35 | 1.00 |
| fearful | `emotions.serene` | 0.8 | 0.95 |
| happy | `emotions.happy` | 0.4 | 1.05 |
| excited | `emotions.happy` | 0.5 | 1.08 |
| surprised | `emotions.interested` | 0.4 | 1.02 |
| disgusted | `emotions.serene` | 0.4 | 1.00 |
| neutral | — | — | — |

Doses are scaled by the user's intensity (`0.4 + 0.6 × intensity`), so mild
irritation gets a light touch. All four direction names were verified against the
live `GET /v2/controls` bundle; `serene`/`content`/`interested` are used because
they read as composed rather than blank.

### Automatic detection — the `pre_transcription` hook

Detection runs **by itself** on every recorded utterance. `pre_transcription`
fires with the recorded file *before any STT backend runs*, so it sees the exact
audio that is about to be transcribed:

```python
def on_pre_transcription(self, **kwargs):
    path = kwargs.get("file_path")      # the recorded utterance
    threading.Thread(target=lambda: self.observe_audio(path), daemon=True).start()
    return None                          # observe only — STT still produces the text
```

This is why the affect never needs a second process in the loop. The hook is a
Hermes-native extension point that fires on the desktop mic, CLI voice mode and
the gateway alike, so it covers every surface without patching a host call site.


Analysis runs on a daemon thread: the user is waiting for their transcript, and
blocking STT dispatch to detect a mood would be the wrong trade. Detection takes
~0.3 s for several seconds of audio, so in practice it lands before the reply is
requested. If it ever lost that race, the turn simply has no affect tag — never a
broken turn.

Set `emotion_auto: false` to go back to manual (`sensevoice_emotion` tool) or to
drive it yourself from an external front-end.

### API

```python
pipe = ctx._zonos3_emotion                 # exposed by register()

pipe.observe_audio("utterance.wav")        # detect; arms the reply voice
pipe.on_pre_llm_call()                     # what the hook returns for this turn
pipe.snapshot()                            # emotion, intensity, events, age

# or drive the voice directly, without STT:
prov = ctx._zonos3_provider
prov.set_emotion("sad", 0.6)               # steer toward sadness
prov.set_emotion_controls({"emotions.serene": 0.6})   # explicit prosody
prov.clear_emotion()
```

Two tools are registered so a voice surface can feed recordings in:
`sensevoice_emotion` (analyse a file, arm the reply voice, `clear=true` to reset)
and `voice_emotion_state` (read the pending affect).

### Settings

| Key | Default | Meaning |
|---|---|---|
| `emotion_stt` | `true` | Run SenseVoice detection at all |
| `emotion_annotate` | `true` | Inject the stance line into the user turn |
| `emotion_reply_prosody` | `true` | Steer the reply's voice from the detected affect |
| `emotion_auto` | `true` | Detect affect from the `pre_transcription` hook (no manual call needed) |
| `ducking_enabled` | `true` | Lower other apps' volume while Hermes speaks |
| `ducking_factor` | `0.20` | Relative volume for other apps during speech (−14 dB) |
| `ducking_watch` | `hermes.exe` | Process(es) whose audio activity triggers ducking |
| `ducking_hold_off_seconds` | `1.2` | Keep ducking this long after speech stops |
| `sensevoice_model_dir` | auto | Override the ONNX model directory. Auto: `$HERMES_HOME/models/sensevoice-onnx`, else a legacy `~/.dsh/speech-to-text/sensevoice/models/sensevoice-onnx` copy if present |
| `sensevoice_engine` | `onnx` | `onnx` (no deps, reports intensity) or `sherpa` (needs `sherpa-onnx`, label only) |
| `sensevoice_threads` | `2` | Decoding threads; 2 measured fastest on this i7-12700K |
| `sensevoice_providers` | `cpu` | Compatibility/wiring value only — the `onnx` engine is CPU-only and always reports `CPUExecutionProvider`. `gpu` is not honoured (no GPU path) and does not fail. |
| `stt_device` | `cpu` | `cpu` uses the local int8 ONNX session. `gpu` (alias `audiocpp`) posts audio to a running audio.cpp server for GPU transcription — requires `audiocpp_url` and a live server. |
| `audiocpp_url` | — | Base URL of the audio.cpp transcription server (e.g. `http://127.0.0.1:18160`). Only used when `stt_device` is `gpu`/`audiocpp`. |
| `vad_enabled` | `true` | Silero VAD trims silence and gates out non-speech before recognition |
| `vad_model_path` | auto | Override the Silero ONNX model (auto: `<sensevoice_model_dir>/../silero/silero_vad.onnx`, then `$HERMES_HOME/models/silero/silero_vad.onnx`) |
| `vad_threshold` | `0.5` | Speech probability that opens a segment |
| `vad_min_speech_ms` | `100` | Drop segments shorter than this (noise blips) |
| `vad_min_silence_ms` | `300` | Pause length that closes a segment |
| `vad_speech_pad_ms` | `100` | Silence kept around each kept segment |
| `stt_enabled` | `false` | Register the `sensevoice` STT provider (set `stt.provider: sensevoice` to use it) |
| `seam_smoothing` | `true` | Trim per-sentence edge padding and match chunk levels before playback |
| `level_match` | `true` | Bring each chunk to the loudest chunk's RMS (capped ±6 dB) |
| `seam_lead_ms` | `40` | Natural silence kept before each chunk's onset |
| `seam_tail_ms` | `20` | Natural silence kept after each chunk's end |
| `fade_out_ms` | `null` (engine: 40) | Engine tail declick; affects only the last ~20-50 ms |

#### The VAD filter

SenseVoice is a CTC model with no "no speech" output: fed a muted mic it emits one
confident token (`我.`), which would become a user turn. The original guard was a
two-statistic heuristic (`_looks_like_speech`: frame-level level range plus
spectral flatness). That heuristic is still the fallback, but the default path is
now a real **Silero VAD** — `silero_vad.onnx`, the 1.8 MB streaming export that
sits beside the SenseVoice weights.

The filter runs before the recogniser, in-process, on CPU:

- **Gates** — a clip whose speech probability never reaches `vad_threshold` is
  returned as `no_speech` and never decoded.
- **Trims** — speech segments (padded by `vad_speech_pad_ms`) are concatenated, so
  the recogniser sees only speech. Dead air no longer costs decode time or lets
  the CTC head wander.

Measured on this host: digital silence and two white-noise floors peak at
0.04–0.20, a pure tone at 0.04, and real speech at 0.999; a 4.1 s clip padded
with 2.2 s of silence trims to 2.0 s and transcribes word-identically.

It is **fail-open**: a missing model, a bad ONNX session or an inference bug logs
once, sets `vad.last_error`, and falls back to the heuristic for that call, so
enabling it can never make transcription stop working. A sub-500 ms one-word clip
that falls below the segmenter's context floor is rescued by the heuristic rather
than eaten. `/status` and the chip payload report `vad.enabled`, `vad.available`,
`vad.loaded` and `vad.last_error`.

Like the SenseVoice weights, the model is a reference, not a copy:
`scripts/setup_sensevoice.py` puts it at `$HERMES_HOME/models/silero/silero_vad.onnx`,
and the plugin loads it from `<sensevoice_model_dir>/../silero/silero_vad.onnx`
(the standalone layout) or from the `$HERMES_HOME/models/silero/` copy when that
sibling is absent. Point `vad_model_path` elsewhere to use a different export, or
set `vad_enabled: false` to use only the heuristic. It must be the Silero **v4**
export (inputs `input`, `sr`, `h`, `c`) — the v5+ single-`state` export is not
compatible with this frontend.

### Execution device

The local `onnx` engine runs on the **CPU** (`CPUExecutionProvider`). The int8
export is latency-bound — CUDA buys essentially nothing on the utterances this
handles — so `sensevoice_providers` is kept only as a wiring/compatibility value
and always resolves to the CPU provider; a `gpu` request does not fail, it
simply is not honoured and `/status` reports `CPUExecutionProvider`. The plugin
never claims a device that is not running the inference.

**GPU transcription via audio.cpp.** For GPU acceleration the plugin can post
audio to an **audio.cpp** server running the official SenseVoice Q8 GGUF on
Vulkan (or CUDA). This is a separate process you run yourself:

```bash
# one-time: download the official GGUF (self-contained, embeds its spec)
hf download FunAudioLLM/SenseVoiceSmall-GGUF-audiocpp \
   sensevoice-small-q8-audiocpp-v1.gguf --local-dir <dir>

# run the server (Vulkan backend; needs the Vulkan SDK runtime)
audiocpp_server --config server.json --backend vulkan
# server.json: {"models":[{"id":"sense_asr","family":"sense_asr",
#   "path":"<dir>/sensevoice-small-q8-audiocpp-v1.gguf","task":"asr",
#   "mode":"offline","session_options":{"weight_type":"native",
#   "encoder_graph_arena_mb":1024}}],
#   "port":18160,"backend":"vulkan","ui":false,"threads":4}
# (`threads`, `weight_type` and `encoder_graph_arena_mb` are the documented
# defaults for this model — set explicitly so the config is self-describing.)
```

Then point the plugin at it:

```bash
hermes config set plugins.entries.zonos3-tts.settings.stt_device gpu
hermes config set plugins.entries.zonos3-tts.settings.audiocpp_url http://127.0.0.1:18160
```

Measured on this host (RTX 4090, Vulkan, `audio_chunk_mode=none`): **~0.25–0.35 s
warm** for a 7.5 s clip (RTF ≈ 0.04–0.06) and ~0.7 s for a 22 s clip (RTF ≈ 0.03),
vs ~0.55 s / ~1.8 s on the local CPU backend. The server-side knobs were all
benchmarked against the documented defaults (`threads=4`, `weight_type=native`,
`encoder_graph_arena_mb=1024`) — none of the documented alternates (threads
1/2/8, `q8_0` weight type, arena 256/4096) beat them consistently; the VAD pass
is what costs time, so `none` (single window) is what the plugin sends. The
one-shot `audiocpp_cli` reloads the model per call (~13 s) and is not what this
uses — the server stays resident. If the endpoint is down, the backend
autostarts the server from `$HERMES_HOME/models/audio_cpp_vulkan/` (see the
`audiocpp_server_exe` / `audiocpp_server_config` settings) and waits for
`/health`; an explicit `audiocpp_url` still works against a server you run
yourself.

Two honest trade-offs:

- **No emotion/intensity.** The endpoint returns clean text without the
  `<|...|>` control tokens, so `emotion` is `neutral` and `intensity` is
  `None` on this path (same envelope sherpa uses). Keep `stt_device: cpu` if
  you want the affect pipeline; the CPU ONNX path is the only one that reports
  posteriors.
- **The server is yours to run.** The plugin posts to `audiocpp_url`; if the
  server is down, transcription reports the connection error instead of
  silently falling back to CPU.

`/status` reports `device` (the ORT provider actually in use — always
`CPUExecutionProvider` for `engine=onnx`), `providers_requested` (the configured
value), `device_describe` (a one-line summary), plus `backend` (`onnx` or
`audiocpp`) and `audiocpp_endpoint` when the GPU path is configured. With
`engine=sherpa` the provider setting likewise has no effect — sherpa-onnx is a
C++ runtime with no provider switch — and the plugin logs a warning rather than
letting you believe it applied.

### Emotion: what SenseVoice actually gives you

FunASR's own guidance shapes three decisions here, and each replaced an earlier
simplification:

**`EMO_UNKNOWN` is not `NEUTRAL`.** The docs say plainly: *"Send unknown or
unparseable results for inspection instead of silently turning them into
NEUTRAL"*, and warn that `ban_emo_unk=True` only masks the unknown token's
decoding score *without providing new evidence* — so banning it fabricates a
label rather than improving one. `EmotionResult.detected` now carries the
distinction (the STT envelope exposes it as `emotion_detected`), and `emotion`
stays `"neutral"` so lookups still resolve. Measured on a synthesised clip:
`emotion=neutral, detected=False` — the model genuinely had no opinion about
synthetic speech, which is useful to know and was previously indistinguishable
from a confident neutral.

**Audio events are affect evidence, not decoration.** The model emits
`<|Cry|>`, `<|Laughter|>`, `<|Applause|>`, `<|BGM|>` and friends alongside the
emotion tag. A crying speaker often reads `NEUTRAL` because the vocal
realisation is flat, while `Cry` is unambiguous. `emotion.infer_affect()`
reconciles the two: an event *upgrades* an unnamed or neutral reading
(`neutral + Cry → sad, 0.85`), confirms an agreeing label (`happy + Laughter →
happy, 0.55`), and **never overrides an explicit disagreement** — a
laughing-but-angry speaker is real, so `angry + Cry` stays angry and only the
disagreement is logged.

**Neutral turns are still unannotated — with one exception.** Adding
`[voice: emotion=neutral]` to every turn would train the model to read noise as
signal, so it stays silent. But if the events carry real affect (`Cry`,
`Laughter`), that is dropped nowhere else and is exactly what the neutral label
hides, so those turns get `[voice: emotion=neutral events=Cry]`. Recording
artefacts (`Speech`, `Speech_Noise`, `BGM`) never do.

**Intensity is a margin, not a probability.** The `onnx` backend maps the winning
token's CTC posterior from 0.45–0.95 onto 0–1, calibrated against measured
real-speech posteriors; below 0.45 is a marginal call. `sherpa` reports the label
only, so intensity is `None` there rather than a fabricated number.

### Tuning: "a bit more dynamic, not crazy"

The guide (`docs/guide.md`) is explicit about which lever does what, and the two
are not interchangeable:

> "Livelier readings are also higher and slower in LibriTTS-R, and the direction
> keeps that; the speaker-embedding `pitch_range` axis widens the spread at a
> constant F0 level, so it is the cleaner control of the two."

Measured here on a 200-char neutral sentence, three seeds each, octave-corrected
F0 (P10–P90 span in semitones):

| control | F0 spread | RMS | peak |
|---|---|---|---|
| *(neutral)* | 7.6 ±0.4 st | −24.6 | −5.0 |
| `pitch.pitch_range` 1.0 | 11.8 ±1.3 st | −24.8 | −3.6 |
| `pitch.pitch_range` 1.5 | 12.9 ±2.7 st | −23.7 | −2.7 |
| `pitch.pitch_range` **2.0** | **12.5 ±0.5 st** | **−26.9** | −2.3 |
| `pitch.pitch_range` 2.5 | 14.8 ±0.6 st | −26.8 | −5.2 |
| `expressive.expressive` 4.0 | 9.8 st | −23.7 | −5.3 |
| `delivery.loud` 2.0 | 9.3 ±0.4 st | **−19.0** | −2.2 |

**`pitch_range` is the dynamics lever**: at 2.0 it takes the F0 spread from
7.6 to 12.5 st (+65%) with the level flat. `expressive` and `delivery.loud` mostly
buy *loudness* — +3 and +5.6 dB respectively, with the contour nearly unchanged.
Using them for "more dynamic" is what made neutral replies sound emphatic.

Shipped defaults: `dynamic_range: 2.0`, `expressive: 0` (opt-in only),
`volume_boost: 2.0`.

### Why it used to shout at random

Two separate causes, both measured.

**`mood.valence` + `mood.arousal` stack super-additively.** Neither axis moves
the level alone, but together they do — the guide's note that the mood directions
"share one large 'emotional reading vs neutral' component":

| control (3 seeds) | RMS | peak(max) |
|---|---|---|
| *(neutral)* | −21.4 | −2.2 |
| `mood.arousal` 5.5 alone | −21.7 | −1.6 |
| `mood.arousal` 6.5 alone | −18.2 | −1.2 |
| `mood.valence` 6.5 alone | −20.9 | −2.6 |
| **both 6.5 / 5.5** | **−14.8** | **−0.4** |

The old presets put those coordinates on every happy/excited turn, so a
mis-detected emotion rendered **12–13 dB hot with the peak on the limiter**. That
is the random yell: an ordinary sentence, delivered at maximum.

The presets no longer send `mood.*` at all. `emotions.*` alone carries the affect
for 1–2 dB instead of 13.

**Emotion doses were uncapped.** Even with the mood coordinates gone, a full-dose
emotion stacked on the always-on prosody reached −0.5 dBFS (the limiter).
`_EMOTION_MAX_DOSE = 0.7` clamps whatever intensity arrives:

| turn | peak before cap | peak after |
|---|---|---|
| neutral | −1.5 | −1.5 |
| happy | **−0.5** | −2.4 |
| excited | −1.7 | −2.4 |
| angry | −1.1 | −1.8 |

The cap matters as much for *wrong* detections as right ones: SenseVoice labels a
lot of ordinary speech "happy", so a dose that stays pleasant when it is wrong
beats maximum expression when it is right. Intensity above 0.7 is clamped rather
than scaled, so `2.0` no longer means "twice as loud".

**Want the old behaviour back?** Set `dynamic_range`, `expressive` and
`volume_boost` as you like, and pass the mood pad explicitly via `controls` — e.g.
`{"mood.valence": 6.5, "mood.arousal": 5.5}` — but expect it to be loud.

### Why the volume dipped between sentences, and what fixes it

Read-aloud does not speak a reply as one utterance. The host cuts it into
sentences and calls the provider once per sentence, and above one engine take the
plugin splits it again. So a reply is a **series of independent engine requests**,
and the engine treats each as a standalone utterance. Two consequences are
audible exactly where the complaint points:

| Engine behaviour (measured) | What it sounds like |
|---|---|
| Pads the front of every take: 224–280 ms of silence | A gap before every sentence |
| Chooses its own level per take: **6.1 dB** spread, from a 55-char sentence to a one-word "Alright." | Volume steps up and down mid-reply |

Replies usually **end on a short sentence**, which is a different take shape
entirely — measured, a short closer landed 3.5 dB below the body of the reply.
That is the dip heard near the end.

`seam_smoothing` (default **on**) fixes both before playback:

- **`_trim_edges`** cuts the padded silence to a short natural margin
  (`seam_lead_ms` 40, `seam_tail_ms` 20). The margin is deliberate: splicing at
  the first non-zero sample clips the onset, so a little silence is kept.
- **`_match_levels`** brings every part to the reply's **median** RMS. Median, not
  maximum: matching everything up to the loudest part would push the whole reply
  louder on the strength of one outlier — usually that short final sentence — and
  risk the limiter. Corrections are capped at ±8 dB, because a part 15 dB down is
  a failed take or a deliberate whisper and flattening it erases intended
  dynamics.
- The **streaming** path has its own version (`_trim_raw_pcm`) because PortAudio
  consumes bare PCM with nothing downstream to clean it. Its reference is a
  **running median** over the reply's sentences — the whole reply is not visible
  while it streams, so anchoring on sentence one would be arbitrary and a short
  first sentence would mis-set the target for all the rest.

Measured on six sentences ending in a one-word closer, streaming path:

| | Before | After |
|---|---|---|
| Level spread across sentences | 5.1 dB | **1.1 dB** |
| Leading silence per sentence | 241 ms | **40 ms** |
| Silence at each seam | 135 ms | **24 ms** |
| Short closer vs the rest | **−3.5 dB** | **+1.1 dB** |

Settings: `seam_smoothing`, `level_match`, `seam_lead_ms`, `seam_tail_ms`,
`fade_out_ms`. Turning `seam_smoothing` off restores raw concatenation.

**On `fade_out_ms`** (engine field, default 40): it is real and it does change the
audio, but it only shapes the final ~20–50 ms — measured, 40 ms costs 15.6 dB at
the last 20 ms against 9.6 dB for 0 ms. It declicks the tail; it is *not* the
source of a dip you can hear over the last word. Left at the engine default
(`fade_out_ms: null`). Raising it makes the ending noticeably clipped; a large
value (200+) is what actually fades a line out.

### Why it loaded "at random times"

Two independent causes. The visible one was configuration; the invisible one was a
lifecycle bug that left engines resident forever.

**`voice.auto_tts_mode` defaults to `"all"`.** With `voice.auto_tts: true` and no
`auto_tts_mode` set, the gateway auto-speaks *every* reply — including typed ones.
`gateway/run_voice.py` is the gate:

```python
if not (voice_mode == "all" or (voice_mode == "voice_only" and is_voice_input)
        or (voice_mode is None and adapter_auto_tts
            and (adapter_auto_tts_mode == "all" or is_voice_input))):
    return False
```

So a text-only chat still synthesised speech for the log, which loads the engine.
Set `voice.auto_tts_mode: voice_only` if you only want spoken replies to spoken
input. Note this is separate from the desktop's Read-aloud toggle
(`hermes.desktop.autoSpeakReplies` in localStorage) — that one holds a TTS lease
and is meant to speak typed replies.

**An engine with no lease never got an unload timer.** `release()` returned early
when `_held` was already False, and `ensure_up()` left the state at `"idle"` even
after a successful start. Between them, an engine brought up by a synthesis
restart (or adopted over the socket) could sit at `idle` with 3.3 GB of VRAM and
no timer — the "it loaded and stayed loaded" shape. Three fixes:

- `ensure_up()` records `warm` on success, including the already-serving path.
- `release()` arms the idle window for a resident engine even when no lease was
  held, since that call is the only notification it gets.
- `arm_if_orphaned()` runs on the heartbeat and arms the timer whenever an engine
  is resident with no lease and no timer. The invariant: a resident engine with no
  holder is always on a timer.

Every spawn now also logs the initiating stack, so the next unexplained start
names its call site instead of leaving it to guesswork.

### When the engine is allowed to load

The engine loads for exactly three reasons: read-aloud is on, conversation mode
is on, or voice mode is active by any other route. Those are the only paths that
hold a TTS lease, and the lease is what starts it. Nothing else may.

When `tts.provider` is **not** `zonos3`, the host's `/api/audio/tts-lease` warm-up
only reaches the configured provider, so the composer toggle never used to lease
this engine. With `warm_on_read_aloud` (default on) the plugin reads the same
machine-level switch (`hermes.desktop.autoSpeakReplies`; when the key has never
been stored it falls back to `voice.auto_tts`, which is what the desktop shows)
and drives its own read-aloud lease: selected warms and holds it; deselected
drops that source and unloads the engine immediately (the idle window is
cancelled, not waited out). The lease is tracked as a separate source alongside
the host's own lease hooks, so a host release never drops the read-aloud hold
and switching the toggle off never kills a running host conversation, a peer
host's lease, or a host's lagging keep-warm copy of this same toggle. Because
every host runs that watch, a small exclusive `_spawn.lock` in the cache
directory elects one spawner when several hosts notice the switch at once.

Two rules keep it that way, both learned from real faults:

**A read path never spawns the engine.** Asking *what the voice is called* is not
asking for speech. `resolve_voice()` therefore takes `spawn=`: synthesis passes
True (it is about to need the engine, so paying ~2 s up front beats dead air),
while `default_voice()` and the catalogue reads pass False and degrade to `None`
when the engine is down. Before this split, `default_voice()` resolved the name
against the server catalogue and called `ensure_up()` on an empty cache — so a
repainting picker cost a ~2 s start and ~3.3 GB of VRAM. `voices()` also carries a
3 s negative cache so a failed probe is not repaid on every repaint.

**Only the owner may stop the engine.** The gateway, dashboard and relay each run
a supervisor on port 1919 and adopt a server they did not spawn. When the engine
is spawned its pid is recorded in `_engine_owner.json`, and a peer that unloads
its own lease leaves the engine alone — otherwise one host dropping its lease
would kill the engine a peer was mid-sentence on, which presents as "TTS reloads
constantly". A record naming a *dead* pid is treated as no record, because the
engine outliving its spawner is normal and must stay unloadable.

### The unload button and the status chip

The chip reads a snapshot several processes publish, so it is treated as a **hint**
and reconciled against the OS before display:

- `_query_engine_pids()` asks `tasklist` for the server image and returns the real
  pids. `_engine_running()` answers "is anything resident" without trusting a
  writer, and `_is_engine_process(pid)` checks the image name, not mere liveness.
- `GET /status` overwrites a snapshot's `tts`/`pid` with that truth, so the chip
  cannot show a stale "loaded" or a stale "unloaded".

Three bugs made the button look broken:

**The published pid was the spawner's, not the engine's.** `_record_owner()` wrote
only `owner_pid` (who may stop the engine), and `snapshot()` fell back to it for the
published `pid`. Every peer that adopted the engine therefore advertised the
**gateway's** pid as the resident engine — and since the gateway is always alive,
that snapshot outranked all others in the reader's evidence ranking forever. The
record now carries `engine_pid` too, and `_engine_pid()` verifies it with a real
liveness check.

**Any host could swallow the request.** Every process hosting the plugin runs the
heartbeat, and `_take_unload_request()` let any of them claim the file by rename —
including hosts that adopted the engine and cannot stop it. Such a host deleted the
request and did nothing. A claimer now checks `_can_stop_engine()` first and
**puts the request back** for a host that can honour it.

**A dead owner made the engine un-unloadable.** The engine deliberately outlives its
spawner, so after a gateway restart the ownership record names a pid that no longer
exists. Refusing to stop in that case left the engine permanently stuck. A dead
owner now counts as "may stop"; a live peer is still respected.

Verified end to end: engine pid ≠ host pid in the record; `/status` reports loaded
with the engine pid; a live non-engine pid is not treated as resident; a peer
leaves the request in place while the owner honours it; a dead owner can still
unload; and an idle unload really frees the process. See `tests_regress.py`.

### Reading the status chip

Several processes publish `_engine_state.<pid>.json` and they disagree by design:
a host with nothing loaded reports `{"tts": "idle", "pid": 0}` forever. The reader
ranks evidence rather than recency — a live engine pid beats a claimed `warm`,
which beats nothing — and ignores snapshots from exited writers. Picking the
newest instead made the chip flap `warm → idle → unloaded` while the engine never
moved.

### STT residency: separate from TTS on purpose

The recogniser and the voice engine are different resources, so they unload
independently:

| | SenseVoice (STT) | ZONOS3 (TTS) |
|---|---|---|
| Where | CPU (`CPUExecutionProvider`) | GPU (CUDA) |
| Residency cost | **~323 MB RAM, 0 VRAM** | ~3.3 GB VRAM |
| Rebuild cost | ~1.5 s | ~2 s |
| Chip action | *Unload STT (free RAM)* | *Unload model now* |

`stt_preload: true` (default) builds the recogniser once at registration, off the
request path. `stt_unload_after_seconds` decides what happens when the last
recording surface releases its lease:

- **-1 — always loaded.** `release()` drops the lease and does nothing else; the
  recogniser stays resident until the chip unloads it. This is the setting for
  "always loaded, with a manual unload" — the chip becomes the *only* unload
  trigger. Note desktop dictation acquires on mic-open and releases on mic-close,
  so any positive window arms a timer after **every** utterance; `-1` is what
  stops that entirely.
- **600** — stay resident for ten minutes, then free the RAM. Cheap in RAM
  (323 MB) next to a rebuild, but the timer re-arms on every mic close.
- **0** — unload the instant the mic closes. Correct only if RAM is the binding
  constraint and you accept the rebuild.
- a timer armed by `release()` is **cancelled by the next `warm()`**. Without that
  a lease taken inside the idle window would be torn down mid-recording.

The chip's *Unload STT* button frees it immediately in every mode, including `-1`,
and is refused while a recording surface holds the recogniser (dropping it then
would force a rebuild inside the user's next utterance). It never touches the voice
engine, and the voice-engine unload never touches the recogniser.

### Adopted engines must be collectable

The engine deliberately outlives the process that spawned it, so after a gateway or
relay restart the running engine has **no owner**. That used to mean no surface
would ever collect it: `arm_if_orphaned()` only armed for a state of
`warm`/`starting`, and an adopted engine has no child handle, so its state could
read `idle` while it held 3.3 GB of VRAM. Measured live: engine up for 30+ minutes
with no lease, no timer, and four live processes each deciding it had nothing to
stop.

Fixed by making adoption a first-class case:

- `_engine_adopted()` — a live engine this object did not spawn (no socket probe, so
  it is safe under the supervisor lock).
- `can_collect_orphan()` — arming is allowed only when the recorded owner is **dead**.
  A live foreign owner keeps its engine; that is the shared-engine race guard.
- `_claim_ownership()` — whoever arms first rewrites the owner record, so exactly one
  process is responsible for a given engine.

`_engine_owner_pid()` also stopped calling `is_up()` (a blocking socket probe between
reading record and returning it), which had made it unusable from the heartbeat
path that holds `lock`.

Verified end-to-end: spawn the engine from a throwaway child, kill that child, and
the orphan is adopted, armed, and stopped inside the idle window — VRAM returned.

### Stale state files outranked fresh ones

`_read_state()` filtered writers whose process had died, but a **still-running**
writer that had not republished in hours kept a frozen `tts: warm` + dead engine pid
in its file — which won the evidence tier and made the chip report a phantom
resident engine. It now also ignores entries older than `_STATE_MAX_AGE_SECONDS`
(90 s), the same window `_staleness` applies to the winner. The directory also
accumulates one file per process that ever loaded the plugin; prune exited ones.

**Not a quality knob:** raising the sample rate is not offered, because the engine's
decoder emits 44.1 kHz and only 44.1 kHz (`/v2/generate` has no rate field; every
candidate name is a 422 on the closed schema). Resampling that to 96 kHz would be a
larger file carrying the same information — the usable band stays at ~22 kHz.
Where a higher rate genuinely matters is STT **input**, and that already accepts
any rate: 44.1k/48k/8k, stereo and 24-bit all decode to the model's fixed 16 kHz.

### Latency: keep it loaded, skip ffmpeg for WAV

Three measured answers, on this host.

**Keep SenseVoice resident — it is not a VRAM question.** The ONNX session is
CPU-only: `onnxruntime` 1.31.0 here offers only `CPUExecutionProvider` and
`AzureExecutionProvider`; a GPU run needs `onnxruntime-gpu` plus the cuDNN/CUDA
runtime DLLs. Keeping it loaded costs **~323 MB of RAM and 0 VRAM**, and saves
**~2.2 s on the first utterance** and ~0.3 s on each later one. It competes with
nothing on the GPU, so there is no reason to unload it: `stt_preload: true`
(default) builds it once, off the request path, at registration.

The cold cost splits in a way that explains the intermittent failures:
**plugin discovery is ~2.9 s and the model is only ~1.5 s.** Discovery is the
larger half and it is host code — `_ensure_plugins_discovered()` is called by the
STT dispatch on first use. The plugin now calls that same public function once at
registration, so the dispatch path finds it already done. No host change, and a
failure is logged and ignored (discovery then merely happens later, as before).

**ffmpeg is no longer needed for WAV.** `load_audio` tries, in order: a native
16 kHz mono PCM WAV via `wave` (~0.3 ms); any other WAV via `soundfile` with a
NumPy resample (**2.4–9.2 ms** measured, against 55–75 ms for an ffmpeg
subprocess); then ffmpeg for compressed containers only. On accuracy a linear
resample is not band-limited and *would* alias music, but for 16 kHz speech
recognition it was **word-identical to ffmpeg on every line tested** — the only
differences were commas and question marks. Compressed sources
(mp3/ogg/flac/m4a/webm/3gp) still go through ffmpeg, and
`ZONOS3_STT_RESAMPLE=ffmpeg` forces the old path for every format.

So ffmpeg remains **required** for compressed audio and for voice-clip prep, but
a relay or mic WAV — the common case — no longer shells out at all.

### Audio ducking (Windows)

Raising the file's loudness stops helping once it is already louder than the
reference material on the machine — measured here, the user's own voice library sits
at −22 LUFS while the normalised output is −16. What actually helps is not
*competing* with the rest of the system.

`ducking.py` lowers every other app's volume to `ducking_factor` while Hermes is
playing audio, and restores it afterwards, using WASAPI per-session volume through
`pycaw`.

**The trigger is session state, not a Python hook.** The first version hooked
`tools.voice_mode.mark_audio_output_active`, which looked like the right seam —
every Python playback path brackets it. It never fired: the desktop app plays TTS
in its **Electron renderer** (`new Audio(...)` and a WebSocket `AudioContext`), so
those Python helpers never run. The symptom was `duck_count: 0` through many
utterances while everything "looked" wired.

The reliable signal is WASAPI's own `State`: `Active` (1) while a process produces
audio, `Inactive` (0) when it stops. A poller (200 ms idle / 120 ms active) watches
Hermes' session and opens/restores the duck around those transitions, which works
for every playback path — renderer, CLI speaker, streamed PCM — with no host
patching. Verified: `ffplay` 100% → 20% → back to exactly 100%, with the speaking
process never attenuated.

Why not Windows' built-in ducking? Sound ▸ Communications ducks on *call* activity
and only to a fixed level; on this host `UserDuckingPreference` was `0x3` ("do
nothing"), i.e. disabled. Per-session control is both more precise and reversible.

Safety rules, because this is a global side effect on other applications:

- each ducked session records its **exact** prior volume and is restored to that,
  never to an assumed 100%;
- **Hermes itself and the watched process are never ducked** — the watch list and
  the skip list are separate, because watching one app must not make another
  duckable;
- a short hold-off (1.2 s) after speech stops prevents flapping between the
  sentences of one reply;
- a 300 s watchdog restores everything even if the stop transition is never
  observed (crashed renderer, killed player);
- it fails open — no `pycaw`/COM means speech plays at normal level and nothing
  else changes.

Settings: `ducking_enabled` (`true`), `ducking_factor` (`0.20` ≈ −14 dB),
`ducking_watch` (`hermes.exe`, comma-separated), `ducking_hold_off_seconds` (`1.2`).
`pycaw`/`comtypes` are **not** declared in `pip_dependencies` — they are optional
and Windows-only; install with `pip install pycaw comtypes` if ducking is wanted.

**Measured on this host** (2026-11-17), with `pycaw 20260927` + `comtypes 1.5.0`
installed into the gateway's own interpreter
(`$HERMES_HOME/tools/python-*/python.exe`, not `python` on PATH — installing
elsewhere leaves the gateway unable to import it and ducking silently reports
`unavailable`): an `ffplay` session at **100%** went to **20%** during `duck()`
and back to exactly **100%** on `restore()`, with 2 sessions ducked/restored.

Install into the interpreter the gateway actually runs — a plain
`pip install pycaw` often targets a different Python. Verify with:

```
<gateway python> -c "from pycaw.pycaw import AudioUtilities; print(len(AudioUtilities.GetAllSessions()))"
```

The gateway must **restart** afterwards; `register()` constructs the ducker once,
so a fresh install is invisible to an already-running process.

### Audio level: the engine's own output, with steering-based lift

The provider writes the engine's WAV **byte-for-byte** — verified: a synthesis and
a direct `POST /v2/generate` for the same request produced identical bytes
(329,324 = 329,324). No gain stage, no re-encode, no ffmpeg.

There was briefly an EBU R128 normalisation step here. It worked (7.9 dB spread
between voices reduced to 0.1 dB, measured 0.04 dB against ffmpeg's `ebur128`),
but it was **removed** on request: the voice was not actually quiet relative to
anything else on the machine — measured, the user's own voice library sits at
−22 LUFS and Windows system sounds at −22.7, so the raw engine output was already
in the normal range. The perceived problem was competition with other audio, which
ducking solves directly and without touching the signal. `loudness.py` was deleted
rather than left dormant.

Amplification now comes from the engine's **own** steering instead, which keeps
the signal path untouched:

| Setting | Direction | Measured effect |
|---|---|---|
| `volume_boost` | `delivery.loud` | ×4 → **+4.7 dB peak / +6.8 dB RMS** (×1 and ×2 do little) |
| `dynamic_range` | `pitch.pitch_range` | +2 → F0 spread **3.17 → 5.93 st** |
| `expressive` | `expressive.expressive` | +16 → F0 spread 3.17 → 4.25 st |

`mood.loudness` is **not** a gain — measured −2.2 dB peak / +0.6 dB RMS. It changes
character, not level.

With the defaults (`dynamic_range 1.5`, `expressive 4`, `volume_boost 2`) a real
A/B on one sentence measured **+10.4 dB peak, +13.8 dB RMS, +57% F0 spread**.

`pitch.pitch_range` re-projects the speaker embedding, so the server refuses it
with a 400 unless `speaker_mode=embedding`. The plugin sets that mode
automatically for bundled voices; a reference-clip voice skips the range control
(its codes cannot be re-projected) while keeping expressive/loud.

Still useful if you ever want it back: the engine attenuates by
`headroom_db: 3` on every request, so `request_options: {"headroom_db": 0}`
recovers that 3 dB for free with no post-processing.

### Spoken text: symbols are never spelled out

Both the engine's normalizer (`text_normalization`, on by default) and the model
itself speak punctuation by name: `2*8` becomes "two asterisk eight",
`snake_case` "snake underscore case", `a | b` "a vertical bar b". Assistant
replies carry those characters as markdown and code residue, so a prosaic answer
used to spell them out. `_strip_symbol_names()` runs on every request before it
reaches the engine and replaces the noise characters with a space (a space, not
nothing, so `snake_case` reads as two words).

**"/" is kept** — it is the one symbol whose name belongs in speech, because a
path or a slash command should read "slash". Signs that mean something next to a
number stay too (`$5.32`, `50%`, `3 + 4` keep their spoken form); a standalone
`+`/`=`/`%` is noise and is dropped. Whole URLs are removed rather than read as
"h t t p s colon slash slash … question mark". Text that is nothing but symbols
is passed through unchanged so the request never becomes empty.

### Long text: chunked, because the engine truncates and then crashes

The engine caps generation at `max_tokens` frames — 2000 on this release at 15 fps,
so **~133 s per request** — and it does **not** report hitting the cap. Measured on
this host:

| Words | Result |
|---|---|
| 116–464 | under the cap, spoken in full |
| 522–638 | **132.7 s returned** — silently truncated at the cap |
| 754+ | **connection reset, engine process died** |

So `synthesize()` splits text at sentence boundaries (then `,;:`, then whitespace)
against a character budget derived from the live `max_tokens`, speaks each piece,
and splices the PCM into one WAV with rewritten sizes. Nothing is dropped and the
header stays honest. Before this, a long reply was either cut short or killed the
engine mid-session.

### Steer then hold: the bundle lacks it, so the plugin approximates it

Zyphra's guide documents `steer_release` (`{onset_seconds, ramp_seconds, hold,
exempt}`): request-level hidden `controls` run at full dose for `onset_seconds`,
ramp linearly to `hold × dose`, then stay. A constant push integrates over a long
line — the model copies the style of speech it already produced — so stacked
liveliness + valence + arousal climb towards shouting. Their measurement: a stacked
voice design held constant climbed in **19 of 24 takes** (+7.2 st, +7.0 dB), while
hold 0.35 gave +0.6 st / +5.2 dB with neutral's climb count.

**This bundle predates the block:** `GET /v2/capabilities` and `/v2/controls` both
report `steer_release: null`, and `steer_hold < 1` without it is a hard 400. So the
engine cannot ramp the push for us.

`steer_scale()` therefore applies the same curve **client-side, per request**: it
estimates the utterance's duration (~14 chars/second, measured), and once past
onset + ramp it scales every prosody control down to `steer_hold`. A short reply
finishes before the onset and is untouched; a long one stops accumulating pitch and
loudness. When a future bundle carries `steer_release`, the plugin sends the real
fields instead and the estimate stops mattering.

Two further doc features are **unavailable on this build**, both capability-gated:
reading-position span steering and `control_spans` emphasis need `laci_languages`
(reported as `[]`), and `short_text` (the 1–2-word filler trick) needs
`pause_tokens` (reported as `null`). Both were checked, not assumed.

### Streaming: native rate, no resampling

The plugin opts into Hermes' raw-PCM path (`streams_pcm`, setting
`streaming: true`), so a streamed reply starts speaking on the first sentence
instead of after the whole text is synthesised.

Two things the engine does that the streaming path must handle, both verified
against the live server:

- **It streams float32, not int16.** The chunked response carries
  `X-Audio-Format: float32` with `Content-Type: audio/pcm`. Handing those bytes
  to a consumer expecting int16 produces loud white noise, not silence. The
  client unpacks float32, clamps to [−1, 1], and emits int16 little-endian.
- **It runs at 44100 Hz, not Hermes' 24000 default.** The rate is read from
  `X-Audio-Sample-Rate` before the first chunk is yielded, so the consumer opens
  its device at the engine's real rate. No resampling happens anywhere; the
  buffered WAV path also carries 44100 Hz in its header.

Neither format nor rate is guessed: a stream without `X-Audio-Sample-Rate` raises
rather than playing at a default.

### The real ffmpeg steps (host-side, not the plugin)

For the record, since "one less ffmpeg step" is a reasonable goal:

| Step | Where | Needed? |
|---|---|---|
| WAV → Opus for the voice bubble | host (`tts_tool_delivery.py`), because `voice_compatible = True` | yes, for `.ogg` |
| Chunk concat (multi-chunk only) | host, and only when text splits | only on long text |
| Voice-clip prep (clone only) | plugin, `ffmpeg -i clip -ar 16000` | only when cloning |
| Loudness normalisation | plugin | **removed** |

The plugin adds **no** ffmpeg step to a normal single-chunk utterance. Setting
`voice_compatible = False` in the provider would skip the Opus encode and hand
back a plain WAV attachment instead of a voice bubble — one fewer ffmpeg call, at
the cost of the bubble presentation in chat clients.

Because Hermes synthesises streamed replies sentence by sentence, a whole-file
normaliser flattens exactly the prosody the emotion steering creates — a whispered
aside gets boosted to a shout. That is a second, independent reason the gain step
was the wrong tool here: ducking lowers the competition instead of flattening the
voice.

`SENSEVOICE_ONNX_DIR` in the environment is an alternative to the setting.

### What is measured, and what is not

- Emotion **labels** are reliable on real speech: 6/6 clips labelled, three
  distinct emotions across speakers.
- Emotion **labels on synthetic TTS** are much weaker (1/3 matched the steering
  used to generate the clip). SenseVoice was trained on human speech; do not
  judge detection quality with TTS fixtures.
- **Intensity** is a heuristic ordering. Treat it as a dial, not a measurement.
- The reply-steer directions were confirmed to change the rendered audio
  (duration, zero-crossing rate and RMS all shift between `serene`, `content`
  and `happy`), but "sounds sympathetic" is a taste judgement, not a metric.

## Verification

`verify_zonos3.py` (in the session scratch dir) drives the real host lifecycle
module and the real `text_to_speech_tool`. Current result: **24/24 checks pass**,
including:

- acquire ×2 → release ×1 leaves one held lease (no counter leak)
- real synthesis: honest RIFF sizes, audible samples, `state = warm`
- idle stop: timer armed → process gone → `unloaded`, VRAM 23595 → 21493 MiB
- recovery: synthesis after an unload restarts the server and works
- emotion: controls reach the request and measurably change the audio
- dispatch: `text_to_speech_tool` reports `provider: zonos3` and delivers a
  playable voice bubble (the host converts the WAV to Opus because
  `voice_compatible` is True)

## Voice cloning

ZONOS3 clones voices from a short clip. Whether it works here depends on the
checkpoint, and this one is a specific case worth stating plainly.

**The release backbone is raw-reference-conditioned.**
`GET /v2/capabilities` reports `speaker_conditioning_type: "raw_reference_prefix"`
and `speaker_mode_default: "reference"`. Consequences, all verified against the
live server:

| Attempt | Result |
|---|---|
| `speaker_audio_base64` + `speaker_mode: reference` | works **only with** `zac-encoder.gguf` + `ssl-teacher.gguf` |
| `speaker_embedding_base64` (a `.npy` file) | **400** — "This checkpoint conditions on raw reference audio and does not accept speaker embedding files" |
| a cached speaker id from `POST /v2/speakers` | **400** — the cached entry is an embedding, which this checkpoint rejects |

So the 27 bundled voices work through the server's own path, and the
`.embedding.npy` sidecars shipped beside them are **not** accepted by this
checkpoint — only the server's internal speaker handling uses them.

**Real cloning = add two GGUFs (+5.6 GB).**

```bash
hf download Zyphra/ZONOS3-Mini gguf/zac-encoder.gguf gguf/ssl-teacher.gguf \
   --local-dir "$HERMES_HOME/models/zonos3-mini"
```

The plugin detects them at spawn and passes `--zac-encoder` / `--ssl-teacher`
automatically (`cloning_supported` reports the state). Once present:

```python
prov.synthesize("Hello in my own voice.", out, voice="C:/path/to/clip.wav")
# or per request: {"speaker_audio_base64": <b64 wav>, "speaker_mode": "reference"}
```

Reference audio must be **WAV** (mixed to mono, resampled to 44.1 kHz, first 60 s
used), and the encoder is a ~3.4 GiB allocation that `--reference-idle-unload 60`
releases a minute after the last clone. Encoding is slow on CPU — the docs quote
~1,740 CPU-seconds for a 10-second clip — so clone once, then reuse the resulting
codes rather than re-encoding per request.

Without the companions the server still runs and answers with bundled voices; it
simply refuses reference-mode cloning with a clear 400 rather than failing
obscurely.

## Known behaviour

- **Startup is ~2 s** because the backbone loads before the listener binds. That
  is why the first lease warms synchronously: the model is genuinely ready when
  `warm()` returns.
- **`/v1/audio/speech` `speed` is not supported** by the engine (422). Rate is
  exposed as the `delivery.tempo` steering direction, which this plugin maps when
  a `speed` multiplier is requested and a steering bundle is loaded.
- The **reference encoder is a separate 3.4 GiB allocation**; `--reference-idle-unload 60`
  lets it decay a minute after use.
- **Silent-audio guard**: a WAV with no audible samples is a *successful* response
  with a valid header, so it is detected from the samples and retried with a fresh
  seed. The native engine measured 0/12 silent, but this catches the failure users
  report as "read-aloud does nothing".
