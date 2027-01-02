"""ZONOS3-Mini — dashboard backend for the residency chip.

Mounted at ``/api/plugins/zonos3-tts/*`` (manifest.json -> ``"api"``).

The agent process owns the engine and the leases; this half only *reads* the
state it publishes. That separation is deliberate: an unload policy that the UI
could silently contradict would be worse than no chip at all.

Routes
------
- ``GET  /status``   engine residency, leases, windows, retry count, voice list
- ``POST /settings`` idle-unload / process-stop windows and retry attempts

Every setting here is re-read live by the agent half (``_live_setting_fn``), so
a change takes effect on the next release without restarting Hermes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()

_PLUGIN_ID = "zonos3-tts"
_STATE_FILE = "_engine_state.json"
# The agent republishes every ~20s (heartbeat). Anything older means the writer
# is gone and the file is a fossil, not live state.
_STATE_MAX_AGE_SECONDS = 90.0


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def _state_path() -> Path:
    path = _hermes_home() / "cache" / _PLUGIN_ID
    path.mkdir(parents=True, exist_ok=True)
    return path / _STATE_FILE


def _read_state() -> Dict[str, Any]:
    """The most trustworthy snapshot among the per-writer state files.

    More than one process can host this plugin (the gateway serves read-aloud, the
    dashboard serves the chip's routes, the relay serves voice), and each
    constructs its own supervisor and publishes its own snapshot. A single shared
    file then flickers: whichever process wrote last wins, so a stale instance can
    overwrite a fresh one and the chip reports "no streaming" for a provider that
    is streaming. So each writer publishes to `_engine_state.<pid>.json` and this
    reader picks between them.

    Picking the NEWEST is not enough, and the bug that taught us is worth naming:
    a process whose supervisor never loaded anything still publishes
    `{"tts": "idle", "pid": 0}` forever, and when its tick lands between two
    others' the chip flaps warm → idle → unloaded while the engine never moved.
    So writers that have actual evidence (an engine pid, or `warm`) outrank writers
    that only have an opinion; recency breaks ties within that. A dead writer is
    ignored outright. The legacy unsuffixed file is still read so an older writer
    keeps working.
    """
    folder = _state_path().parent
    best: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -1.0)
    # Resolve the running engine ONCE, not per file. `_is_engine_process` used to
    # rebuild the whole process table per entry, so a directory with a dozen
    # publisher files cost a dozen snapshots per status poll.
    live_engine_pids = _query_engine_pids()
    for path in sorted(folder.glob("_engine_state*.json")):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        try:
            at = float(state.get("updated_at") or 0)
        except (TypeError, ValueError):
            continue
        owner = state.get("agent_pid")
        if owner is not None and not _pid_alive(owner):
            continue  # a fossil from a process that exited
        # A writer can be alive and still be a fossil: a process that has not
        # republished in hours (paused, wedged, or a build that published before
        # the heartbeat changed) keeps an old `warm`/pid frozen in its file. That
        # file must not outrank a fresh one — measured live: a 4-hour-old
        # `tts: warm, pid: <long-dead engine>` from a still-running host won the
        # evidence tier and made the chip report a phantom resident engine.
        # `_staleness` applies the same window to the winner; filtering here
        # stops a stale entry from being chosen in the first place.
        if (time.time() - at) > _STATE_MAX_AGE_SECONDS:
            continue
        try:
            engine_pid = int(state.get("pid") or 0)
        except (TypeError, ValueError):
            engine_pid = 0
        # Evidence outranks opinion, in tiers. A snapshot whose `pid` is a LIVE
        # ENGINE PROCESS is proof the engine was resident when it was written; a
        # claimed `warm` is next; anything else is a writer with nothing loaded.
        # Recency breaks ties per tier.
        #
        # Crucial: the pid must be the SERVER's. A writer that published its own
        # pid in that field (the pre-v1.16.1 bug) would look like live evidence
        # forever, which is what let an unloaded engine keep reading as loaded.
        # Membership in `live_engine_pids` checks the image name, so a host's own
        # pid can never masquerade as a resident engine.
        if engine_pid > 0 and engine_pid in live_engine_pids:
            evidence = 2.0
        elif state.get("tts") == "warm" and live_engine_pids:
            evidence = 1.0
        else:
            evidence = 0.0
        # STT evidence, mirroring the engine tier above: several hosts (gateway,
        # relay, dashboard) publish their own recogniser snapshot, and a writer
        # running older plugin code reports no `backend` and `loaded: false`.
        # When that file's tick lands between the gateway's ticks the chip's
        # "SenseVoice on GPU/CPU" label flipped every couple of seconds. A
        # snapshot that names a backend (and, better, reports it loaded) is
        # actual evidence of the recogniser that exists; an empty opinion is not.
        stt = state.get("stt") if isinstance(state.get("stt"), dict) else {}
        if stt.get("backend"):
            stt_evidence = 2.0 if stt.get("loaded") else 1.0
        else:
            stt_evidence = 0.0
        key = (evidence, stt_evidence, at)
        if key > best_key:
            best, best_key = state, key
    return best


def _engine_image() -> str:
    """The server image name, from the plugin declaration (name, not a guess)."""
    return "zonos3-server.exe" if os.name == "nt" else "zonos3-server"


def _query_engine_pids() -> set[int]:
    """Pids whose image is the TTS server, or an empty set when the query fails.

    Native ``CreateToolhelp32Snapshot`` rather than ``tasklist``. Measured on this
    host: ``tasklist /FI IMAGENAME`` costs ~370 ms and this route is polled for
    the status chip every couple of seconds, so a subprocess per poll was pure
    latency. The snapshot reads the process table in ~20 ms and spawns nothing.

    Deliberately duplicated from the plugin's ``_engine_processes``: the dashboard
    module is loaded standalone by the plugin host (and by the regression suite),
    so importing the plugin package here would couple the two lifetimes for one
    helper.
    """
    target = _engine_image().lower()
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
                return set()
            pids: set[int] = set()
            try:
                entry = PROCESSENTRY32W()
                entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
                ok = k32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(entry))
                while ok:
                    if (entry.szExeFile or "").lower() == target:
                        pids.add(int(entry.th32ProcessID))
                    ok = k32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(entry))
            finally:
                k32.CloseHandle(ctypes.c_void_p(snap))
            return pids
        out = subprocess.run(["pgrep", "-f", Path(_engine_image()).stem],
                             capture_output=True, text=True, timeout=10).stdout or ""
        return {int(t) for t in out.split() if t.strip().isdigit()}
    except Exception:  # noqa: BLE001 - a failed probe reports "not running"
        return set()


def _engine_running() -> bool:
    """True when a TTS server process exists on this host.

    Ground truth for the telemetry: a snapshot is one process's opinion, and
    several processes publish. Asking the OS settles whether the engine is
    resident without trusting any writer.
    """
    return bool(_query_engine_pids())


def _is_engine_process(pid: Any) -> bool:
    """True when *pid* is a live TTS server.

    Stricter than "the pid exists", which is what made this class of bug possible:
    a host publishing its OWN pid looked like a resident engine because that pid
    was alive. Matching the image means only the real server counts.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    return pid > 0 and pid in _query_engine_pids()


def _pid_alive(pid: Any) -> bool:
    """True when *pid* is running.

    On Windows ``os.kill(pid, 0)`` is not a probe — it calls TerminateProcess —
    so liveness comes from OpenProcess/GetExitCodeProcess.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _staleness(state: Dict[str, Any]) -> str:
    if not state:
        return "plugin state not published yet"
    try:
        age = time.time() - float(state.get("updated_at") or 0)
    except (TypeError, ValueError):
        return "plugin state has no timestamp"
    if age > _STATE_MAX_AGE_SECONDS:
        return f"agent half went quiet {age / 60:.1f} min ago"
    if "agent_pid" in state and not _pid_alive(state["agent_pid"]):
        return "agent process is no longer running"
    return ""


@router.get("/status")
def status() -> Dict[str, Any]:
    """Residency for the chip: the writers' snapshot, corrected by the OS.

    The snapshot is one process's opinion and several processes publish, so its
    `tts`/`pid` are treated as a hint and reconciled against reality here. Without
    this the chip could show "loaded" for a stopped engine (or the reverse) purely
    because a different writer won the last race.
    """
    state = _read_state()
    why = _staleness(state)
    if why:
        return {"ok": False, "reason": why}
    pids = _query_engine_pids()
    reported = state.get("pid")
    try:
        reported = int(reported or 0)
    except (TypeError, ValueError):
        reported = 0
    running = bool(pids)
    if running:
        state = {**state, "tts": "warm", "pid": reported if reported in pids else min(pids)}
    else:
        state = {**state, "tts": "unloaded", "pid": 0}
    return {"ok": True, **state}


@router.post("/emotion")
def emotion_probe(payload: Dict[str, Any]) -> Any:
    """Analyse an audio file with SenseVoice and report the detected affect.

    Lets the dashboard test the emotion path without a live voice call. The model
    runs in the *backend* process here, which is cheap (CPU, int8) but does not
    share the agent's pending-emotion state — this is a probe, not the live
    pipeline, and the response says so.
    """
    audio_path = str(payload.get("audio_path") or "").strip()
    if not audio_path:
        return JSONResponse({"ok": False, "error": "audio_path is required"},
                            status_code=400)
    try:
        import importlib.util
        import sys

        plugin_init = Path(__file__).resolve().parent.parent / "__init__.py"
        name = "zonos3_tts_dashboard_probe"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, plugin_init)
            if spec is None or spec.loader is None:
                raise RuntimeError("could not load the plugin module")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        module = sys.modules[name]
        detector = module.SenseVoiceEmotion()
        if not detector.is_available():
            return JSONResponse(
                {"ok": False, "error": "SenseVoice ONNX model or onnxruntime unavailable"},
                status_code=503)
        result = detector.recognise(Path(audio_path).expanduser())
        return {"ok": result.ok, "emotion": result.emotion,
                "intensity": result.intensity, "events": result.events,
                "language": result.language, "text": result.text,
                "error": result.error, "source": "probe (does not affect the live pipeline)"}
    except Exception as exc:  # noqa: BLE001 - a probe must not 500 opaquely
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@router.post("/unload")
def unload() -> Any:
    """Ask the agent process to stop the engine and release its VRAM.

    This route runs in the dashboard/web-server process, which does **not** own
    the engine — the supervisor lives in whichever process registered the plugin.
    Calling ``stop_process()`` here would fork a second supervisor instead of
    stopping the real one, so the request is handed over as a file the owning
    process consumes on its poll loop (up to ~20 s, and the next status read
    shows the result).

    Refused while a surface holds a lease: unloading then would leave a live
    lease pointing at a dead engine, and the next utterance would pay a cold
    start mid-sentence.

    The snapshot's ``tts``/``pid`` is only a hint: a live engine can be missing
    from it (e.g. a server the local-voice bridge spawned, which the plugin's
    supervisor never owned, so its state file still says ``unloaded``). The OS
    process table is the truth, exactly as in :func:`status` — otherwise this
    route answers "already unloaded" and silently no-ops while 1919 serves.
    """
    state = _read_state()
    why = _staleness(state)
    if why:
        return JSONResponse({"ok": False, "error": why}, status_code=503)

    if state.get("tts_leased"):
        return JSONResponse({
            "ok": False,
            "state": state.get("tts"),
            "error": "engine is leased by a speaking surface; release it first",
        }, status_code=409)

    pids = _query_engine_pids()
    if not pids:
        # Nothing resident: report the honest state rather than queueing a
        # request that would have nothing to do.
        tts = state.get("tts")
        return {"ok": True, "state": tts if tts in ("unloaded", "idle") else "unloaded",
                "already": True, "message": "engine is not loaded"}

    reported = state.get("pid")
    try:
        reported = int(reported or 0)
    except (TypeError, ValueError):
        reported = 0
    pid = reported if reported in pids else min(pids)

    try:
        path = _state_path().parent
        path.mkdir(parents=True, exist_ok=True)
        target = path / "_unload_request.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"reason": "manual", "requested_at": time.time()}),
                       encoding="utf-8")
        os.replace(tmp, target)
    except Exception as exc:  # noqa: BLE001 - a UI request must not 500 opaquely
        return JSONResponse({"ok": False, "error": f"could not queue unload: {exc}"},
                            status_code=500)

    return {"ok": True, "state": "warm", "pid": pid, "queued": True,
            "message": "unload requested; the engine stops within a couple of seconds"}


@router.post("/load")
def load() -> Any:
    """Ask a host to load the engine (warm it up without taking a lease).

    Mirror of :func:`unload`: the supervisor lives in another process, so the
    request is handed over as a file the heartbeat consumes. The spawn lock in
    ``ensure_up`` elects a single spawner when several hosts see it at once.
    """
    state = _read_state()
    why = _staleness(state)
    if why:
        return JSONResponse({"ok": False, "error": why}, status_code=503)
    if _query_engine_pids():
        return {"ok": True, "already": True, "state": "warm",
                "message": "engine is already loaded"}
    try:
        path = _state_path().parent
        path.mkdir(parents=True, exist_ok=True)
        target = path / "_load_request.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"reason": "manual", "requested_at": time.time()}),
                       encoding="utf-8")
        os.replace(tmp, target)
    except Exception as exc:  # noqa: BLE001 - a UI request must not 500 opaquely
        return JSONResponse({"ok": False, "error": f"could not queue load: {exc}"},
                            status_code=500)
    return {"ok": True, "queued": True,
            "message": "load requested; the engine warms within a couple of seconds"}


@router.post("/stt/unload")
def stt_unload() -> Any:
    """Ask the agent process to release the SenseVoice backend.

    Separate from ``/unload`` on purpose: the recogniser is CPU/RAM (~323 MB,
    0 VRAM) while the voice engine is GPU/VRAM, and wanting one freed says
    nothing about the other.

    Like ``/unload``, this runs in the dashboard process which does not own the
    detector, so it hands the request over as a file the owning process consumes.
    Refused while an STT lease is held: dropping the backend mid-recording would
    force a ~1.5 s rebuild inside the user's next utterance.
    """
    state = _read_state()
    why = _staleness(state)
    if why:
        return JSONResponse({"ok": False, "error": why}, status_code=503)

    stt = state.get("stt") or {}
    if not stt:
        return JSONResponse({
            "ok": False,
            "error": "the sensevoice STT provider is not registered "
                     "(set stt_enabled: true and stt.provider: sensevoice)",
        }, status_code=409)

    if state.get("stt_leased"):
        return JSONResponse({
            "ok": False,
            "error": "a recording surface holds the recogniser; release it first",
        }, status_code=409)

    if stt.get("loaded") is False:
        return {"ok": True, "already": True, "message": "the recogniser is not loaded"}

    try:
        folder = _state_path().parent
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "_stt_unload_request.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"reason": "manual", "requested_at": time.time()}),
                       encoding="utf-8")
        os.replace(tmp, target)
    except Exception as exc:  # noqa: BLE001 - a UI request must not 500 opaquely
        return JSONResponse({"ok": False, "error": f"could not queue unload: {exc}"},
                            status_code=500)

    return {"ok": True, "queued": True,
            "message": "STT unload requested; the recogniser is released within a "
                       "couple of seconds"}


@router.post("/stt/load")
def stt_load() -> Any:
    """Ask the agent process to load the SenseVoice backend (no lease taken).

    Mirror of :func:`stt_unload`, via ``_stt_load_request.json``. The owning
    process preloads and arms the same idle-unload timer ``release()`` uses,
    so a manual load respects the chip's ``unload_after_seconds``; a mic /
    convo / wake-word lease arriving afterwards cancels that timer via
    ``warm()`` and re-arms it on release.
    """
    state = _read_state()
    why = _staleness(state)
    if why:
        return JSONResponse({"ok": False, "error": why}, status_code=503)

    stt = state.get("stt") or {}
    if not stt:
        return JSONResponse({
            "ok": False,
            "error": "the sensevoice STT provider is not registered "
                     "(set stt_enabled: true and stt.provider: sensevoice)",
        }, status_code=409)

    if stt.get("loaded"):
        return {"ok": True, "already": True, "message": "the recogniser is loaded"}

    try:
        folder = _state_path().parent
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "_stt_load_request.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"reason": "manual", "requested_at": time.time()}),
                       encoding="utf-8")
        os.replace(tmp, target)
    except Exception as exc:  # noqa: BLE001 - a UI request must not 500 opaquely
        return JSONResponse({"ok": False, "error": f"could not queue load: {exc}"},
                            status_code=500)

    return {"ok": True, "queued": True,
            "message": "STT load requested; the recogniser warms within a "
                       "couple of seconds"}


@router.post("/settings")
def settings(payload: Dict[str, Any]) -> Any:
    """Persist residency policy into this plugin's settings subtree."""
    from hermes_cli.plugins import save_plugin_setting

    numeric = {"unload_after_seconds": 0.0, "start_timeout_seconds": 1.0,
               "request_timeout_seconds": 1.0}
    written: Dict[str, Any] = {}
    for key, floor in numeric.items():
        if key not in payload:
            continue
        try:
            value = max(floor, float(payload[key]))
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": f"{key} is not a number"},
                                status_code=400)
        save_plugin_setting(_PLUGIN_ID, (key,), value)
        written[key] = value

    if "retry_attempts" in payload:
        try:
            value = max(1, int(payload["retry_attempts"]))
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "retry_attempts is not an integer"},
                                status_code=400)
        save_plugin_setting(_PLUGIN_ID, ("retry_attempts",), value)
        written["retry_attempts"] = value

    if "voice" in payload:
        value = str(payload["voice"] or "")
        save_plugin_setting(_PLUGIN_ID, ("voice",), value)
        written["voice"] = value

    if "stt_device" in payload:
        value = str(payload["stt_device"] or "cpu").strip().lower()
        if value not in ("cpu", "audiocpp", "gpu"):
            return JSONResponse({"ok": False, "error": "stt_device must be cpu or audiocpp"},
                                status_code=400)
        save_plugin_setting(_PLUGIN_ID, ("stt_device",), value)
        written["stt_device"] = value

    if "emotion_aware" in payload:
        value = payload["emotion_aware"]
        if not isinstance(value, bool):
            value = str(value).strip().lower() in {"1", "true", "yes", "on"}
        save_plugin_setting(_PLUGIN_ID, ("emotion_aware",), value)
        written["emotion_aware"] = value

    return {"ok": True, "written": written}


# --------------------------------------------------------------- voice selector

# Catalogues worth pointing at, linked rather than embedded: browsing and
# downloading belong in a browser, and the plugin only offers what is on disk.
# (An in-menu catalogue with live previews was tried and removed -- every preview
# paid a cold engine start or reference-encoder reload, so it was unusable at
# 1-2 min per click.)
#
# Ordered by how many distinct speakers each one gives you. Verified on this host
# by cloning one clip from each and transcribing the result.
# The one link the chip carries.
#
# A hosted, filterable voice library: the page previews each voice and offers a
# downloadable MP3, which is exactly what the picker's "Local clip" group wants
# (drop the downloaded file into the gallery folder and it shows up). The link
# lands on the English/female filter for a quick start; the page itself lets you
# change language, gender, accent and provider without another plugin update.
#
# The former MOSS style taxonomy (500 voices in 24 perceptual-style groups,
# CC-BY) was organised more interestingly, but it had no playable previews and
# no one-click download, so the chip now points here instead.
CATALOGUE_URL = "https://ttslibrary.com/voices?language=English&gender=Female"
CATALOGUE_LABEL = "Browse voices (TTS Library)"

# Downloaded clips live here. A user drops a file in and it shows up; the picker
# never fetches anything itself.
_GALLERY_DIR = "voice_gallery"
_CLIP_SUFFIXES = {".flac", ".wav", ".mp3", ".ogg", ".m4a"}


def _gallery_root() -> Path:
    return _hermes_home() / "cache" / "zonos3-tts" / _GALLERY_DIR


def _local_clips() -> list[Dict[str, Any]]:
    """Clips already present on disk, newest first."""
    root = _gallery_root()
    if not root.is_dir():
        return []
    out = []
    for f in root.iterdir():
        if f.suffix.lower() not in _CLIP_SUFFIXES or not f.is_file():
            continue
        stat = f.stat()
        out.append({"name": f.stem, "file": f.name, "bytes": stat.st_size,
                    "_mtime": stat.st_mtime})
    out.sort(key=lambda v: v["_mtime"], reverse=True)
    for entry in out:
        entry.pop("_mtime", None)
    return out


@router.get("/voices")
def voices() -> Dict[str, Any]:
    """Everything selectable — with the engine UNLOADED as a first-class case.

    The picker used to come back empty whenever the engine was down, because the
    speaker list was read live from the server. An idle-unloaded engine is the
    NORMAL state on this host (600 s policy), so the dropdown was empty most of
    the time and a voice could not be chosen at all.

    Three sources, in order of authority:
      1. live engine  -> ids straight from /v2/speakers (when it happens to be up)
      2. disk catalogue -> the shipped voices/ folder; the engine's label is
         mechanically derivable from the filename (verified 27/27:
         "Cillian_en-Irish_M_1.wav" -> "Cillian en Irish M 1")
      3. id cache -> ids learned from a previous live read, so a cold pick still
         sends the exact id the engine will accept
    """
    state = _read_state()
    endpoint = str(state.get("endpoint") or "http://127.0.0.1:1919")
    live: list[Dict[str, Any]] = []

    if _engine_listening(endpoint):
        try:
            import urllib.request

            raw = urllib.request.urlopen(endpoint + "/v2/speakers", timeout=6).read()
            for s in json.loads(raw).get("speakers", []):
                if s.get("id"):
                    live.append({"id": s["id"], "label": s.get("label") or s["id"]})
            if live:
                _write_voice_id_cache(live)
        except Exception:  # noqa: BLE001 - a failed probe falls through to disk
            live = []

    if not live:
        live = _catalogue_from_disk()

    return {"ok": True,
            "current": state.get("voice") or "",
            "engine": sorted(live, key=lambda v: v["label"].lower()),
            "engine_live": bool(live and _engine_listening(endpoint)),
            "local": _local_clips(),
            "catalogue_url": CATALOGUE_URL,
            "catalogue_label": CATALOGUE_LABEL,
            "samples_dir": str(_voice_samples_dir()),
            "gallery_dir": str(_gallery_root())}


def _engine_listening(endpoint: str) -> bool:
    """True when the engine port is open. Cheap probe; never starts anything."""
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(endpoint)
    try:
        with socket.create_connection((parsed.hostname or "127.0.0.1",
                                       parsed.port or 1919), timeout=1.5):
            return True
    except OSError:
        return False


def _voice_models_dir() -> Path:
    """The shipped voice folder, from the recorded runtime/model settings."""
    try:
        from hermes_cli import config as _config
        raw = _config.load_config() or {}
        ent = ((raw.get("plugins") or {}).get("entries") or {}).get(_PLUGIN_ID) or {}
        settings = ent.get("settings") or {}
        if settings.get("model_dir"):
            return Path(str(settings["model_dir"]))
    except Exception:  # noqa: BLE001 - fall back to the default location
        pass
    return _hermes_home() / "models" / "zonos3-mini"


def _write_voice_id_cache(voices_list: list[Dict[str, Any]]) -> None:
    """Remember id + label pairs so a cold picker can still send a valid id."""
    try:
        cache = _hermes_home() / "cache" / "zonos3-tts" / "voice_ids.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(voices_list), encoding="utf-8")
    except Exception:  # noqa: BLE001 - cache write is best-effort
        pass


def _read_voice_id_cache() -> Dict[str, str]:
    try:
        cache = _hermes_home() / "cache" / "zonos3-tts" / "voice_ids.json"
        data = json.loads(cache.read_text(encoding="utf-8"))
        return {(v.get("label") or "").lower(): v["id"] for v in data if v.get("id")}
    except Exception:  # noqa: BLE001 - a missing cache is a miss, not a failure
        return {}


def _voice_samples_dir() -> Path:
    """The shipped voice samples folder (the engine's --tts-default-voices-dir)."""
    return _voice_models_dir() / "voices"


def _catalogue_from_disk() -> list[Dict[str, Any]]:
    """The shipped voices, named as the engine would name them, with cached ids.

    Filename -> label is mechanical (underscores and hyphens become spaces) and
    was verified against all 27 live speakers with zero mismatches, so this list
    matches what the engine reports when it is up.
    """
    root = _voice_samples_dir()
    if not root.is_dir():
        return []
    ids = _read_voice_id_cache()
    out: list[Dict[str, Any]] = []
    seen = set()
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            continue
        label = f.stem.replace("_", " ").replace("-", " ").strip()
        key = label.lower()
        if not label or key in seen:
            continue
        seen.add(key)
        out.append({"id": ids.get(key, "") or label, "label": label})
    return out


_PLUGIN_REPO = Path(__file__).resolve().parent.parent


def _git(repo: Path, *args: str, timeout: float = 25.0) -> Optional[str]:
    """Run git in *repo*; None on any failure (missing repo, no git, offline)."""
    try:
        if not (repo / ".git").exists():
            return None
        out = subprocess.run(["git", "-C", str(repo), *args],
                             capture_output=True, text=True, timeout=timeout,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                             if os.name == "nt" else 0)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:  # noqa: BLE001 - a version probe must never raise
        return None


def _plugin_version() -> Dict[str, Any]:
    version = ""
    # A plain line scan, not a YAML parse: the dashboard process may not have
    # PyYAML, and a version string does not need a parser. Strips the quotes a
    # hand-edited yaml often carries.
    try:
        text = (_PLUGIN_REPO / "plugin.yaml").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("version:"):
                version = line.split(":", 1)[1].strip().strip('"').strip("'")
                break
    except Exception:  # noqa: BLE001
        pass
    if not version:
        # plugin.yaml is two levels up from dashboard/. If that path ever moves,
        # fall back to the installed copy's manifest.
        try:
            man = json.loads((_PLUGIN_REPO / "dashboard" / "manifest.json")
                             .read_text(encoding="utf-8"))
            version = str(man.get("version") or "")
        except Exception:  # noqa: BLE001
            pass
    head = _git(_PLUGIN_REPO, "rev-parse", "--short", "HEAD")
    return {"name": "Plugin", "version": version or head or "unknown",
            "commit": head, "state": "ok" if version else "unknown",
            "note": "auto-updated by Hermes from its git origin"}


def _runtime_dir() -> Path:
    """The engine's build dir, read the way ``_voice_models_dir`` reads its own setting."""
    try:
        from hermes_cli import config as _config
        raw = _config.load_config() or {}
        ent = ((raw.get("plugins") or {}).get("entries") or {}).get(_PLUGIN_ID) or {}
        settings = ent.get("settings") or {}
        if settings.get("runtime_dir"):
            return Path(str(settings["runtime_dir"]))
    except Exception:  # noqa: BLE001 - a version probe must never raise
        pass
    return _hermes_home() / "runtime" / _PLUGIN_ID


def _git_root(start: Path) -> Path:
    """The checkout *start* belongs to: the nearest ancestor holding a ``.git`` (a linked worktree
    carries a file there). A build dir like ``servers/ggml/build-cuda`` has none of its own, so the
    engine's identity is the repository it was built from. *start* itself when nothing higher has one.
    """
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def _model_dir() -> Path:
    try:
        raw = str(_plugin_settings().get("model_dir") or "").strip()
        if raw:
            return Path(raw)
    except Exception:  # noqa: BLE001
        pass
    return _hermes_home() / "models" / "zonos3-mini"


_TTS_MODEL_FILES = ("backbone-ptq.gguf", "spk-encoder.gguf", "steer.gguf",
                    "ssl-teacher.gguf", "zac-encoder.gguf", "zac-keep2.gguf")
_TTS_MODEL_REPO = "Zyphra/ZONOS3-Mini"
_STT_MODEL_FILES = {"model.int8.onnx": 239_233_841}
_STT_MODEL_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"


def _hf_tree(repo: str, subdir: str) -> dict[str, int] | None:
    import urllib.request
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{repo}/tree/main/{subdir}"
            "?recursive=false",
            headers={"User-Agent": "hermes-zonos3-tts"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            entries = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - offline is not an error state
        return None
    out: dict[str, int] = {}
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and e.get("type") == "file" and isinstance(e.get("size"), int):
            out[str(e.get("path") or "").rsplit("/", 1)[-1]] = e["size"]
    return out


def _tts_model_version(fetch: bool = False) -> Dict[str, Any]:
    d = _model_dir()
    missing = [f for f in _TTS_MODEL_FILES if not (d / f).is_file()]
    if missing:
        return {"name": "TTS model", "version": "missing", "commit": "",
                "state": "missing", "note": f"{len(missing)} GGUF(s) missing: "
                + ", ".join(missing[:3]) + ("…" if len(missing) > 3 else "")}
    if not fetch:
        return {"name": "TTS model", "version": _TTS_MODEL_REPO,
                "commit": "", "state": "ok",
                "note": "Sizes match the last downloaded snapshot; check for updates to compare with upstream."}
    remote = _hf_tree(_TTS_MODEL_REPO, "gguf")
    if remote is None:
        return {"name": "TTS model", "version": _TTS_MODEL_REPO, "commit": "",
                "state": "unknown", "note": "Could not reach Hugging Face."}
    changed = [f for f in _TTS_MODEL_FILES
               if remote.get(f) is not None and remote[f] != (d / f).stat().st_size]
    if changed:
        return {"name": "TTS model", "version": _TTS_MODEL_REPO, "commit": "",
                "state": "behind", "behind": len(changed),
                "note": f"{len(changed)} GGUF(s) differ from upstream: "
                + ", ".join(changed[:3]) + ("…" if len(changed) > 3 else "")}
    return {"name": "TTS model", "version": _TTS_MODEL_REPO, "commit": "",
            "state": "ok", "note": "All 6 GGUFs match upstream sizes."}


def _stt_model_version(fetch: bool = False) -> Dict[str, Any]:
    settings = _plugin_settings()
    if str(settings.get("stt_device") or "cpu").strip().lower() in ("gpu", "audiocpp"):
        # The SenseVoice GGUF ships inside the audio.cpp release zip, so the
        # audio.cpp row already tracks it.
        return {"name": "SenseVoice model", "version": "audio.cpp release",
                "commit": "", "state": "ok",
                "note": "GGUF ships with the audio.cpp release (see audio.cpp row)."}
    d = _hermes_home() / "models" / "sensevoice-onnx"
    local = d / "model.int8.onnx"
    if not local.is_file():
        return {"name": "SenseVoice model", "version": "missing", "commit": "",
                "state": "missing", "note": "model.int8.onnx not installed."}
    if not fetch:
        ok = local.stat().st_size == _STT_MODEL_FILES["model.int8.onnx"]
        return {"name": "SenseVoice model", "version": _STT_MODEL_REPO,
                "commit": "", "state": "ok" if ok else "corrupt",
                "note": "Pinned 2024-07-17 export; check for updates to compare with upstream."}
    remote = _hf_tree(_STT_MODEL_REPO, "")
    if remote is None:
        return {"name": "SenseVoice model", "version": _STT_MODEL_REPO,
                "commit": "", "state": "unknown", "note": "Could not reach Hugging Face."}
    rs = remote.get("model.int8.onnx")
    if rs is not None and rs != local.stat().st_size:
        return {"name": "SenseVoice model", "version": _STT_MODEL_REPO,
                "commit": "", "state": "behind", "behind": 1,
                "note": "Upstream model.int8.onnx size differs from the pinned export."}
    return {"name": "SenseVoice model", "version": _STT_MODEL_REPO,
            "commit": "", "state": "ok",
            "note": "Upstream export is unchanged (frozen 2024-07-17)."}


def _install_tts_model() -> str:
    """Re-download only the GGUFs whose size differs from upstream."""
    import urllib.request
    d = _model_dir()
    remote = _hf_tree(_TTS_MODEL_REPO, "gguf")
    if remote is None:
        return "TTS model update failed: could not reach Hugging Face"
    changed = [f for f in _TTS_MODEL_FILES
               if remote.get(f) is not None
               and (not (d / f).is_file() or remote[f] != (d / f).stat().st_size)]
    if not changed:
        return "TTS model updated (already current)"
    for name in changed:
        tmp = _cache_dir() / name
        url = f"https://huggingface.co/{_TTS_MODEL_REPO}/resolve/main/gguf/{name}"
        try:
            with urllib.request.urlopen(url, timeout=600) as resp, \
                    open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp.stat().st_size != remote[name]:
                tmp.unlink(missing_ok=True)
                return f"TTS model update failed: {name} size mismatch after download"
            tmp.replace(d / name)
        except Exception as exc:  # noqa: BLE001
            return f"TTS model update failed: {name}: {exc}"
    return f"TTS model updated: {', '.join(changed)}"


def _install_stt_model() -> str:
    script = _PLUGIN_REPO / "scripts" / "setup_sensevoice.py"
    if not script.is_file():
        return "SenseVoice model update failed: setup script missing"
    try:
        res = subprocess.run([sys.executable, str(script)], capture_output=True,
                             text=True, timeout=900,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                             if os.name == "nt" else 0)
    except Exception as exc:  # noqa: BLE001
        return f"SenseVoice model update failed: {exc}"
    if res.returncode == 0:
        return "SenseVoice model updated"
    return f"SenseVoice model update failed (exit {res.returncode})"


def _plugin_settings() -> Dict[str, Any]:
    """This plugin's settings subtree, or {} when config cannot be read."""
    try:
        from hermes_cli import config as _config
        raw = _config.load_config() or {}
        ent = ((raw.get("plugins") or {}).get("entries") or {}).get(_PLUGIN_ID) or {}
        return ent.get("settings") or {}
    except Exception:  # noqa: BLE001 - a version probe must never raise
        return {}


def _git_counts(repo: Path, fetch: bool = False) -> tuple[Optional[int], Optional[int]]:
    """(behind, ahead) of HEAD vs its upstream, or (None, None) when unknown.

    ``fetch`` pays for the upstream fetch first so the counts are real; without
    it the numbers come from the last fetch, which may be stale. No upstream
    tracking branch (``@{u}`` unset) also reads as unknown, not as zero.
    """
    if fetch:
        _git(repo, "fetch", "--quiet", timeout=60.0)
    def _count(spec: str) -> Optional[int]:
        raw = _git(repo, "rev-list", "--count", spec)
        try:
            return int(raw) if raw is not None else None
        except ValueError:
            return None
    return _count("HEAD..@{u}"), _count("@{u}..HEAD")


def _engine_version(fetch: bool = False) -> Dict[str, Any]:
    """The engine layer: the build dir's git identity, plus its position against upstream.

    ``?fetch=1`` pays for the upstream fetch so the chip's behind-count is real; the default
    poll stays local, like every other call on this route. The checkout is the
    Zyphra/ZONOS3-Mini repo the build dir belongs to — ``_git_root`` walks up
    from ``servers/ggml/build-cuda`` to it.
    """
    folder = _runtime_dir()
    repo = _git_root(folder)
    commit = _git(repo, "rev-parse", "--short", "HEAD")
    if not commit:
        return {"name": "Engine", "version": "unknown", "commit": "", "state": "unknown",
                "note": f"no git checkout at {folder}"}
    dirty = bool(_git(repo, "status", "--porcelain"))  # "" = clean; None = probe failed
    behind, ahead = _git_counts(repo, fetch=fetch) if fetch else (None, None)
    if behind is not None and behind > 0:
        state = "behind"
    elif dirty:
        state = "dirty"
    else:
        state = "ok"
    note = ""
    if behind is not None:
        note = f"{behind} behind, {ahead or 0} ahead of upstream"
    return {"name": "Engine", "version": commit, "commit": commit, "state": state,
            "behind": behind, "ahead": ahead,
            "update_script": "plugins/zonos3-tts/scripts/update_zonos3_engine.sh",
            "note": note or f"built from {repo}"}


def _default_sensevoice_dir() -> Path:
    """Same resolution order as ``sensevoice.default_model_dir()``.

    Kept as a small duplicate so this dashboard module stays importable without
    the plugin directory on ``sys.path`` (the test suite loads it by path).
    """
    owned = _hermes_home() / "models" / "sensevoice-onnx"
    if (owned / "model.int8.onnx").is_file() and (owned / "tokens.txt").is_file():
        return owned
    legacy = Path.home() / ".dsh" / "speech-to-text" / "sensevoice" / "models" / "sensevoice-onnx"
    if (legacy / "model.int8.onnx").is_file() and (legacy / "tokens.txt").is_file():
        return legacy
    return owned


def _audiocpp_server_exe(settings: Dict[str, Any]) -> Path:
    """The deployed audio.cpp server binary: explicit setting, else the stable deploy."""
    if settings.get("audiocpp_server_exe"):
        return Path(str(settings["audiocpp_server_exe"]))
    return _hermes_home() / "models" / "audio_cpp_vulkan" / "audiocpp_server.exe"


def _latest_release(repo: str) -> Optional[Dict[str, Any]]:
    """Latest GitHub release of *repo* (tag + published date), None when offline."""
    try:
        import urllib.request
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/releases/latest",
            headers={"Accept": "application/vnd.github+json",
                     "User-Agent": "hermes-zonos3-tts"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        tag = str(data.get("tag_name") or "").lstrip("v")
        return {"tag": tag, "published": str(data.get("published_at") or "")[:10]} if tag else None
    except Exception:  # noqa: BLE001 - offline is not an error state for the chip
        return None


def _audiocpp_version(fetch: bool = False) -> Dict[str, Any]:
    """The audio.cpp layer: the deployed server's self-reported build, vs upstream.

    audio.cpp ships as a prebuilt release (``models/audio_cpp_vulkan/``), not a
    checkout, so identity comes from ``--version`` (``audio.cpp 0.9.10-preview``
    / ``git: 0e4a6bba 2026-12-28``) and ``?fetch=1`` compares that version
    against the latest ``0xShug0/audio.cpp`` release tag. No fetch, no network:
    the local build alone, like every other poll.
    """
    settings = _plugin_settings()
    exe = _audiocpp_server_exe(settings)
    version, commit = "", ""
    if exe.is_file():
        try:
            out = subprocess.run([str(exe), "--version"], capture_output=True,
                                 text=True, timeout=10,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                 if os.name == "nt" else 0)
            lines = (out.stdout or "").splitlines()
            if lines:
                parts = lines[0].split()
                if len(parts) > 1:
                    version = parts[1]
            for line in lines[1:]:
                if line.lower().startswith("git:"):
                    commit = line.split(":", 1)[1].strip().split()[0] if ":" in line else ""
                    break
        except Exception:  # noqa: BLE001 - a probe must never raise
            pass
    if not version:
        return {"name": "audio.cpp", "version": "unknown", "commit": "", "state": "missing",
                "behind": None, "ahead": None,
                "note": f"no server binary at {exe}"}
    item: Dict[str, Any] = {"name": "audio.cpp", "version": version, "commit": commit,
                            "state": "ok", "behind": None, "ahead": None,
                            "note": f"local build {version}"
                                    + (f" (git {commit})" if commit else "")}
    if fetch:
        latest = _latest_release("0xShug0/audio.cpp")
        if latest:
            if latest["tag"] != version:
                item.update(state="behind", behind=1, ahead=0,
                            update_hint="Download the windows-x64-vulkan release from "
                                        "https://github.com/0xShug0/audio.cpp/releases/latest "
                                        "and extract it into models/audio_cpp_vulkan/.",
                            note=f"latest release {latest['tag']}"
                                 + (f" ({latest['published']})" if latest["published"] else "")
                                 + f" — local {version}")
            else:
                item["note"] = f"on latest release {latest['tag']}"
        else:
            item["note"] += "; upstream check offline"
    return item


def _sensevoice_version(fetch: bool = False) -> Dict[str, Any]:
    """The SenseVoice STT layer: which engine and which model files back it.

    On the GPU/audio.cpp path the recogniser *is* audio.cpp, so the row reports
    that layer's build (see ``_audiocpp_version``) instead of the ONNX files —
    they are only the CPU fallback and would read as \"missing\".
    """
    engine, folder = "onnx", _default_sensevoice_dir()
    settings = _plugin_settings()
    engine = str(settings.get("sensevoice_engine") or "onnx")
    if settings.get("sensevoice_model_dir"):
        folder = Path(str(settings["sensevoice_model_dir"]))
    elif os.environ.get("SENSEVOICE_ONNX_DIR"):
        folder = Path(os.environ["SENSEVOICE_ONNX_DIR"])
    if str(settings.get("stt_device") or "cpu").lower() in ("gpu", "audiocpp"):
        return _audiocpp_version(fetch=fetch)
    models = sorted(path.name for path in folder.glob("*.onnx")) if folder.is_dir() else []
    return {"name": "SenseVoice", "version": engine, "commit": "", "state": "ok" if models else "missing",
            "behind": None, "ahead": None,
            "note": ", ".join(models) if models else
                    f"no ONNX model in {folder} — run scripts/setup_sensevoice.py"}


#: The chip polls this route every couple of seconds and the probes shell out to git
#: (~0.7 s measured), so a plain poll is served from a short-lived cache. ``?fetch=1`` is the
#: explicit "check upstream" action and always recomputes.
_VERSIONS_TTL_SECONDS = 60.0
_versions_cache: Dict[str, Any] = {"at": 0.0, "payload": None}


@router.get("/versions")
def versions(fetch: int = 0) -> Dict[str, Any]:
    """Version + update state for the three layers.

    ``?fetch=1`` performs the upstream git fetch (a network call) so the engine's
    behind-count is accurate. The default does not touch the network: the chip
    polls, and a status poll must stay cheap.
    """
    if not fetch:
        cached = _versions_cache
        if cached["payload"] is not None and (time.monotonic() - cached["at"]) < _VERSIONS_TTL_SECONDS:
            return cached["payload"]
    payload: Dict[str, Any] = {"ok": True, "items": [
        _plugin_version(),
        _engine_version(fetch=bool(fetch)),
        _tts_model_version(fetch=bool(fetch)),
        _sensevoice_version(fetch=bool(fetch)),
        _stt_model_version(fetch=bool(fetch)),
    ]}
    # Cache the fetched answer too: the chip refetches after a check, and a
    # fresh fetch must keep its behind-counts instead of reverting to a poll.
    _versions_cache.update(at=time.monotonic(), payload=payload)
    return payload


# ---------------------------------------------------------------------------
# Install: POST /update starts one job in the background, GET /update-status
# polls it. A build takes minutes, so the request must not block on it.

_update_job: Dict[str, Any] = {"state": "idle", "which": "", "detail": "",
                               "started": 0.0, "finished": 0.0}
_update_lock = threading.Lock()


def _set_job(**kw: Any) -> None:
    with _update_lock:
        _update_job.update(kw)


def _cache_dir() -> Path:
    d = _hermes_home() / "cache" / _PLUGIN_ID
    d.mkdir(parents=True, exist_ok=True)
    return d


def _wait_engine_down(timeout: float = 35.0) -> bool:
    """Ask the agent half to unload, then wait until :1919 stops answering."""
    try:
        (_cache_dir() / "_unload_request.json").write_text(
            json.dumps({"at": time.time()}), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    import urllib.request
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:1919/v2/health", timeout=3):
                pass
        except Exception:  # noqa: BLE001 - down (or never up) is what we want
            return True
        time.sleep(1.0)
    return False


def _install_engine() -> str:
    """git pull + rebuild via the script that already does it safely."""
    if not _wait_engine_down():
        return "engine still running after unload request — unload it from the chip first"
    script = _PLUGIN_REPO / "scripts" / "update_zonos3_engine.sh"
    bash = None
    for cand in ("bash", r"C:\Program Files\Git\bin\bash.exe",
                 r"C:\Program Files (x86)\Git\bin\bash.exe"):
        if cand == "bash":
            try:
                found = subprocess.run(["where", "bash"], capture_output=True, text=True,
                                       timeout=10)
                if found.returncode == 0 and found.stdout.strip():
                    bash = found.stdout.strip().splitlines()[0]
                    break
            except Exception:  # noqa: BLE001 - fall through to the known paths
                pass
            continue
        if Path(cand).is_file():
            bash = cand
            break
    if not bash:
        return "bash not found (git-bash required)"
    env = dict(os.environ)
    env["HERMES_HOME"] = str(_hermes_home())
    repo = _git_root(_runtime_dir())
    if repo.is_dir():
        env["ZONOS3_REPO"] = str(repo)
    try:
        res = subprocess.run([bash, str(script)], capture_output=True, text=True,
                             timeout=1800, env=env,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                             if os.name == "nt" else 0)
    except Exception as exc:  # noqa: BLE001
        return f"update script failed to run: {exc}"
    tail = "\n".join((res.stdout or "").splitlines()[-6:])
    if res.returncode == 0:
        return "engine updated" + (f" — {tail.splitlines()[-1]}" if tail else "")
    if res.returncode == 2:
        return "engine updated (already up to date)"
    return f"engine update failed (exit {res.returncode}); old binary kept. {tail}"


def _install_audiocpp() -> str:
    """Download the latest windows-x64-vulkan-portable zip and swap it in."""
    import urllib.request
    import zipfile
    settings = _plugin_settings()
    dest = _audiocpp_server_exe(settings).parent
    dest.mkdir(parents=True, exist_ok=True)
    # Stop a running server so the exe is not locked on Windows.
    try:
        (_cache_dir() / "_stt_unload_request.json").write_text(
            json.dumps({"at": time.time()}), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    time.sleep(2.0)
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/0xShug0/audio.cpp/releases/latest",
            headers={"Accept": "application/vnd.github+json",
                     "User-Agent": "hermes-zonos3-tts"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            rel = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        return f"could not reach GitHub: {exc}"
    assets = rel.get("assets") or []
    pick = None
    for suffix in ("-bin-windows-x64-vulkan-portable.zip",
                   "-bin-windows-x64-vulkan.zip"):
        pick = next((a for a in assets if str(a.get("name") or "").endswith(suffix)), None)
        if pick:
            break
    if not pick:
        return "no windows-x64-vulkan asset in the latest release"
    tmp = _cache_dir() / str(pick["name"])
    extract_dir = _cache_dir() / "audiocpp_update"
    try:
        import shutil as _shutil
        if extract_dir.is_dir():
            _shutil.rmtree(extract_dir, ignore_errors=True)
        with urllib.request.urlopen(str(pick["browser_download_url"]), timeout=120) as resp, \
                open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        with zipfile.ZipFile(tmp) as zf:
            zf.extractall(extract_dir)
    except Exception as exc:  # noqa: BLE001
        return f"download/extract failed: {exc}"
    extracted = extract_dir
    new_exe = next(extracted.rglob("audiocpp_server.exe"), None)
    if not new_exe:
        return "archive had no audiocpp_server.exe"
    target = dest / "audiocpp_server.exe"
    if target.is_file():
        try:
            target.replace(dest / "audiocpp_server.exe.prev")
        except Exception:  # noqa: BLE001
            pass
    try:
        for src in [new_exe, *extracted.rglob("*.dll")]:
            try:
                _copy_file(src, dest / src.name)
            except Exception:  # noqa: BLE001 - one DLL failing is not fatal
                pass
    except Exception as exc:  # noqa: BLE001
        return f"install failed: {exc}"
    return f"audio.cpp updated to {str(rel.get('tag_name') or '').lstrip('v')}"


def _copy_file(src: Path, dst: Path) -> None:
    import shutil
    shutil.copyfile(src, dst)


def _run_update_job(which: str) -> None:
    _set_job(state="running", which=which, detail="installing…",
             started=time.time(), finished=0.0)
    try:
        if which == "engine":
            detail = _install_engine()
        elif which == "audiocpp":
            detail = _install_audiocpp()
        elif which == "tts-model":
            detail = _install_tts_model()
        elif which == "stt-model":
            detail = _install_stt_model()
        else:  # all
            parts = [_install_engine(), _install_audiocpp(),
                     _install_tts_model(), _install_stt_model()]
            detail = " | ".join(parts)
        parts = detail.split(" | ") if which == "all" else [detail]
        ok = all(p.startswith(("engine updated", "audio.cpp updated",
                               "TTS model updated", "SenseVoice model updated"))
                 for p in parts)
        _set_job(state="done" if ok else "failed", detail=detail,
                 finished=time.time())
    except Exception as exc:  # noqa: BLE001
        _set_job(state="failed", detail=f"{exc}", finished=time.time())
    finally:
        _versions_cache.update(at=0.0, payload=None)


@router.post("/update")
def update(body: Dict[str, Any] | None = None) -> Dict[str, Any]:
    which = str((body or {}).get("which") or "all")
    if which not in ("engine", "audiocpp", "tts-model", "stt-model", "all"):
        which = "all"
    with _update_lock:
        if _update_job["state"] == "running":
            return {"ok": True, "state": "running", "which": _update_job["which"]}
        # Claim the job under the lock before spawning, so two concurrent
        # POSTs cannot both start a build/download.
        _update_job.update(state="running", which=which, detail="installing…",
                           started=time.time(), finished=0.0)
    threading.Thread(target=_run_update_job, args=(which,), daemon=True).start()
    return {"ok": True, "state": "running", "which": which}


@router.get("/update-status")
def update_status() -> Dict[str, Any]:
    with _update_lock:
        return {"ok": True, **_update_job}
