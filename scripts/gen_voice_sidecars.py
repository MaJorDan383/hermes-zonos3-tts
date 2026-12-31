#!/usr/bin/env python3
"""Auto-generate voice sidecars (`.embedding.npy`, `.codes.npy`) for clips
dropped into the engine's default-voices folder.

ZONOS3's ggml server ships default voices from `--tts-default-voices-dir`
(default ``$HERMES_HOME/models/zonos3-mini/voices``). A clip with sibling
sidecars gets both ``reference`` and ``embedding`` modes on ``GET /v2/speakers``,
which unlocks the plugin's ``pitch.pitch_range`` dynamic-range control; a clip
without them falls back to emotion-only shaping.

This script runs the two encoder CLIs that ship with the engine build::

    spk-encoder-cli  spk-encoder.gguf  --audio CLIP <stem>.embedding.npy --cpu
    zac-encoder-cli  zac-encoder.gguf ssl-teacher.gguf --audio CLIP <stem>.codes.npy --gpu

The GGUFs live in ``$HERMES_HOME/models/zonos3-mini/``; the CLIs live beside
``zonos3-server.exe`` in the engine build dir. Stdlib only; nothing is
downloaded at runtime. Safe to re-run: a clip whose sidecars already exist is
skipped unless ``--force`` is given.

Usage:
    python scripts/gen_voice_sidecars.py                       # generate missing sidecars
    python scripts/gen_voice_sidecars.py --check               # report only, change nothing
    python scripts/gen_voice_sidecars.py --force               # regenerate even if present
    python scripts/gen_voice_sidecars.py --voices-dir DIR      # custom voices folder
    python scripts/gen_voice_sidecars.py --runtime-dir DIR     # custom engine build dir
    python scripts/gen_voice_sidecars.py --cpu                 # CPU for both encoders
    python scripts/gen_voice_sidecars.py --gpu                 # GPU for both encoders
    python scripts/gen_voice_sidecars.py --spk-cpu --zac-gpu   # per-encoder device

Exit codes: 0 all done, 1 one or more clips failed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

AUDIO_SUFFIXES = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".webm"}


def default_models_root() -> Path:
    """``$HERMES_HOME/models`` — same rule as the plugin's ``models_root()``."""
    home = os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")
    return Path(home) / "models"


def default_model_dir() -> Path:
    return default_models_root() / "zonos3-mini"


def _exe_name(name: str) -> str:
    return name + (".exe" if os.name == "nt" else "")


def default_runtime_dir() -> Path:
    """Where the built zonos3-server lives: the plugin's own runtime/, else the
    checkout's ``build*/`` dirs, else ``~/.local/share/zonos3``."""
    name = _exe_name("zonos3-server")
    plugin_runtime = Path(__file__).resolve().parent.parent / "runtime"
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


def _encoder_args(
    cli: Path,
    gguf: Path,
    audio: Path,
    out: Path,
    device: str | None,
    teacher_gguf: Path | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    args = [str(cli), str(gguf)]
    if teacher_gguf is not None:
        args.append(str(teacher_gguf))
    args.extend(["--audio", str(audio), str(out)])
    if extra:
        args.extend(extra)
    if device == "cpu":
        args.append("--cpu")
    elif device == "gpu":
        args.append("--gpu")
    return args


def _have_sidecar(audio: Path) -> bool:
    return audio.with_suffix(".embedding.npy").is_file() and audio.with_suffix(
        ".codes.npy"
    ).is_file()


def _validate_sidecars(audio: Path) -> str:
    """Return an empty string when both sidecars load with sane shapes."""
    try:
        import numpy as np  # local import: numpy is already a Hermes dependency

        emb = np.load(audio.with_suffix(".embedding.npy"))
        cod = np.load(audio.with_suffix(".codes.npy"))
        if emb.shape != (192,) or emb.dtype != np.float32:
            return f"embedding shape {emb.shape} dtype {emb.dtype} (expected float32 [192])"
        if cod.ndim != 2 or cod.shape[1] != 10 or cod.dtype != np.int32:
            return f"codes shape {cod.shape} dtype {cod.dtype} (expected int32 [N,10])"
    except Exception as exc:  # noqa: BLE001
        return f"sidecar load failed: {exc}"
    return ""


def _generate(
    audio: Path,
    cli_dir: Path,
    model_dir: Path,
    spk_device: str | None,
    zac_device: str | None,
    force: bool,
) -> tuple[bool, str]:
    """Generate both sidecars for one clip. Returns (ok, message)."""
    stem = audio.with_suffix("")
    emb_out = stem.with_suffix(".embedding.npy")
    cod_out = stem.with_suffix(".codes.npy")

    if not force and _have_sidecar(audio):
        err = _validate_sidecars(audio)
        if err:
            return False, f"existing sidecars invalid: {err}"
        return True, "already present"

    spk_cli = cli_dir / _exe_name("spk-encoder-cli")
    zac_cli = cli_dir / _exe_name("zac-encoder-cli")
    spk_gguf = model_dir / "spk-encoder.gguf"
    zac_gguf = model_dir / "zac-encoder.gguf"
    teacher = model_dir / "ssl-teacher.gguf"

    missing = [
        str(p)
        for p in (spk_cli, zac_cli, spk_gguf, zac_gguf, teacher)
        if not p.is_file()
    ]
    if missing:
        return False, "missing encoder files: " + ", ".join(missing)

    def run(cmd: list[str], what: str) -> tuple[bool, str]:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=900,
            )
        except FileNotFoundError:
            return False, f"{what}: CLI not found: {cmd[0]}"
        except subprocess.TimeoutExpired:
            return False, f"{what}: timed out after 15 min"
        if proc.returncode != 0:
            lines = proc.stderr.strip().splitlines() if proc.stderr else []
            tail = lines[-1] if lines else ""
            return False, f"{what}: exit {proc.returncode} ({tail})"
        return True, ""

    ok, msg = run(
        _encoder_args(spk_cli, spk_gguf, audio, emb_out, spk_device),
        "spk-encoder",
    )
    if not ok:
        return False, msg

    ok, msg = run(
        _encoder_args(zac_cli, zac_gguf, audio, cod_out, zac_device, teacher_gguf=teacher),
        "zac-encoder",
    )
    if not ok:
        return False, msg

    # Validate what we just wrote.
    err = _validate_sidecars(audio)
    if err:
        # Clean up the bad sidecars so a re-run retries cleanly.
        emb_out.unlink(missing_ok=True)
        cod_out.unlink(missing_ok=True)
        return False, err

    return True, "generated"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate `.embedding.npy` / `.codes.npy` sidecars for voice clips."
    )
    ap.add_argument(
        "--voices-dir",
        type=Path,
        default=None,
        help="default-voices folder (default: $HERMES_HOME/models/zonos3-mini/voices)",
    )
    ap.add_argument(
        "--runtime-dir",
        type=Path,
        default=None,
        help="engine build dir holding the encoder CLIs (default: auto-discovered)",
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="folder holding spk-encoder.gguf / zac-encoder.gguf / ssl-teacher.gguf "
        "(default: $HERMES_HOME/models/zonos3-mini)",
    )
    ap.add_argument("--check", action="store_true", help="report only; generate nothing")
    ap.add_argument("--force", action="store_true", help="regenerate even if sidecars exist")
    ap.add_argument("--cpu", action="store_true", help="CPU for both encoders")
    ap.add_argument("--gpu", action="store_true", help="GPU for both encoders")
    ap.add_argument("--spk-cpu", action="store_true", help="CPU for spk-encoder")
    ap.add_argument("--zac-gpu", action="store_true", help="GPU for zac-encoder")
    args = ap.parse_args(argv)

    if args.cpu and args.gpu:
        ap.error("--cpu and --gpu are mutually exclusive")

    model_dir = args.model_dir or default_model_dir()
    voices_dir = args.voices_dir or (model_dir / "voices")
    runtime_dir = args.runtime_dir or default_runtime_dir()

    if not voices_dir.is_dir():
        print(f"voices dir not found: {voices_dir}", file=sys.stderr)
        return 1

    spk_device: str | None = None
    zac_device: str | None = None
    if args.cpu:
        spk_device = zac_device = "cpu"
    elif args.gpu:
        spk_device = zac_device = "gpu"
    if args.spk_cpu:
        spk_device = "cpu"
    if args.zac_gpu:
        zac_device = "gpu"

    print(f"voices dir: {voices_dir}")
    print(f"engine build: {runtime_dir}")
    print(f"model dir: {model_dir}")
    print()

    clips = sorted(
        p for p in voices_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
    )
    if not clips:
        print("no audio clips found")
        return 0

    failed = 0
    done = 0
    skipped = 0
    for audio in clips:
        tag = "check  " if args.check else "gen    "
        if not args.check and _have_sidecar(audio) and not args.force:
            err = _validate_sidecars(audio)
            status = "invalid sidecars" if err else "present"
            print(f"{tag} {audio.name:45s} {status}{' — ' + err if err else ''}")
            if err:
                failed += 1
            else:
                skipped += 1
            continue
        if args.check:
            err = _validate_sidecars(audio) if _have_sidecar(audio) else "missing sidecars"
            print(f"{tag} {audio.name:45s} {'ok' if not err else err}")
            if err:
                failed += 1
            else:
                done += 1
            continue
        ok, msg = _generate(audio, runtime_dir, model_dir, spk_device, zac_device, args.force)
        print(f"{tag} {audio.name:45s} {'ok' if ok else 'FAIL'} — {msg}")
        if ok:
            done += 1
        else:
            failed += 1

    print()
    if args.check:
        print(f"{done} verified, {failed} failed of {len(clips)} clip(s)")
    else:
        print(
            f"{done} generated/ok, {skipped} already present, {failed} failed "
            f"of {len(clips)} clip(s)"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
