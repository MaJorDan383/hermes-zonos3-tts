#!/usr/bin/env python3
"""Standalone SenseVoice setup for zonos3-tts — no PyTorch, no extra server.

Downloads the int8 ONNX SenseVoice model, its vocabulary and the Silero VAD
export into the plugin's own model directory (default ``$HERMES_HOME/models``):

    models/sensevoice-onnx/model.int8.onnx   239 MB   SenseVoice-small, int8 ONNX
    models/sensevoice-onnx/tokens.txt        316 KB   vocabulary + control tokens
    models/silero/silero_vad.onnx            1.8 MB   Silero VAD v4 (h/c state)

That is the complete speech-recognition backend the plugin uses: one pass over
``model.int8.onnx`` produces the transcript *and* the emotion/affect, on CPU,
through ``onnxruntime`` (already a Hermes dependency). No torch, no funasr, no
sherpa-onnx, no separate STT server.

Every file is checked against a pinned SHA-256, so a redirected, truncated or
substituted download fails loudly instead of being loaded as a model. Stdlib
only; safe to re-run (a file that already matches is skipped).

Usage:
    python scripts/setup_sensevoice.py                       # download (default dir)
    python scripts/setup_sensevoice.py --check               # verify only
    python scripts/setup_sensevoice.py --force               # re-download
    python scripts/setup_sensevoice.py --models-root D:/m    # custom location

Exit codes: 0 ok, 1 a file is missing/corrupt or the download failed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

# Pinned sources. The SenseVoice export is csukuangfj's sherpa-onnx int8 export
# of FunAudioLLM/SenseVoiceSmall; the Silero export is the v4.0 tag's h/c-state
# model (the one SileroVAD in sensevoice.py drives), pinned to the tag's commit
# because the repo's default branch has since moved to a different input schema.
SENSEVOICE_BASE = (
    "https://huggingface.co/csukuangfj/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main"
)
SILERO_V4 = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    "915dd3d639b8/files/silero_vad.onnx"
)

# relative path under --models-root, URL, size in bytes, sha256
FILES = (
    ("sensevoice-onnx/model.int8.onnx", f"{SENSEVOICE_BASE}/model.int8.onnx",
     239_233_841, "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
    ("sensevoice-onnx/tokens.txt", f"{SENSEVOICE_BASE}/tokens.txt",
     315_894, "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"),
    ("silero/silero_vad.onnx", SILERO_V4,
     1_807_522, "a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28"),
)


def default_models_root() -> Path:
    """``$HERMES_HOME/models`` — same rule as the plugin's ``models_root()``."""
    home = os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")
    return Path(home) / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _status(path: Path, size: int, digest: str) -> str:
    """``ok`` | ``missing`` | ``wrong-size`` | ``corrupt``."""
    if not path.is_file():
        return "missing"
    if path.stat().st_size != size:
        return "wrong-size"
    return "ok" if _sha256(path) == digest else "corrupt"


def _download(url: str, dest: Path, size: int, digest: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    done = 0
    next_report = 0
    req = urllib.request.Request(url, headers={"User-Agent": "zonos3-tts-setup/1"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or size)
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if done >= next_report or done == total:
                    pct = 100.0 * done / max(total, size)
                    print(f"\r  {dest.name}: {done / 1e6:7.1f} / {size / 1e6:.1f} MB ({pct:5.1f}%)",
                          end="", flush=True)
                    next_report = done + (8 << 20)
        print()
    except Exception:
        part.unlink(missing_ok=True)
        raise
    if done != size or h.hexdigest() != digest:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"{dest.name}: download failed verification "
            f"(got {done} bytes, sha256 {h.hexdigest()[:16]}…; "
            f"expected {size} bytes, sha256 {digest[:16]}…)")
    os.replace(part, dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models-root", type=Path, default=None,
                    help="directory that holds sensevoice-onnx/ and silero/ "
                         "(default: $HERMES_HOME/models)")
    ap.add_argument("--check", action="store_true", help="verify only; download nothing")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args(argv)

    root = args.models_root or default_models_root()
    print(f"SenseVoice target: {root}")
    failed = False

    for rel, url, size, digest in FILES:
        dest = root / rel
        state = _status(dest, size, digest)
        if state == "ok" and not (args.force and not args.check):
            print(f"  ok         {rel}  ({size / 1e6:.1f} MB, sha256 verified)")
            continue
        if args.check:
            print(f"  {state:<10} {rel}  ({dest})")
            failed = True
            continue
        print(f"  fetching   {rel}  ({size / 1e6:.1f} MB)  <- {url}")
        try:
            _download(url, dest, size, digest)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print(f"  FAILED     {rel}: {exc}")
            failed = True
            continue
        print(f"  ok         {rel}  (sha256 verified)")

    if failed:
        print("\nSetup incomplete — see the lines above.", file=sys.stderr)
        return 1

    model_dir = root / "sensevoice-onnx"
    if not args.check:
        print("\nDone. The plugin picks this directory up automatically.")
        if args.models_root is not None and root != default_models_root():
            print("For a custom location, point the plugin at it:")
            print(f"  hermes config set plugins.entries.zonos3-tts.settings."
                  f"sensevoice_model_dir \"{model_dir}\"")
        print("Then enable the STT provider:")
        print("  hermes config set plugins.entries.zonos3-tts.settings.stt_enabled true")
        print("  hermes config set stt.provider sensevoice")
    return 0


if __name__ == "__main__":
    sys.exit(main())
