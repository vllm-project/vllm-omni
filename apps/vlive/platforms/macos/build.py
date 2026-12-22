# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build an isolated Mac bundle without importing the server's GPU dependencies."""

import os
import plistlib
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LIVE = ROOT / "apps/vlive"


def stage_sources(stage: Path):
    engine = stage / "vllm_omni/engine/duplex"
    engine.mkdir(parents=True)
    for package in (engine.parent, engine):
        (package / "__init__.py").touch()
    shutil.copyfile(ROOT / "vllm_omni/engine/duplex/vad.py", engine / "vad.py")
    clients = stage / "vllm_omni/clients"
    clients.mkdir(parents=True)
    (clients.parent / "__init__.py").touch()
    (clients / "__init__.py").touch()
    for name in ("duplex.py", "tool_calls.py", "utils.py"):
        shutil.copyfile(ROOT / "vllm_omni/clients" / name, clients / name)
    # Preserve nested packages while keeping the server outside the client bundle.
    for package in ("client", "core", "platforms/macos"):
        for file in (LIVE / package).rglob("*.py"):
            if file.name == "build.py" or "__pycache__" in file.parts:
                continue
            dest = stage / "apps/vlive" / file.relative_to(LIVE)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    shutil.copyfile(LIVE / "contract.json", stage / "apps/vlive/contract.json")


def build(stage: Path, identity: str):
    pin = ROOT / ".local_private/vlive/apple-development.sha1"
    if not re.fullmatch("[0-9A-F]{40}", identity) or identity != pin.read_text().strip():
        raise SystemExit("Build requires the pinned Apple Development identity.")
    stage_sources(stage)
    model = Path(os.environ.get("VLIVE_VAD_MODEL_PATH", ROOT / ".local_private/vlive/models/silero_vad.onnx")).resolve()
    if not model.is_file():
        raise SystemExit("Set VLIVE_VAD_MODEL_PATH to the pinned Silero ONNX artifact.")
    shutil.copyfile(model, stage / "silero_vad.onnx")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from vllm_omni.engine.duplex.vad import SileroVADBackendProvider; "
                "SileroVADBackendProvider(model_path='silero_vad.onnx').get()"
            ),
        ],
        cwd=stage,
        check=True,
    )
    entry = stage / "vLive.py"
    entry.write_text(
        "import sys\n"
        "if '--check-vad' in sys.argv:\n"
        "    from apps.vlive.core.audio.speech import new_detector\n"
        "    detector = new_detector()\n"
        "    for _ in range(5): detector.mark(bytes(640))\n"
        "else:\n"
        "    from apps.vlive.platforms.macos.app import main\n"
        "    main()\n"
    )
    folder = "_sounddevice_data/portaudio-binaries"
    notice = Path(find_spec("sounddevice").origin).parent / folder / "README.md"
    cmd = [
        sys.executable,
        "-I",
        "-m",
        "PyInstaller",
        "--windowed",
        "--onedir",
        "--codesign-identity",
        identity,
        "--log-level=WARN",
        "--osx-bundle-identifier=org.vllm.vlive.prototype",
        "--add-data",
        f"{LIVE / 'contract.json'}:apps/vlive",
        "--add-data",
        f"{stage / 'silero_vad.onnx'}:apps/vlive/core/audio",
        "--add-data",
        f"{notice}:{folder}",
        "--additional-hooks-dir",
        str(LIVE / "platforms/macos/hooks"),
        "--hidden-import",
        "websockets.asyncio.client",
    ]
    env = {**os.environ, "PYINSTALLER_CONFIG_DIR": str(stage / "cache")}
    subprocess.run([*cmd, str(entry)], check=True, cwd=stage, env=env)
    app = stage / "dist/vLive.app"
    plist = app / "Contents/Info.plist"
    info = plistlib.loads(plist.read_bytes())
    info.update(plistlib.loads((Path(__file__).with_name("Info.plist")).read_bytes()))
    plist.write_bytes(plistlib.dumps(info))
    subprocess.run(["codesign", "--force", "--sign", identity, "--timestamp=none", str(app)], check=True)
    requirement = f'anchor apple generic and certificate leaf = H"{identity}"'
    subprocess.run(["codesign", "--verify", "--strict", "--deep", f"-R={requirement}", str(app)], check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), sys.argv[2])
