# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The wheel also ships Windows DLLs. Include only the macOS backend."""

from importlib.util import find_spec
from pathlib import Path

folder = "_sounddevice_data/portaudio-binaries"
library = Path(find_spec("sounddevice").origin).parent / folder / "libportaudio.dylib"
binaries = [(str(library), folder)]
