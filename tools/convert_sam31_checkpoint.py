#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Convert Meta's facebook/sam3.1 checkpoint into a directory ``vllm serve`` can load.

The hub repo ships ``config.json``, the tokenizer files and ``sam3.1_multiplex.pt``; the SAM 3
loader reads safetensors, not the ``.pt``. All tensors (detector, tracker and neck) are saved
unchanged, so ``vllm serve <out> --omni`` selects the multiplex tracker. The tokenizer files
are copied from the same snapshot. The checkpoint is read the way Meta's builder reads it:
https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/sam3/model_builder.py#L1053-L1057

    python tools/convert_sam31_checkpoint.py --sam31 <facebook/sam3.1 snapshot> --out <out dir>
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

CHECKPOINT = "sam3.1_multiplex.pt"
TOKENIZER_FILES = (
    "merges.txt",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sam31", type=Path, required=True, help="facebook/sam3.1 snapshot directory")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()

    sources = [args.sam31 / CHECKPOINT, args.sam31 / "config.json", *(args.sam31 / name for name in TOKENIZER_FILES)]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        parser.error("missing input files: " + ", ".join(missing))

    state = torch.load(sources[0], map_location="cpu", weights_only=True)
    state = {name: tensor.contiguous() for name, tensor in state.get("model", state).items()}
    if not any(name.startswith("tracker.model.") for name in state):
        parser.error(f"{sources[0]} has no tracker.model.* tensors; it is not a SAM 3.1 multiplex checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    converted = args.out / "sam3.1_multiplex.safetensors"
    save_file(state, str(converted))
    converted.chmod(0o644)  # save_file creates 0600; the other files are 0644 and a mount may run as another user
    for path in sources[1:]:
        shutil.copy(path, args.out / path.name)
    digest = hashlib.sha256()
    with converted.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    print(f"{len(state)} tensors saved to {converted}")
    print(f"sha256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
