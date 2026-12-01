# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Convert pyannote/speaker-diarization-3.1 into a directory ``--diarizer`` loads.

The pipeline repository holds only ``config.yaml``; its segmentation and
embedding models are separate gated repositories whose ``pytorch_model.bin``
files are Lightning checkpoints that pickle pyannote.audio objects. This
script reads their tensors without pyannote.audio and writes
``config.json`` + ``model.safetensors``::

    python -m vllm_omni.model_executor.models.pyannote_diarization.convert_checkpoint \\
        --output /models/pyannote-diarization-3.1

Accept the user conditions of the three repositories on the Hugging Face Hub
and log in (``hf auth login``) first.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import save_file

from vllm_omni.transformers_utils.repo_utils import hf_api

from .configuration_pyannote_diarization import PyannoteDiarizationConfig

DEFAULT_PIPELINE = "pyannote/speaker-diarization-3.1"
# Training metadata the checkpoints pickle next to their tensors.
_METADATA_PACKAGES = ("pyannote", "pytorch_lightning", "lightning_fabric")


class _Metadata:
    """Placeholder for a pickled pyannote/Lightning object or enum; its value is dropped."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _Metadata:
        return super().__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass


def _state_dict(repo_id: str) -> dict[str, torch.Tensor]:
    path = hf_api().hf_hub_download(repo_id, "pytorch_model.bin")
    names = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    allowed: list[Any] = []
    for name in names:
        if name.split(".")[0] in _METADATA_PACKAGES:
            allowed.append((type(name.rsplit(".", 1)[-1], (_Metadata,), {}), name))
        elif name == "torch.torch_version.TorchVersion":
            allowed.append(torch.torch_version.TorchVersion)
        else:
            raise ValueError(f"{repo_id}: unexpected object {name!r} in the checkpoint")
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["state_dict"]


def segmentation_weights(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """segmentation-3.0 names -> ``PyanNet`` names (SincNet's first conv is the sinc filterbank)."""
    out = {}
    for key, value in state.items():
        key = key.replace("sincnet.conv1d.0.filterbank.", "sincnet.sinc.")
        if key.startswith("sincnet.conv1d."):
            index = int(key.split(".")[2])
            key = key.replace(f"sincnet.conv1d.{index}.", f"sincnet.conv1d.{index - 1}.")
        out[f"segmentation.{key}"] = value
    return out


def embedding_weights(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """wespeaker-voxceleb-resnet34-LM names -> ``ResNet34`` names."""
    return {f"embedding.{k.removeprefix('resnet.')}": v for k, v in state.items() if k.startswith("resnet.")}


def convert(pipeline: str, output: Path, revision: str | None = None) -> None:
    with open(hf_api().hf_hub_download(pipeline, "config.yaml", revision=revision), encoding="utf-8") as f:
        pipeline_config = yaml.safe_load(f)
    params = pipeline_config["pipeline"]["params"]
    clustering = pipeline_config["params"]["clustering"]
    if clustering.get("method", "centroid") != "centroid":
        raise ValueError(f"only centroid clustering is supported, {pipeline} uses {clustering['method']!r}")

    weights = {
        **segmentation_weights(_state_dict(params["segmentation"])),
        **embedding_weights(_state_dict(params["embedding"])),
    }
    output.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in weights.items()}, str(output / "model.safetensors"))
    config = PyannoteDiarizationConfig(
        clustering_threshold=clustering["threshold"],
        min_cluster_size=clustering["min_cluster_size"],
        torch_dtype="float32",
    )
    config.save_pretrained(str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pipeline", default=DEFAULT_PIPELINE, help="pyannote pipeline repository on the Hugging Face Hub"
    )
    parser.add_argument("--revision", default=None, help="pipeline repository revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.pipeline, args.output, args.revision)


if __name__ == "__main__":
    main()
