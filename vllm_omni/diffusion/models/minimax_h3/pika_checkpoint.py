# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The merged Pika NVFP4 release, using H3's packed projection loaders."""

import json
from dataclasses import dataclass
from pathlib import Path

from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy, resolve_offload
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_extras.pika_h3 import PIKA_NVFP4_MODEL_ID, PIKA_NVFP4_REVISION

from .pika import PIKA_BASE_REVISION, PikaSpec

PIKA_MERGED_MARKER = "pika_h3_flex_merged.json"
_ADAPTER_DIGESTS = {
    "fl2va": "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327",
    "ref2va": "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5",
}


@dataclass(frozen=True)
class PikaNVFP4Checkpoint:
    root: Path
    spec: PikaSpec
    native_base: str | None = None

    name = "Pika NVFP4 QAD"

    @property
    def partition(self) -> str:
        return self.spec.task

    @property
    def transformer_component(self) -> str:
        return "transformer_ref" if self.partition == "ref2va" else "transformer"

    @classmethod
    def resolve(
        cls, model: str, *, task_type: str | None, revision: str | None, native_base: str | None = None
    ) -> "PikaNVFP4Checkpoint | None":
        root = Path(model)
        if model.rstrip("/") != PIKA_NVFP4_MODEL_ID and not (root / PIKA_MERGED_MARKER).is_file():
            return None
        task = str(task_type or "auto").lower()
        if task not in {"auto", "t2va", "fl2va", "ref2va"}:
            raise ValueError("Pika NVFP4 requires one task partition: fl2va or ref2va")
        task = "ref2va" if task == "ref2va" else "fl2va"
        component = "transformer_ref" if task == "ref2va" else "transformer"
        if not root.is_dir():
            root = Path(
                download_weights_from_hf_specific(
                    model_name_or_path=PIKA_NVFP4_MODEL_ID,
                    cache_dir=None,
                    allow_patterns=[
                        PIKA_MERGED_MARKER,
                        f"{component}/**",
                        "text_encoder/**",
                        "tokenizer/**",
                        "processor/**",
                        "vae_decoder_nvfp4/**",
                        "LICENSE",
                        "NOTICE",
                        "licenses/**",
                    ],
                    revision=revision or PIKA_NVFP4_REVISION,
                    require_all=True,
                )
            )
        marker = json.loads((root / PIKA_MERGED_MARKER).read_text())
        if marker.get("format_version") != 1:
            raise ValueError("Unsupported Pika merged-checkpoint format")
        entry = marker.get("merged", {}).get(task, {})
        expected = {"trunk": component, "release_id": f"pika-flex-{task}-v1", "adapter_sha256": _ADAPTER_DIGESTS[task]}
        if entry != expected:
            raise ValueError(f"Pika NVFP4 {task} must identify its original merged adapter")
        if not (root / component / "nvfp4_weights.safetensors").is_file():
            raise ValueError(f"Pika NVFP4 is missing {component}/nvfp4_weights.safetensors")
        return cls(root, PikaSpec(task=task, sha256=_ADAPTER_DIGESTS[task]), native_base)

    def release_metadata(self) -> dict[str, object]:
        return {
            "partition": self.partition,
            "tasks": ["ref2va"] if self.partition == "ref2va" else ["t2va", "fl2va"],
            "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            "base_schedule": list(self.spec.base_schedule),
        }

    def resolve_native_vaes(self, model_root: Path) -> Path:
        del model_root
        subdir = "Ref2VA" if self.partition == "ref2va" else "FL2VA"
        if self.native_base is not None:
            base = Path(self.native_base)
            return base if base.name == subdir else base / subdir
        root = download_weights_from_hf_specific(
            model_name_or_path="MiniMaxAI/MiniMax-H3",
            cache_dir=None,
            allow_patterns=[f"{subdir}/video_vae/**", f"{subdir}/audio_vae/**"],
            revision=PIKA_BASE_REVISION,
            require_all=True,
        )
        return Path(root) / subdir

    def check_serving_contract(self, *, partition: str, od_config) -> None:
        if partition != self.partition:
            raise ValueError(f"Pika NVFP4 requires its {self.partition} partition")
        if od_config.quantization_config is not None:
            raise ValueError("Pika NVFP4 contains packed weights; remove the quantization override")
        if (od_config.additional_config or {}).get("minimax_h3_reference_numerics", False):
            raise ValueError("Pika NVFP4 cannot use BF16 reference numerics")
        offload = resolve_offload(od_config)
        if offload.strategy is not OffloadStrategy.NONE and offload.offloads(DIT_COMPONENT):
            raise ValueError("Pika NVFP4 does not support DiT offload")
