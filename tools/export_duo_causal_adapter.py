# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Export Duo 1.2/1.0 causal-base student LoRA from DCP and optionally run standalone load-check."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from vllm_omni.diffusion.models.duo.bundle import (
    DUO_EXPECTED_LORA_MODULES,
    DuoBundleError,
    DuoBundlePlan,
    resolve_duo_bundle,
    resolve_weights_subfolder,
    sha256_file,
)

BACKBONE_ARCH = "DuoPipeline"


def export_dcp_adapter(
    checkpoint: str | Path, backbone: str | Path, output: str | Path, *, verify_hashes: bool = True
) -> DuoBundlePlan:
    """Validate a Duo causal-base bundle and export all 635 student FP32 LoRA tensors."""
    import torch
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    plan = resolve_duo_bundle(checkpoint, verify_hashes=verify_hashes, require_duplex_assets=False)
    for fname in ("config.json", "model.safetensors.index.json"):
        target = Path(backbone) / fname
        if not target.is_file() or sha256_file(target) != sha256_file(plan.backbone_dir / fname):
            raise ValueError(f"Duo DCP backbone mismatch or missing required file: {target}")

    expected = {"role_embeddings.weight"} | {
        f"{n}.lora_{s}.default.weight" for n in DUO_EXPECTED_LORA_MODULES for s in ("A", "B")
    }
    prefix, reader = "models.student.", FileSystemReader(plan.dcp_dir)
    selected = {
        k.removeprefix(prefix): v for k, v in reader.read_metadata().state_dict_metadata.items() if k.startswith(prefix)
    }
    if selected.keys() != expected:
        miss, extra = sorted(expected - selected.keys())[:4], sorted(selected.keys() - expected)[:4]
        raise ValueError(f"Duo DCP adapter inventory mismatch (expected 635): missing={miss}, extra={extra}")
    if any(not isinstance(e, TensorStorageMetadata) or e.properties.dtype != torch.float32 for e in selected.values()):
        raise ValueError("Duo DCP adapter tensors must be FP32")

    tensors = {prefix + n: torch.empty(e.size, dtype=torch.float32, device="cpu") for n, e in selected.items()}
    load(tensors, storage_reader=reader, no_dist=True)

    rank, hidden, exported = plan.lora_rank, int(plan.geometry["hidden_size"]), {}
    for full_name, value in tensors.items():
        short = full_name.removeprefix(prefix)
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Duo DCP tensor must be finite FP32: {short}")
        if (
            (short == "role_embeddings.weight" and tuple(value.shape) != (2, hidden))
            or (short.endswith(".lora_A.default.weight") and (value.ndim != 2 or value.shape[0] != rank))
            or (short.endswith(".lora_B.default.weight") and (value.ndim != 2 or value.shape[1] != rank))
        ):
            raise ValueError(f"Invalid exported tensor shape for {short}: {tuple(value.shape)}")
        exported[short] = value

    metadata = {
        "checkpoint_id": plan.release_name,
        "stage": plan.stage,
        "flow_shift": str(plan.flow_shift),
        "sampling_steps": str(plan.sampling_steps),
        "rank": str(plan.lora_rank),
        "alpha": str(plan.lora_alpha),
        "role_embedding": "false",
        "layout": "diffusers_split_qkv",
        "source_manifest_sha256": plan.complete_manifest_sha256,
    }
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    try:
        save_file(exported, str(tmp_output), metadata=metadata)
        os.replace(tmp_output, out_path)
    except Exception:
        tmp_output.unlink(missing_ok=True)
        raise
    return plan


def check_realization_load(
    model: str | Path,
    adapter: str | Path,
    *,
    deploy_config: str | Path = "vllm_omni/deploy/duo_causal.yaml",
    tensor_parallel_size: int = 1,
    verify_hashes: bool = True,
) -> DuoBundlePlan:
    """Run standalone Realization load verification without mutating the source bundle."""
    import yaml  # type: ignore[import-untyped]

    from vllm_omni.entrypoints.omni import Omni

    if not (adapter_path := Path(adapter)).is_file():
        raise FileNotFoundError(f"adapter not found: {adapter_path}")
    plan = resolve_duo_bundle(model, verify_hashes=verify_hashes, require_duplex_assets=False)
    deploy = yaml.safe_load(Path(deploy_config).read_text(encoding="utf-8"))
    stages = deploy.get("stages") or []
    if len(stages) != 1 or stages[0].get("stage_id") != 0:
        raise ValueError(f"Standalone Realization deploy config must define a single stage 0: {deploy_config}")

    with TemporaryDirectory(prefix="duo-backbone-") as tmp_dir:
        tmp, staged_model = Path(tmp_dir), Path(tmp_dir) / "model"
        staged_model.mkdir()
        cfg = json.loads((plan.weights_dir / "config.json").read_bytes())
        cfg.pop("model_type", None)
        cfg["architectures"] = [BACKBONE_ARCH]
        (staged_model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if (sub := resolve_weights_subfolder(plan.weights_dir)) is not None:
            (staged_model / sub).symlink_to(plan.weights_dir.absolute() / sub, target_is_directory=True)
        else:
            for src in plan.weights_dir.absolute().iterdir():
                if src.name.endswith((".safetensors", ".index.json")):
                    (staged_model / src.name).symlink_to(src)

        s0 = stages[0]
        s0.update(
            model=str(staged_model),
            model_class_name=BACKBONE_ARCH,
            step_execution=True,
            tensor_parallel_size=tensor_parallel_size,
            devices=",".join(map(str, range(tensor_parallel_size))),
        )
        s0.setdefault("model_config", {}).setdefault("duo", {}).update(
            bundle_root=str(plan.root.resolve()),
            verify_bundle_hashes=verify_hashes,
            checkpoint_id=plan.release_name,
            source_manifest_sha256=plan.complete_manifest_sha256,
            adapter_path=str(adapter_path.resolve()),
            adapter_manifest_path=str(plan.complete_manifest_path),
            sampling_stage=plan.stage,
            sampling_steps=plan.sampling_steps,
            flow_shift=plan.flow_shift,
        )
        (staged_deploy := tmp / "deploy.yaml").write_text(yaml.safe_dump(deploy, sort_keys=False), encoding="utf-8")
        engine = Omni(model=str(staged_model), deploy_config=str(staged_deploy), disable_log_stats=True)
        try:
            if (sc := getattr(engine, "stage_configs", None) or ()) and (
                arch := getattr(getattr(sc[0], "diffusion_config", None), "model_class_name", None)
            ) not in (None, BACKBONE_ARCH):
                raise RuntimeError(f"Expected {BACKBONE_ARCH}, resolved {arch!r}")
        finally:
            engine.close()
    return plan


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="Duo causal-base root, realization/, or realization/dcp/")
    p.add_argument("target", type=Path, help="Backbone dir (export) or existing adapter path (with --check-load)")
    p.add_argument("output", type=Path, nargs="?", help="Output adapter safetensors path when exporting with backbone")
    p.add_argument("--check-load", action="store_true", help="Verify standalone Realization load after/without export")
    p.add_argument("--deploy-config", default="vllm_omni/deploy/duo_causal.yaml")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--no-verify-hashes", action="store_true")
    args = p.parse_args(argv)
    if args.output is not None:
        backbone: Path | None = args.target
        output = args.output
    elif args.check_load:
        backbone, output = None, args.target
    else:
        p.error("backbone and output paths are required unless --check-load is specified")
    try:
        if backbone is not None:
            export_dcp_adapter(args.checkpoint, backbone, output, verify_hashes=not args.no_verify_hashes)
        if args.check_load:
            check_realization_load(
                args.checkpoint,
                output,
                deploy_config=args.deploy_config,
                tensor_parallel_size=args.tensor_parallel_size,
                verify_hashes=not args.no_verify_hashes,
            )
    except DuoBundleError as exc:
        raise SystemExit(f"invalid Duo causal-base bundle: {exc}") from exc


if __name__ == "__main__":
    main()
