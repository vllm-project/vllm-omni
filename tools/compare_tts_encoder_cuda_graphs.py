#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the encoder graph contracts discussed in vllm-omni issue #11525.

Run from the Omni checkout in an installed CUDA environment:
    CUDA_VISIBLE_DEVICES=0 python -m tools.compare_tts_encoder_cuda_graphs

The default uses seeded small encoders and the serving graph implementations.
Local safetensors checkpoints are optional. No TTS server or model download
is needed. The checks cover encoder outputs, not generated speech or speed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.ming3_tts.prompt_encoder_graph import PaddedBucketGraphs


def load_parameters(checkpoint: Path, modules: dict[str, torch.nn.Module]) -> None:
    from safetensors import safe_open

    params = {
        f"{prefix}.{name}": param for prefix, module in modules.items() for name, param in module.named_parameters()
    }
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = sorted({checkpoint / weight_map[name] for name in params.keys() & weight_map.keys()})
    else:
        shards = sorted(checkpoint.glob("*.safetensors"))
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as weights:
            for name in params.keys() & weights.keys():
                params.pop(name).copy_(weights.get_tensor(name))
    if params:
        raise ValueError(f"{checkpoint}: missing weights ({len(params)}), first five: {sorted(params)[:5]}")


def make_ming3(checkpoint: Path | None, device: torch.device):
    from vllm_omni.model_executor.models.common.ming.aggregator import Aggregator
    from vllm_omni.model_executor.models.common.ming.audio_vae import AudioVAE, AudioVAEConfig

    if checkpoint is None:
        backbone = {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 4096,
            "sliding_window": 8,
            "use_sliding_window": True,
            "max_window_layers": 0,
            "vocab_size": 1,
            "_attn_implementation": "sdpa",
        }
        audio = AudioVAEConfig(
            sample_rate=800,
            enc_kwargs={"backbone": backbone, "input_dim": 16, "hop_size": 16, "latent_dim": 8},
            patch_size=4,
        )
        flow_patch, latent_dim, llm_hidden = 1, 8, 48
        projection_config = {"hidden_size": 64, "depth": 2, "num_heads": 2}
        sample_rate = audio.sample_rate
    else:
        from vllm_omni.model_executor.models.ming3_tts.config_ming3_tts import Ming3TTSConfig, Ming3TTSRuntimeConfig

        config = Ming3TTSConfig(**json.loads((checkpoint / "config.json").read_text()))
        runtime = Ming3TTSRuntimeConfig.from_hf_config(config)
        audio = runtime.audio_tokenizer_config
        flow_patch, latent_dim, llm_hidden = runtime.patch_size, runtime.latent_dim, runtime.llm_hidden_size
        projection_config = runtime.aggregator_config
        sample_rate = runtime.sample_rate

    encoder = AudioVAE(audio, build_decoder=False).encoder
    projection = Aggregator(in_channels=latent_dim, llm_input_dim=llm_hidden, **projection_config)
    if checkpoint is not None:
        load_parameters(checkpoint, {"audio.encoder": encoder, "linear_proj_audio": projection})
    for block in projection.blocks:
        block.attn.short_attention = True
        block.mlp.fused_gelu = True
    encoder = encoder.to(device=device, dtype=torch.bfloat16).eval()
    projection = projection.to(device=device, dtype=torch.bfloat16).eval()
    group_samples = int((float(sample_rate) / 12.5) * flow_patch)
    if group_samples != encoder.hop_size * encoder.patch_size:
        raise ValueError("Ming3 waveform bucket size does not match one AudioVAE output group")
    return encoder, projection, group_samples, (flow_patch, latent_dim)


def make_breeze(checkpoint: Path | None, device: torch.device):
    from transformers import T5Gemma2TextConfig
    from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2TextEncoder

    if checkpoint is None:
        config = T5Gemma2TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=16,
            layer_types=["sliding_attention", "full_attention"],
            dropout_rate=0.0,
        )
        hidden = 48
    else:
        from vllm_omni.model_executor.models.breeze_tts_2.configuration_breeze import BreezeConfig

        model_config = BreezeConfig(**json.loads((checkpoint / "config.json").read_text()))
        config, hidden = model_config.text_encoder_config, model_config.backbone_config.hidden_size

    config._attn_implementation = "sdpa"
    encoder = T5Gemma2TextEncoder(config)
    projection = torch.nn.Linear(config.hidden_size, hidden, bias=False)
    if checkpoint is None:
        encoder.embed_tokens.eoi_token_index = 17
        encoder.embed_tokens.eoi_embedding.fill_(0.4)
    else:
        load_parameters(checkpoint, {"text_encoder": encoder, "text_encoder_proj": projection})
    return (
        encoder.to(device=device, dtype=torch.bfloat16).eval(),
        projection.to(device=device, dtype=torch.bfloat16).eval(),
    )


class Checks:
    def __init__(self, atol: float, rtol: float) -> None:
        self.atol, self.rtol = atol, rtol
        self.max_abs_errors: dict[str, float] = {}
        self.borrowed_overwrite_max_abs: dict[str, float] = {}
        self.unpadded_eager_drift: dict[str, dict[str, float | int]] = {}

    def close(self, name: str, actual: torch.Tensor, expected: torch.Tensor, *, exact: bool = False) -> None:
        try:
            torch.testing.assert_close(actual, expected, atol=0 if exact else self.atol, rtol=0 if exact else self.rtol)
        except AssertionError as exc:
            raise AssertionError(f"{name}: {exc}") from exc
        self.max_abs_errors[name] = (actual.float() - expected.float()).abs().max().item()

    def rows(self, name: str, actual: list[torch.Tensor], expected: list[torch.Tensor], *, exact: bool = False) -> None:
        for row, (got, want) in enumerate(zip(actual, expected, strict=True)):
            self.close(f"{name}.row{row}", got, want, exact=exact)

    def record_unpadded_drift(self, name: str, padded: list[torch.Tensor], unpadded: list[torch.Tensor]) -> None:
        for row, (left, right) in enumerate(zip(padded, unpadded, strict=True)):
            left, right = left.float(), right.float()
            self.unpadded_eager_drift[f"{name}.row{row}"] = {
                "max_abs": (left - right).abs().max().item(),
                "outside_tolerance": (~torch.isclose(left, right, atol=self.atol, rtol=self.rtol)).sum().item(),
                "elements": left.numel(),
            }


def check_ming3_bucket(
    name: str,
    graphs: PaddedBucketGraphs,
    eager: Callable[[torch.Tensor], torch.Tensor],
    inputs: tuple[torch.Tensor, torch.Tensor],
    checks: Checks,
) -> None:
    """Check parity and observe the borrowed output over two replays of one bucket."""
    expected_a, expected_b = [eager(value) for value in inputs]
    first = graphs(inputs[0])
    if first is None:
        raise AssertionError(f"{name}: first input unexpectedly missed its CUDA graph")
    checks.close(f"{name}.a_vs_eager", first, expected_a)
    owned_a = first.clone()
    snapshot_a = owned_a.clone()

    second = graphs(inputs[1])
    if second is None:
        raise AssertionError(f"{name}: second input unexpectedly missed its CUDA graph")
    checks.close(f"{name}.b_vs_eager", second, expected_b)
    checks.close(f"{name}.owned_a_after_b", owned_a, snapshot_a, exact=True)
    if first.data_ptr() != second.data_ptr():
        raise AssertionError(f"{name}: A and B did not return views of the same bucket")
    prefix_b = second.narrow(graphs.out_dim, 0, first.shape[graphs.out_dim])
    checks.close(f"{name}.borrowed_a_now_contains_b", first, prefix_b, exact=True)
    overwrite = (first.float() - owned_a.float()).abs().max().item()
    if overwrite == 0:
        raise AssertionError(f"{name}: replay B did not change the borrowed output from A")
    checks.borrowed_overwrite_max_abs[name] = overwrite


def check_ming3(args: argparse.Namespace, device: torch.device, checks: Checks) -> dict[str, object]:
    from vllm_omni.model_executor.models.ming3_tts.packed_prompt_encoder import PACKED_GRAPH_CLIPS, PackedPromptEncoder
    from vllm_omni.model_executor.models.ming3_tts.prompt_encoder_graph import DEFAULT_BUCKET_GROUPS, PaddedBucketGraphs

    encoder, projection, group_samples, patch_shape = make_ming3(args.ming3_checkpoint, device)
    cpu_generator = torch.Generator().manual_seed(101)

    def waveform(samples: int) -> torch.Tensor:
        return (0.1 * torch.randn((1, samples), generator=cpu_generator)).bfloat16()

    packed = PackedPromptEncoder(encoder, max(DEFAULT_BUCKET_GROUPS) * group_samples // encoder.hop_size)
    wav_graphs = PaddedBucketGraphs(
        packed,
        torch.zeros((1, group_samples), device=device, dtype=torch.bfloat16),
        in_dim=1,
        in_unit=group_samples,
        out_dim=1,
        bucket_groups=(24, 32),
    )
    proj_graphs = PaddedBucketGraphs(
        projection,
        torch.zeros((1, *patch_shape), device=device, dtype=torch.bfloat16),
        in_dim=0,
        in_unit=1,
        out_dim=0,
        bucket_groups=(24, 32),
    )
    pool = torch.cuda.graph_pool_handle()
    wav_graphs.capture(pool)
    proj_graphs.capture(pool)

    groups = (19, 23)
    clips = tuple(waveform(count * group_samples).to(device) for count in groups)
    check_ming3_bucket("ming3.single", wav_graphs, packed, clips, checks)
    patches = tuple(
        torch.randn((count, *patch_shape), generator=cpu_generator).to(device=device, dtype=torch.bfloat16)
        for count in groups
    )
    check_ming3_bucket("ming3.projection", proj_graphs, projection, patches, checks)
    if wav_graphs(clips[0][:, :-1]) is not None or wav_graphs(waveform(33 * group_samples).to(device)) is not None:
        raise AssertionError("Ming3 single-clip helper accepted a misaligned input or unsupported bucket")

    packed.capture_graphs(torch.cuda.graph_pool_handle())
    if 512 not in packed._packed_graphs:
        raise AssertionError("Ming3 packed-frame bucket 512 was not captured")
    captured = packed._packed_graphs[512]
    graph, static_frames, static_long, static_int, _ = captured
    if not isinstance(graph, torch.cuda.CUDAGraph):
        raise AssertionError("Ming3 packed-frame bucket 512 has no CUDA graph")
    packed_frames = ((37, 69), (79, 33))
    batches = [[waveform(frames * encoder.hop_size) for frames in batch] for batch in packed_frames]
    del packed._packed_graphs[512]
    try:
        unpadded_a, unpadded_b = (packed.encode_clips(batch) for batch in batches)
    finally:
        packed._packed_graphs[512] = captured

    def compare_packed(name: str, batch: list[torch.Tensor], unpadded: list[torch.Tensor]) -> list[torch.Tensor]:
        actual = packed.encode_clips(batch)
        eager = packed._packed_forward(static_frames, static_long, static_int, PACKED_GRAPH_CLIPS)
        group_counts = [-(-(clip.numel() // encoder.hop_size) // packed.patch) for clip in batch]
        expected = [row.unsqueeze(0) for row in eager[: sum(group_counts)].split(group_counts)]
        checks.rows(f"ming3.packed.{name}_vs_padded_eager", actual, expected)
        checks.record_unpadded_drift(f"ming3.packed.{name}", expected, unpadded)
        return actual

    owned_a = compare_packed("a", batches[0], unpadded_a)
    snapshots = [row.clone() for row in owned_a]
    compare_packed("b", batches[1], unpadded_b)
    checks.rows("ming3.packed.a_after_b", owned_a, snapshots, exact=True)
    return {"groups": groups, "single_and_projection_bucket": 24, "packed_frames": packed_frames, "packed_bucket": 512}


def check_breeze(args: argparse.Namespace, device: torch.device, checks: Checks) -> dict[str, object]:
    from vllm_omni.model_executor.models.breeze_tts_2.text_encoder_graph import BreezeTextEncoderGraph

    encoder, projection = make_breeze(args.breeze_checkpoint, device)
    graph = BreezeTextEncoderGraph(encoder, projection, size=64, batch_size=2)
    if not isinstance(graph.graph, torch.cuda.CUDAGraph):
        raise AssertionError("Breeze did not capture a CUDA graph")

    lengths = ((47, 61), (58, 37))
    generator = torch.Generator().manual_seed(102)
    vocab = encoder.embed_tokens.weight.shape[0]
    batches = [[torch.randint(1, min(vocab, 64), (n,), generator=generator) for n in batch] for batch in lengths]
    eoi = encoder.embed_tokens.eoi_token_index
    if 0 <= eoi < vocab:
        for batch in batches:
            for prompt in batch:
                prompt[3] = eoi

    def unpadded_eager(batch: list[torch.Tensor]) -> list[torch.Tensor]:
        return [projection(encoder(input_ids=prompt[None].to(device)).last_hidden_state)[0] for prompt in batch]

    batch_a, batch_b = batches
    captured, static_output = graph.graph, graph.output
    graph.graph = None
    try:
        expected_a, expected_b = (graph.run_batch(batch) for batch in batches)
    finally:
        graph.graph, graph.output = captured, static_output

    actual_a = graph.run_batch(batch_a)
    checks.rows("breeze.a_vs_padded_eager", actual_a, expected_a)
    snapshots = [output.clone() for output in actual_a]
    actual_b = graph.run_batch(batch_b)
    checks.rows("breeze.b_vs_padded_eager", actual_b, expected_b)
    checks.rows("breeze.a_after_b", actual_a, snapshots, exact=True)
    checks.rows("breeze.a_after_b_vs_padded_eager", actual_a, expected_a)
    checks.rows("breeze.replay_a_again", graph.run_batch(batch_a), expected_a)
    checks.record_unpadded_drift("breeze.a", expected_a, unpadded_eager(batch_a))
    checks.record_unpadded_drift("breeze.b", expected_b, unpadded_eager(batch_b))
    return {
        "batch_lengths": lengths,
        "bucket": 64,
        "sliding_window": encoder.config.sliding_window,
        "eoi_injected": 0 <= eoi < vocab,
    }


def source_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("both", "ming3", "breeze"), default="both")
    parser.add_argument("--ming3-checkpoint", type=Path, help="Local Ming-3.0-TTS safetensors snapshot")
    parser.add_argument("--breeze-checkpoint", type=Path, help="Local Breeze-TTS-2 safetensors snapshot")
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--json-out", type=Path, help="Write the result as standalone JSON")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value >= 0 for value in (args.atol, args.rtol)):
        parser.error("--atol and --rtol must be finite and nonnegative")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("an NVIDIA CUDA environment is required")
    device = torch.device("cuda")
    torch.manual_seed(42)
    checks = Checks(args.atol, args.rtol)
    report = {
        "status": "passed",
        "omni_commit": source_commit(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": importlib.metadata.version("vllm"),
        "transformers": importlib.metadata.version("transformers"),
        "dtype": "bfloat16",
        "seed": 42,
        "atol": args.atol,
        "rtol": args.rtol,
        "models": {},
        "max_abs_errors": checks.max_abs_errors,
        "borrowed_overwrite_max_abs": checks.borrowed_overwrite_max_abs,
        "unpadded_eager_drift": checks.unpadded_eager_drift,
    }
    if args.model in ("both", "ming3"):
        report["models"]["ming3"] = {
            "weights": str(args.ming3_checkpoint or "seeded_small_model"),
            **check_ming3(args, device, checks),
        }
    if args.model in ("both", "breeze"):
        report["models"]["breeze"] = {
            "weights": str(args.breeze_checkpoint or "seeded_small_model"),
            **check_breeze(args, device, checks),
        }
    output = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
