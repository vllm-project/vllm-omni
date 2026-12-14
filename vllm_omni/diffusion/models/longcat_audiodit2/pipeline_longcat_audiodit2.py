# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Load a merged LongCat checkpoint and synthesize one waveform per request."""

from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torchaudio.functional import resample
from transformers import AutoTokenizer

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

if TYPE_CHECKING:
    from longcat_audiodit import LongCatAudioDiT
    from transformers import PreTrainedTokenizerBase


def load_longcat_checkpoint(
    checkpoint: str | Path,
    device: torch.device,
) -> tuple["LongCatAudioDiT", "PreTrainedTokenizerBase"]:
    """Restore UMT5 weight sharing and non-persistent RoPE buffers for Transformers 5."""
    path = Path(checkpoint)
    if not (path / "config.json").is_file():
        raise ValueError("Pass a downloaded LongCat-AudioDiT2-AR-2.5B dmdr/ or nft/ checkpoint directory.")

    try:
        from longcat_audiodit import LongCatAudioDiT, LongCatAudioDiTConfig
    except ModuleNotFoundError as exc:
        if exc.name != "longcat_audiodit":
            raise
        raise ImportError("Install the pinned LongCat runtime using the A3 deployment recipe.") from exc

    class LongCatTransformers5(LongCatAudioDiT):
        _tied_weights_keys = {
            "text_encoder.encoder.embed_tokens.weight": "text_encoder.shared.weight",
        }

    config = LongCatAudioDiTConfig.from_pretrained(path, local_files_only=True)
    if config.architecture != "ar" or not config.synthesis or not config.merged:
        raise ValueError("Expected a merged LongCat-AudioDiT2 AR checkpoint with the text encoder and WavVAE.")

    with torch.device("cpu"):
        model = LongCatTransformers5.from_pretrained(path, config=config, dtype=torch.float32, local_files_only=True)
        transformer = model.generator.transformer
        rotary = transformer.rotary_embed
        transformer.rotary_embed = type(rotary)(rotary.dim, rotary.max_position_embeddings, rotary.base, device="cpu")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model.eval().to(device), tokenizer


class LongCatAudioDiT2Pipeline(nn.Module):
    """Run the official LongCat sampler on a single FP32 device."""

    support_audio_output = True
    audio_sample_rate = 24000
    dummy_run_num_frames = 0
    weights_sources = ()

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        if od_config.parallel_config.world_size != 1 or od_config.dtype != torch.float32:
            raise ValueError("LongCat-AudioDiT2 requires one device and float32.")
        self.checkpoint = od_config.model
        self.device = get_local_device()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the local checkpoint via Transformers and report the loaded parameter names."""
        self.model, self.tokenizer = load_longcat_checkpoint(self.checkpoint, self.device)
        return set(dict(self.named_parameters()))

    @torch.inference_mode()
    def forward(self, batch: DiffusionRequestBatch) -> list[DiffusionOutput]:
        """Synthesize text with optional reference audio and a request-local seed."""
        outputs = []
        for request in batch.requests:
            prompt = request.prompt
            if isinstance(prompt, str):
                prompt = {"input": prompt}
            text = prompt.get("input", prompt.get("prompt"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError("LongCat-AudioDiT2 requires non-empty text.")

            audio = None
            if (reference := prompt.get("ref_audio")) is not None:
                samples, sample_rate = reference
                target_rate = self.model.config.hparams["sampling_rate"]
                with torch.device("cpu"):
                    audio = torch.as_tensor(samples, dtype=torch.float32)
                    if sample_rate != target_rate:
                        audio = resample(audio, sample_rate, target_rate)

            seed = request.sampling_params.seed
            if seed is None:
                generator = request.sampling_params.generator
                if not isinstance(generator, torch.Generator):
                    raise ValueError("LongCat-AudioDiT2 requires a resolved seed or a single generator.")
                seed = generator.initial_seed()
            npu = self.device.type == "npu"
            rng_scope = torch.random.fork_rng(devices=[self.device.index], device_type="npu") if npu else nullcontext()
            with rng_scope:
                if npu:
                    torch.get_device_module(self.device).manual_seed(seed)
                result = self.model.synthesize(
                    text,
                    tokenizer=self.tokenizer,
                    prompt_audio=audio,
                    prompt_text=prompt.get("ref_text"),
                    seed=seed,
                )
            outputs.append(DiffusionOutput(output=result.waveform.float().cpu()))
        return outputs
