# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Kimi-Audio dual-stream AR forward, weight loading, and input encoding."""

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.distributed import get_pp_group
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.worker_v2.omni_sampler import OmniSampler

from .audio_processing import CHUNK_SAMPLES, SAMPLE_RATE, SAMPLES_PER_TOKEN, KimiAudioWhisperInputs
from .prompt import KimiAudioEncodedAudio, KimiAudioPreparedInput, KimiAudioSpecialTokens
from .sampling import KimiAudioSamplingParams, sample_kimi_audio_step, scheduler_token_id

if TYPE_CHECKING:
    from transformers import WhisperFeatureExtractor
    from vllm.config import VllmConfig
    from vllm.model_executor.models.kimi_audio import KimiAudioWhisperEncoder
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_omni.model_executor.models.common.whisper_vq import WhisperVQEncoder
    from vllm_omni.model_executor.models.output_templates import OmniOutput


class KimiAudioInputEncoder(torch.nn.Module):
    """Own the GLM tokenizer and continuous audio encoder inside the AR worker.

    Construction does not import vLLM, read checkpoints, or allocate model
    weights. When audio input is enabled, the enclosing AR model must call
    ``load_glm_weights`` and ``load_whisper_weights`` from its weight-loading
    hook, before memory profiling and KV-cache allocation. Deployments without
    audio input can omit both; audio-text history alone does not need Whisper.
    The enclosing vLLM loader also performs normal weight postprocessing.
    """

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.audio_tokenizer: WhisperVQEncoder | None = None
        self.glm_feature_extractor: WhisperFeatureExtractor | None = None
        self._glm_tokenizer_path: Path | None = None
        self._glm_loaded_weights: set[str] = set()
        self.whisper_encoder: KimiAudioWhisperEncoder | None = None
        self._whisper_loaded_weights: set[str] = set()

    def load_glm_weights(self, tokenizer_path: str) -> set[str]:
        """Load the internal WhisperVQ encoder from a local GLM-4-Voice snapshot.

        The enclosing model resolves the GLM checkpoint separately from the
        Kimi LLM checkpoint. Keep the checkpoint's FP32 tensors, independently
        of the LLM dtype. Returned weight names are relative to this input
        module, as with ``load_whisper_weights``.
        """
        path = Path(tokenizer_path).expanduser().resolve()
        if self.audio_tokenizer is not None:
            if path != self._glm_tokenizer_path:
                raise ValueError("This input encoder already holds a different GLM checkpoint")
            return set(self._glm_loaded_weights)
        if not path.is_dir():
            raise ValueError("GLM tokenizer_path must be a resolved local checkpoint directory")

        from safetensors.torch import load_file
        from transformers import WhisperConfig, WhisperFeatureExtractor

        from vllm_omni.model_executor.models.common.whisper_vq import WhisperVQEncoder

        config = WhisperConfig.from_pretrained(path, local_files_only=True)
        feature_extractor = WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)
        config.quantize_encoder_only = True
        # Construct on meta to avoid allocating/initializing the unused
        # post-quantization layers. Assignment preserves checkpoint dtypes.
        with torch.device("meta"):
            tokenizer = WhisperVQEncoder(
                config,
                causal_block_size=config.quantize_causal_block_size,
                preserve_padding=True,
            )
        stride = tokenizer.conv1.stride[0] * tokenizer.conv2.stride[0] * config.pooling_kernel_size
        if feature_extractor.sampling_rate != SAMPLE_RATE or stride * feature_extractor.hop_length != SAMPLES_PER_TOKEN:
            raise ValueError("Expected a GLM-4-Voice tokenizer with 16 kHz input and 12.5 Hz output")
        weights = load_file(str(path / "model.safetensors"))
        # EMA statistics belong to codebook training, not inference. Every
        # inference tensor must still match; do not silently skip model keys.
        weights.pop("ema_count", None)
        weights.pop("ema_weight", None)
        tokenizer.load_state_dict(weights, strict=True, assign=True)
        device = self.vllm_config.load_config.device or self.vllm_config.device_config.device
        tokenizer = tokenizer.to(device=device).eval()
        loaded = {f"audio_tokenizer.{name}" for name, _ in tokenizer.named_parameters()}
        self.audio_tokenizer = tokenizer
        self.glm_feature_extractor = feature_extractor
        self._glm_tokenizer_path = path
        self._glm_loaded_weights = loaded
        return set(loaded)

    def load_whisper_weights(self) -> set[str]:
        """Load once during worker initialization, with distributed state ready.

        Returned names are relative to this input module, for the enclosing
        model's loaded-weight bookkeeping. A failed load leaves no cached
        encoder, so it cannot accidentally be used with incomplete weights.
        """
        if self.whisper_encoder is not None:
            return set(self._whisper_loaded_weights)

        from vllm.model_executor.model_loader import DefaultModelLoader
        from vllm.model_executor.models.kimi_audio import KimiAudioWhisperEncoder
        from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
        from vllm.model_executor.models.whisper import _create_fake_bias_for_k_proj
        from vllm.utils.torch_utils import set_default_torch_dtype

        config = self.vllm_config
        load_device = config.load_config.device or config.device_config.device
        with set_default_torch_dtype(config.model_config.dtype), torch.device(load_device):
            encoder = KimiAudioWhisperEncoder(vllm_config=config, prefix=maybe_prefix(self.prefix, "whisper_encoder"))
        source = DefaultModelLoader.Source(
            model_or_path=config.model_config.model,
            revision=config.model_config.revision,
            subfolder="whisper-large-v3",
        )
        weights = DefaultModelLoader(config.load_config)._get_weights_iterator(source)
        # Whisper's k_proj has no bias, but the fused qkv_proj bias has a k
        # slice. Callers that reuse the encoder supply it as zeros (as glmasr).
        weights = _create_fake_bias_for_k_proj(weights, ".k_proj.weight")
        # Match vLLM's Kimi parent mapping; the reused encoder handles fused
        # Q/K/V loading itself. Whisper's text decoder is not an input encoder.
        mapper = WeightsMapper(
            orig_to_new_prefix={"model.encoder.": "", "model.decoder.": None, "proj_out.": None},
            orig_to_new_substr={".fc1.": ".mlp.fc1.", ".fc2.": ".mlp.fc2."},
        )
        loaded = encoder.load_weights(mapper.apply(weights))
        missing = set(dict(encoder.named_parameters())) - loaded
        if missing:
            raise ValueError(f"Missing Kimi-Audio Whisper weights: {sorted(missing)}")

        self.whisper_encoder = encoder.eval()
        self._whisper_loaded_weights = {f"whisper_encoder.{name}" for name in loaded}
        return set(self._whisper_loaded_weights)

    @torch.inference_mode()
    def encode_audio(
        self,
        waveform: np.ndarray,
        *,
        sampling_rate: int,
        whisper_inputs: KimiAudioWhisperInputs | None = None,
    ) -> KimiAudioEncodedAudio:
        """Encode one resolved recording for the prompt builder.

        ``audio`` messages provide CPU-prepared Whisper inputs; ``audio-text``
        history omits them and only needs GLM codes. This request path never
        loads models. Both encoders were prepared during worker initialization
        and are reused across recordings. Continuous features stay on Whisper's
        device.
        """
        if sampling_rate != SAMPLE_RATE:
            raise ValueError("Kimi-Audio expects audio resampled to 16000 Hz by the input layer")
        if waveform.ndim != 1 or waveform.size == 0 or not np.issubdtype(waveform.dtype, np.floating):
            raise ValueError("Expected a nonempty mono floating point waveform")
        if not np.isfinite(waveform).all():
            raise ValueError("Audio waveform must contain finite samples")
        token_lengths = tuple(
            (min(CHUNK_SAMPLES, waveform.size - start) - 1) // SAMPLES_PER_TOKEN + 1
            for start in range(0, waveform.size, CHUNK_SAMPLES)
        )
        whisper_encoder = self.whisper_encoder
        if whisper_inputs is not None:
            if whisper_encoder is None:
                raise RuntimeError("Load Whisper weights during worker initialization before encoding audio")
            if (
                whisper_inputs.token_lengths != token_lengths
                or whisper_inputs.input_features.ndim != 3
                or whisper_inputs.input_features.shape[0] != len(token_lengths)
            ):
                raise ValueError("Whisper inputs do not match the recording's chunk lengths")

        audio_tokenizer = self.audio_tokenizer
        feature_extractor = self.glm_feature_extractor
        if audio_tokenizer is None or feature_extractor is None:
            raise RuntimeError("Load GLM weights during worker initialization before encoding audio")

        # Preserve the official GLM flow: batch up to 128 consecutive 30 s
        # chunks, pad the waveform to the codec stride, and filter tokens only
        # after encoding. Whisper's full 30 s mel padding is a separate path.
        chunks = [
            waveform[start : start + CHUNK_SAMPLES].astype(np.float32, copy=False)
            for start in range(0, waveform.size, CHUNK_SAMPLES)
        ]
        weight = audio_tokenizer.conv1.weight
        conv_stride = audio_tokenizer.conv1.stride[0] * audio_tokenizer.conv2.stride[0]
        pooling = audio_tokenizer.config.pooling_kernel_size
        codes = []
        for start in range(0, len(chunks), 128):
            glm_features = feature_extractor(
                chunks[start : start + 128],
                sampling_rate=SAMPLE_RATE,
                return_attention_mask=True,
                return_tensors="pt",
                device=weight.device,
                padding="longest",
                pad_to_multiple_of=conv_stride * pooling * feature_extractor.hop_length,
            )
            outputs = audio_tokenizer(
                input_features=glm_features.input_features.to(device=weight.device, dtype=weight.dtype),
                attention_mask=glm_features.attention_mask.to(device=weight.device),
            )
            raw_codes = outputs.quantized_token_ids
            mask = glm_features.attention_mask[:, ::conv_stride][:, ::pooling].to(
                device=weight.device, dtype=torch.bool
            )
            if raw_codes is None or raw_codes.shape != mask.shape:
                raise ValueError("GLM codes do not match the padded feature mask")
            if raw_codes.dtype not in (torch.int32, torch.int64):
                raise ValueError("GLM must return integer codebook IDs")
            codes.extend(raw_codes[mask].tolist())
        if len(codes) != sum(token_lengths):
            raise ValueError("GLM code count does not match the recording's 12.5 Hz length")

        continuous_features = None
        if whisper_inputs is not None and whisper_encoder is not None:
            # Encode the complete padded mel, then crop and group four frames.
            weight = whisper_encoder.conv1.weight
            features = []
            for mel, length in zip(whisper_inputs.input_features, token_lengths):
                hidden = whisper_encoder(mel.unsqueeze(0).to(device=weight.device, dtype=weight.dtype))
                frame_count = length * 4
                if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] < frame_count:
                    raise ValueError("Whisper output has fewer frames than the recording requires")
                features.append(hidden[0, :frame_count].reshape(length, 4 * hidden.shape[-1]))
            continuous_features = torch.cat(features, dim=0)

        return KimiAudioEncodedAudio(codes=codes, continuous_features=continuous_features)


class KimiAudioARStage(torch.nn.Module, SupportsPP):
    """Own both output branches and load all three input/model checkpoints.

    Decoder layers are vLLM's Qwen3 layers with Qwen2 attention and follow Kimi's shared trunk and text/audio branches.
    Model Runner V2 samples both streams through ``mrv2_custom_sampler``.

    ``additional_config["kimi_audio"]["glm_tokenizer_path"]`` can point to an
    existing local GLM snapshot; otherwise loading resolves the pinned source.
    Construction itself does not fetch or load any checkpoint.
    """

    has_preprocess = True
    have_multimodal_outputs = True
    requires_request_sample_eligibility = True
    omni_pooler_payload_include_hidden = False
    # make_omni_output allocates each step's payload and sampling fills it.
    mm_outputs_fresh_per_step = True
    # preprocess adds the text stream to the runner's merged audio embeddings.
    # Without this, Model Runner V2 disables multimodal inputs for preprocess
    # models, and audio spans would be embedded as their placeholder IDs.
    preprocess_keeps_mm_inputs = True
    # The packed branch states are only needed for current-step logits. They
    # are not downstream conditioning and have width 2H, unlike the H-wide
    # model activations stored by Omni's full-prefix hidden-state cache.
    requires_full_prefix_cached_hidden_states = False

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = "") -> None:
        super().__init__()
        from transformers import Qwen2Config
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
        from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, use_qwen2_attention
        from vllm.model_executor.models.utils import PPMissingLayer, make_layers, maybe_prefix
        from vllm.model_executor.offloader import get_offloader

        pp = get_pp_group()
        if pp.world_size > 1:
            # The last rank's sampled text/audio history must reach every rank
            # before its next preprocess; Model Runner V2 has no such hook.
            raise ValueError("Kimi-Audio does not support pipeline parallelism on Model Runner V2")
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError("Kimi-Audio dual-stream speculative decoding is not implemented")
        if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
            # Generated audio IDs are absent from the scheduler's token hashes.
            # The prompt's cache_salt cannot distinguish divergent audio tails.
            raise ValueError(
                "Kimi-Audio dual-stream prefix hashes are not implemented; set enable_prefix_caching=False"
            )
        self.vllm_config = vllm_config
        self.config = config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.branch_layer = config.kimia_mimo_transformer_from_layer_index
        if not 0 <= self.branch_layer < config.num_hidden_layers or config.kimia_mimo_layers <= 0:
            raise ValueError("Kimi-Audio requires a valid shared branch point and audio decoder layers")
        if config.tie_word_embeddings:
            raise ValueError("Kimi-Audio expects separate embedding, text head, and audio head weights")
        if config.kimia_mimo_layers != config.num_hidden_layers - self.branch_layer - 1:
            raise ValueError("Kimi-Audio requires matching text/audio branch depths")

        # Normalize the original HF config to Qwen2's current RoPE fields without
        # changing the Kimi config held by the worker.
        decoder_config = Qwen2Config(**config.to_dict())
        use_qwen2_attention(decoder_config)
        self.embed_tokens = (
            VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
            if pp.is_first_rank
            else PPMissingLayer()
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Qwen3DecoderLayer(
                config=decoder_config,
                cache_config=vllm_config.cache_config,
                quant_config=self.quant_config,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )
        if self.start_layer == self.end_layer:
            raise ValueError("Kimi-Audio PP requires at least one decoder depth per rank")
        self.mimo_start_layer = max(0, self.start_layer - self.branch_layer - 1)
        self.mimo_end_layer = max(0, self.end_layer - self.branch_layer - 1)
        self.mimo_layers = torch.nn.ModuleList(
            [PPMissingLayer() for _ in range(self.mimo_start_layer)]
            + get_offloader().wrap_modules(
                Qwen3DecoderLayer(
                    config=decoder_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"mimo_layers.{index}"),
                )
                for index in range(self.mimo_start_layer, self.mimo_end_layer)
            )
            + [PPMissingLayer() for _ in range(self.mimo_end_layer, config.kimia_mimo_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if pp.is_last_rank else PPMissingLayer()
        self.mimo_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if pp.is_last_rank else PPMissingLayer()
        # Both checkpoint heads span the FULL vocabulary. Official inference
        # also samples their full logits; do not slice by *_output_vocab.
        self.lm_head = (
            ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if pp.is_last_rank
            else PPMissingLayer()
        )
        self.mimo_output = (
            ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "mimo_output"),
            )
            if pp.is_last_rank
            else PPMissingLayer()
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        # Ephemeral handoff for ONE execute_model -> sample_tokens call. The
        # histories themselves belong to the runner's per-request buffers.
        self._sampling_context = None
        self._audio_logits = None
        if config.use_whisper_feature:
            # Preserve official VQAdaptor indices, SiLU, and LayerNorm epsilon.
            self.vq_adaptor = (
                torch.nn.Sequential(
                    torch.nn.Linear(config.kimia_adaptor_input_dim, config.hidden_size),
                    torch.nn.SiLU(),
                    torch.nn.Dropout(0.0),
                    torch.nn.Linear(config.hidden_size, config.hidden_size),
                    torch.nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps),
                )
                if pp.is_first_rank
                else PPMissingLayer()
            )
        self.input_encoder = (
            KimiAudioInputEncoder(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "input_encoder"))
            if pp.is_first_rank
            else PPMissingLayer()
        )

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        from vllm.model_executor.models.utils import make_empty_intermediate_tensors_factory

        keys = ["hidden_states", "residual"]
        if self.start_layer > self.branch_layer:
            keys += ["mimo_hidden_states", "mimo_residual"]
        return make_empty_intermediate_tensors_factory(keys, self.config.hidden_size)(batch_size, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: "IntermediateTensors | None" = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        """Run the shared trunk and both branches on already-fused embeddings.

        Return [num_tokens, 2 * hidden_size], ordered [text | audio], so the
        runner's row selection keeps both branches aligned for compute_logits.
        Each vLLM attention layer owns its framework-managed KV-cache binding;
        this method neither creates a cache nor runs a generation loop.
        """
        pp = get_pp_group()
        mimo_hidden_states = mimo_residual = None
        if pp.is_first_rank:
            if inputs_embeds is None:
                raise ValueError("Kimi-Audio forward requires fused text/audio inputs_embeds from preprocess")
            hidden_states, residual = inputs_embeds, None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            if self.start_layer > self.branch_layer:
                mimo_hidden_states = intermediate_tensors["mimo_hidden_states"]
                mimo_residual = intermediate_tensors["mimo_residual"]
        if (
            hidden_states.ndim != 2
            or hidden_states.shape[1] != self.config.hidden_size
            or positions.ndim != 1
            or positions.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError("Kimi-Audio expects [num_tokens, hidden_size] embeddings and matching 1D positions")

        for index in range(self.start_layer, self.end_layer):
            layer = self.layers[index]
            hidden_states, residual = layer(positions, hidden_states, residual)
            if index == self.branch_layer:
                # The official model clones the completed layer output here.
                # vLLM carries it as TWO tensors until the next fused add/norm.
                # Clone both: later text layers may overwrite either in place.
                mimo_hidden_states = hidden_states.clone()
                mimo_residual = residual.clone()

        for index in range(self.mimo_start_layer, self.mimo_end_layer):
            layer = self.mimo_layers[index]
            assert mimo_hidden_states is not None and mimo_residual is not None
            mimo_hidden_states, mimo_residual = layer(positions, mimo_hidden_states, mimo_residual)
        if not pp.is_last_rank:
            tensors = {"hidden_states": hidden_states, "residual": residual}
            if mimo_hidden_states is not None:
                tensors.update(mimo_hidden_states=mimo_hidden_states, mimo_residual=mimo_residual)
            return IntermediateTensors(tensors)
        hidden_states, _ = self.norm(hidden_states, residual)
        assert mimo_hidden_states is not None and mimo_residual is not None
        mimo_hidden_states, _ = self.mimo_norm(mimo_hidden_states, mimo_residual)
        return torch.cat((hidden_states, mimo_hidden_states), dim=-1)

    def make_omni_output(self, model_outputs: torch.Tensor, **kwargs: Any) -> "OmniOutput":
        """Bind this step's request context outside the compiled forward."""
        from vllm_omni.model_executor.models.output_templates import OmniOutput
        from vllm_omni.worker_v2.warmup import is_warmup_request

        infos = kwargs.get("model_intermediate_buffer")
        if not infos:
            return OmniOutput(text_hidden_states=model_outputs)
        if self._sampling_context is not None:
            raise RuntimeError("Kimi-Audio previous sampling context has not been consumed")
        eligible = kwargs.get("request_sample_eligible", ())
        if len(infos) != len(eligible):
            raise ValueError("Kimi-Audio needs aligned request buffers and sample eligibility")

        context = []
        for info, can_sample in zip(infos, eligible, strict=True):
            req_id = info.get("req_id")
            if not isinstance(req_id, str) or is_warmup_request(req_id):
                # Runner warmup requests bypass admission and preprocess.
                context.append(None)
                continue
            if not info.get("kimi_audio_request_validated"):
                raise ValueError("Kimi-Audio requires prepare_kimi_audio_request before engine admission")
            state = info.get("kimi_audio_generation")
            if state is None:
                raise ValueError("Missing Kimi-Audio generation state from preprocess")
            special = KimiAudioSpecialTokens(**state["special_tokens"])
            if special.kimia_text_blank in self._checkpoint_eos_ids():
                raise ValueError("Kimi-Audio scheduler blank must not be a checkpoint EOS")
            if state["max_tokens"] is None:
                raise ValueError("Kimi-Audio needs the runner's _omni_max_tokens for final output delivery")
            params = KimiAudioSamplingParams.from_sampling_params(info["sampling_params"])
            if max(params.text_top_k, params.audio_top_k) > self.config.vocab_size:
                raise ValueError("Kimi-Audio top_k exceeds the checkpoint vocabulary")
            context.append((state, params, special, bool(can_sample)))
        # compute_logits and the registered sampler consume this mapping in the
        # same step. Sampling fills ONLY this step's deltas; the runner copies
        # the payload afterwards (mm_outputs_fresh_per_step). Per-request lists
        # keep token-span slicing from confusing batch rows with prefill.
        outputs = {
            "codes": {"audio": [torch.empty(0, dtype=torch.long) for _ in context]},
            "meta": {"finished": [torch.tensor(False) for _ in context]},
        }
        self._sampling_context = (context, outputs)
        return OmniOutput(text_hidden_states=model_outputs, multimodal_outputs=outputs)

    def _checkpoint_eos_ids(self) -> tuple[int, ...]:
        eos = getattr(self.config, "eos_token_ids", None) or getattr(self.config, "eos_token_id", None) or ()
        return (eos,) if isinstance(eos, int) else tuple(eos)

    def compute_logits(self, hidden_states: torch.Tensor, *args: Any) -> torch.Tensor | None:
        """Expose normal [requests, vocab] text logits to the runner.

        The aligned audio logits are retained only until sample() consumes the
        same batch. Both heads use native vocabulary projection/TP gathering.
        """
        if hidden_states.ndim != 2 or hidden_states.shape[1] != 2 * self.config.hidden_size:
            raise ValueError("Kimi-Audio logits require packed [text | audio] hidden states")
        if self._audio_logits is not None:
            raise RuntimeError("Kimi-Audio previous audio logits have not been consumed")
        text_hidden, audio_hidden = hidden_states.chunk(2, dim=-1)
        text_logits = self.logits_processor(self.lm_head, text_hidden)
        audio_logits = self.logits_processor(self.mimo_output, audio_hidden)
        if text_logits is None or audio_logits is None:
            self._sampling_context = None
            return None
        # Sampler warmup calls compute_logits without a request handoff and
        # uses the native sampler. Exercise both heads for peak memory,
        # but do not leave audio logits pending for the first real request.
        if self._sampling_context is not None:
            self._audio_logits = audio_logits
        return text_logits

    def mrv2_custom_sampler(self, sampler: Any) -> tuple["_KimiAudioSampler", None]:
        return _KimiAudioSampler(sampler, self), None

    def sample(self, logits: torch.Tensor) -> torch.Tensor | None:
        """Sample once per eligible request and retain its actual dual-stream IDs.

        Return one scheduler ID per request: the visible text, blanks elsewhere,
        then msg_end, declared as a stop token at admission. Native
        detokenization therefore yields the text. Audio deltas and the end
        marker go into this step's OmniOutput, including the final code on stop
        or length limit. Without a request handoff (sampler warmup), return None.
        """
        handoff, audio_logits = self._sampling_context, self._audio_logits
        self._sampling_context = self._audio_logits = None
        if handoff is None:
            return None
        context, outputs = handoff
        if audio_logits is None or logits.shape != audio_logits.shape or len(context) != len(logits):
            raise ValueError("Kimi-Audio sample requires the matching request context and both logits")

        pending, scheduler_tokens = [], []
        checkpoint_eos = self._checkpoint_eos_ids()
        for row, entry in enumerate(context):
            if entry is None:
                # Warmup rows carry no request state; their tokens are discarded.
                scheduler_tokens.append(int(logits[row].argmax()))
                continue
            state, params, special, eligible = entry
            if not eligible:
                # Partial prefill/recomputation has no accepted output token.
                # In particular, it must not advance either history or RNG.
                scheduler_tokens.append(special.kimia_text_blank)
                continue
            if state["finished"]:
                raise ValueError("Kimi-Audio cannot sample an already finished request")
            generator = None
            if state["seed"] is not None:
                # Both streams draw from one per-request generator, resumed
                # from the previous step, so seeded requests are reproducible.
                generator = torch.Generator(device=logits.device).manual_seed(state["seed"])
                if state.get("rng_state") is not None:
                    generator.set_state(state["rng_state"])
            result = sample_kimi_audio_step(
                logits[row],
                audio_logits[row],
                text_history=state["text_history"],
                audio_history=state["audio_history"],
                text_finished=state["text_finished"],
                output_type=state["output_type"],
                special_tokens=special,
                audio_delay=self.config.kimia_mimo_audiodelaytokens,
                params=params,
                generator=generator,
            )
            # Official text trimming excludes EOS, the forced post-EOS blanks
            # and audio-vocabulary IDs. The scheduler's own stop IDs (the
            # checkpoint EOS and msg_end) must not end the request from the
            # text stream, so they are reported as blanks, too.
            token = scheduler_token_id(
                result,
                special,
                text_vocab_size=self.config.kimia_token_offset,
                stop_token_ids=(*checkpoint_eos, special.msg_end),
            )
            scheduler_tokens.append(token)
            pending.append((row, state, result, token, None if generator is None else generator.get_state()))

        # Commit only after the whole batch sampled successfully.
        for row, state, result, token, rng_state in pending:
            state["text_history"].append(result.text_token)
            state["audio_history"].append(result.audio_token)
            state["scheduler_history"].append(token)
            generated = len(state["scheduler_history"])
            # Mirror the native length boundary for the payload's final flag.
            # Leave the scheduler token unchanged: native check_stop remains
            # responsible for reporting stopped vs length-capped completion.
            length_capped = (
                generated >= state["max_tokens"]
                or state["prompt_len"] + generated >= self.vllm_config.model_config.max_model_len
            )
            state["text_finished"] = result.text_finished
            state["finished"] = result.finished or length_capped
            # Audio stays in the LLM vocabulary here; the downstream adapter
            # will filter control tokens and remove kimia_token_offset.
            if state["output_type"] == "both" and generated > self.config.kimia_mimo_audiodelaytokens:
                outputs["codes"]["audio"][row] = torch.tensor([result.audio_token], dtype=torch.long)
            outputs["meta"]["finished"][row] = torch.tensor(state["finished"])
            if rng_state is not None:
                state["rng_state"] = rng_state
        return torch.tensor(scheduler_tokens, device=logits.device, dtype=torch.long).reshape(-1, 1)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from vllm.model_executor.models.qwen3 import Qwen3Model
        from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

        mapper = Qwen3Model.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_prefix={"model.vq_adaptor.layers.": "vq_adaptor.", "model.": ""},
            # vLLM derives RoPE frequencies from config. Both MIMO and text
            # branch parameters must load; do not inherit the ASR-only skips.
            orig_to_new_suffix={".rotary_emb.inv_freq": None},
        )
        loaded = AutoWeightsLoader(self).load_weights(weights, mapper=mapper)
        if not get_pp_group().is_first_rank:
            return loaded

        settings = self.vllm_config.additional_config.get("kimi_audio", {})
        tokenizer_path = settings.get("glm_tokenizer_path")
        if tokenizer_path is None:
            from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

            tokenizer_path = download_weights_from_hf_specific(
                model_name_or_path="THUDM/glm-4-voice-tokenizer",
                revision="a5f2404e63c84e92f5238908e1706316324ebafa",
                cache_dir=self.vllm_config.load_config.download_dir,
                allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
                require_all=True,
            )
        loaded.update(f"input_encoder.{name}" for name in self.input_encoder.load_glm_weights(tokenizer_path))
        if self.config.use_whisper_feature:
            loaded.update(f"input_encoder.{name}" for name in self.input_encoder.load_whisper_weights())
        # The enclosing framework loader checks these names against ALL owned
        # parameters, including the newly materialized input encoders.
        return loaded

    @torch.inference_mode()
    def embed_multimodal(self, **kwargs: Any) -> list[torch.Tensor]:
        """Encode actual audio items for the framework's encoder cache."""
        waveforms = kwargs.get("kimi_waveform", [])
        features = kwargs.get("kimi_whisper_features", [])
        lengths = kwargs.get("kimi_whisper_lengths", [])
        embeddings = []
        for waveform, mel, token_lengths in zip(waveforms, features, lengths, strict=True):
            whisper = KimiAudioWhisperInputs(mel, tuple(token_lengths.tolist())) if token_lengths.numel() else None
            encoded = self.input_encoder.encode_audio(
                waveform.numpy(), sampling_rate=SAMPLE_RATE, whisper_inputs=whisper
            )
            count = (waveform.numel() - 1) // SAMPLES_PER_TOKEN + 1
            if len(encoded.codes) != count:
                raise ValueError("Kimi-Audio encoder output does not fill its reserved token span")
            if any(not 0 <= code < self.config.vocab_size - self.config.kimia_token_offset for code in encoded.codes):
                raise ValueError("Expected raw GLM codebook IDs before applying the Kimi offset")
            codes = torch.tensor(encoded.codes, device=self.embed_tokens.weight.device, dtype=torch.long)
            audio = self.embed_tokens(codes + self.config.kimia_token_offset)
            if whisper is not None:
                if encoded.continuous_features is None or encoded.continuous_features.shape != (
                    count,
                    self.config.kimia_adaptor_input_dim,
                ):
                    raise ValueError("Kimi-Audio continuous features do not match the audio span")
                continuous = encoded.continuous_features.to(device=audio.device, dtype=audio.dtype)
                audio = (audio + self.vq_adaptor(continuous)) * audio.new_tensor(2.0).sqrt()
            embeddings.append(audio)
        return embeddings

    def embed_input_ids(
        self, input_ids: torch.Tensor, multimodal_embeddings=None, *, is_multimodal: torch.Tensor | None = None
    ) -> torch.Tensor:
        from vllm.model_executor.models.utils import _merge_multimodal_embeddings

        inputs_embeds = self.embed_tokens(input_ids)
        if multimodal_embeddings is not None and len(multimodal_embeddings):
            inputs_embeds = _merge_multimodal_embeddings(inputs_embeds, multimodal_embeddings, is_multimodal)
        return inputs_embeds

    @torch.inference_mode()
    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info_dict: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Add aligned text to native audio embeddings, or replay accepted IDs.

        The framework owns audio embedding caching and scheduled slices.
        Absolute offsets also handle one-token prefill tails and replay across
        the prompt/generation boundary without advancing either history.
        """
        generation = info_dict.get("kimi_audio_generation")
        if not info_dict.get("_omni_is_prefill", False) and generation is None:
            raise ValueError("Missing Kimi-Audio generation state for decode")
        offset = int(info_dict["_omni_num_computed_tokens"])
        prompt_len = int(info_dict["_omni_prompt_len"])
        end = offset + input_ids.numel()
        generated_len = len(generation["scheduler_history"]) if generation is not None else 0
        if input_ids.ndim != 1 or not 0 <= offset < end <= prompt_len + generated_len:
            raise ValueError("Invalid Kimi-Audio scheduled input span")

        payload = info_dict.get("kimi_audio_prompt")
        update = {}
        if payload is None:
            wire = info_dict.get("kimi_audio_input")
            if wire is None:
                raise ValueError("Missing Kimi-Audio prepared input; use prepare_kimi_audio_inputs")
            payload = KimiAudioPreparedInput.from_wire(wire)
            audio_ids = payload.audio_token_ids
            text_ids = payload.text_token_ids
            if not len(audio_ids) == len(text_ids) == prompt_len:
                raise ValueError("Kimi-Audio prepared input length differs from the scheduled prompt")
            last_end = 0
            for _, start, stop in payload.audio_spans:
                if not last_end <= start < stop <= prompt_len:
                    raise ValueError("Invalid or overlapping Kimi-Audio audio spans")
                last_end = stop
            update["kimi_audio_prompt"] = payload
            if generation is None:
                KimiAudioSpecialTokens(**payload.special_tokens)
                if any(not 0 <= value < self.config.vocab_size for value in payload.special_tokens.values()):
                    raise ValueError("Kimi-Audio special tokens exceed the checkpoint vocabulary")
                if payload.output_type not in ("text", "both"):
                    raise ValueError("Kimi-Audio requires output_type text/both")
                generation = {
                    "special_tokens": payload.special_tokens,
                    "seed": info_dict.get("_omni_seed"),
                    "max_tokens": info_dict.get("_omni_max_tokens"),
                    "prompt_len": prompt_len,
                    "output_type": payload.output_type,
                    "text_history": [],
                    "audio_history": [],
                    "scheduler_history": [],
                    "text_finished": False,
                    "finished": False,
                }
                update["kimi_audio_generation"] = generation

        if generation is None or not (
            len(generation["text_history"]) == len(generation["audio_history"]) == len(generation["scheduler_history"])
        ):
            raise ValueError("Incomplete Kimi-Audio dual-stream history")

        if not get_pp_group().is_first_rank:
            # Other PP ranks consume hidden states, but still initialize their
            # request metadata. Only the last rank owns sampling/RNG state.
            assert input_embeds is not None
            return input_ids, input_embeds, update

        ids, embeds = [], []
        if offset < prompt_len:
            stop = min(end, prompt_len)
            prompt_ids = payload.audio_token_ids[offset:stop]
            # With audio disabled, Omni may pass an uninitialized embedding
            # buffer to preprocess. Text-only prompts need no MM cache values.
            if input_embeds is None or not payload.audio_spans:
                if any(start < stop and span_end > offset for _, start, span_end in payload.audio_spans):
                    raise ValueError("Kimi-Audio audio spans require native multimodal embeddings")
                audio = self.embed_tokens(input_ids[: stop - offset])
            else:
                audio = input_embeds[: stop - offset]
            text = torch.tensor(payload.text_token_ids[offset:stop], device=input_ids.device, dtype=torch.long)
            ids.extend(prompt_ids)
            embeds.append(audio + self.embed_tokens(text))
        if end > prompt_len:
            start, stop = max(0, offset - prompt_len), end - prompt_len
            audio = generation["audio_history"][start:stop]
            text = generation["text_history"][start:stop]
            ids.extend(audio)
            embeds.append(
                self.embed_tokens(torch.tensor(audio, device=input_ids.device, dtype=torch.long))
                + self.embed_tokens(torch.tensor(text, device=input_ids.device, dtype=torch.long))
            )
        return (
            torch.tensor(ids, device=input_ids.device, dtype=input_ids.dtype),
            torch.cat(embeds),
            update,
        )


class _KimiAudioSampler(OmniSampler):
    """Report Kimi's scheduler IDs through the Model Runner V2 sampler contract."""

    def __init__(self, sampler: Any, model: KimiAudioARStage):
        super().__init__(sampler)
        self.model = model

    def __call__(self, logits: torch.Tensor, input_batch: "InputBatch") -> SamplerOutput:
        tokens = self.model.sample(logits)
        if tokens is None:
            return self.base_sampler(logits, input_batch)
        # As in the native sampler: one token per request, except rows still
        # in chunked prefill, which produce none.
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=tokens,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
