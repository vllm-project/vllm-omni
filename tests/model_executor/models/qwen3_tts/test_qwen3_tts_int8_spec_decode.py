# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.qwen3_tts.int8_drafter import Int8DraftLinear
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_tts.spec_config import QWEN3_TTS_SPEC_METHOD, Qwen3TTSSpeculatorConfig
from vllm_omni.model_executor.models.qwen3_tts.spec_decode import Qwen3TTSSpeculator
from vllm_omni.model_executor.models.qwen3_tts.talker_sampler import Qwen3TTSTalkerSampler
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker.model_states.mtp_model_state import MTPState
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_sampler import sample_with_output

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_VOCAB = 64
_CODEBOOK_VOCAB = 32
_EOS_ID = 50
_PAD_ID = 51
_HIDDEN = 16
_NUM_GROUPS = 16


@dataclass
class _TalkerCfg:
    vocab_size: int = _VOCAB
    hidden_size: int = _HIDDEN
    num_code_groups: int = _NUM_GROUPS
    codec_eos_token_id: int = _EOS_ID
    codec_pad_id: int = _PAD_ID


@dataclass
class _SamplingParamsStub:
    seed: int | None = 42
    max_tokens: int = 32
    temperature: float = 0.8
    top_k: int = 16
    repetition_penalty: float = 1.2
    logprobs: int | None = None
    prompt_logprobs: int | None = None


@dataclass
class _ModelCfgStub:
    max_model_len: int = 128
    dtype: torch.dtype = torch.bfloat16
    quantization: str | None = None
    async_chunk: bool = True


@dataclass
class _SchedCfgStub:
    max_num_seqs: int = 8
    async_scheduling: bool = True


@dataclass
class _CacheCfgStub:
    enable_prefix_caching: bool = False


@dataclass
class _CompCfgStub:
    cudagraph_mode: object = None
    cudagraph_capture_sizes: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    cudagraph_num_of_warmups: int = 1


@dataclass
class _ParallelCfgStub:
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    pipeline_parallel_size: int = 1


@dataclass
class _SpecCfgStub:
    method: str = QWEN3_TTS_SPEC_METHOD
    num_speculative_tokens: int = 1


@dataclass
class _VllmCfgStub:
    model_config: _ModelCfgStub = field(default_factory=_ModelCfgStub)
    scheduler_config: _SchedCfgStub = field(default_factory=_SchedCfgStub)
    cache_config: _CacheCfgStub = field(default_factory=_CacheCfgStub)
    compilation_config: _CompCfgStub = field(default_factory=_CompCfgStub)
    parallel_config: _ParallelCfgStub = field(default_factory=_ParallelCfgStub)
    speculative_config: _SpecCfgStub | None = field(default_factory=_SpecCfgStub)
    num_speculative_tokens: int = 1


@dataclass
class _DualBuf:
    np: np.ndarray
    gpu: torch.Tensor


@dataclass
class _ReqStatesStub:
    max_num_reqs: int
    prompt_len: _DualBuf
    prefill_len: _DualBuf
    last_sampled_tokens: torch.Tensor


@dataclass
class _PenaltiesStateStub:
    output_bin_counts: torch.Tensor
    repetition_penalty: _DualBuf


@dataclass
class _SamplingStatesStub:
    vocab_size: int
    seeds: _DualBuf
    temperature: _DualBuf


@dataclass
class _TestInputBatch:
    req_ids: list[str]
    num_reqs: int
    num_reqs_after_padding: int
    num_tokens: int
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor
    positions: torch.Tensor
    input_ids: torch.Tensor
    logits_indices: torch.Tensor
    cu_num_logits: torch.Tensor
    cu_num_logits_np: np.ndarray
    query_start_loc: torch.Tensor
    query_start_loc_np: np.ndarray
    seq_lens: torch.Tensor
    is_prefilling_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    num_computed_tokens_np: np.ndarray
    num_scheduled_tokens: np.ndarray
    num_draft_tokens: int
    num_draft_tokens_per_req: np.ndarray | None


class _DeterministicCPUSampler:
    """Position- and seed-keyed Gumbel sampler with repetition penalty for CPU parity tests."""

    def __init__(self, max_reqs: int, vocab_size: int, req_states: _ReqStatesStub) -> None:
        self.req_states = req_states
        self.sampling_states = _SamplingStatesStub(
            vocab_size=vocab_size,
            seeds=_DualBuf(
                np=np.zeros(max_reqs, dtype=np.int64),
                gpu=torch.zeros(max_reqs, dtype=torch.int64),
            ),
            temperature=_DualBuf(
                np=np.ones(max_reqs, dtype=np.float32),
                gpu=torch.ones(max_reqs, dtype=torch.float32),
            ),
        )
        self.penalties_state = _PenaltiesStateStub(
            output_bin_counts=torch.zeros((max_reqs, vocab_size), dtype=torch.int32),
            repetition_penalty=_DualBuf(
                np=np.ones(max_reqs, dtype=np.float32),
                gpu=torch.ones(max_reqs, dtype=torch.float32),
            ),
        )
        self.logits_processors = None

    def add_request(self, req_idx: int, sampling_params: _SamplingParamsStub) -> None:
        seed = 0 if sampling_params.seed is None else int(sampling_params.seed)
        self.sampling_states.seeds.np[req_idx] = seed
        self.sampling_states.seeds.gpu[req_idx] = seed
        self.sampling_states.temperature.np[req_idx] = sampling_params.temperature
        self.sampling_states.temperature.gpu[req_idx] = sampling_params.temperature
        self.penalties_state.repetition_penalty.np[req_idx] = sampling_params.repetition_penalty
        self.penalties_state.repetition_penalty.gpu[req_idx] = sampling_params.repetition_penalty

    def __call__(self, logits: torch.Tensor, input_batch: _TestInputBatch):
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        n = input_batch.num_reqs
        sampled = torch.empty((n, 1), dtype=torch.long)
        num_sampled = torch.ones(n, dtype=torch.int32)
        num_rejected = torch.zeros(n, dtype=torch.int32)
        for row in range(n):
            slot = int(input_batch.idx_mapping[row].item())
            logit_pos_idx = int(input_batch.logits_indices[row].item())
            pos = int(input_batch.positions[logit_pos_idx].item())
            row_logits = logits[row].float().clone()
            rep = float(self.penalties_state.repetition_penalty.gpu[slot].item())
            if rep != 1.0:
                seen = self.penalties_state.output_bin_counts[slot] > 0
                scale = torch.where(row_logits > 0, 1.0 / rep, rep)
                row_logits = torch.where(seen, row_logits * scale, row_logits)
            temp = float(self.sampling_states.temperature.gpu[slot].item())
            if temp > 0.0:
                gen = torch.Generator().manual_seed(int(self.sampling_states.seeds.gpu[slot].item()) * 1009 + pos)
                u = torch.empty_like(row_logits).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
                gumbel = -torch.log(-torch.log(u))
                tok = int(torch.argmax(row_logits / temp + gumbel).item())
            else:
                tok = int(torch.argmax(row_logits).item())
            sampled[row, 0] = tok
            if int(input_batch.seq_lens[row].item()) < int(self.req_states.prefill_len.gpu[slot].item()):
                num_sampled[row] = 0
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )


class _LogitsProcStub:
    def __call__(self, lm_head: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
        return lm_head(hidden)


class _InnerBackboneStub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(_VOCAB, _HIDDEN)
        self.proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(_HIDDEN)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: object = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        pos_scale = (positions.float().unsqueeze(-1) + 1.0) * 0.05
        return self.norm(self.proj(x) + pos_scale)


class _FakeDrafter:
    def __init__(self, talker: Qwen3TTSTalkerForConditionalGeneration, perturbation: float = 0.0) -> None:
        self.talker = talker
        self.perturbation = perturbation
        self.block_tables: object = None
        self.layer_names: list[str] = []
        self.graphs: dict[tuple[int, int], object] = {}

    def forward(
        self,
        batch_rows: torch.Tensor,
        starts: torch.Tensor,
        positions: torch.Tensor,
        feedback: torch.Tensor,
        max_context: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del batch_rows, starts, max_context
        hidden = self.talker.model(
            torch.zeros(positions.shape[0], dtype=torch.long),
            positions,
            None,
            feedback,
        )
        if self.perturbation != 0.0:
            hidden = hidden + self.perturbation
        logits = self.talker.logits_processor(self.talker.lm_head, hidden)
        return hidden, logits


def _build_talker_and_state(*, spec_enabled: bool, perturbation: float = 0.0):
    torch.manual_seed(7)
    cfg = _VllmCfgStub(speculative_config=_SpecCfgStub() if spec_enabled else None)
    talker = object.__new__(Qwen3TTSTalkerForConditionalGeneration)
    nn.Module.__init__(talker)
    talker.vllm_config = cfg
    talker.talker_config = _TalkerCfg()
    talker._codebook_vocab_size = _CODEBOOK_VOCAB
    talker._codec_eos_token_id = _EOS_ID
    talker._silence_ban_frames = 0
    talker._req_x_vector_only = {}
    talker._batch_req_ids = []
    talker._mrv2_silence_ban_mask = None
    talker._mrv2_num_output_tokens = None
    talker._embedding_dtype = torch.float32
    talker.has_preprocess = True
    talker.has_postprocess = True
    talker.have_multimodal_outputs = True
    talker.has_talker_mtp = True
    talker.eager_frames_active = True
    talker.stream_decoder = None
    talker.stream_graphs = None
    talker.first_frame_decoder = None
    talker.talker_mtp_output_key = ("codes", "audio")
    talker.talker_mtp_graph_safe = False
    talker.mtp_sample_uniforms = True
    talker.mtp_sample_steps = _NUM_GROUPS - 1
    talker.mtp_sample_vocab_size = _CODEBOOK_VOCAB
    talker.mtp_sampling_params = {"do_sample": True, "temperature": 0.9, "top_k": 16, "top_p": 1.0}
    talker.gpu_resident_buffer_keys = {
        ("codes", "audio"),
        ("hidden_states", "last"),
        ("hidden_states", "trailing_text"),
        ("codes", "ref"),
        ("embed", "prefill"),
        ("meta", "codec_frame_valid"),
    }
    mask = torch.ones(_VOCAB, dtype=torch.bool)
    mask[1:_CODEBOOK_VOCAB] = False
    mask[_EOS_ID] = False
    talker.register_buffer("_codec_disallowed_mask", mask, persistent=False)
    talker.register_buffer("_silence_mask", torch.zeros(_VOCAB, dtype=torch.bool), persistent=False)
    talker.register_buffer("_tts_pad_embed", torch.full((1, _HIDDEN), 0.125), persistent=False)
    talker.model = _InnerBackboneStub()
    talker.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)
    talker.logits_processor = _LogitsProcStub()
    residual_tables = torch.randn(_NUM_GROUPS - 1, _CODEBOOK_VOCAB, _HIDDEN) * 0.2
    cp_proj = nn.Linear(_HIDDEN, (_NUM_GROUPS - 1) * _CODEBOOK_VOCAB, bias=False)

    def _fake_talker_mtp(
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        last_talker_hidden: torch.Tensor,
        text_step: torch.Tensor,
        sample_uniforms: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        generators: list[torch.Generator | None] | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del kwargs
        bsz = int(input_ids.shape[0])
        h = last_talker_hidden.reshape(bsz, _HIDDEN)
        cb0 = input_ids.reshape(bsz, 1).long()
        emb0 = input_embeds.reshape(bsz, _HIDDEN)
        step = text_step.reshape(bsz, _HIDDEN)
        logits = cp_proj(h + emb0).view(bsz, _NUM_GROUPS - 1, _CODEBOOK_VOCAB)
        if sample_uniforms is not None:
            u = sample_uniforms[:bsz]
        else:
            u = torch.empty((bsz, _NUM_GROUPS - 1, _CODEBOOK_VOCAB))
            for r in range(bsz):
                g = generator if bsz == 1 else (generators[r] if generators else None)
                u[r : r + 1].uniform_(1e-20, 1.0 - 1e-20, generator=g)
        gumbel = -torch.log(-torch.log(u))
        res_codes = torch.argmax(logits + gumbel, dim=-1)
        codes = torch.cat([cb0, res_codes], dim=1)
        invalid = (cb0 < 0) | (cb0 >= _CODEBOOK_VOCAB)
        codes = torch.where(invalid.expand_as(codes), torch.zeros_like(codes), codes)
        row_idx = torch.arange(_NUM_GROUPS - 1).unsqueeze(0).expand(bsz, -1)
        summed = emb0 + residual_tables[row_idx, codes[:, 1:]].sum(dim=1)
        return summed + step, codes

    talker.talker_mtp = _fake_talker_mtp
    talker.mtp = _fake_talker_mtp
    talker.get_mtp_seed = staticmethod(lambda sp: getattr(sp, "seed", None))
    talker.get_mtp_sampling_overrides = lambda _sp: None

    state = object.__new__(OmniModelState)
    state.vllm_config = cfg
    state.scheduler_config = cfg.scheduler_config
    state.model = talker
    state.device = torch.device("cpu")
    state.dtype = torch.float32
    state.max_num_tokens = 64
    state._embed_dim = _HIDDEN
    state.has_preprocess = True
    state.has_postprocess = True
    state.have_multimodal_outputs = True
    state.preprocess_keeps_mm_inputs = False
    state._decode_preprocess_is_identity = False
    state._decode_preprocess = talker.preprocess_decode_batch_mrv2
    state.intermediate_buffer = OmniIntermediateBuffer(cfg.scheduler_config.max_num_seqs)
    state._static_inputs_embeds = torch.zeros((64, _HIDDEN), dtype=torch.float32)
    state.audio_speculator = None
    state._mtp_state = MTPState(state)
    state._has_mtp = True

    max_reqs = cfg.scheduler_config.max_num_seqs
    req_states = _ReqStatesStub(
        max_num_reqs=max_reqs,
        prompt_len=_DualBuf(np=np.full(max_reqs, 4, dtype=np.int32), gpu=torch.full((max_reqs,), 4, dtype=torch.long)),
        prefill_len=_DualBuf(np=np.full(max_reqs, 4, dtype=np.int32), gpu=torch.full((max_reqs,), 4, dtype=torch.long)),
        last_sampled_tokens=torch.ones(max_reqs, dtype=torch.long),
    )
    base_sampler = _DeterministicCPUSampler(max_reqs, _VOCAB, req_states)
    custom = talker.mrv2_custom_sampler(base_sampler)
    sampler = custom[0] if custom is not None else Qwen3TTSTalkerSampler(base_sampler, talker)

    speculator: Qwen3TTSSpeculator | None = None
    if spec_enabled:
        speculator = Qwen3TTSSpeculator(cfg, torch.device("cpu"), skip_platform_check=True)
        speculator.drafter = _FakeDrafter(talker, perturbation=perturbation)  # type: ignore[assignment]
        speculator.bind_model_state(state)

    return talker, state, req_states, base_sampler, sampler, speculator


def _make_decode_batch(
    req_ids: list[str],
    slots: list[int],
    start_positions: list[int],
    scheduled_per_req: list[int],
    drafts_per_req: list[int] | None,
) -> _TestInputBatch:
    n = len(req_ids)
    qsl_list = [0]
    positions_list: list[int] = []
    logits_idx_list: list[int] = []
    cu_logits_list = [0]
    exp_idx_list: list[int] = []
    exp_local_list: list[int] = []
    seq_lens_list: list[int] = []
    for i in range(n):
        base_tok = qsl_list[-1]
        sched = scheduled_per_req[i]
        qsl_list.append(base_tok + sched)
        for d in range(sched):
            positions_list.append(start_positions[i] + d)
            logits_idx_list.append(base_tok + d)
            exp_idx_list.append(slots[i])
            exp_local_list.append(d)
        cu_logits_list.append(cu_logits_list[-1] + sched)
        seq_lens_list.append(start_positions[i] + sched)
    total_tokens = qsl_list[-1]
    return _TestInputBatch(
        req_ids=req_ids,
        num_reqs=n,
        num_reqs_after_padding=n,
        num_tokens=total_tokens,
        idx_mapping=torch.tensor(slots, dtype=torch.long),
        idx_mapping_np=np.array(slots, dtype=np.int32),
        expanded_idx_mapping=torch.tensor(exp_idx_list, dtype=torch.long),
        expanded_local_pos=torch.tensor(exp_local_list, dtype=torch.int32),
        positions=torch.tensor(positions_list, dtype=torch.long),
        input_ids=torch.ones(total_tokens, dtype=torch.long),
        logits_indices=torch.tensor(logits_idx_list, dtype=torch.long),
        cu_num_logits=torch.tensor(cu_logits_list, dtype=torch.int32),
        cu_num_logits_np=np.array(cu_logits_list, dtype=np.int32),
        query_start_loc=torch.tensor(qsl_list, dtype=torch.int32),
        query_start_loc_np=np.array(qsl_list, dtype=np.int32),
        seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32),
        is_prefilling_np=np.zeros(n, dtype=bool),
        prefill_len_np=np.full(n, 4, dtype=np.int32),
        num_computed_prefill_tokens_np=np.full(n, 4, dtype=np.int32),
        num_computed_tokens_np=np.array(start_positions, dtype=np.int32),
        num_scheduled_tokens=np.array(scheduled_per_req, dtype=np.int32),
        num_draft_tokens=0 if drafts_per_req is None else int(sum(drafts_per_req)),
        num_draft_tokens_per_req=None if drafts_per_req is None else np.array(drafts_per_req, dtype=np.int32),
    )


def _seed_request(
    state: OmniModelState,
    sampler: Qwen3TTSTalkerSampler,
    slot: int,
    req_id: str,
    seed: int | None,
    trailing_rows: int = 3,
) -> None:
    sp = _SamplingParamsStub(seed=seed)
    sampler.add_request(slot, sp)
    tail = torch.arange(trailing_rows * _HIDDEN, dtype=torch.float32).reshape(trailing_rows, _HIDDEN) * 0.01
    state.intermediate_buffer.buffers[slot] = {
        "req_id": req_id,
        "sampling_params": sp,
        "text": ["hello world"],
        "hidden_states": {"trailing_text": tail.clone()},
        "meta": {"talker_text_offset": 0, "codec_streaming": False},
    }
    assert state._mtp_state.embeds is not None
    state._mtp_state.embeds[slot].copy_(torch.linspace(-0.2, 0.2, _HIDDEN))
    state._mtp_state.ready[slot] = req_id


@torch.inference_mode()
def _run_one_step(
    talker: Qwen3TTSTalkerForConditionalGeneration,
    state: OmniModelState,
    req_states: _ReqStatesStub,
    base_sampler: _DeterministicCPUSampler,
    sampler: Qwen3TTSTalkerSampler,
    batch: _TestInputBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object]]:
    model_inputs = {
        "input_ids": batch.input_ids.clone(),
        "positions": batch.positions,
        "inputs_embeds": torch.zeros((batch.num_tokens, _HIDDEN), dtype=torch.float32),
    }
    state.run_preprocess(batch, model_inputs, req_states=req_states)
    hidden = talker.forward(
        model_inputs["input_ids"],
        batch.positions,
        None,
        model_inputs["inputs_embeds"],
    )
    assert isinstance(hidden, torch.Tensor)
    spans = [(int(batch.query_start_loc_np[i]), int(batch.query_start_loc_np[i + 1])) for i in range(batch.num_reqs)]
    infos = [state.intermediate_buffer.buffers[int(s)] for s in batch.idx_mapping_np]
    mm = talker.make_omni_output(hidden, model_intermediate_buffer=infos, request_token_spans=spans).multimodal_outputs

    def _std_sample(h: torch.Tensor, b: _TestInputBatch, _g: object):
        logits = talker.compute_logits(h.index_select(0, b.logits_indices))
        assert logits is not None
        out = sampler(logits, b)
        return out, out.num_sampled, out.num_rejected

    sampling_out = sample_with_output(sampler, _std_sample, hidden, batch, req_states, None)  # type: ignore[arg-type]
    sampled_ids = sampling_out.sampler_output.sampled_token_ids
    num_sampled = sampling_out.num_sampled
    num_rejected = sampling_out.num_rejected
    state.post_sample(batch, hidden, sampled_ids, mm)
    for row in range(batch.num_reqs):
        slot = int(batch.idx_mapping_np[row])
        kept = int(num_sampled[row].item())
        for col in range(kept):
            tok = int(sampled_ids[row, col].item())
            if 0 <= tok < _VOCAB:
                base_sampler.penalties_state.output_bin_counts[slot, tok] += 1
            req_states.last_sampled_tokens[slot] = tok
    return sampled_ids, num_sampled, num_rejected, mm


def test_spec_config_registers_qwen3_tts_int8() -> None:
    assert Qwen3TTSSpeculatorConfig.speculator_class.endswith("Qwen3TTSSpeculator")
    assert QWEN3_TTS_SPEC_METHOD == "qwen3_tts_int8"


def test_int8_draft_linear_validates_weight_shape_and_quantizes(monkeypatch) -> None:
    import vllm_omni.model_executor.layers.int8_draft_linear as mod

    with pytest.raises(ValueError, match="divisible by 128"):
        Int8DraftLinear(torch.randn(16, 64))
    with pytest.raises(ValueError, match="2-D weights"):
        Int8DraftLinear(torch.randn(16, 128, 2))

    monkeypatch.setattr(mod, "marlin_padded_nk", lambda n, k, _g: (n, k))
    monkeypatch.setattr(mod, "marlin_pad_qweight", lambda p, *_a: p)
    monkeypatch.setattr(mod.ops, "gptq_marlin_repack", lambda p, **_kw: p)
    monkeypatch.setattr(mod, "marlin_pad_scales", lambda s, *_a: s)
    monkeypatch.setattr(mod, "marlin_permute_scales", lambda s, **_kw: s)
    monkeypatch.setattr(mod, "marlin_make_empty", lambda dev: torch.empty(0, device=dev))
    monkeypatch.setattr(mod, "marlin_make_workspace_new", lambda dev, **_kw: torch.zeros(1, device=dev))

    weight = torch.randn(32, 256, dtype=torch.bfloat16)
    draft_linear = Int8DraftLinear(weight)
    assert draft_linear.n == 32
    assert draft_linear.k == 256
    assert draft_linear.weight.dtype == torch.int32


def test_speculator_accepts_matching_16_codebook_frame_and_matches_two_single_steps() -> None:
    b_talker, b_state, b_reqs, b_base, b_sampler, _ = _build_talker_and_state(spec_enabled=False)
    _seed_request(b_state, b_sampler, slot=0, req_id="r0", seed=123)
    b1_ids, b1_n, _, b1_mm = _run_one_step(
        b_talker,
        b_state,
        b_reqs,
        b_base,
        b_sampler,
        _make_decode_batch(["r0"], [0], [4], [1], None),
    )
    b2_ids, b2_n, _, b2_mm = _run_one_step(
        b_talker,
        b_state,
        b_reqs,
        b_base,
        b_sampler,
        _make_decode_batch(["r0"], [0], [5], [1], None),
    )
    assert b1_n.tolist() == [1] and b2_n.tolist() == [1]
    expected_codes = torch.cat([b1_mm["codes"]["audio"], b2_mm["codes"]["audio"]], dim=0)  # type: ignore[index]

    s_talker, s_state, s_reqs, s_base, s_sampler, spec = _build_talker_and_state(spec_enabled=True, perturbation=0.0)
    assert spec is not None
    _seed_request(s_state, s_sampler, slot=0, req_id="r0", seed=123)
    prev_batch = _make_decode_batch(["r0"], [0], [3], [1], None)
    proposal = spec.reserve_audio_drafts(s_state, prev_batch, torch.tensor([1], dtype=torch.int32), 1)
    assert proposal is not None
    assert proposal[0].tolist() == [0] and proposal[1] == _PAD_ID

    spec_batch = _make_decode_batch(["r0"], [0], [4], [2], [1])
    s_ids, s_n, s_rej, s_mm = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, spec_batch)
    assert s_n.tolist() == [2]
    assert s_rej.tolist() == [0]
    assert s_ids[0].tolist() == [int(b1_ids[0, 0].item()), int(b2_ids[0, 0].item())]
    torch.testing.assert_close(s_mm["codes"]["audio"], expected_codes)  # type: ignore[index]
    assert s_mm["meta"]["codec_frame_valid"].tolist() == [1, 1]  # type: ignore[index]
    assert s_state._mtp_state.embeds is not None and b_state._mtp_state.embeds is not None
    torch.testing.assert_close(s_state._mtp_state.embeds[0], b_state._mtp_state.embeds[0])
    assert (
        s_state.intermediate_buffer.buffers[0]["meta"]["talker_text_offset"]
        == b_state.intermediate_buffer.buffers[0]["meta"]["talker_text_offset"]
    )
    assert torch.equal(
        s_state._mtp_state._mtp_generators["r0"].get_state(),
        b_state._mtp_state._mtp_generators["r0"].get_state(),
    )


def test_speculator_rejects_mismatched_residual_codebooks_and_restores_rng_and_replay_history() -> None:
    b_talker, b_state, b_reqs, b_base, b_sampler, _ = _build_talker_and_state(spec_enabled=False)
    _seed_request(b_state, b_sampler, slot=0, req_id="r0", seed=77)
    b1_ids, _, _, b1_mm = _run_one_step(
        b_talker,
        b_state,
        b_reqs,
        b_base,
        b_sampler,
        _make_decode_batch(["r0"], [0], [4], [1], None),
    )
    b2_ids, _, _, b2_mm = _run_one_step(
        b_talker,
        b_state,
        b_reqs,
        b_base,
        b_sampler,
        _make_decode_batch(["r0"], [0], [5], [1], None),
    )

    s_talker, s_state, s_reqs, s_base, s_sampler, spec = _build_talker_and_state(spec_enabled=True, perturbation=50.0)
    assert spec is not None
    _seed_request(s_state, s_sampler, slot=0, req_id="r0", seed=77)
    s_state._mtp_state.record_inputs(
        _make_decode_batch(["r0"], [0], [0], [4], None),
        torch.ones((4, _HIDDEN), dtype=torch.float32),
    )
    prev_batch = _make_decode_batch(["r0"], [0], [3], [1], None)
    assert spec.reserve_audio_drafts(s_state, prev_batch, torch.tensor([1], dtype=torch.int32), 1) is not None

    spec_batch = _make_decode_batch(["r0"], [0], [4], [2], [1])
    s1_ids, s1_n, s1_rej, s1_mm = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, spec_batch)
    assert s1_n.tolist() == [1]
    assert s1_rej.tolist() == [1]
    assert int(s1_ids[0, 0].item()) == int(b1_ids[0, 0].item())
    torch.testing.assert_close(s1_mm["codes"]["audio"][:1], b1_mm["codes"]["audio"])  # type: ignore[index]
    assert s_state._mtp_state._talker_inputs["r0"].length == 5

    s_state.on_request_preempted("r0", 0)
    saved_buf = s_state._mtp_state._suspended_audio["r0"]
    assert saved_buf.frame_embed.shape == (_HIDDEN,)
    s_state._mtp_state.resume_audio("r0", 0)
    replayed = torch.zeros((6, _HIDDEN), dtype=torch.float32)
    assert s_state._mtp_state.replay_inputs("r0", 0, 0, torch.ones(6, dtype=torch.long), replayed)
    s_state._mtp_state._restore_audio.pop("r0", None)
    s_state.intermediate_buffer.buffers[0]["meta"]["talker_text_offset"] = 1

    s2_ids, s2_n, _, s2_mm = _run_one_step(
        s_talker,
        s_state,
        s_reqs,
        s_base,
        s_sampler,
        _make_decode_batch(["r0"], [0], [5], [1], None),
    )
    assert s2_n.tolist() == [1]
    assert int(s2_ids[0, 0].item()) == int(b2_ids[0, 0].item())
    torch.testing.assert_close(s2_mm["codes"]["audio"], b2_mm["codes"]["audio"])  # type: ignore[index]


def test_mixed_unseeded_and_seeded_speculative_batch() -> None:
    assert not hasattr(_build_talker_and_state(spec_enabled=True)[1], "req_states")
    s_talker, s_state, s_reqs, s_base, s_sampler, spec = _build_talker_and_state(spec_enabled=True, perturbation=0.0)
    assert spec is not None
    _seed_request(s_state, s_sampler, slot=0, req_id="unseeded", seed=None, trailing_rows=1)
    _seed_request(s_state, s_sampler, slot=1, req_id="seeded", seed=99, trailing_rows=3)

    prev_batch = _make_decode_batch(["unseeded", "seeded"], [0, 1], [3, 3], [1, 1], None)
    proposal = spec.reserve_audio_drafts(s_state, prev_batch, torch.tensor([1, 1], dtype=torch.int32), 1)
    assert proposal is not None
    assert proposal[0].tolist() == [1]

    async_mixed_batch = _make_decode_batch(["unseeded", "seeded"], [0, 1], [4, 4], [2, 2], [1, 1])
    async_mixed_batch.input_ids[1] = -1
    ids, n_sampled, n_rejected, mm = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, async_mixed_batch)
    assert n_sampled.tolist() == [1, 2]
    assert n_rejected.tolist() == [1, 0]
    assert ids.shape == (2, 2)
    assert mm["meta"]["codec_frame_valid"].tolist() == [1, 0, 1, 1]  # type: ignore[index]
    assert s_state._mtp_state._talker_inputs["unseeded"].length == 5
    assert s_state._mtp_state.settled is not None and s_state._mtp_state.settled[0] == "unseeded"

    proposal2 = spec.reserve_audio_drafts(s_state, async_mixed_batch, n_sampled, 1)
    assert proposal2 is not None
    settled_mixed_batch = _make_decode_batch(["unseeded", "seeded"], [0, 1], [5, 6], [2, 2], [1, 1])
    settled_mixed_batch.input_ids[1] = -1
    _, n_sampled2, n_rejected2, mm2 = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, settled_mixed_batch)
    assert n_sampled2.tolist() == [1, 2]
    assert n_rejected2.tolist() == [1, 0]
    assert mm2["meta"]["codec_frame_valid"].tolist() == [1, 0, 1, 1]  # type: ignore[index]


def test_post_eos_inflight_step_and_logprobs_guard() -> None:
    s_talker, s_state, s_reqs, s_base, s_sampler, spec = _build_talker_and_state(spec_enabled=True, perturbation=0.0)
    assert spec is not None
    _seed_request(s_state, s_sampler, slot=0, req_id="r-eos", seed=42)
    _seed_request(s_state, s_sampler, slot=1, req_id="r-logprobs", seed=42)
    s_state.intermediate_buffer.buffers[1]["sampling_params"].logprobs = 1

    prev_batch = _make_decode_batch(["r-eos", "r-logprobs"], [0, 1], [3, 3], [1, 1], None)
    s_reqs.last_sampled_tokens[0] = _EOS_ID
    proposal = spec.reserve_audio_drafts(s_state, prev_batch, torch.tensor([1, 1], dtype=torch.int32), 1)
    assert proposal is not None
    assert proposal[0].tolist() == [0]
    assert int(spec.pending["r-eos"][1].item()) == -1
    assert "r-logprobs" not in spec.pending

    inflight_batch = _make_decode_batch(["r-eos", "r-logprobs"], [0, 1], [4, 4], [2, 2], [1, 1])
    inflight_batch.input_ids[0] = _EOS_ID
    inflight_batch.input_ids[3] = -1
    _, n_sampled, n_rejected, mm = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, inflight_batch)
    assert n_sampled.tolist() == [1, 1]
    assert n_rejected.tolist() == [1, 1]
    assert mm["meta"]["codec_frame_valid"].tolist() == [0, 0, 1, 0]  # type: ignore[index]


def test_silence_ban_boundary_and_first_audio_across_preemption() -> None:
    b_talker, b_state, b_reqs, b_base, b_sampler, _ = _build_talker_and_state(spec_enabled=False)
    b_talker._silence_ban_frames = 2
    b_talker._silence_mask[3] = True
    b_talker._req_x_vector_only["r0"] = True
    _seed_request(b_state, b_sampler, slot=0, req_id="r0", seed=314)

    with b_talker.mrv2_sampling_context(req_ids=["r0"], num_output_tokens=torch.tensor([1])):
        b1_ids, _, _, b1_mm = _run_one_step(
            b_talker, b_state, b_reqs, b_base, b_sampler, _make_decode_batch(["r0"], [0], [4], [1], None)
        )
    with b_talker.mrv2_sampling_context(req_ids=["r0"], num_output_tokens=torch.tensor([2])):
        b2_ids, _, _, b2_mm = _run_one_step(
            b_talker, b_state, b_reqs, b_base, b_sampler, _make_decode_batch(["r0"], [0], [5], [1], None)
        )

    s_talker, s_state, s_reqs, s_base, s_sampler, spec = _build_talker_and_state(spec_enabled=True, perturbation=0.0)
    assert spec is not None
    s_talker._silence_ban_frames = 2
    s_talker._silence_mask[3] = True
    s_talker._req_x_vector_only["r0"] = True
    _seed_request(s_state, s_sampler, slot=0, req_id="r0", seed=314)
    s_state._mtp_state.first_audio_requests.add("r0")
    s_state._mtp_state._first_audio_valid = torch.zeros(8, dtype=torch.bool)
    s_state._mtp_state._first_audio_valid[0] = True
    s_state._mtp_state.record_inputs(
        _make_decode_batch(["r0"], [0], [0], [4], None),
        torch.ones((4, _HIDDEN), dtype=torch.float32),
    )

    prev_batch = _make_decode_batch(["r0"], [0], [3], [1], None)
    assert spec.reserve_audio_drafts(s_state, prev_batch, torch.tensor([1], dtype=torch.int32), 1) is not None
    spec_batch = _make_decode_batch(["r0"], [0], [4], [2], [1])
    s_ids, s_n, _, s_mm = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, spec_batch)
    assert s_n.tolist() == [2]
    assert s_ids[0].tolist() == [int(b1_ids[0, 0].item()), int(b2_ids[0, 0].item())]
    torch.testing.assert_close(
        s_mm["codes"]["audio"],  # type: ignore[index]
        torch.cat([b1_mm["codes"]["audio"], b2_mm["codes"]["audio"]], dim=0),  # type: ignore[index]
    )
    assert s_mm["meta"]["first_audio"].tolist() == [1, 1]  # type: ignore[index]

    class _FailIfCalledFirstFrameDecoder:
        sample_rate = 24000

        def decode(self, _codes: torch.Tensor) -> torch.Tensor:
            raise AssertionError("first_frame_decoder must not re-fire after preemption replay")

    s_talker.first_frame_decoder = _FailIfCalledFirstFrameDecoder()  # type: ignore[assignment]
    s_state.on_request_preempted("r0", 0)
    s_state._mtp_state.release_request("r0", 0)
    assert "r0" not in s_state._mtp_state.first_audio_requests

    s_sampler.add_request(2, _SamplingParamsStub(seed=314))
    s_state._mtp_state.resume_audio("r0", 2)
    assert "r0" in s_state._mtp_state.first_audio_requests
    assert bool(s_state._mtp_state._first_audio_valid[2].item()) is True

    replay_batch = _make_decode_batch(["r0"], [2], [0], [7], None)
    replay_batch.is_prefilling_np[:] = True
    replay_batch.prefill_len_np[:] = 7
    replay_batch.num_computed_prefill_tokens_np[:] = 0
    _, r_n, _, r_mm = _run_one_step(s_talker, s_state, s_reqs, s_base, s_sampler, replay_batch)
    assert r_n.tolist() == [1]
    assert r_mm["meta"]["first_audio"][-1].item() == 1  # type: ignore[index]


def test_qwen3_tts_int8_deploy_overlay_leaves_default_unchanged(monkeypatch) -> None:
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    is_unspec = getattr(current_omni_platform, "is_unspecified", None)
    if not callable(is_unspec) or is_unspec():
        monkeypatch.setattr(current_omni_platform, "get_omni_ar_worker_cls", lambda: "unused", raising=False)
        monkeypatch.setattr(current_omni_platform, "device_name", "cuda", raising=False)

    default_deploy = load_deploy_config(get_deploy_config_path("qwen3_tts.yaml"))
    default_stages = merge_pipeline_deploy(QWEN3_TTS_PIPELINE, default_deploy)
    assert "speculative_config" not in default_stages[0].yaml_engine_args

    int8_deploy = load_deploy_config(get_deploy_config_path("qwen3_tts_int8.yaml"))
    int8_stages = merge_pipeline_deploy(QWEN3_TTS_PIPELINE, int8_deploy)
    spec = int8_stages[0].yaml_engine_args["speculative_config"]
    assert spec["method"] == QWEN3_TTS_SPEC_METHOD
    assert spec["num_speculative_tokens"] == 1
    assert int8_stages[0].yaml_engine_args["enable_prefix_caching"] is False
    assert int8_stages[0].yaml_engine_args["async_scheduling"] is True
    assert "speculative_config" not in int8_stages[1].yaml_engine_args
