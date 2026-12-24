# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 on Model Runner V2 and both samplers, on the GPU.

Each checkpoint's stage 0 runs in a real ``OmniARModelRunner``, set up as a
worker sets it up: vLLM's dummy loader fills the weights, the KV cache
layout is resolved as the engine core resolves it, and requests arrive as
the scheduler hands them over. Only the scheduler is played by the test.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    record_kv_cache_layout,
    resolve_kv_cache_layout,
)
from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

from tests.helpers.mark import hardware_test
from tests.model_executor.models.chatterbox.helpers import (
    DEPLOY,
    SEED,
    build_stage,
    model_parallel,
    random_voice,
    stage_vllm_config,
    write_model_dir,
)
from vllm_omni.core.sched.output import OmniNewRequestData, OmniSchedulerOutput
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.chatterbox.cfg_sampler import ChatterboxCFGSamplerAdapter
from vllm_omni.model_executor.models.chatterbox.chatterbox_s3gen import (
    ChatterboxS3Gen,
    Chunk,
    Reference,
    S3GenDecoder,
)
from vllm_omni.model_executor.models.chatterbox.conditioning import build_prompt
from vllm_omni.model_executor.models.chatterbox.original_heads import original_prefill_embeds, original_speech_embeds
from vllm_omni.model_executor.stage_input_processors.chatterbox import (
    expand_original_cfg_prompts,
    prepare_original_prompt,
)
from vllm_omni.request import OmniRequest
from vllm_omni.transformers_utils.configs.chatterbox import START_SPEECH_TOKEN, STOP_SPEECH_TOKEN, ChatterboxConfig
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

pytestmark = [pytest.mark.advanced_model]

# Room for every request a test schedules; the deploy files' budget is for a whole GPU.
KV_CACHE_BYTES = 1 << 30
BLOCKS_PER_REQUEST = 32
Runner = tuple[OmniARModelRunner, VllmConfig]


@pytest.fixture(scope="module")
def runners(model_dir: str) -> Iterator[Callable[[str], Runner]]:
    """Model Runner V2 for a checkpoint's stage 0, set up once per module as a worker sets it up."""
    built: dict[str, Runner] = {}

    def runner(variant: str) -> Runner:
        if variant not in built:
            config = stage_vllm_config(model_dir, DEPLOY[variant], 0, load_format="dummy")
            with set_current_vllm_config(config):
                model_runner = OmniARModelRunner(config, torch.device("cuda:0"))
                model_runner.load_model()
                layer_configs = model_runner.get_kv_cache_layer_configs()
                layouts = [layout.name for layout in get_supported_kv_cache_layouts(get_current_attn_backends(config))]
                record_kv_cache_layout(
                    config.cache_config, resolve_kv_cache_layout(config, [layouts], list(layer_configs.values())).name
                )
                (kv_cache_config,) = get_kv_cache_configs(
                    config, [layer_configs], [KV_CACHE_BYTES], get_global_kv_cache_groups(config, [layer_configs])
                )
                model_runner.initialize_kv_cache(kv_cache_config)
            built[variant] = model_runner, config
        return built[variant]

    with model_parallel():
        yield runner
        for model_runner, _ in built.values():
            model_runner.shutdown()


def new_request(
    req_id: str,
    prompt: dict,
    params: SamplingParams,
    *,
    slot: int = 0,
    external_id: str | None = None,
    generated: tuple[int, ...] = (),
    computed: int = 0,
) -> OmniNewRequestData:
    """A request as the scheduler hands it to the runner: new, or resumed after preemption.

    ``generated`` are the tokens a resumed request had sampled, recomputed
    with its prompt; ``computed`` how much of that the cache already holds.
    ``slot`` picks the request's KV cache blocks, distinct from those of the
    other requests of its test; every test finishes its requests.
    """
    request = OmniRequest(
        request_id=req_id,
        prompt_token_ids=prompt["prompt_token_ids"],
        sampling_params=params,
        pooling_params=None,
        external_req_id=external_id or req_id,
        additional_information=serialize_additional_information(prompt["additional_information"]),
    )
    request.num_computed_tokens = computed
    return OmniNewRequestData.from_request(
        request,
        (list(range(slot * BLOCKS_PER_REQUEST, (slot + 1) * BLOCKS_PER_REQUEST)),),
        prefill_token_ids=[*prompt["prompt_token_ids"], *generated],
    )


def step(
    new: Sequence[OmniNewRequestData] = (), decode: dict[str, int] | None = None, finished: set[str] | None = None
) -> OmniSchedulerOutput:
    """One scheduler step: new requests in full, and one token for each ``decode`` request at its progress."""
    decode = decode or {}
    num_scheduled = {data.req_id: len(data.prefill_token_ids) - data.num_computed_tokens for data in new}
    num_scheduled |= dict.fromkeys(decode, 1)
    return OmniSchedulerOutput(
        scheduled_new_reqs=list(new),
        scheduled_cached_reqs=CachedRequestData(
            req_ids=list(decode),
            new_token_ids=[[] for _ in decode],
            new_block_ids=[None for _ in decode],
            num_computed_tokens=list(decode.values()),
            num_output_tokens=[1 for _ in decode],
        ),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=finished or set(),
        free_encoder_mm_hashes=[],
    )


def run_step(runner: OmniARModelRunner, scheduler_output: OmniSchedulerOutput) -> dict[str, int]:
    """Execute and sample one step; the token each request sampled."""
    runner.execute_model(scheduler_output)
    output = runner.sample_tokens(None).get_output()
    return {req_id: tokens[0] for req_id, tokens in zip(output.req_ids, output.sampled_token_ids, strict=True)}


def greedy() -> SamplingParams:
    return SamplingParams(temperature=0.0, max_tokens=64)


def original_prompts(
    external_id: str, weight: float, params: SamplingParams | None = None
) -> list[tuple[dict, SamplingParams, str]]:
    """An Original request admitted as the engine admits it: with its companion when guided."""
    prompt = build_prompt(
        [12, 13, 14], random_voice(8, 250), ChatterboxConfig("original"), exaggeration=0.5, cfg_weight=weight
    )
    prompt["additional_information"]["global_request_id"] = [external_id]
    params = params or greedy()
    prepare_original_prompt(prompt, [params])
    admitted = [(prompt, params, external_id)]
    for expanded in expand_original_cfg_prompts(prompt, params):
        companion_params, _ = expanded.apply_overrides(params, [params])
        companion_id = external_id + expanded.request_id_suffix
        expanded.prompt["additional_information"]["global_request_id"] = [companion_id]
        admitted.append((expanded.prompt, companion_params, companion_id))
    return admitted


def stage0_request(variant: str, external_id: str) -> tuple[dict, SamplingParams, str]:
    """One unguided request of either checkpoint, admitted as the engine admits it."""
    return original_prompts(external_id, 0.0)[0]


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("variant", ["original"])
def test_forward_returns_the_backbones_tensor_unwrapped(runners: Callable[[str], Runner], variant: str) -> None:
    """Model Runner V2 sizes its CUDA graph's output from what ``forward`` returns.

    The registered class's output is a bare hidden-state tensor, nothing
    wrapped around it, and the step keeps it and samples from it.
    """
    runner, config = runners(variant)
    outputs: list[object] = []

    def forward_output(module: torch.nn.Module, args: tuple, output: object) -> None:
        outputs.append(output)

    hook = runner.model.register_forward_hook(forward_output)
    req_id = f"forward-{variant}"
    prompt, params, external_id = stage0_request(variant, req_id)
    try:
        with set_current_vllm_config(config):
            runner.execute_model(step([new_request(req_id, prompt, params, external_id=external_id)]))
            kept = runner.execute_model_state.hidden_states
            sampled = runner.sample_tokens(None).get_output().sampled_token_ids
    finally:
        hook.remove()
        runner.finish_requests(step(finished={req_id}))

    (output,) = outputs
    assert type(output) is torch.Tensor
    assert output.shape[0] >= len(prompt["prompt_token_ids"])
    assert output.shape[1] == runner.model.model.config.hidden_size
    # The runner keeps forward's tensor as the step's hidden states and samples from it.
    assert kept.data_ptr() == output.data_ptr()
    assert torch.equal(kept, output[: kept.shape[0]])
    assert 0 <= sampled[0][0] <= STOP_SPEECH_TOKEN


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_model_runner_v2_embeds_a_mixed_step_through_the_hooks(runners: Callable[[str], Runner]) -> None:
    """V2 orders decode rows first, embeds every row itself, then calls the hooks.

    The second step holds two decode rows; a one-token row of a request
    recomputed after preemption, which is past its prompt and so goes to the
    decode hook too; a recomputed request whose prefill runs two generated
    tokens past its prompt; and a whole prompt. What reaches ``forward`` is
    compared with the embeddings each row should have, and no hook wrote
    anything into a request's payload.
    """
    runner, config = runners("original")
    heads = runner.model.model.heads
    torch.manual_seed(6)
    admitted = {name: original_prompts(f"mixed-{name}", 0.0)[0] for name in "abcde"}
    prompts = {name: prompt for name, (prompt, _, _) in admitted.items()}
    lengths = {name: len(prompt["prompt_token_ids"]) for name, prompt in prompts.items()}
    embeds: dict[str, torch.Tensor] = {}

    def forward_inputs(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        embeds["step"] = kwargs["inputs_embeds"].clone()

    def prompt_embeds(name: str) -> torch.Tensor:
        info = prompts[name]["additional_information"]
        return original_prefill_embeds(
            heads,
            torch.tensor(info["ids"]["prompt"], device="cuda"),
            torch.tensor(info["ids"]["speech_token"], device="cuda"),
            info["embed"]["voice"].to(device="cuda", dtype=heads.text_emb.weight.dtype),
            exaggeration=info["chatterbox"]["exaggeration"],
        )

    def speech_embeds(ids: list[int], first_position: int) -> torch.Tensor:
        tokens = torch.tensor(ids, device="cuda")
        positions = torch.arange(first_position, first_position + len(ids), device="cuda")
        return original_speech_embeds(heads, tokens, positions)

    req = {name: f"mixed-{name}" for name in prompts}
    with set_current_vllm_config(config):
        first = run_step(
            runner,
            step(
                [
                    new_request(req[name], prompts[name], admitted[name][1], slot=slot, external_id=admitted[name][2])
                    for slot, name in enumerate("ab")
                ]
            ),
        )
        hook = runner.model.register_forward_pre_hook(forward_inputs, with_kwargs=True)
        try:
            # A resumed row past its prompt takes the decode hook, which does
            # not register guidance. Production registers on the first prefill.
            runner.model.model.cfg_pairs[req["c"]] = admitted["c"][1].extra_args["chatterbox_cfg"]
            second = step(
                [
                    new_request(
                        req["c"],
                        prompts["c"],
                        admitted["c"][1],
                        slot=2,
                        external_id=admitted["c"][2],
                        generated=(12,),
                        computed=lengths["c"],
                    ),
                    new_request(
                        req["d"],
                        prompts["d"],
                        admitted["d"][1],
                        slot=3,
                        external_id=admitted["d"][2],
                        generated=(13, 14),
                    ),
                    new_request(req["e"], prompts["e"], admitted["e"][1], slot=4, external_id=admitted["e"][2]),
                ],
                decode={req["a"]: lengths["a"], req["b"]: lengths["b"]},
            )
            run_step(runner, second)
        finally:
            hook.remove()
            buffers = {
                req_id: set(runner.model_state.intermediate_buffer.buffers[index])
                for req_id, index in runner.req_states.req_id_to_index.items()
                if req_id in req.values()
            }
            runner.finish_requests(step(finished=set(req.values())))

    expected = {
        req["a"]: speech_embeds([first[req["a"]]], 1),
        req["b"]: speech_embeds([first[req["b"]]], 1),
        req["c"]: speech_embeds([12], 1),
        req["d"]: torch.cat([prompt_embeds("d"), speech_embeds([13, 14], 1)]),
        req["e"]: prompt_embeds("e"),
    }
    order = sort_batch_req_ids(second.num_scheduled_tokens, {}, runner.decode_query_len)
    assert set(order[:3]) == {req["a"], req["b"], req["c"]}
    assert torch.equal(embeds["step"][: second.total_num_scheduled_tokens], torch.cat([expected[r] for r in order]))
    # The request's payload beside the runner's own two keys, as the requests arrived.
    assert buffers == dict.fromkeys(
        req.values(), {"req_id", "sampling_params", "ids", "embed", "chatterbox", "global_request_id"}
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("variant", ["original"])
def test_mrv2_sampling_transports_tokens_without_unused_hidden_states(
    runners: Callable[[str], Runner], variant: str
) -> None:
    """The stage's sampler returns the runner's own sampling, flagged token-only.

    Stage 1 reads the sampled ids, never the hidden states, and the runner
    keeps forward's per-token streaming payload.
    """
    runner, config = runners(variant)
    req_id = f"transport-{variant}"
    prompt, params, external_id = stage0_request(variant, req_id)
    with set_current_vllm_config(config):
        runner.execute_model(step([new_request(req_id, prompt, params, external_id=external_id)]))
        state = runner.execute_model_state
        try:
            standard = runner.sample(state.hidden_states, state.input_batch, None)
            result = runner.sampler.sample_step(
                state.hidden_states, state.input_batch, runner.req_states, None, runner.sample
            )
        finally:
            runner.sample_tokens(None)
            runner.finish_requests(step(finished={req_id}))

    assert torch.equal(result.sampler_output.sampled_token_ids, standard[0].sampled_token_ids)
    assert torch.equal(result.num_sampled, standard[1]) and torch.equal(result.num_rejected, standard[2])
    assert result.multimodal_outputs is None  # Preserve forward's per-token streaming metadata.
    assert result.include_hidden_states is False
    assert result.owns_multimodal_outputs is True


def guided_step(runner: OmniARModelRunner, config: VllmConfig, name: str, seed: int | None) -> tuple:
    """A guided Original pair prefilled in one step; its batch, before sampling."""
    params = greedy() if seed is None else SamplingParams(temperature=1.0, seed=seed, max_tokens=64)
    admitted = original_prompts(name, 0.5, params)
    if seed is not None:
        # The companion inherits its parent's seed; its own makes the delegate's
        # draws differ between the rows, so whose token they end with shows.
        admitted[1][1].seed = seed + 1
    new = [
        new_request(name + suffix, prompt, request_params, slot=slot, external_id=external_id)
        for slot, ((prompt, request_params, external_id), suffix) in enumerate(zip(admitted, ("", "-u"), strict=True))
    ]
    with set_current_vllm_config(config):
        runner.execute_model(step(new))
    return runner.execute_model_state.input_batch, [data.req_id for data in new]


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_mrv2_guidance_precedes_delegate_and_tokens_follow_conditional(runners: Callable[[str], Runner]) -> None:
    """Both rows sample the guided logits, and the companion takes the conditional's token.

    The pair is registered by the stage's own preprocessing of the step.
    Greedy: either row alone would pick token 1, the guided logits pick 0.
    Seeded: the delegate draws differently for the two rows, and the
    companion still ends with the conditional row's token.
    """
    runner, config = runners("original")
    for name, seed in (("guided-greedy", None), ("guided-seeded", 9)):
        batch, (cond_id, uncond_id) = guided_step(runner, config, name, seed)
        rows = {req_id: row for row, req_id in enumerate(batch.req_ids)}
        logits = torch.zeros(2, runner.model.model.config.vocab_size, device="cuda")
        if seed is None:
            logits[rows[uncond_id], :2] = torch.tensor([-2.0, 1.5])
            logits[rows[cond_id], :2] = torch.tensor([1.0, 1.2])
        try:
            with set_current_vllm_config(config):
                guided, _ = runner.sampler.cfg_sampler.prepare_logits(logits, batch.req_ids)
                delegate = runner.sampler.base_sampler(guided.clone(), batch).sampled_token_ids.clone()
                tokens = runner.sampler(logits.clone(), batch).sampled_token_ids
        finally:
            runner.sample_tokens(None)
            runner.finish_requests(step(finished={cond_id, uncond_id}))
        if seed is None:
            assert logits.argmax(dim=1).tolist() == [1, 1]
            assert tokens.tolist() == [[0], [0]]
        else:
            assert delegate[rows[uncond_id]] != delegate[rows[cond_id]]
            assert tokens[rows[uncond_id]] == tokens[rows[cond_id]] == delegate[rows[cond_id]]


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_mrv2_warmup_rows_sample_unpaired_and_masked(runners: Callable[[str], Runner]) -> None:
    """The runner's own warmup batches carry random ids and no prompt; kernel warmup uses ``_warmup_`` ids.

    Neither needs a guidance registration, both still get the speech-token
    mask (token 5 or 7 wins only if the start token and the ids past the
    stop token are masked), and each row keeps its own token. A batch that
    reports a real prompt for an unregistered id is refused.
    """
    runner, config = runners("original")
    sampler = ChatterboxCFGSamplerAdapter(runner.sampler.base_sampler, {})
    vocab = runner.model.model.config.vocab_size
    logits = torch.ones(2, vocab, device="cuda")
    logits[:, START_SPEECH_TOKEN] = 100.0
    logits[:, STOP_SPEECH_TOKEN + 1 :] = 100.0
    logits[0, 5], logits[1, 7] = 50.0, 50.0
    with set_current_vllm_config(config):
        warmup = InputBatch.make_dummy(2, 2, runner.input_buffers)
        assert not warmup.prefill_len_np.any()
        assert sampler(logits.clone(), warmup).sampled_token_ids.tolist() == [[5], [7]]

        kernel = replace(
            InputBatch.make_dummy(1, 1, runner.input_buffers), req_ids=["_warmup_0_"], prefill_len_np=np.array([1])
        )
        assert sampler(logits[:1].clone(), kernel).sampled_token_ids.tolist() == [[5]]

        real = replace(InputBatch.make_dummy(1, 1, runner.input_buffers), prefill_len_np=np.array([42]))
        with pytest.raises(ValueError, match="Missing Chatterbox CFG registration"):
            sampler(logits[:1].clone(), real)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_stage_1_noise_is_the_same_draw_when_built_on_the_gpu(model_dir: str) -> None:
    """vLLM's loader builds stage 1 inside a GPU default-device context; its flow noise is the CPU's draw."""
    config = stage_vllm_config(model_dir, DEPLOY["original"], 1)
    on_cpu = S3GenDecoder(config.model_config.hf_config, config.model_config.max_model_len, SEED)

    stage = build_stage(config, "cuda").model

    assert stage.flow_noise.device.type == stage.trim_fade.device.type == "cuda"
    assert torch.equal(stage.flow_noise.cpu(), on_cpu.flow_noise)


def _gpu_reference(prompt_tokens: int, device: torch.device) -> Reference:
    return Reference(
        prompt_token=torch.randint(0, 6560, (1, prompt_tokens), device=device, dtype=torch.long),
        prompt_feat=torch.randn(1, prompt_tokens * 2, 80, device=device, dtype=torch.float32),
        embedding=torch.randn(1, 192, device=device, dtype=torch.float32),
    )


def _stage_1_batches(device: torch.device) -> tuple[list[Chunk], list[Chunk]]:
    """An equal-length and a mixed-length batch of first chunks."""
    ref_a, ref_b = _gpu_reference(40, device), _gpu_reference(32, device)

    def chunk(tokens: int, ref: Reference, final: bool) -> Chunk:
        return Chunk(torch.randint(0, 6560, (tokens,), device=device), 0, ref, None, final, start=0)

    return [chunk(23, ref_a, False), chunk(23, ref_a, False)], [chunk(23, ref_a, False), chunk(20, ref_b, True)]


def _cosine(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    flat_a, flat_b = (torch.cat([m.reshape(-1) for m in mels]) for mels in (a, b))
    assert torch.isfinite(flat_a).all() and torch.isfinite(flat_b).all()
    return torch.nn.functional.cosine_similarity(flat_a, flat_b, dim=0).item()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("variant", ["original"])
def test_stage_1_flow_mirror_matches_autocast(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The BF16 mirror gives the mels of the FP32 flow under BF16 autocast, on equal and mixed batches."""
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    cfg = ChatterboxConfig(variant=variant, flow_dtype="bfloat16")
    decoder = S3GenDecoder(cfg, max_utterance_tokens=512, noise_seed=0).to(device).eval()

    for chunks in _stage_1_batches(device):
        with monkeypatch.context() as patch:
            patch.setattr(decoder, "_get_flow_mirror", lambda: None)
            expected = decoder.chunk_mels(chunks)
        assert _cosine(expected, decoder.chunk_mels(chunks)) > 0.999

    assert decoder._flow_mirror is not None
    assert decoder._flow_mirror.flow.input_embedding.weight.dtype == torch.bfloat16


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("variant", ["original"])
def test_stage_1_varlen_runs_on_mixed_batches_only_and_matches_sdpa(variant: str) -> None:
    """Only mixed-length batches call the varlen kernel, whose mels match masked SDPA's."""
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    cfg = ChatterboxConfig(variant=variant, flow_dtype="bfloat16")
    decoder = S3GenDecoder(cfg, max_utterance_tokens=512, noise_seed=0).to(device).eval()
    mirror = decoder._get_flow_mirror()
    assert mirror is not None
    estimator = mirror.estimator
    if not estimator.uses_fa_varlen:
        pytest.skip("vLLM's FlashAttention varlen kernel does not support this GPU")

    kernel = estimator.fa_varlen
    calls: list[int] = []

    def record(*args, **kwargs):
        calls.append(kwargs["fa_version"])
        return kernel(*args, **kwargs)

    blocks = [tb for group in (estimator.down_tbs, estimator.mid_tbs, estimator.up_tbs) for tbs in group for tb in tbs]
    for block in blocks:
        block.fa_varlen = record
    equal, mixed = _stage_1_batches(device)

    decoder.chunk_mels(equal)
    assert not calls
    varlen = decoder.chunk_mels(mixed)
    assert calls == [estimator.fa_version] * (len(blocks) * cfg.n_cfm_timesteps)

    calls.clear()
    estimator.fa_varlen = None
    sdpa = decoder.chunk_mels(mixed)
    assert not calls
    assert _cosine(sdpa, varlen) > 0.999


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_stage_1_flow_mirror_keeps_fp32_weights_and_drops_on_reload() -> None:
    """The mirror leaves the FP32 state dict and module hooks alone.

    Loading weights into the whole decoder or only into its flow replaces it.
    """
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    cfg = ChatterboxConfig(variant="original", flow_dtype="bfloat16")
    decoder = S3GenDecoder(cfg, max_utterance_tokens=512, noise_seed=0).to(device).eval()
    keys = set(decoder.state_dict())
    chunks = [Chunk(torch.randint(0, 6560, (23,), device=device), 0, _gpu_reference(30, device), None, True)]

    before = decoder.chunk_mels(chunks)
    assert decoder._flow_mirror is not None
    assert set(decoder.state_dict()) == keys
    assert all(p.dtype == torch.float32 for p in decoder.flow.parameters())

    torch.manual_seed(99)
    other = S3GenDecoder(cfg, max_utterance_tokens=512, noise_seed=0).to(device).eval()
    decoder.load_state_dict(other.state_dict(), strict=True)
    assert decoder._flow_mirror is None
    after = decoder.chunk_mels(chunks)
    assert not torch.allclose(before[0], after[0])
    assert torch.equal(after[0], other.chunk_mels(chunks)[0])
    decoder.flow.load_state_dict(other.flow.state_dict(), strict=True)
    assert decoder._flow_mirror is None

    flow_dtypes: list[torch.dtype] = []
    vocoder_dtypes: list[torch.dtype] = []
    hooks = [
        decoder.flow.decoder.register_forward_hook(lambda _m, _inp, out: flow_dtypes.append(out[0].dtype)),
        decoder.mel2wav.conv_pre.register_forward_pre_hook(lambda _m, inp: vocoder_dtypes.append(inp[0].dtype)),
    ]
    try:
        ((audio, state),) = decoder.chunked_decode_streaming(chunks)
    finally:
        for hook in hooks:
            hook.remove()
    assert flow_dtypes == [torch.bfloat16]
    assert vocoder_dtypes == [torch.float32]
    assert audio.dtype == torch.float32 and torch.isfinite(audio).all() and state is None


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_stage_1_flow_mirror_follows_flow_dtype_and_device() -> None:
    """A mirror built for one ``flow_dtype`` is not reused for another, nor kept off CUDA.

    The decoder benchmark's precision probe switches ``flow_dtype`` between
    calls on one decoder.
    """
    device = torch.device("cuda:0")
    torch.manual_seed(12)
    cfg = ChatterboxConfig(variant="original", flow_dtype="float32")
    decoder = S3GenDecoder(cfg, max_utterance_tokens=512, noise_seed=0).to(device).eval()

    fp32 = decoder._get_flow_mirror()
    assert fp32 is not None and fp32.dtype == torch.float32 and fp32.flow is decoder.flow
    cfg.flow_dtype = "bfloat16"
    bf16 = decoder._get_flow_mirror()
    assert bf16 is not None and bf16.dtype == torch.bfloat16 and bf16 is not fp32
    cfg.flow_dtype = "float32"
    decoder.process_weights_after_loading()
    assert decoder._flow_mirror is not bf16 and decoder._flow_mirror.dtype == torch.float32

    decoder.to("cpu")
    assert decoder._get_flow_mirror() is None and decoder._flow_mirror is None


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_stage_1_flow_mirror_follows_kernel_format_reload(tmp_path: Path) -> None:
    """A kernel-format reload copies into the parameters without ``load_state_dict``.

    The mirror follows it in place: same object, same tensor addresses.
    """
    device = torch.device("cuda:0")
    vllm_config = stage_vllm_config(write_model_dir(tmp_path), DEPLOY["original"], 1)
    torch.manual_seed(1)
    with torch.device(device):
        stage = ChatterboxS3Gen(vllm_config=vllm_config)
    stage.load_weights([(name, tensor.to(device)) for name, tensor in stage.state_dict().items()])
    finalize_model_weights(stage)
    stage.eval()
    mirror = stage._flow_mirror
    assert mirror is not None
    addresses = {name: tensor.data_ptr() for name, tensor in mirror.flow.state_dict().items()}

    torch.manual_seed(2)
    new = {name: torch.randn_like(param) for name, param in stage.named_parameters()}
    with set_current_vllm_config(vllm_config), torch.no_grad():
        reload_weights(vllm_config, stage, iter(new.items()), None, is_checkpoint_format=False)

    assert stage._get_flow_mirror() is mirror
    assert {name: tensor.data_ptr() for name, tensor in mirror.flow.state_dict().items()} == addresses
    for name, param in mirror.flow.named_parameters():
        assert torch.equal(param, new[f"flow.{name}"].to(torch.bfloat16)), name


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_stage_1_startup_hook_runs_the_varlen_kernel(tmp_path: Path) -> None:
    """Loading builds the mirror and the worker's startup hook runs its varlen kernel once."""
    device = torch.device("cuda:0")
    with torch.device(device):
        stage = ChatterboxS3Gen(vllm_config=stage_vllm_config(write_model_dir(tmp_path), DEPLOY["original"], 1))
    assert stage._flow_mirror is None
    stage.load_weights([(name, tensor.to(device)) for name, tensor in stage.state_dict().items()])
    finalize_model_weights(stage)
    stage.eval()
    mirror = stage._flow_mirror
    assert mirror is not None
    if not mirror.estimator.uses_fa_varlen:
        pytest.skip("vLLM's FlashAttention varlen kernel does not support this GPU")

    block = mirror.estimator.mid_tbs[0][0]
    kernel = block.fa_varlen
    seqlens: list[list[int]] = []

    def record(*args, **kwargs):
        out = kernel(*args, **kwargs)
        assert torch.isfinite(out).all()
        seqlens.append(kwargs["cu_seqlens_q"].tolist())
        return out

    block.fa_varlen = record
    stage.capture_auxiliary_graphs()

    assert seqlens == [[0, 1, 2]]
    assert stage._flow_mirror is mirror
