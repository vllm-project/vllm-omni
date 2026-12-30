# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure-CPU tests for Duo Intent C2 clock_off, protocol binding, prompt v2/legacy, and turn-taking."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace as Ns

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.models.duo import bundle as _b
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.model_executor.models.duo import duplex as duplex_mod
from vllm_omni.model_executor.models.duo import frame_v5 as f5
from vllm_omni.model_executor.models.duo import intent as intent_mod
from vllm_omni.model_executor.models.duo import intent_c2 as c2
from vllm_omni.model_executor.models.duo.intent_adapter import load_intent_adapter
from vllm_omni.worker.model_states.omni_model_state import OmniModelState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _clock(freq: bool = True, seed: int = 7) -> dict[str, torch.Tensor]:
    g, ck = torch.Generator().manual_seed(seed), {}
    for i in range(8):
        ck[f"{i}.q.weight"] = torch.randn(c2.EXTRA_DIM, c2.HEAD_DIM, generator=g) * 0.1
        ck[f"{i}.k.weight"] = torch.randn(c2.EXTRA_DIM, c2.HEAD_DIM, generator=g) * 0.1
        ck[f"{i}.gate"] = torch.randn(64, generator=g) * 0.2
        if freq:
            ck[f"{i}.freq"] = torch.linspace(1.0, 2.0, c2.EXTRA_DIM // 2)
    return ck


def _save(tmp_path, ck, name="c2.pt"):
    p = tmp_path / name
    torch.save({"clock": ck}, p)
    return p


class _Tok:
    def __init__(self, eos: int = 151645):
        self._s = {"<wait>": 151676, "<blank>": 151677, "<chunk_708>": 151679, "<speak>": 151680, "<|im_end|>": eos}
        self._r = {v: k for k, v in self._s.items()}
        self.all_special_tokens, self.all_special_ids = list(self._s), list(self._s.values())

    def __len__(self):
        return 152000

    def encode(self, t, add_special_tokens=False):
        return [self._s[t]] if t in self._s else [ord(c) % 1000 + 10 for c in t]

    def convert_tokens_to_ids(self, t):
        return self._s.get(t, -1)

    def convert_ids_to_tokens(self, i):
        return self._r.get(i)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

    def __call__(self, t, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) % 1000 + 10 for c in t]}
        return {**out, "offset_mapping": [(i, i + 1) for i in range(len(t))]} if return_offsets_mapping else out


def test_clock_checkpoint_and_tp(tmp_path):
    for inc in (True, False):
        ld = c2.load_clock(_save(tmp_path, _clock(inc), f"c2_{inc}.pt"))
        assert ld["0.q.weight"].shape == (16, 128) and ld["7.gate"].shape == (64,)
    for key, val in (("7.gate", None), ("2.gate", torch.full((64,), float("nan")))):
        ck = _clock()
        ck.pop(key) if val is None else ck.__setitem__(key, val)
        with pytest.raises(ValueError):
            c2.load_clock(_save(tmp_path, ck, "bad.pt"))
    clock, g = _clock(seed=13), torch.Generator().manual_seed(99)
    q, k = torch.randn(5, 64, c2.HEAD_DIM, generator=g), torch.randn(5, 8, c2.HEAD_DIM, generator=g)
    en = torch.tensor([False, False, True, True, False])
    rdq, rdk = c2.ClockOff(clock, c2.FIRST_LAYER + 3, 1, 0, "cpu", torch.float32)(q, k, en)
    z = zip(q.chunk(4, 1), k.chunk(4, 1), strict=True)
    ps = [c2.ClockOff(clock, c2.FIRST_LAYER + 3, 4, r, "cpu", torch.float32)(a, b, en) for r, (a, b) in enumerate(z)]
    torch.testing.assert_close(torch.cat([p[0] for p in ps], 1), rdq)
    torch.testing.assert_close(torch.cat([p[1] for p in ps], 1), rdk)
    for bad in ((55, 1, 0), (56, 3, 0), (56, 4, 4)):
        with pytest.raises(ValueError):
            c2.ClockOff(clock, *bad, "cpu", torch.float32)


def test_c2_attention_mask_and_transactional_install(tmp_path, monkeypatch):
    import vllm.distributed as vllm_dist
    import vllm.model_executor.layers.attention as vllm_attn

    H, E, C, S, n = c2.HEAD_DIM, c2.EXTRA_DIM, c2.CACHE_DIM, c2.SCALE, 6
    qs, kvs = 8 * H, H
    qkv = torch.randn(n, qs + 2 * kvs, generator=torch.Generator().manual_seed(42))

    def _rope(pos, qf, kf):
        qf.mul_(-1.5)
        kf.mul_(-1.5)
        return qf, kf

    def _sdpa(qh, kh, vh):
        kh, vh = kh.repeat_interleave(8, 1).transpose(0, 1), vh.repeat_interleave(8, 1).transpose(0, 1)
        out = F.scaled_dot_product_attention(qh.transpose(0, 1), kh, vh, is_causal=True, scale=S)
        return out.transpose(0, 1).reshape(n, -1)

    class _Attn(nn.Module):
        def forward(self, qf, kf, vf):
            self.v = vf.view(n, 1, C).clone()
            return _sdpa(qf.view(n, 8, C), kf.view(n, 1, C), self.v)

    clock, mask, pos, idn, attn = _clock(seed=21), c2.C2Mask(16, "cpu"), torch.arange(n), nn.Identity(), _Attn()
    mask.prepare([0], [n], [{"intent_first_user": 3}])
    kw_o = {"qkv_proj": lambda x: (qkv.clone(), None), "o_proj": lambda x: (x, None), "rotary_emb": _rope}
    orig = Ns(**kw_o, q_norm=idn, k_norm=idn, q_size=qs, kv_size=kvs)
    branch = c2.ClockOff(clock, c2.FIRST_LAYER, 8, 2, "cpu", torch.float32)
    out = c2.C2Attention(orig, attn, branch, mask)(pos, torch.zeros(n, 4))
    assert torch.equal(attn.v[..., H:], torch.zeros(n, 1, E))
    q0, k0, v0 = (t.view(n, -1, H) for t in qkv.split((qs, kvs, kvs), -1))
    dq, dk = branch(q0, k0, mask.enabled[:n])
    ref = _sdpa(torch.cat((q0 * -1.5, dq), -1), torch.cat((k0 * -1.5, dk), -1), v0)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)

    m, a, b = c2.C2Mask(8, "cpu"), c2.C2Mask(8, "cpu"), c2.C2Mask(8, "cpu")
    ptr = m.enabled.data_ptr()
    m.prepare([0, 7], [3, 2], [{"intent_first_user": 2}, {"intent_first_user": 4}])
    assert m.enabled.tolist() == [False, False, True, True, True, False, False, False] and m.enabled.data_ptr() == ptr
    a.prepare([1], [4], [{"intent_first_user": 3}])
    b.prepare([1, 3], [2, 2], [{"intent_first_user": 3}, {"intent_first_user": 3}])
    assert a.enabled.tolist() == b.enabled.tolist()

    clock_path = _save(tmp_path, clock)
    reg: dict[str, object] = {}

    class _FakeAttn(nn.Module):
        def __init__(self, nh, hs, scale, num_kv_heads, cache_config, prefix, attn_type):
            super().__init__()
            self.num_heads, self.head_size, self.num_kv_heads, self.layer_name = nh, hs, num_kv_heads, prefix
            reg[prefix] = self

    def _dec():
        reg.clear()
        kw = {"qkv_proj": idn, "o_proj": idn, "q_norm": idn, "k_norm": idn, "rotary_emb": idn}
        lys = []
        for i in range(64):
            o = Ns(head_size=128, num_heads=16, num_kv_heads=2, layer_name=f"l.{i}", attn_type="dec")
            reg[o.layer_name] = o
            lys.append(Ns(self_attn=Ns(**kw, q_size=2048, kv_size=256, attn=o)))
        return Ns(layers=lys, embed_tokens=Ns(weight=torch.empty(1)))

    sc, cc, mc = Ns(max_num_batched_tokens=32), Ns(static_forward_context=reg), Ns(dtype=torch.float32)
    cfg = Ns(scheduler_config=sc, compilation_config=cc, model_config=mc, cache_config=object())
    monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(vllm_attn, "Attention", _FakeAttn)
    dec_w, real_cls, calls = _dec(), c2.C2Attention, [0]
    origs = {i: (dec_w.layers[i].self_attn, dec_w.layers[i].self_attn.attn) for i in range(56, 64)}

    def _fail_wrap(*args, **kw):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("boom")
        return real_cls(*args, **kw)

    monkeypatch.setattr(c2, "C2Attention", _fail_wrap)
    with pytest.raises(RuntimeError, match="boom"):
        c2.install_c2(dec_w, cfg, clock_path)
    assert all(dec_w.layers[i].self_attn is sa and reg[oa.layer_name] is oa for i, (sa, oa) in origs.items())
    monkeypatch.setattr(c2, "C2Attention", real_cls)
    dec_ok = _dec()
    inst = c2.install_c2(dec_ok, cfg, clock_path)
    assert not isinstance(dec_ok.layers[55].self_attn, c2.C2Attention)
    ok_ly = [isinstance(dec_ok.layers[i].self_attn, c2.C2Attention) for i in range(56, 64)]
    assert all(ok_ly) and dec_ok.layers[56].self_attn.mask is inst

    model = object.__new__(intent_mod.DuoIntentForConditionalGeneration)
    nn.Module.__init__(model)
    model.deepstack_input_embeds, model.deepstack_input_embeds_num_tokens = [torch.ones(8, 4)], 0
    model.c2_mask = c2.C2Mask(8, "cpu")
    st = object.__new__(intent_mod.DuoIntentModelState)
    st.model = model
    a1 = {"start": 9, "limit": 4, "wait": 10, "speak": 11, "eos": 12, "speak_bias": 0.5}
    a2 = {**a1, "start": 3}
    sbufs = [
        {"sampling_params": Ns(extra_args={"intent_first_user": 4, "realization_action": a1})},
        {"sampling_params": Ns(extra_args={"intent_first_user": 2, "realization_action": a2})},
    ]
    ids_t, pos_t = torch.tensor([100, 101, 200, 201, 202, 9, 9, 9]), torch.tensor([[0, 1, 2, 3, 4, 9, 9, 9]] * 3)
    ns_t, nc_t = np.array([2, 3]), np.array([7, 0])
    batch = Ns(num_reqs=2, input_ids=ids_t, positions=pos_t, num_scheduled_tokens=ns_t, num_computed_tokens_np=nc_t)
    monkeypatch.setattr(OmniModelState, "prepare_inputs", lambda *a: {"model_intermediate_buffer": sbufs})
    monkeypatch.setattr(OmniModelState, "prepare_dummy_inputs", lambda *a: {})
    monkeypatch.setattr(OmniModelState, "postprocess_model_output", lambda *a: (torch.zeros(5, 2), {}))
    monkeypatch.setattr(OmniModelState, "on_requests_finished", lambda *a: None)
    st.prepare_inputs(batch, None)
    assert model.c2_mask.enabled.tolist() == [True, True, False, False, True, False, False, False]
    assert model._realization_speak_bias.tolist() == [0.5, 0.5]
    got_ids = st.postprocess_model_output(None, batch, None)[1]["realization_token_ids"].tolist()
    assert got_ids == [100, 101, 200, 201, 202]
    st.prepare_dummy_inputs(1, 4)
    assert not model.c2_mask.enabled.any() and model._realization_action_rows is None
    st.on_requests_finished({"req-b"})
    assert torch.equal(model.deepstack_input_embeds[0], torch.zeros(8, 4))


def test_protocol_worker_binding_prompts_and_action_grammar(tmp_path, monkeypatch):
    root, tids = tmp_path / "ad", [151676, 151677, 151679, 151680]
    root.mkdir()
    mods = "q_proj k_proj v_proj o_proj lm_head".split()
    acfg = {"r": 8, "lora_alpha": 16, "target_modules": mods, "trainable_token_indices": tids}
    files = {
        "tokenizer.json": b'{"model":{"vocab":{}},"added_tokens":[]}',
        "chat_template.jinja": b"{{ m }}",
        "adapter_model.safetensors": b"ad",
        "adapter_config.json": json.dumps(acfg).encode(),
    }
    for n, raw in files.items():
        (root / n).write_bytes(raw)
    (root / _b.DUO_1_2_INTENT_C2_FILENAME).write_bytes(b"c2")
    sh = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    sp = {k: {"text": f"<{k}>", "id": tid} for k, tid in (("wait", 151676), ("blank", 151677), ("speak", 151680))}
    ad_sha, c2_sha = _b.DUO_1_2_INTENT_ADAPTER_SHA256, _b.DUO_1_2_INTENT_C2_SHA256
    base: dict[str, object] = {
        "schema": "duplex_qwenvl_checkpoint_v1",
        "training_protocol": "strict_causal_chunk_prediction_v1",
    }
    base |= {"h50_layer": 50, "chunk_clock": {"fps": 24, "frames": [17]}, "trainable_token_ids": tids}
    base |= {"chunk_tokens": {"708": {"text": "<chunk_708>", "id": 151679}}, "special_tokens": sp}
    base |= {"training_options": {"explicit_speak_token": True}, "tokenizer_json_sha256": sh["tokenizer.json"]}
    base |= {"chat_template_sha256": sh["chat_template.jinja"], "adapter_model_sha256": ad_sha}
    base["adapter_config_sha256"] = sh["adapter_config.json"]
    pm12, r12 = root / "protocol_manifest.json", root / "serving.protocol.json"
    pm12.write_text(json.dumps({**base, "tokenizer_json_sha256": "old_tok"}))
    tr = {"old_sha256": "old_tok", "actual_sha256": sh["tokenizer.json"]}
    topts = {"explicit_speak_token": True, "video_cache_contract": {"max_pixels": [262144]}}
    r12_doc = {**base, "intent_version": "2.1.3", "intent_c2_clock_off": _b.DUO_1_2_INTENT_C2_FILENAME}
    r12_doc |= {"intent_c2_sha256": c2_sha, "tokenizer_transition": tr, "training_options": topts}
    r12.write_text(json.dumps(r12_doc))
    alt_c2, bad_c2, wrong_ad = tmp_path / "alt.pt", tmp_path / "bad.pt", tmp_path / "wrong_ad"
    alt_c2.write_bytes(b"c2")
    bad_c2.write_bytes(b"bad")
    wrong_ad.mkdir()
    (wrong_ad / "adapter_model.safetensors").write_bytes(b"wrong")
    smap = {str(pm12): _b.DUO_1_2_PROTOCOL_MANIFEST_SHA256, str(alt_c2): c2_sha}
    smap |= {str(root / _b.DUO_1_2_INTENT_C2_FILENAME): c2_sha, str(root / "adapter_model.safetensors"): ad_sha}
    for mod in (f5, duplex_mod):
        monkeypatch.setattr(mod, "sha256_file", lambda p: smap.get(str(p), _b.sha256_file(p)))

    tok = _Tok()
    res = f5.bind_intent_protocol(tok, root, r12, protocol_manifest_path=pm12, profile="1.2")
    assert res["intent_version"] == "2.1.3"
    with pytest.raises(ValueError, match="EOS"):
        f5.bind_intent_protocol(_Tok(eos=999999), root, r12, protocol_manifest_path=pm12, profile="1.2")
    mk = f5.forbidden_token_ids(tok)

    def _mc(ap, mask, c2p):
        return Ns(hf_config=Ns(intent_adapter_path=ap, duo_forbidden_token_ids=mask, intent_c2_clock_off=c2p))

    assert duplex_mod.DuoDuplexPlugin._validate_worker_config(_mc(str(root), mk, str(alt_c2)), tok) == "1.2"
    bad_w = [(None, mk, str(alt_c2)), (str(wrong_ad), mk, str(alt_c2)), (str(root), None, str(alt_c2))]
    for bad in (*bad_w, (str(root), mk, str(bad_c2))):
        with pytest.raises(DuplexRuntimeConfigError):
            duplex_mod.DuoDuplexPlugin._validate_worker_config(_mc(*bad), tok)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_intent_adapter(wrong_ad, {"vocab_size": 152000}, profile="1.2")

    fields = {"appearance": "Host", "environment": "Studio", "voice": "Warm", "initial_pose": "Seated"}
    for ver in ("v2", "legacy"):
        r = f5.render_prompt(fields, ver)
        assert f5.parse_prompt(r.text) == r and r.version == ver
    four = "Identity and appearance: Host\nInitial scene: Room\nVoice and speaking style: Clear\nInitial pose: Seated\n"
    canon = f5.parse_prompt(f5.V2_PREFIX + four + f5.V2_SUFFIX.lstrip("\n"))
    assert f5.parse_prompt(canon.text) == canon
    for bad_desc in ("<|im_start|>user", "<chunk_708>", "<wait>", "   "):
        with pytest.raises(ValueError):
            f5.normalize_description(bad_desc)
    proc, leg = (
        Ns(video_processor=Ns(size={"shortest_edge": 100, "longest_edge": 200})),
        f5.render_prompt("H", "legacy").text,
    )
    with pytest.raises(ValueError, match="disagrees"):
        f5.NativeFrameV5Serializer(
            tok, proc, assistant_description="H", total_frames=170, system_message=leg, prompt_version="v2"
        )

    g = duplex_mod.BlankWaitGuard(2)
    assert g.begin_block(has_text=False) and not g.begin_block(has_text=True)
    g.record(waited=False, text="<speak>好的")
    for _ in range(2):
        assert not g.begin_block(has_text=False)
        g.record(waited=True, text="")
    assert g.begin_block(has_text=False) and f5.question_speak_bias("What?", 0.5) == 0.5
    for bad_b in (-0.1, float("nan"), True):
        with pytest.raises(ValueError):
            f5.question_speak_bias("Why?", bad_b)

    def _va(seq, pre):
        return f5.validate_completed_action(
            seq, prefilled_wait=pre, wait_id=10, speak_id=11, eos_id=12, max_body_tokens=4
        )

    assert _va([12], True) == (True, [10]) and _va([10, 12], False) == (True, [10])
    assert _va([11, 50, 12], False) == (False, [11, 50])
    for bad_g, pre in (([10, 12], True), ([10, 50, 12], False), ([50, 12], False), ([11, 10, 12], False)):
        with pytest.raises(ValueError):
            _va(bad_g, pre)
    ra, rb = [1.0, 0.75, -1.0, 1.1], [0.2, 0.3, -1.0, 5.0]
    logits = torch.tensor([ra, ra, rb, rb])
    cfg_t = torch.tensor([[0, 3, 0, 1, 2], [0, 3, 0, 1, 2], [1, 3, 0, 1, 2], [3, 3, 0, 1, 2]])
    sb = torch.tensor([0.5, 0.0, 0.5, 0.5])
    intent_mod.normalize_action_logits(logits, torch.tensor([9, 9, 0, 1]), cfg_t, speak_bias=sb)
    assert logits[0].argmax().item() == 1 and logits[1, 0].item() == 0.0
    assert logits[2, 2].item() == 0.0 and logits[3, 2].item() == 0.0
    with pytest.raises(ValueError, match="empty finite support"):
        intent_mod.normalize_action_logits(
            torch.full((1, 4), -float("inf")), torch.tensor([1]), torch.tensor([[1, 3, 0, 1, 2]])
        )
