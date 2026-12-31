# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang-Omni Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for vLLM-Omni from inclusionAI/LLaDA3.0-Live@978590d, hf/llada_live_tts.
"""Codec backbone, shared temporal MTP and causal waveform decoder."""

import torch
from torch import nn
from torch.nn import functional as F


class Weights(nn.Module):
    """Frozen checkpoint tensors, moved with the owning generation worker."""

    def __init__(self, tensors):
        super().__init__()
        for name, value in tensors.items():
            self.register_buffer(name.replace(".", "__"), value)

    def __getitem__(self, name):
        return self.get_buffer(name.replace(".", "__"))

    def linear(self, x, name, bias=False):
        return F.linear(x, self[name + ".weight"], self[name + ".bias"] if bias else None)

    def norm(self, x, name, eps=1e-6):
        return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * self[name + ".weight"]

    def attention(self, q, k, v, mask, dim, groups):
        return attend(q, k, v, mask, dim, groups)

    def gated(self, x, gate, up):
        return F.silu(self.linear(x, gate)) * self.linear(x, up)

    def transformer(self, x, prefix, cos, sin, bias, kv, *, decoder=False, capture=None, slots=None):
        """Pre-norm transformer shared by the Talker and waveform decoder."""
        b, t = x.shape[:2]
        dim, heads, eps = (64, 16, 1e-5) if decoder else (128, 8, 1e-6)
        attn = prefix + ".self_attn."
        z = self.norm(x, prefix + ".input_layernorm", eps)
        q = self.linear(z, attn + "q_proj").reshape(b, t, 16, dim)
        k = self.linear(z, attn + "k_proj").reshape(b, t, heads, dim)
        v = self.linear(z, attn + "v_proj").reshape(b, t, heads, dim).transpose(1, 2)
        if not decoder:
            q, k = self.norm(q, attn + "q_norm"), self.norm(k, attn + "k_norm")
        q = rotate(q.transpose(1, 2), cos, sin, dim // 2)
        k = rotate(k.transpose(1, 2), cos, sin, dim // 2)
        if capture is not None:
            capture.pause(q, k, v)
        if slots is not None:
            z = slots.attention(q, k, v)
        else:
            k = torch.cat((kv[0], k), 2)
            v = torch.cat((kv[1], v), 2)
            if decoder:
                k, v = k[:, :, -72:], v[:, :, -72:]
            z = self.attention(q, k, v, bias, dim, 16 // heads)
        if capture is not None:
            capture.resume(z)
        z = self.linear(z, attn + "o_proj")
        if decoder:
            z = z * self[prefix + ".self_attn_layer_scale.scale"]
        x = x + z
        z = self.norm(x, prefix + ".post_attention_layernorm", eps)
        mlp = prefix + ".mlp."
        z = self.linear(
            self.gated(z, mlp + "gate_proj", mlp + "up_proj"),
            mlp + "down_proj",
        )
        if decoder:
            z = z * self[prefix + ".mlp_layer_scale.scale"]
        return x + z, k, v


def rotate(x, cos, sin, half):
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


def attend(q, k, v, bias, dim, groups):
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    scores = (q @ k.transpose(-1, -2)) * (dim**-0.5)
    out = (scores + bias).softmax(-1) @ v
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], 16 * dim)


class TextEmbedding(Weights):
    def forward(self, ids):
        x = F.embedding(ids, self["model.text_embedding.weight"])
        return self.linear(
            F.silu(self.linear(x, "text_projection.linear_fc1", True)),
            "text_projection.linear_fc2",
            True,
        )


class CodecBackbone(Weights):
    def forward(self, x, bias, cos, sin, *past, capture=None, slots=None):
        # All three position tracks are identical for audio-only text synthesis.
        cos, sin = cos[:, :1], sin[:, :1]
        if slots is None:
            seq = x.shape[1]
            offsets = torch.arange(seq, device=x.device) + past[0].shape[2]
            blocked = torch.arange(bias.shape[-1], device=x.device)[None, :] > offsets[:, None]
            bias = bias + blocked.to(x.dtype) * -1e4
        cache = []
        for i in range(28):
            x, k, v = self.transformer(
                x, f"model.layers.{i}", cos, sin, bias, past[2 * i : 2 * i + 2], capture=capture, slots=slots
            )
            cache.extend((k, v))
        x = self.norm(x, "model.norm")
        return x, self.linear(x, "codec_head"), *cache


def temporal_rotate(x, cos, sin):
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)


class Temporal(Weights):
    def attention(self, q, k, v, mask, dim, groups):
        z = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(groups, 1),
            v.repeat_interleave(groups, 1),
            attn_mask=mask,
        )
        return z.transpose(1, 2).reshape(q.shape[0], q.shape[2], 16 * dim)

    def layer(self, h, idx, code, extra, cos, sin, mask, past, capture=None, slots=None):
        p = f"mtp.shared.{idx}." if idx < 4 else f"mtp.residual.{idx - 4}."
        if slots is not None and slots.fused:
            from .speech_kernels import temporal_attention

            return temporal_attention(self, p, code, extra, h, cos, sin, slots), None, None
        e = torch.zeros_like(h) if code is None else F.embedding(code, self[p + "embedding.weight"])
        if extra is not None:
            e = e + extra
        h = h + self.linear(
            torch.cat((self.norm(e, p + "e_norm"), self.norm(h, p + "h_norm")), -1),
            p + "merge",
        )
        b, t = h.shape[:2]
        a = p + "attn."
        q, k, v, g = self.linear(self.norm(h, p + "attn_norm"), a + "qkvg").split((2048, 1024, 1024, 2048), -1)
        q = self.norm(q.reshape(b, t, 16, 128), a + "q_norm").transpose(1, 2)
        k = self.norm(k.reshape(b, t, 8, 128), a + "k_norm").transpose(1, 2)
        v = v.reshape(b, t, 8, 128).transpose(1, 2)
        q, k = temporal_rotate(q, cos, sin), temporal_rotate(k, cos, sin)
        if capture is not None:
            capture.pause(q, k, v)
        if slots is not None:
            z = slots.attention(q, k, v)
        else:
            if past:
                k = torch.cat((past[0], k), 2)
                v = torch.cat((past[1], v), 2)
            z = self.attention(q, k, v, mask, 128, 2)
        if capture is not None:
            capture.resume(z)
        h = h + self.linear(z * g.sigmoid(), a + "out")
        z = self.norm(h, p + "ffn_norm")
        h = h + self.linear(self.gated(z, p + "gate", p + "up"), p + "down")
        return h, k, v

    def prefill(self, hidden, pos, cos, sin):
        h = self.linear(hidden, "mtp.hidden_projection")
        mask = (pos[:, None, :] <= pos[:, :, None])[:, None]
        cache = []
        for i in range(19):
            h, k, v = self.layer(h, i, None, None, cos[:, None], sin[:, None], mask, ())
            cache.extend((k, v))
        return tuple(cache)


class AcousticDecoder(Temporal):
    def __init__(self, tensors, decoder, feedback_codebooks):
        super().__init__(tensors)
        self.decoder = decoder
        self.feedback_codebooks = feedback_codebooks

    @staticmethod
    def visible_mask(pos, previous, valid):
        visible = (previous <= pos) & valid
        return torch.cat((visible, torch.ones_like(pos, dtype=torch.bool)), 1)[:, None, None]

    def forward(
        self,
        hidden,
        codec0,
        detail,
        inv_temp,
        gumbel,
        pos,
        previous,
        valid,
        frame,
        bias,
        cos,
        sin,
        *past,
        capture=None,
        slots=None,
        wave_slots=None,
    ):
        h = self.linear(hidden, "mtp.hidden_projection")
        extra = self.linear(detail, "mtp.detail_projection")
        mask = None if slots is not None else self.visible_mask(pos, previous, valid)
        cache = []
        codes = [codec0]
        main = torch.zeros_like(detail)
        side = torch.zeros_like(detail)
        for i in range(19):
            h, k, v = self.layer(
                h,
                i,
                codes[-1],
                extra if i == 0 else None,
                cos[:, None],
                sin[:, None],
                mask,
                past[2 * i : 2 * i + 2],
                capture=capture,
                slots=slots,
            )
            if slots is None:
                cache.extend((k, v))
            if i >= 4:
                j = i - 4
                z = self.norm(h, f"mtp.residual.{j}.final_norm")
                values, ids = self.linear(z, f"mtp.heads.{j}").topk(50, -1)
                if slots is not None and values.is_cuda:
                    from vllm_omni.model_executor.models.qwen3_tts.code_predictor_sampling import (
                        sample_code_topk_gumbel,
                    )

                    # The vocabulary is already the ordered top 50.
                    pick = sample_code_topk_gumbel(values[:, 0], gumbel[:, j], 0, 1 / 0.7)[:, None]
                elif slots is not None:
                    noise = -torch.log(-torch.log(gumbel[:, j : j + 1]))
                    pick = (values * (1 / 0.7) + noise).argmax(-1, keepdim=True)
                else:
                    pick = (values * inv_temp.unsqueeze(-1) + gumbel[:, j : j + 1]).argmax(-1, keepdim=True)
                code = ids.gather(-1, pick).squeeze(-1)
                codes.append(code)
                emb = F.embedding(code, self[f"feedback.embeddings.{j}.weight"])
                if j + 1 < self.feedback_codebooks:
                    main = main + emb
                else:
                    side = side + emb
        full = torch.stack(codes, -1)
        feedback = F.embedding(codec0, self["model.codec_embedding.weight"]) + main
        if slots is not None and wave_slots is None:
            return full, feedback, side
        if slots is not None:
            wave, *state = self.decoder(full, frame, bias, past, slots=wave_slots)
            return full, feedback, side, wave, *state
        wave, *state = self.decoder(full, frame, bias, past[38:])
        return full, feedback, side, wave, *cache, *state


class WaveDecoder(Weights):
    """One causal 12.5 Hz frame. All KV, conv and overlap state belongs to the caller."""

    def __init__(self, tensors):
        tensors = dict(tensors)
        for part, n in (("rvq_first", 1), ("rvq_rest", 15)):
            p = "quantizer." + part + ".vq.layers."
            tables = []
            for i in range(n):
                key = p + str(i) + "._codebook."
                count = tensors.pop(key + "cluster_usage").clamp_min(1e-5)
                tables.append(tensors.pop(key + "embedding_sum") / count[:, None])
            tensors[part] = torch.cat(tables)
        # Replace strided ConvTranspose with a zero-inserted convolution.
        transposed = [f"upsample.{i}.0.conv.weight" for i in range(2)]
        transposed.extend(f"decoder.{i}.block.1.conv.weight" for i in range(1, 5))
        for key in transposed:
            tensors[key] = tensors[key].transpose(0, 1).flip(-1).contiguous()
        super().__init__(tensors)
        self.register_buffer("freq", 10000.0 ** (-torch.arange(0, 64, 2).float() / 64))
        self.register_buffer("offsets", torch.arange(15) * 2048)

    def conv(self, x, p, dilation=1, groups=1):
        return F.conv1d(x, self[p + ".weight"], self[p + ".bias"], dilation=dilation, groups=groups)

    def upsample(self, x, p, rate):
        weight = self[p + ".weight"]
        up = F.pad(x.unsqueeze(-1), (0, rate - 1)).flatten(-2)[:, :, : 1 - rate]
        return F.conv1d(up, weight, self[p + ".bias"], padding=weight.shape[-1] - 1)

    def snake(self, x, p):
        a = self[p + ".alpha"].exp()[None, :, None]
        b = (-self[p + ".beta"]).exp()[None, :, None]
        return x + (x * a).sin().square() * b

    def forward(self, codes, frame, bias, states, *, slots=None):
        offset = 16 if slots is None else 0
        first = F.embedding(codes[:, :, 0], self["rvq_first"])
        rest = F.embedding(codes[:, :, 1:] + self.offsets, self["rvq_rest"]).sum(2)
        x = F.conv1d(first.transpose(1, 2), self["quantizer.rvq_first.output_proj.weight"])
        x = x + F.conv1d(rest.transpose(1, 2), self["quantizer.rvq_rest.output_proj.weight"])
        kv, convs, overlaps = [], [], []

        def causal(value, p, dilation=1, groups=1):
            old = states[offset + len(convs)]
            joined = torch.cat((old, value), -1)
            convs.append(joined[:, :, -old.shape[-1] :])
            return self.conv(joined, p, dilation, groups)

        x = causal(x, "pre_conv.conv").transpose(1, 2)
        x = self.linear(x, "pre_transformer.input_proj", True)
        angle = frame[:, :, None] * self.freq
        angle = torch.cat((angle, angle), -1)[:, None]
        cos, sin = angle.cos(), angle.sin()
        for i in range(8):
            x, k, v = self.transformer(
                x,
                f"pre_transformer.layers.{i}",
                cos,
                sin,
                bias,
                states[2 * i : 2 * i + 2],
                decoder=True,
                slots=slots,
            )
            if slots is None:
                kv.extend((k, v))
        x = self.norm(x, "pre_transformer.norm", 1e-5)
        x = self.linear(x, "pre_transformer.output_proj", True).transpose(1, 2)
        for i in range(2):
            p = f"upsample.{i}."
            x = self.upsample(x, p + "0.conv", 2)
            p += "1."
            z = causal(x, p + "dwconv.conv", groups=1024).transpose(1, 2)
            z = F.layer_norm(z, (1024,), self[p + "norm.weight"], self[p + "norm.bias"], 1e-6)
            z = self.linear(F.gelu(self.linear(z, p + "pwconv1", True)), p + "pwconv2", True)
            x = x + (z * self[p + "gamma"]).transpose(1, 2)
        x = causal(x, "decoder.0.conv")
        for i, rate in enumerate((8, 5, 4, 3)):
            p = f"decoder.{i + 1}.block."
            x = self.upsample(self.snake(x, p + "0"), p + "1.conv", rate)
            # Overlap carries samples from the preceding frame without a second bias.
            overlaps.append(x[:, :, -rate:] - self[p + "1.conv.bias"][None, :, None])
            x = torch.cat((x[:, :, :rate] + states[offset + 17 + i], x[:, :, rate:-rate]), -1)
            for j, dilation in enumerate((1, 3, 9)):
                r = p + str(j + 2) + "."
                z = causal(self.snake(x, r + "act1"), r + "conv1.conv", dilation)
                x = x + self.conv(self.snake(z, r + "act2"), r + "conv2.conv")
        wave = causal(self.snake(x, "decoder.5"), "decoder.6.conv")
        return wave.flatten(1).clamp(-1, 1), *kv, *convs, *overlaps
