# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import torch
import torch.nn.functional as F


def pv_attention(q, k, v, n, quant_qk, layer=-1, step=None):
    h = v.size(2)
    if v.size(1) >= 65536:
        a = v.abs().view(-1, h * 128).amax(0).view(h, 128).amax(1)
    else:
        a = v.abs().amax(3).amax(1)
    s = a.float().clamp_min(1e-9).reshape(-1) / 127
    pad = (-k.size(1)) % 256
    ops = torch.ops.mindiesd
    if quant_qk:
        x, y, z, qs, ks = ops.laser_vpack(q, k, v, s, n)
    else:

        def layout(t, valid):
            return F.pad(t[:, :valid].transpose(1, 2).contiguous(), (0, 0, 0, (-t.size(1)) % 256 + t.size(1) - valid))

        x, y = layout(q / 256, n), layout(k / 256, k.size(1))
        codes = (v.float() / s.view(1, 1, h, 1)).round().clamp(-127, 127).to(torch.int8)
        z = layout(codes, v.size(1)).view(1, h, -1, 128, 128).transpose(-1, -2).contiguous().view_as(y)
    from .dense07 import record_inputs
    from .quant_abi import bind

    args = bind(q, k, v, n, x, y, z, qs if quant_qk else None, ks if quant_qk else None, s, qk8=quant_qk, pv8=True)
    record_inputs(args, layer, step)
    x, y, z, s = args.q.data, args.k.data, args.v.data, args.v.scale
    if quant_qk:
        qs, ks = args.q.scale, args.k.scale
    chunk = (80 // h) * 256 if y.size(2) < 4096 else x.size(2)
    ys = []
    for i in range(0, x.size(2), chunk):
        qi = x[:, :, i : i + chunk].contiguous()
        if quant_qk:
            scale = qs[:, :, i // 128 : (i + chunk) // 128].contiguous()
            out = ops.laser_pv_fuse(qi, y, z, scale, ks, s, pad, 7)
        else:
            out = ops.laser_pv_only(qi, y, z, s, pad, 7)
        if not quant_qk and __import__("os").getenv("H3_CHECK_PV") == "1":
            if not bool(out.isfinite().all()):
                raise RuntimeError(
                    f"PV-only non-finite, Q/K/V max {[float(t.abs().max()) for t in (q, k, v)]}, {q.shape}, {k.shape}"
                )
        ys.append(out)
    return (ys[0] if len(ys) == 1 else torch.cat(ys, 2))[:, :, : q.size(1)].transpose(1, 2)
