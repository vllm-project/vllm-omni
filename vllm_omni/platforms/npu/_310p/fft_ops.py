"""310P NPU 上的纯张量重组 FFT —— 无自定义内核，只用 310P 已验证的快路径算子。

原理（与 vllm-omni PR #9869 在 950DT 上的做法同思路，但 310P 连 aclnn rfft 都没有，
因此走得更底层）：

    DFT:  X[k] = Σ_n x[n]·W^{nk},  W = e^{-2πi/N}
    → 拆成实部/虚部两个实数矩阵乘：
        Re = x · cos(2πnk/N),  Im = -x · sin(2πnk/N)
    → 用 matmul 实现（310P 的 matmul 是快路径，含 fp16 TensorCore）。

提供 radix-2 迭代蝶形（Cooley-Tukey，N=2^k）：
    需要 gather（bit-reversal 置换，310P 已验证 OK）+ 复数乘（手工实虚部，已验证 OK）。
    复杂度 O(N log N)，batch 并行度高，适合长帧（1024/2048 点 mel 前端）。

本 PR 范围内的顶层 API（与 torch 语义对齐，支持 batch/多音频）：
    stft              —— 与 torch.stft 参数对齐（center/pad_mode/normalized/onesided）
    hann_window / hamming_window / kaiser_window —— CPU 生成一次后缓存到 NPU

通用 FFT wrapper（fft/ifft/rfft/irfft/istft/Bluestein 任意 N）不在本 PR
scope 内（Qwen3-TTS mel 仅使用 stft），完整版本维护在
green-hand-shandong/npu-fft-310p，将在有真实 caller 时另行贡献。

复数约定：310P 的复数乘法/abs 内核缺失，因此所有中间计算都用
`... , 2>` 末维实虚对（view_as_real 布局）表示，仅在函数边界用
view_as_complex 组装，供调用方无缝对接 torch 复数 API。

真机验证（310P3, CANN 9.2, torch_npu 2.10.post7）：
    ✅ matmul(fp32/fp16)、gather、unfold、roll、view_as_real/complex
    ❌ fft/stft/hann_window/复数 abs（内核缺失，本模块的重组目标）
"""

from __future__ import annotations

import math

import torch

__all__ = ["fft_pow2", "stft", "hann_window", "hamming_window", "kaiser_window"]


# ---------------------------------------------------------------- 蝶形基底
def _bit_reverse_permute(n: int, device) -> torch.Tensor:
    """bit-reversal 置换索引（Cooley-Tukey 迭代版第 0 步）。CPU 生成后搬运。"""
    bits = n.bit_length() - 1
    idx = torch.arange(n)
    rev = torch.zeros_like(idx)
    for b in range(bits):
        rev = (rev << 1) | ((idx >> b) & 1)
    return rev.to(device)


def _twiddles_pow2(n: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """radix-2 蝶形旋转因子，按 stage 预生成: 返回 (cos, sin) 各 (log2N, N/2)。CPU 生成后搬运。"""
    stages = n.bit_length() - 1
    half = n // 2
    cos_s = torch.empty(stages, half, dtype=dtype)
    sin_s = torch.empty(stages, half, dtype=dtype)
    for s in range(stages):
        m = 1 << (s + 1)  # 蝶形跨度
        k = torch.arange(half, dtype=torch.float64)
        k = (k % (m // 2)) * (2 * math.pi / m)
        cos_s[s] = torch.cos(k).to(dtype)
        sin_s[s] = torch.sin(k).to(dtype)
    return cos_s.to(device), sin_s.to(device)


def _fft_pow2_re_im(re: torch.Tensor, im: torch.Tensor, inverse: bool):
    """radix-2 迭代 FFT，实虚分离版本。re/im: (..., N)，N=2^k。原地重写。"""
    n = re.shape[-1]
    assert n & (n - 1) == 0 and n >= 2, f"fft_pow2 要求 N=2^k, got {n}"
    device, dtype = re.device, re.dtype

    perm = _bit_reverse_permute(n, device)
    re = re.gather(-1, perm.expand_as(re))
    im = im.gather(-1, perm.expand_as(im))

    sign = 1.0 if inverse else -1.0
    cos_s, sin_s = _twiddles_pow2(n, device, dtype)
    log2n = n.bit_length() - 1

    for s in range(log2n):
        m = 1 << (s + 1)
        mh = m // 2
        # 蝶形索引: 对每组 block, re[..., j] 与 re[..., j+mh] 配对
        # 用 reshape (..., n/m, m) 实现 in-place 风格（out-of-place 张量代数）
        re = re.view(*re.shape[:-1], n // m, m)
        im = im.view(*im.shape[:-1], n // m, m)
        wr = cos_s[s][:mh]  # (mh,)
        wi = sin_s[s][:mh] * sign
        # 奇偶分半
        xr, xi = re[..., :mh], im[..., :mh]  # 偶部
        yr, yi = re[..., mh:], im[..., mh:]  # 奇部
        # (yr + i·yi) * (wr + i·wi)
        tr = yr * wr - yi * wi
        ti = yr * wi + yi * wr
        re = torch.cat([xr + tr, xr - tr], dim=-1)
        im = torch.cat([xi + ti, xi - ti], dim=-1)
        re = re.view(*re.shape[:-2], n)
        im = im.view(*im.shape[:-2], n)
    return re, im


def fft_pow2(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """N=2^k 的 FFT。x: (..., N) 实数或末维实虚对 (...,[re,im]) → complex64 张量。"""
    if x.is_complex():
        pair = torch.view_as_real(x)
        re, im = pair[..., 0], pair[..., 1]
    else:
        re, im = x, torch.zeros_like(x)
    n = re.shape[-1]
    re, im = _fft_pow2_re_im(re.contiguous(), im.contiguous(), inverse)
    if not inverse:
        pass  # forward 不归一化（与 torch 一致）
    else:
        re = re / n
        im = im / n
    return torch.view_as_complex(torch.stack([re, im], dim=-1))


def hann_window(
    window_length: int, periodic: bool = True, dtype=None, device=None, requires_grad: bool = False
) -> torch.Tensor:
    """对齐 torch.hann_window：CPU 生成（310P 的 cos_ 内核缺失）后搬运。"""
    w = torch.hann_window(window_length, periodic=periodic, dtype=dtype or torch.float32, device="cpu")
    return w.to(device) if device is not None else w


def hamming_window(
    window_length: int, periodic: bool = True, dtype=None, device=None, requires_grad: bool = False
) -> torch.Tensor:
    w = torch.hamming_window(window_length, periodic=periodic, dtype=dtype or torch.float32, device="cpu")
    return w.to(device) if device is not None else w


def kaiser_window(
    window_length: int, beta: float, periodic: bool = True, dtype=None, device=None, requires_grad: bool = False
) -> torch.Tensor:
    w = torch.kaiser_window(window_length, periodic=periodic, beta=beta, dtype=dtype or torch.float32, device="cpu")
    return w.to(device) if device is not None else w


# ---------------------------------------------------------------- STFT / ISTFT
def stft(
    input: torch.Tensor,
    n_fft: int,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: torch.Tensor | None = None,
    center: bool = True,
    pad_mode: str = "reflect",
    normalized: bool = False,
    onesided: bool = True,
    return_complex: bool = True,
) -> torch.Tensor:
    """对齐 torch.stft 的常用签名（短时傅里叶变换）。

    input: (..., L) 实数波形
    返回: (..., freq, time) complex64（onesided 时 freq = n_fft//2 + 1）
    实现: F.pad → unfold 分帧 → 乘窗 → radix-2/DFT 矩阵乘 → 复数谱
    """
    assert onesided and return_complex, "npu_fft.stft 仅支持 onesided+complex（TTS 前端够用）"
    if hop_length is None:
        hop_length = n_fft // 4
    if win_length is None:
        win_length = n_fft
    assert win_length == n_fft, "npu_fft.stft 要求 win_length == n_fft（TTS 场景均如此）"
    if window is None:
        window = hann_window(n_fft, device=input.device)
    window = window.to(input.device, torch.float32)  # stft 输入是实数，float32 即可

    x = input
    if center:
        l_pad = n_fft // 2
        r_pad = n_fft // 2
        x = torch.nn.functional.pad(x, (l_pad, r_pad), mode=pad_mode)

    # 分帧: (..., n_frames, n_fft)
    frames = x.unfold(-1, n_fft, hop_length)
    frames = frames * window
    spec = fft_pow2(frames, inverse=False)  # (..., n_frames, n_fft) complex
    if normalized:
        spec = spec / math.sqrt(n_fft)
    spec = spec.transpose(-1, -2)  # (..., freq, time) 与 torch.stft 布局一致
    return spec[..., : n_fft // 2 + 1, :] if onesided else spec
