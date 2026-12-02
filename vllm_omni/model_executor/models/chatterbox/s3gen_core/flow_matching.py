# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""S3Gen's flow-matching solvers: guided Euler for the standard checkpoint, plain Euler for meanflow."""

from collections.abc import Callable

import torch

from vllm_omni.model_executor.models.chatterbox.s3gen_core.decoder import build_attn_mask

# Upstream's classifier-free guidance strength (``CFM_PARAMS``), used by the
# standard checkpoint; the distilled meanflow checkpoint needs none.
INFERENCE_CFG_RATE = 0.7


def cast_all(*args, dtype):
    """Cast every floating-point tensor to ``dtype``; leave None and non-float tensors as they are."""
    return [a if (a is None or (not a.dtype.is_floating_point) or a.dtype == dtype) else a.to(dtype) for a in args]


class CausalConditionalCFM(torch.nn.Module):
    """S3Gen's flow-matching solver around the U-Net estimator.

    Args:
        estimator (torch.nn.Module): The velocity estimator, ``ConditionalDecoder``.
    """

    def __init__(self, estimator: torch.nn.Module):
        super().__init__()
        self.estimator = estimator

    @torch.inference_mode()
    def forward(
        self,
        mu,
        mask,
        n_timesteps,
        noised_mels,
        spks=None,
        cond=None,
        meanflow=False,
        estimator_fn: Callable[..., torch.Tensor] | None = None,
        estimator_dtype: torch.dtype | None = None,
    ):
        """Integrate the flow from noise to a mel.

        The step times are computed in ``mu``'s dtype, as on an FP32 flow under
        autocast, and the solvers then carry them in FP32.

        Args:
            mu (torch.Tensor): The encoder's output, shape (batch_size, n_feats, mel_timesteps).
            mask (torch.Tensor | None): Frame mask, shape (batch_size, 1, mel_timesteps), or None
                when every frame in the batch is valid.
            n_timesteps (int): Euler steps.
            noised_mels (torch.Tensor): The noise every frame starts from, shape (batch_size, n_feats, mel_timesteps).
            spks (torch.Tensor, optional): Speaker embedding, shape (batch_size, spk_emb_dim).
            cond (torch.Tensor, optional): Conditioning mel, the reference prompt's frames.
            meanflow (bool, optional): Whether the estimator is a distilled meanflow model, which
                is stepped without guidance. Defaults to False.
            estimator_fn (Callable, optional): The estimator to call, such as the mirror's flat
                one. Defaults to ``self.estimator.forward``.
            estimator_dtype (torch.dtype, optional): The dtype of the estimator's inputs.

        Returns:
            output (tuple[torch.Tensor, None]): The generated mel-spectrogram, shape
                (batch_size, n_feats, mel_timesteps), and None.
        """
        z = noised_mels.to(mu.dtype)
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        if meanflow:
            return (
                self.basic_euler(
                    z,
                    t_span=t_span,
                    mu=mu,
                    mask=mask,
                    spks=spks,
                    cond=cond,
                    estimator_fn=estimator_fn,
                    estimator_dtype=estimator_dtype,
                ),
                None,
            )

        # The standard checkpoint steps on a cosine schedule.
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        return (
            self.solve_euler(
                z,
                t_span=t_span,
                mu=mu,
                mask=mask,
                spks=spks,
                cond=cond,
                estimator_fn=estimator_fn,
                estimator_dtype=estimator_dtype,
            ),
            None,
        )

    def solve_euler(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        mask: torch.Tensor | None,
        spks: torch.Tensor,
        cond: torch.Tensor,
        estimator_fn: Callable[..., torch.Tensor] | None = None,
        estimator_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Euler steps with classifier-free guidance, the conditional and unconditional rows in one batch.

        The Euler state, the step times and the guidance combination stay in
        FP32, as in an FP32 estimator under autocast. Only the estimator's
        inputs are cast to its dtype.

        Args:
            x (torch.Tensor): The starting noise, shape (B, 80, T).
            t_span (torch.Tensor): The step times, shape (n_timesteps + 1,).
            mu (torch.Tensor): The encoder's output, shape (B, 80, T).
            mask (torch.Tensor | None): Frame mask, shape (B, 1, T), or None when every frame is valid.
            spks (torch.Tensor): Speaker embedding, shape (B, 80).
            cond (torch.Tensor): Conditioning mel, shape (B, 80, T).
            estimator_fn: The estimator to call, such as the mirror's flat one.
                Defaults to ``self.estimator.forward``.
            estimator_dtype: The dtype of the estimator's inputs. Defaults to
                the estimator's parameter dtype.

        Returns:
            torch.Tensor: The mel, shape (B, 80, T), in ``x``'s dtype.
        """
        in_dtype = x.dtype
        target_dtype = self.estimator.dtype if estimator_dtype is None else estimator_dtype
        x = x.float()
        t_span = t_span.float()
        mu, mask, spks, cond = cast_all(mu, mask, spks, cond, dtype=target_dtype)
        run_est = self.estimator.forward if estimator_fn is None else estimator_fn

        # Rows [:B] are conditional; rows [B:] keep zero mu, speaker and condition.
        B, T = mu.size(0), x.size(2)
        x_in = torch.empty([2 * B, 80, T], device=x.device, dtype=target_dtype)
        mu_in = torch.zeros([2 * B, 80, T], device=x.device, dtype=target_dtype)
        mu_in[:B] = mu
        spks_in = torch.zeros([2 * B, 80], device=x.device, dtype=target_dtype)
        spks_in[:B] = spks
        cond_in = torch.zeros([2 * B, 80, T], device=x.device, dtype=target_dtype)
        cond_in[:B] = cond
        if mask is None:
            mask_in = None
            attn_mask = None
        else:
            mask_in = torch.cat([mask, mask], dim=0)
            attn_mask = None if getattr(run_est, "uses_fa_varlen", False) else build_attn_mask(mask_in, target_dtype)

        for t, r in zip(t_span[:-1], t_span[1:]):
            t1 = t.unsqueeze(dim=0)
            r1 = r.unsqueeze(dim=0)
            x_step = x if x.dtype == target_dtype else x.to(target_dtype)
            x_in[:B] = x_step
            x_in[B:] = x_step
            t_in = t1.expand(2 * B)
            dxdt = run_est(
                x=x_in,
                mask=mask_in,
                mu=mu_in,
                t=t_in,
                spks=spks_in,
                cond=cond_in,
                attn_mask=attn_mask,
            ).float()
            dxdt, cfg_dxdt = torch.split(dxdt, [B, B], dim=0)
            dxdt = (1.0 + INFERENCE_CFG_RATE) * dxdt - INFERENCE_CFG_RATE * cfg_dxdt
            dt = r1 - t1
            x = x + dt * dxdt

        return x.to(in_dtype)

    def basic_euler(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        mask: torch.Tensor | None,
        spks: torch.Tensor,
        cond: torch.Tensor,
        estimator_fn: Callable[..., torch.Tensor] | None = None,
        estimator_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Plain Euler steps, each also giving the estimator its end time, as meanflow needs.

        Args:
            x (torch.Tensor): The starting noise, shape (B, 80, T).
            t_span (torch.Tensor): The step times, shape (n_timesteps + 1,).
            mu (torch.Tensor): The encoder's output, shape (B, 80, T).
            mask (torch.Tensor | None): Frame mask, shape (B, 1, T), or None when every frame is valid.
            spks (torch.Tensor): Speaker embedding, shape (B, 80).
            cond (torch.Tensor): Conditioning mel, shape (B, 80, T).
            estimator_fn: The estimator to call, such as the mirror's flat one.
                Defaults to ``self.estimator.forward``.
            estimator_dtype: The dtype of the estimator's inputs. Defaults to
                the estimator's parameter dtype.

        Returns:
            torch.Tensor: The mel, shape (B, 80, T), in ``x``'s dtype.
        """
        in_dtype = x.dtype
        target_dtype = self.estimator.dtype if estimator_dtype is None else estimator_dtype
        x = x.float()
        t_span = t_span.float()
        mu, mask, spks, cond = cast_all(mu, mask, spks, cond, dtype=target_dtype)
        run_est = self.estimator.forward if estimator_fn is None else estimator_fn
        attn_mask = None if getattr(run_est, "uses_fa_varlen", False) else build_attn_mask(mask, target_dtype)

        for t, r in zip(t_span[..., :-1], t_span[..., 1:]):
            t1, r1 = t[None], r[None]
            x_step = x if x.dtype == target_dtype else x.to(target_dtype)
            dxdt = run_est(x_step, mask=mask, mu=mu, t=t1, spks=spks, cond=cond, r=r1, attn_mask=attn_mask).float()
            dt = r1 - t1
            x = x + dt * dxdt

        return x.to(in_dtype)
