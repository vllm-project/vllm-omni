# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest


@pytest.fixture
def release_params() -> dict:
    return {
        "n_layers": 11,
        "dim": 1024,
        "head_dim": 32,
        "n_heads": 16,
        "n_kv_heads": 4,
        "norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_seqlen": 32768,
        "loss_softcap": 15.0,
        "attention_pattern": "gdn3_global1",
        "residual_type": "full_attnres",
        "use_xsa": False,
        "n_codebooks": 10,
        "codebook_size": 4096,
        "eoa_id": 4096,
        "audio_pad_id": 4097,
        "text_vocab": 8196,
        "speaker_enabled": True,
        "speaker_embedding_dim": 192,
        "condition_tokens_enabled": True,
        "condition_count": 3,
        "condition_n_buckets": 10,
        "condition_names": ["loudness", "fmax", "speaking_rate"],
        "condition_bucket_counts": [10, 10, 30],
        "moe_router_type": "linear",
        "moe_router_use_eda": False,
        "moe_balancing_strategy": "quantile",
        "moe_router_topk": 2,
        "moe_start_from_layer": 1,
        "moe_end_from_layer": 0,
        "moe_alpha": 0.25,
        "moe_n_experts": 64,
        "multiple_of": 64,
        "ffn_dim_multiplier": 2.0,
        "moe_ffn_dim_multiplier": 1.5,
        "audio_codec": "opus_dual_3n_600k_sched600k_r4096_step600000",
    }
