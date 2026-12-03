# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tests.e2e.online_serving.minimax_h3._common import assert_h3_video, post_sync
from tests.helpers.runtime import OmniServer


def main():
    cards = os.environ["H3_A5_CARDS"]
    assert torch.npu.device_count() == int(cards)
    model = (
        os.environ.get("VLLM_TEST_MINIMAX_H3_FL2VA_MODEL")
        or os.environ.get("VLLM_TEST_MINIMAX_H3_MODEL")
        or "MiniMaxAI/MiniMax-H3"
    )
    root = Path(model).expanduser()
    if not root.is_dir():
        root = Path(snapshot_download(model, local_files_only=True))
    partition = root / "FL2VA"
    model = str(partition if partition.is_dir() else root)
    adapter = hf_hub_download(
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors",
        local_files_only=True,
    )
    offload = {
        "mode": "layer",
        "components": ["dit"],
        "layer_options": {"dit": {"weight_transfer": "rank-local" if cards == "1" else "allgather"}},
    }
    if cards in ("1", "8"):
        offload["pin_memory"] = False
    args = [
        "--trust-remote-code",
        "--task-type",
        "fl2va",
        "--num-gpus",
        cards,
        "--usp",
        cards,
        "--ring",
        "1",
        "--text-encoder-tp-size",
        cards,
        "--vae-parallel-mode",
        "tile",
        "--vae-use-tiling",
        "--vae-patch-parallel-size",
        cards,
        "--diffusion-offload-config",
        json.dumps(offload),
        "--diffusion-attention-backend",
        "FLASH_ATTN",
        "--lora-backend",
        "peft",
        "--lora-path",
        adapter,
        "--stage-init-timeout",
        "7200",
        "--init-timeout",
        "7200",
    ]
    with OmniServer(model, args, startup_timeout=7800) as server:
        print("A5_LIGHTX2V_SERVER_READY", flush=True)
        client = SimpleNamespace(base_url=f"http://{server.host}:{server.port}")
        video = post_sync(
            client,
            {
                "model": model,
                "prompt": "A small boat rocks gently near a dock. Include the sound of waves.",
                "width": "832",
                "height": "480",
                "fps": "24",
                "num_inference_steps": "8",
                "flow_shift": "6",
                "seed": "42",
                "extra_params": json.dumps({"task": "t2va", "duration": 2.0, "audio_flow_shift": 3.0}),
                "lora": json.dumps({"name": "h3-turbo-8step", "path": adapter, "scale": 1.0}),
            },
            timeout=900,
        )
        assert_h3_video(video, width=832, height=480)
        print("A5_LIGHTX2V_REQUEST_PASS", flush=True)


if __name__ == "__main__":
    main()
