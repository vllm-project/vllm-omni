# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run Qwen2.5-Omni offline with text, image, audio or video input."""

import json

from vllm import SamplingParams

from vllm_omni.entrypoints.offline_multimodal import make_parser, run_multimodal
from vllm_omni.model_extras.multimodal_chat import QUERY_TYPES
from vllm_omni.utils.tracking_parser import TrackingNamespace


def parse_args() -> TrackingNamespace:
    parser = make_parser(
        "Qwen/Qwen2.5-Omni-7B", QUERY_TYPES, default_query="use_mixed_modalities", default_profile_stages=[0]
    )
    parser.add_argument("--quantization-config", type=json.loads, help="JSON quantization config for Omni.")
    parser.add_argument("--worker-backend", default="multi_process", choices=["multi_process", "ray"])
    parser.add_argument("--ray-address", help="Address of the Ray cluster.")
    parser.add_argument("--strategy-config", help="Composable parallelism strategy YAML.")
    parser.add_argument("--stage-overrides", help="JSON per-stage overrides applied to the deploy config.")
    parser.add_argument("--omni-lb-policy", choices=["random", "round-robin", "least-queue-length"])
    return parser.parse_args()


def main(args: TrackingNamespace) -> None:
    greedy = SamplingParams(temperature=0.0, top_k=-1, max_tokens=2048, seed=42, repetition_penalty=1.1)
    talker = SamplingParams(
        temperature=0.9, top_p=0.8, top_k=40, max_tokens=2048, seed=42, repetition_penalty=1.05, stop_token_ids=[8294]
    )
    run_multimodal(args, "qwen2_5_omni", [greedy, talker, greedy.clone()])


if __name__ == "__main__":
    main(parse_args())
