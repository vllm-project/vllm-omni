# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run Qwen3-Omni offline with text, image, audio or video input."""

from vllm import SamplingParams

from vllm_omni.entrypoints.offline_multimodal import make_parser, run_multimodal
from vllm_omni.model_extras.multimodal_chat import QUERY_TYPES
from vllm_omni.utils.tracking_parser import TrackingNamespace


def parse_args() -> TrackingNamespace:
    parser = make_parser("Qwen/Qwen3-Omni-30B-A3B-Instruct", QUERY_TYPES, default_query="use_mixed_modalities")
    parser.add_argument("--dtype", default="auto", help="Engine model dtype.")
    parser.add_argument("--log-dir", default="logs", help="[Deprecated] Unused; retained for CLI compatibility.")
    return parser.parse_args()


def main(args: TrackingNamespace) -> None:
    thinker = SamplingParams(
        temperature=0.9, top_p=0.9, top_k=-1, max_tokens=1200, repetition_penalty=1.05, logit_bias={}, seed=42
    )
    talker = SamplingParams(
        temperature=0.9,
        top_k=50,
        max_tokens=4096,
        seed=42,
        detokenize=False,
        repetition_penalty=1.05,
        stop_token_ids=[2150],
    )
    code2wav = SamplingParams(temperature=0.0, top_k=-1, max_tokens=65536, seed=42, repetition_penalty=1.1)
    run_multimodal(args, "qwen3_omni_moe", [thinker, talker, code2wav])


if __name__ == "__main__":
    main(parse_args())
