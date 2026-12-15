# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run MiniCPM-o 4.5 offline with its Thinker and Talker/Token2Wav stages."""

from vllm import SamplingParams

from vllm_omni.entrypoints.offline_multimodal import make_parser, run_multimodal
from vllm_omni.model_extras.multimodal_chat import QUERY_TYPES
from vllm_omni.utils.tracking_parser import TrackingNamespace


def parse_args() -> TrackingNamespace:
    queries = [query for query in QUERY_TYPES if query != "use_audio_in_video"]
    parser = make_parser("openbmb/MiniCPM-o-4_5", queries, default_query="text")
    parser.add_argument("--dtype", default="auto", help="Engine model dtype.")
    parser.add_argument("--log-dir", default="logs", help="[Deprecated] Unused; retained for CLI compatibility.")
    return parser.parse_args()


def main(args: TrackingNamespace) -> None:
    thinker = SamplingParams(temperature=0.0, top_k=-1, max_tokens=2048, seed=42, repetition_penalty=1.1)
    talker = SamplingParams(temperature=0.0, top_k=-1, max_tokens=1, seed=42, detokenize=False)
    run_multimodal(args, "minicpmo", [thinker, talker], trust_remote_code=True)


if __name__ == "__main__":
    main(parse_args())
