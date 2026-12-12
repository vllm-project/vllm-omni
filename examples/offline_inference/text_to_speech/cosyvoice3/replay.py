# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import json

from vllm import SamplingParams

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_executor.models.cosyvoice3.replay import build_replay_prompt, load_replay_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a CosyVoice3 rollout without exporting hidden states.")
    parser.add_argument("trajectory", help="Safetensors file containing prefix_embeddings and generated_token_ids.")
    parser.add_argument("--model", default="FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
    parser.add_argument("--deploy-config", default="vllm_omni/deploy/cosyvoice3_ar_only.yaml")
    args = parser.parse_args()

    trajectory = load_replay_trajectory(args.trajectory)
    prompt = build_replay_prompt(trajectory["prefix_embeddings"], trajectory["generated_token_ids"].tolist())
    omni = Omni(model=args.model, deploy_config=args.deploy_config, enable_prompt_embeds=True)
    try:
        (result,) = omni.generate(
            prompts=prompt,
            sampling_params_list=[SamplingParams(max_tokens=1, temperature=0, detokenize=False)],
            use_tqdm=False,
        )
        if not result.finished or result.final_output_type != "token" or not result.outputs:
            raise RuntimeError("CosyVoice3 replay did not return a final token output")
        token_ids = list(result.outputs[0].token_ids)
        if len(token_ids) != 1 or not 0 <= token_ids[0] < 6761:
            raise RuntimeError(f"Expected one valid CosyVoice3 continuation token, got {token_ids}")
        print(json.dumps({"replay_input_length": len(prompt["prompt_token_ids"]), "token_ids": token_ids}))
    finally:
        omni.close()


if __name__ == "__main__":
    main()
