# CosyVoice3 offline trajectory replay

Run the following from the vLLM-Omni repository root with a CUDA-enabled
installation. Set `TRAJECTORY_PATH` to a rollout `.safetensors` file containing
`prefix_embeddings` and `generated_token_ids`.

```bash
TRAJECTORY_PATH=/path/to/trajectory.safetensors python - <<'PY'
import json
import os

from vllm import SamplingParams

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_executor.models.cosyvoice3.replay import build_replay_prompt, load_replay_trajectory

trajectory = load_replay_trajectory(os.environ["TRAJECTORY_PATH"])
prompt = build_replay_prompt(trajectory["prefix_embeddings"], trajectory["generated_token_ids"].tolist())
omni = Omni(
    model="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    deploy_config="vllm_omni/deploy/cosyvoice3_ar_only.yaml",
)
try:
    (result,) = omni.generate(
        prompts=prompt,
        sampling_params_list=[SamplingParams(max_tokens=1, temperature=0, detokenize=False)],
        use_tqdm=False,
    )
    if not result.finished or result.final_output_type != "token" or not result.outputs:
        raise RuntimeError("CosyVoice3 replay did not return a final token output")
    print(json.dumps({"token_ids": list(result.outputs[0].token_ids)}))
finally:
    omni.close()
PY
```

The command prints the continuation token. With the shipped replay deployment,
the connector also exports the configured hidden states to the deployment's
`shared_storage_path`. See the [trajectory design](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/cosyvoice3_trajectory.md)
for the file format and publication lifecycle.
