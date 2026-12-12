# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import tempfile
import time
from pathlib import Path

import pytest
import requests
import torch
import yaml
from vllm import SamplingParams

from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServer
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_executor.models.cosyvoice3.replay import build_replay_prompt, load_replay_trajectory

pytestmark = [pytest.mark.slow, pytest.mark.tts, pytest.mark.core_model]
MODEL = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"


def _config(root: Path, name: str, mode: str) -> tuple[Path, Path]:
    config = yaml.safe_load(Path(get_deploy_config_path("cosyvoice3_ar_only.yaml")).read_text())
    output = root / name
    output.mkdir()
    config["stages"][0]["kv_transfer_config"]["kv_connector_extra_config"].update(
        trajectory_mode=mode, shared_storage_path=str(output)
    )
    path = output / "deploy.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, output


def _artifact(directory: Path) -> Path:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        paths = list(directory.glob("*.safetensors"))
        if paths:
            (path,) = paths
            return path
        time.sleep(0.05)
    pytest.fail(f"No trajectory artifact in {directory}")


def _post(server, route, payload):
    response = requests.post(f"http://{server.host}:{server.port}{route}", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_cosyvoice3_rollout_and_online_offline_replay_parity():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rollout_config, rollout_dir = _config(root, "rollout", "rollout")
        with OmniServer(MODEL, ["--deploy-config", str(rollout_config), "--enforce-eager"]) as server:
            output = _post(
                server,
                "/v1/audio/speech",
                {
                    "model": MODEL,
                    "input": "你好，这是一条生成测试。",
                    "ref_audio": get_asset_path("cosyvoice3/zero_shot_prompt.wav", as_data_url=True),
                    "ref_text": "希望你以后能够做的比我还好呦。",
                    "response_mode": "token",
                    "max_new_tokens": 8,
                },
            )
            path = _artifact(rollout_dir)
            trajectory = load_replay_trajectory(path)
            assert set(trajectory) == {"prefix_embeddings", "generated_token_ids"}
            prefix = trajectory["prefix_embeddings"]
            ids = trajectory["generated_token_ids"].tolist()
            assert ids and ids == output["token_ids"]
            assert prefix.ndim == 2 and prefix.shape[0] > 0 and prefix.shape[1] == 896
            assert prefix.isfinite().all() and prefix.any()

        online_config, online_dir = _config(root, "online", "replay")
        with OmniServer(
            MODEL,
            ["--deploy-config", str(online_config), "--enforce-eager"],
            env_dict={"VLLM_OMNI_REPLAY_DIR": str(rollout_dir)},
        ) as server:
            online = _post(server, "/v1/trajectories/replay", {"trajectory_id": path.stem})
            online_states = load_replay_trajectory(_artifact(online_dir))

        offline_config, offline_dir = _config(root, "offline", "replay")
        omni = Omni(model=MODEL, deploy_config=str(offline_config), enforce_eager=True)
        try:
            prompt = build_replay_prompt(prefix, ids)
            (result,) = omni.generate(
                prompts=prompt,
                sampling_params_list=[SamplingParams(max_tokens=1, temperature=0, detokenize=False)],
                use_tqdm=False,
            )
            assert result.finished and result.final_output_type == "token"
            assert list(result.outputs[0].token_ids) == online["token_ids"]
            offline_states = load_replay_trajectory(_artifact(offline_dir))
        finally:
            omni.close()

        for data in (online_states, offline_states):
            assert data["token_ids"].tolist() == prompt["prompt_token_ids"]
            assert data["hidden_states"].shape == (len(prompt["prompt_token_ids"]), 4, 896)
            assert data["hidden_states"].isfinite().all()
        torch.testing.assert_close(
            online_states["hidden_states"], offline_states["hidden_states"], rtol=0.02, atol=0.02
        )
