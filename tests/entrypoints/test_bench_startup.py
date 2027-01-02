# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import subprocess

import pytest
from huggingface_hub import scan_cache_dir

from tests.helpers.mark import hardware_test
from vllm_omni.entrypoints.cli.benchmark import startup
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

MODEL = "akshan-main/tiny-ernie-image-modular-pipe"


@pytest.mark.benchmark
@pytest.mark.core_model
@pytest.mark.cpu
class TestStartupServeCmd:
    @pytest.fixture
    def parser(self, monkeypatch):
        def unexpected_prestage(args):
            pytest.fail("Server benchmarks must not pre-download the offline model")

        monkeypatch.setattr(startup, "prestage_in_subprocess", unexpected_prestage)
        parser = TrackingArgumentParser()
        startup.OmniBenchmarkStartupSubcommand.add_cli_args(parser)
        parser.set_defaults(num_iters_cold=0, num_iters_warmup=0, num_iters_warm=0)
        return parser

    def test_server_results(self, parser, tmp_path):
        output = tmp_path / "startup.json"
        cmd = "vllm serve test-model --omni --deploy-config custom.yaml"
        args = parser.parse_args(["--serve-cmd", cmd, "--output-json", str(output)])
        startup.OmniBenchmarkStartupSubcommand.cmd(args)

        results = json.loads(output.read_text())
        for phase in ("cold", "warmup", "warm"):
            assert results[f"{phase}_verified_starts"] == 0
            assert results[f"{phase}_iterations"] == []

    def test_forwards_serve_cmd_and_warm_iterations(self, parser, monkeypatch):
        cmd = "vllm serve test-model --omni --deploy-config custom.yaml"
        calls = []

        def spy_startup(args):
            calls.append((args.serve_cmd, args.num_iters_warm))

        monkeypatch.setattr(startup, "vllm_startup_main", spy_startup)
        args = parser.parse_args(["--serve-cmd", cmd, "--num-iters-warm", "1"])
        startup.OmniBenchmarkStartupSubcommand.cmd(args)

        assert calls == [(cmd, 1)]

    @pytest.mark.parametrize(
        ("argv", "match"),
        [
            (["--serve-cmd", ""], "non-empty command"),
            (["--serve-cmd", "vllm serve test-model --omni", "--deploy-config", "custom.yaml"], "Put --deploy-config"),
            (["--serve-cmd", "vllm serve test-model --omni", "--model", "other-model"], "Put --model"),
        ],
    )
    def test_invalid_server_args(self, parser, argv, match):
        with pytest.raises(ValueError, match=match):
            startup.OmniBenchmarkStartupSubcommand.cmd(parser.parse_args(argv))


def build_bench_command(num_iters_cold, num_iters_warmup, num_iters_warm, output):
    return [
        "vllm",
        "bench",
        "startup",
        "--omni",
        "--model",
        MODEL,
        "--enforce-eager",
        "--num-iters-cold",
        str(num_iters_cold),
        "--num-iters-warmup",
        str(num_iters_warmup),
        "--num-iters-warm",
        str(num_iters_warm),
        "--output-json",
        str(output),
    ]


@pytest.mark.benchmark
@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4", "rocm": "MI325"})
def test_bench_startup_omni(tmp_path):
    """Ensure `vllm bench startup --omni` predownloads, runs end to end, and reports startup time."""
    output = tmp_path / "startup.json"
    hf_cache = tmp_path / "hf_cache"

    env_for_download = {**os.environ, "HF_HUB_CACHE": str(hf_cache), "HF_HUB_OFFLINE": "0"}
    no_iter_cmd = build_bench_command(0, 0, 0, output)
    subprocess.run(no_iter_cmd, check=True, timeout=900, env=env_for_download)
    # Ensure that we have the model in our HF cache even though we ran no iterations
    cached_repos = {repo.repo_id for repo in scan_cache_dir(hf_cache).repos}
    assert MODEL in cached_repos

    # Since we already prefetched the model, we should now be able to run a real iteration offline
    env_for_bench = {**env_for_download, "HF_HUB_OFFLINE": "1"}
    offline_iter_cmd = build_bench_command(1, 0, 0, output)
    subprocess.run(offline_iter_cmd, check=True, timeout=900, env=env_for_bench)

    results = json.loads(output.read_text())
    (startup_time,) = results["cold_startup_times"]
    assert startup_time > 0
    # Since we only run once with cold to keep the test lighter, we only have cold metrics here
    actual_keys = list(results.keys())
    expected_keys = ["avg_cold_startup_time", "cold_startup_times", "cold_startup_percentiles"]
    assert actual_keys == expected_keys
