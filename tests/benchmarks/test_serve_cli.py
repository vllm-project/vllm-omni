# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import io
import json
import os
import subprocess
import textwrap
import time
from pathlib import Path

import av
import pybase64
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from vllm.benchmarks import serve as vllm_benchmark_serve

import vllm_omni.benchmarks.patch.patch  # noqa: F401
from vllm_omni.entrypoints.cli.benchmark.cli_args import (
    add_omni_args,
    extend_omni_choices,
    preprocess_serve_args,
    update_omni_help,
)
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


@pytest.mark.parametrize("fps", [None, 7.5], ids=["legacy-default", "explicit-fps"])
def test_random_mm_video_sampling_honors_encode_fps(fps):
    from vllm_omni.benchmarks.patch import patch
    from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand

    parser = argparse.ArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    cli_args = [
        "--model",
        "test-model",
        "--dataset-name",
        "random-mm",
        "--num-prompts",
        "1",
        "--random-input-len",
        "4",
        "--random-output-len",
        "4",
        "--random-mm-limit-mm-per-prompt",
        '{"video": 1}',
        "--random-mm-bucket-config",
        '{"(16, 32, 3)": 1.0}',
    ]
    if fps is not None:
        cli_args.extend(["--random-mm-video-encode-fps", str(fps)])
    args = parser.parse_args(cli_args)
    if fps is None:
        vars(args).pop("random_mm_video_encode_fps", None)

    backend = Tokenizer(WordLevel({"<unk>": 0, "word": 1}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")

    (request,) = patch.get_samples(args, tokenizer)
    (video,) = request.multi_modal_data
    assert video["type"] == "video_url"
    header, encoded = video["video_url"]["url"].split(",", 1)
    assert header == "data:video/mp4;base64"
    with av.open(io.BytesIO(pybase64.b64decode(encoded))) as container:
        stream = container.streams.video[0]
        assert stream.average_rate == (30 if fps is None else fps)
        assert stream.codec_context.name == "h264"
        assert (stream.width, stream.height) == (32, 16)
        assert len(list(container.decode(stream))) == 3


def test_it2i_dataset_uses_upstream_warmups(monkeypatch, tmp_path):
    """Exercise real dataset/benchmark code; replace only the HTTP backend."""
    from vllm_omni.benchmarks import serve
    from vllm_omni.benchmarks.patch import patch
    from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand

    dataset_path = Path(__file__).parents[1] / "assets/hunyuan_image3/it2i.jsonl"
    sample = json.loads(dataset_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model",
            "test-model",
            "--endpoint",
            "/v1/images/edits",
            "--dataset-name",
            "custom_image",
            "--dataset-path",
            str(dataset_path),
            "--skip-tokenizer-init",
            "--disable-shuffle",
            "--disable-tqdm",
            "--num-prompts",
            "8",
            "--num-warmups",
            "2",
            "--max-concurrency",
            "1",
            "--ready-check-timeout-sec",
            "0",
            "--percentile-metrics",
            "e2el",
            "--extra-body",
            '{"seed":42,"guidance_scale":2.5,"bot_task":"think_recaption"}',
            "--save-result",
            "--result-dir",
            str(tmp_path),
            "--result-filename",
            "result.json",
        ]
    )
    requests = []

    async def request_func(request_func_input, session, pbar=None):
        requests.append(request_func_input)
        if pbar is not None:
            pbar.update(1)
        return patch.MixRequestFuncOutput(
            success=True,
            prompt_len=1,
            output_tokens=1,
            image_count=1,
            start_time=time.perf_counter(),
            latency=99.0 if len(requests) <= 2 else 0.1,
        )

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "/v1/images/edits", request_func)
    result = serve.main(args)
    assert len(requests) == 10
    for request in requests:
        assert request.prompt == sample["prompt"]
        assert [image["image_url"]["url"] for image in request.multi_modal_content] == sample["image_files"]
        assert request.extra_body == args.extra_body
    assert result["completed"] == 8
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["completed"] == 8
    assert saved["mean_e2el_ms"] == pytest.approx(100.0)  # Excludes both 99-second warmups.


@pytest.mark.parametrize(
    "dataset_name",
    [
        "daily-omni",
        "omniinteract",
        "seed-tts",
        "seed-tts-text",
        "seed-tts-design",
        "ttsd",
        "sound-effect",
    ],
)
def test_extend_omni_choices_updates_tracking_parser_shadow(dataset_name: str) -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--dataset-name", choices=["random"])
    parser.add_argument("--backend", choices=["openai-chat-omni"])

    extend_omni_choices(parser)

    args = parser.parse_args(
        [
            "--dataset-name",
            dataset_name,
            "--backend",
            "openai-image-edits-omni",
        ]
    )

    assert args.dataset_name == dataset_name
    assert args.backend == "openai-image-edits-omni"
    assert args.explicit_keys == {"dataset_name", "backend"}


@pytest.mark.parametrize(
    ("argv", "dest", "expected"),
    [
        (["--print-stage"], "print_stage", True),
        (["--omni-fail-fast-on-timeout"], "omni_fail_fast_on_timeout", True),
        (["--daily-omni-input-mode", "audio"], "daily_omni_input_mode", "audio"),
        (["--omniinteract-subsets", "1qna"], "omniinteract_subsets", ["1qna"]),
        (["--seed-tts-locale", "zh"], "seed_tts_locale", "zh"),
        (["--seed-tts-reference-as-input"], "seed_tts_reference_as_input", True),
    ],
)
def test_add_omni_args_registers_arguments_on_tracking_parser(
    argv: list[str],
    dest: str,
    expected: object,
) -> None:
    parser = TrackingArgumentParser()

    add_omni_args(parser)

    args = parser.parse_args(argv)
    assert getattr(args, dest) == expected
    assert args.explicit_keys == {dest}


def test_add_omni_args_preserves_implicit_defaults() -> None:
    parser = TrackingArgumentParser()

    add_omni_args(parser)

    args = parser.parse_args([])
    assert args.print_stage is False
    assert args.omni_fail_fast_on_timeout is False
    assert args.daily_omni_input_mode == "all"
    assert args.omniinteract_subsets == ["1q1a", "1q1a_math", "1qna"]
    assert args.seed_tts_locale == "en"
    assert args.explicit_keys == set()


def test_update_omni_help_updates_upstream_actions() -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--num-prompts", default=1000, help="Number of prompts.")
    parser.add_argument("--percentile-metrics", help="Upstream percentile help.")
    parser.add_argument("--goodput", help="Upstream goodput help.")
    parser.add_argument("--random-mm-limit-mm-per-prompt", help="Upstream limit help.")
    parser.add_argument("--random-mm-bucket-config", help="Upstream bucket help.")

    update_omni_help(parser)

    actions = {action.dest: action for action in parser._actions}
    assert "OmniInteract uses 3" in actions["num_prompts"].help
    assert all(metric in actions["percentile_metrics"].help for metric in ("ttfc", "tpop", "audio_rtf"))
    assert "audio_ttfp" in actions["goodput"].help
    assert "probabilities are renormalized" in actions["random_mm_limit_mm_per_prompt"].help
    assert "Currently allows for 3 modalities" in actions["random_mm_bucket_config"].help


def test_goodput_accepts_audio_ttfp_and_combines_slos() -> None:
    args = argparse.Namespace(goodput=["ttft:500", "audio_ttfp:1000"])

    assert vllm_benchmark_serve.check_goodput_args(args) == {
        "ttft": 500.0,
        "audio_ttfp": 1000.0,
    }


def test_goodput_rejects_unsupported_metric() -> None:
    args = argparse.Namespace(goodput=["audio_ttft:500"])

    with pytest.raises(ValueError, match="Invalid metric name"):
        vllm_benchmark_serve.check_goodput_args(args)


@pytest.mark.parametrize(
    ("backend", "extra_body", "bot_task", "expected"),
    [
        ("openai-chat-omni", None, "think", {}),
        ("openai-image-edits-omni", None, "think", {"bot_task": "think"}),
        ("openai-image-edits-omni", {"bot_task": "recaption"}, "think", {"bot_task": "recaption"}),
        ("openai-image-edits-omni", {"custom": True}, None, {"custom": True}),
    ],
)
def test_preprocess_serve_args_merges_bot_task_without_overriding_extra_body(
    backend: str,
    extra_body: dict | None,
    bot_task: str | None,
    expected: dict,
) -> None:
    args = argparse.Namespace(backend=backend, extra_body=extra_body, bot_task=bot_task)

    preprocess_serve_args(args)

    assert args.extra_body == expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], 3),
        (["--num-prompts", "0"], 0),
        (["--num-prompts", "12"], 12),
    ],
)
def test_preprocess_serve_args_applies_safe_omniinteract_prompt_default(
    argv: list[str],
    expected: int,
) -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--dataset-name", default="omniinteract")
    parser.add_argument("--backend", default="openai-realtime-duplex")
    parser.add_argument("--endpoint", default="/v1/realtime")
    parser.add_argument("--omniinteract-ref-audio", default="reference.wav")
    parser.add_argument("--num-prompts", type=int, default=1000)
    args = parser.parse_args(argv)

    preprocess_serve_args(args)

    assert args.num_prompts == expected


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["--seed", "7"], "cannot be combined with --seed"),
        (["--dataset-path", "/tmp/omniinteract-data"], "cannot be combined with --dataset-path"),
        (["--omniinteract-scenario-tags", "realtime"], "cannot be combined with --omniinteract-scenario-tags"),
        (["--omniinteract-scenario-focus"], "cannot be combined with --omniinteract-scenario-focus"),
    ],
)
def test_preprocess_serve_args_rejects_omniinteract_video_list_conflicts(
    tmp_path: Path,
    extra: list[str],
    match: str,
) -> None:
    ref = tmp_path / "ref.wav"
    ref.touch()
    video_list = tmp_path / "list.jsonl"
    video_list.write_text("{}\n")
    parser = TrackingArgumentParser()
    parser.add_argument("--dataset-name", default="sharegpt")
    parser.add_argument("--backend", default="vllm")
    parser.add_argument("--endpoint", default="/v1/completions")
    parser.add_argument("--model", default="dummy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--max-concurrency", type=int, default=None)
    add_omni_args(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "omniinteract",
            "--backend",
            "openai-realtime-duplex",
            "--endpoint",
            "/v1/realtime",
            "--omniinteract-ref-audio",
            str(ref),
            "--omniinteract-video-list",
            str(video_list),
            *extra,
        ]
    )
    with pytest.raises(ValueError, match=match):
        preprocess_serve_args(args)


@pytest.mark.parametrize(
    ("argv", "expected_extra_body", "expected_explicit"),
    [
        (
            [
                "--backend",
                "openai-image-edits-omni",
                "--print-stage",
                "--image-edits-bot-task",
                "recaption",
            ],
            {"bot_task": "recaption"},
            {"backend", "print_stage", "bot_task"},
        ),
        (
            [
                "--endpoint",
                "/v1/images/edits",
                "--image-edits-bot-task",
                "think",
            ],
            {"bot_task": "think"},
            {"endpoint", "bot_task"},
        ),
        (
            [
                "--backend",
                "/v1/images/edits",
                "--image-edits-bot-task",
                "recaption",
            ],
            {"bot_task": "recaption"},
            {"backend", "bot_task"},
        ),
        (
            ["--extra-body", '{"bot_task":"vanilla"}'],
            {"bot_task": "vanilla"},
            {"extra_body"},
        ),
    ],
)
def test_omni_args_parse_and_preprocess(
    argv: list[str],
    expected_extra_body: dict,
    expected_explicit: set[str],
) -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--extra-body", type=json.loads, default=None)
    parser.add_argument("--backend", default="openai-chat-omni")
    parser.add_argument("--endpoint", default="/v1/chat/completions")
    add_omni_args(parser)

    args = parser.parse_args(argv)
    preprocess_serve_args(args)

    assert args.extra_body == expected_extra_body
    assert args.explicit_keys == expected_explicit


def test_bench_serve_cli_mocks_http_request(tmp_path: Path):
    num_prompts = 5
    port = 18000
    result_filename = "bench-result.json"
    calls_filename = "http-post-calls.json"
    result_path = tmp_path / result_filename
    calls_path = tmp_path / calls_filename

    sitecustomize_path = tmp_path / "sitecustomize.py"
    sitecustomize_path.write_text(
        textwrap.dedent(
            """
            import atexit
            import json
            import os

            POST_CALLS = []
            SSE_CHUNKS = [
                b'data: {"choices":[{"delta":{"content":"hi"}}],"modality":"text"}\\n\\n',
                b'data: {"choices":[{"delta":{"content":" there"}}],"modality":"text","metrics":{"num_tokens_out":4,"num_tokens_in":5}}\\n\\n',
                b"data: [DONE]\\n\\n",
            ]

            class _Content:
                def __init__(self, chunks):
                    self._chunks = chunks

                async def iter_any(self):
                    for chunk in self._chunks:
                        yield chunk

            class MockResponse:
                def __init__(self, status=200, reason="OK", chunks=None):
                    self.status = status
                    self.reason = reason
                    self.content = _Content(chunks or SSE_CHUNKS)
                    self._json_data = None
                    self._text_data = None

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return False

                async def text(self):
                    if self._text_data is not None:
                        return self._text_data
                    return json.dumps({"tokens": [1, 2, 3, 4, 5]})

                async def json(self):
                    if self._json_data is not None:
                        return self._json_data
                    return {"tokens": [1, 2, 3, 4, 5]}

                def raise_for_status(self):
                    pass

            class MockClientSession:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return False

                def post(self, url=None, *args, **kwargs):
                    if url is not None:
                        POST_CALLS.append(url)
                    return MockResponse(status=200)

                async def get(self, url=None, *args, **kwargs):
                    if url is not None:
                        POST_CALLS.append(url)
                    return MockResponse(status=200)

                async def close(self):
                    return None

            class MockTokenizer:
                vocab_size = 256
                all_special_ids = []

                def num_special_tokens_to_add(self, *args, **kwargs):
                    return 0

                def decode(self, token_ids, *args, **kwargs):
                    return " ".join(str(token_id) for token_id in token_ids)

                def encode(self, text, *args, **kwargs):
                    return [int(token_id) for token_id in text.split()]

            # Patch globally so modules loaded after this also see the mock
            import aiohttp
            aiohttp.ClientSession = MockClientSession
            aiohttp.TCPConnector = lambda *args, **kwargs: object()

            # Also patch in the patch module
            import vllm_omni.benchmarks.patch.patch as patch_mod
            patch_mod.aiohttp.ClientSession = MockClientSession
            patch_mod.aiohttp.TCPConnector = lambda *args, **kwargs: object()

            # This test exercises CLI and HTTP routing, not model tokenization.
            # Keep its subprocess independent of hub access and model caches.
            import vllm.benchmarks.serve as benchmark_serve
            benchmark_serve.get_tokenizer = lambda *args, **kwargs: MockTokenizer()

            calls_file = os.environ.get("VLLM_OMNI_TEST_POST_CALLS_FILE")

            if calls_file:
                def _write_calls():
                    with open(calls_file, "w", encoding="utf-8") as f:
                        json.dump({"requested_urls": POST_CALLS}, f)

                atexit.register(_write_calls)
            """
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    env["VLLM_OMNI_TEST_POST_CALLS_FILE"] = str(calls_path)
    env["HF_HOME"] = str(tmp_path / "hf-cache")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = [
        "vllm",
        "bench",
        "serve",
        "--omni",
        "--model",
        "Qwen/Qwen2.5-Omni-7B",
        "--port",
        str(port),
        "--dataset-name",
        "random",
        "--random-input-len",
        "32",
        "--random-output-len",
        "4",
        "--num-prompts",
        str(num_prompts),
        "--endpoint",
        "/v1/chat/completions",
        "--backend",
        "openai-chat-omni",
        "--disable-tqdm",
        "--num-warmups",
        "0",
        "--ready-check-timeout-sec",
        "0",
        "--save-result",
        "--result-dir",
        str(tmp_path),
        "--result-filename",
        result_filename,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env,
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    print(f"CLI output: {proc.stdout}")
    assert result_path.exists()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert calls_path.exists()
    calls = json.loads(calls_path.read_text(encoding="utf-8"))

    expected_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    requested_urls = calls["requested_urls"]
    # Count only benchmark requests (to the chat completions endpoint),
    # excluding tokenize/detokenize alignment calls from the upstream.
    bench_requests = [url for url in requested_urls if url == expected_url]
    sent_bench_requests = len(bench_requests)

    assert result["completed"] == sent_bench_requests == num_prompts, (
        f"completed={result['completed']}, bench_requests={sent_bench_requests}, all_requested_urls={requested_urls}"
    )
    assert bench_requests
    assert all(url == expected_url for url in bench_requests), f"Unexpected target URLs: {bench_requests}"


def test_omni_request_timeout_s_flag_defaults_and_parses() -> None:
    parser = TrackingArgumentParser()
    add_omni_args(parser)

    args = parser.parse_args([])
    assert args.omni_request_timeout_s is None

    args = parser.parse_args(["--omni-request-timeout-s", "0"])
    assert args.omni_request_timeout_s == 0.0

    args = parser.parse_args(["--omni-request-timeout-s", "3600"])
    assert args.omni_request_timeout_s == 3600.0

    args = parser.parse_args(["--omni-fail-fast-on-timeout"])
    assert args.omni_fail_fast_on_timeout is True


@pytest.mark.parametrize(
    ("backend", "request_rate", "self_timed"),
    [
        ("openai-image-edits-omni", float("inf"), False),
        ("openai-chat-omni", 1.0, False),
        ("openai-chat-omni", float("inf"), True),
    ],
)
def test_fail_fast_on_timeout_rejects_unsupported_dispatch_modes(
    backend: str,
    request_rate: float,
    self_timed: bool,
) -> None:
    from vllm_omni.benchmarks.serve import _validate_fail_fast_on_timeout

    args = argparse.Namespace(
        omni_fail_fast_on_timeout=True,
        backend=backend,
        request_rate=request_rate,
        self_timed=self_timed,
    )

    with pytest.raises(ValueError, match="requires --backend openai-chat-omni"):
        _validate_fail_fast_on_timeout(args)


def test_fail_fast_on_timeout_accepts_immediate_chat_omni_dispatch() -> None:
    from vllm_omni.benchmarks.serve import _validate_fail_fast_on_timeout

    args = argparse.Namespace(
        omni_fail_fast_on_timeout=True,
        backend="openai-chat-omni",
        request_rate=float("inf"),
        self_timed=False,
    )

    _validate_fail_fast_on_timeout(args)


def test_fail_fast_on_timeout_rejects_finite_rate_before_dispatch(mocker) -> None:
    from vllm_omni.benchmarks import serve

    run_benchmark = mocker.patch.object(serve, "vllm_main_async")
    enable_fail_fast = mocker.patch.object(serve, "set_fail_fast_on_timeout")
    args = argparse.Namespace(
        omni_fail_fast_on_timeout=True,
        backend="openai-chat-omni",
        endpoint="/v1/chat/completions",
        request_rate=1.0,
        self_timed=False,
    )

    with pytest.raises(ValueError, match="requires --backend openai-chat-omni"):
        serve.main(args)

    run_benchmark.assert_not_called()
    enable_fail_fast.assert_not_called()


@pytest.mark.parametrize(
    ("task", "expected_endpoint"),
    [
        ("t2i", "/v1/images/generations"),
        ("i2i", "/v1/images/edits"),
        ("t2v", "/v1/videos"),
        ("i2v", "/v1/videos"),
    ],
)
def test_diffusion_task_auto_maps_endpoint(task: str, expected_endpoint: str) -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--endpoint", default="/v1/completions")
    parser.add_argument("--backend", default="openai")
    add_omni_args(parser)
    args = parser.parse_args(["--diffusion-task", task])
    preprocess_serve_args(args)
    assert args.endpoint == expected_endpoint


def test_diffusion_task_does_not_override_explicit_endpoint() -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--endpoint", default="/v1/completions")
    parser.add_argument("--backend", default="openai")
    add_omni_args(parser)
    args = parser.parse_args(["--diffusion-task", "t2i", "--endpoint", "/v1/videos"])
    preprocess_serve_args(args)
    assert args.endpoint == "/v1/videos"


def _parse_real_serve_args(argv: list[str]) -> argparse.Namespace:
    """Parse argv through the full serve parser (upstream + omni) and preprocess."""
    parser = TrackingArgumentParser()
    vllm_benchmark_serve.add_cli_args(parser)
    add_omni_args(parser)
    extend_omni_choices(parser)
    args = parser.parse_args(argv)
    preprocess_serve_args(args)
    return args


def test_diffusion_cli_flags_reach_request_overrides() -> None:
    """Diffusion generation flags must flow into per-request overrides."""
    from vllm_omni.benchmarks.patch.patch import get_samples

    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--diffusion-task",
            "t2i",
            "--width",
            "512",
            "--height",
            "768",
            "--num-inference-steps",
            "7",
            "--num-frames",
            "9",
            "--fps",
            "12",
            "--seed",
            "42",
            "--num-prompts",
            "2",
        ]
    )
    assert args.endpoint == "/v1/images/generations"
    samples = get_samples(args, tokenizer=None)
    assert len(samples) == 2
    for sample in samples:
        assert sample.request_overrides == {
            "width": 512,
            "height": 768,
            "num_inference_steps": 7,
            "num_frames": 9,
            "fps": 12,
            "seed": 42,
        }


def test_diffusion_dataset_selection_from_cli(tmp_path: Path) -> None:
    """--diffusion-dataset selects the diffusion loader, not upstream random."""
    from vllm_omni.benchmarks.patch.patch import get_samples

    jsonl = tmp_path / "prompts.jsonl"
    jsonl.write_text('{"prompt": "a red car"}\n{"prompt": "a blue sky"}\n', encoding="utf-8")

    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--diffusion-task",
            "t2i",
            "--diffusion-dataset",
            "custom",
            "--dataset-path",
            str(jsonl),
            "--num-prompts",
            "0",
        ]
    )
    samples = get_samples(args, tokenizer=None)
    assert [s.prompt for s in samples] == ["a red car", "a blue sky"]
    assert all(s.prompt_len == 0 for s in samples)


def test_explicit_extra_body_precedence_over_cli_flags() -> None:
    """Request overrides win over --extra-body base; extra-body-only keys survive."""
    from vllm_omni.benchmarks.patch.patch import _merge_overrides, get_samples

    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--diffusion-task",
            "t2i",
            "--width",
            "512",
            "--extra-body",
            '{"width": 256, "guidance_scale": 3.0}',
            "--num-prompts",
            "1",
        ]
    )
    samples = get_samples(args, tokenizer=None)
    merged = _merge_overrides(args.extra_body, samples[0].request_overrides)
    assert merged["width"] == 512
    assert merged["guidance_scale"] == 3.0


def test_extra_body_generation_values_survive_when_flags_omitted() -> None:
    """Omitted generation flags must not clobber explicit --extra-body values."""
    from vllm_omni.benchmarks.patch.patch import _merge_overrides, get_samples

    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--diffusion-task",
            "t2i",
            "--extra-body",
            '{"width": 512, "height": 768, "num_inference_steps": 7, "guidance_scale": 3.0}',
            "--num-prompts",
            "1",
        ]
    )
    samples = get_samples(args, tokenizer=None)
    merged = _merge_overrides(args.extra_body, samples[0].request_overrides)
    assert merged["width"] == 512
    assert merged["height"] == 768
    assert merged["num_inference_steps"] == 7
    assert merged["guidance_scale"] == 3.0


def test_generation_defaults_fill_fields_missing_from_extra_body() -> None:
    """Argparse defaults still apply to fields --extra-body does not provide."""
    from vllm_omni.benchmarks.patch.patch import _merge_overrides, get_samples

    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--diffusion-task",
            "t2i",
            "--extra-body",
            '{"guidance_scale": 3.0}',
            "--num-prompts",
            "1",
        ]
    )
    samples = get_samples(args, tokenizer=None)
    merged = _merge_overrides(args.extra_body, samples[0].request_overrides)
    assert merged["width"] == 1024
    assert merged["height"] == 1024
    assert merged["num_inference_steps"] == 20
    assert merged["guidance_scale"] == 3.0


def test_legacy_dataset_name_custom_reads_file(tmp_path: Path) -> None:
    """An endpoint-only legacy command with an explicit dataset reads the file."""
    from vllm_omni.benchmarks.patch.patch import get_samples

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "a cat sitting on a mat"}) + "\n", encoding="utf-8")
    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--endpoint",
            "/v1/images/generations",
            "--dataset-name",
            "custom",
            "--dataset-path",
            str(prompts),
            "--num-prompts",
            "1",
        ]
    )
    samples = get_samples(args, tokenizer=None)
    assert len(samples) == 1
    assert samples[0].prompt == "a cat sitting on a mat"


def test_diffusion_random_request_config_profiles() -> None:
    """--random-request-config samples weighted profiles into per-request overrides."""
    from vllm_omni.benchmarks.patch.patch import get_samples

    config = json.dumps(
        [
            {"prompt": "landscape", "width": 512, "height": 512, "num_inference_steps": 4},
            {"prompt": "portrait", "width": 1024, "height": 768, "num_inference_steps": 8, "weight": 0.0},
        ]
    )
    args = _parse_real_serve_args(
        [
            "--model",
            "test-model",
            "--diffusion-task",
            "t2i",
            "--random-request-config",
            config,
            "--num-prompts",
            "2",
        ]
    )
    samples = get_samples(args, tokenizer=None)
    # weight 0 on the second profile pins sampling to the first one.
    assert [s.prompt for s in samples] == ["landscape", "landscape"]
    for sample in samples:
        assert sample.request_overrides["width"] == 512
        assert sample.request_overrides["height"] == 512
        assert sample.request_overrides["num_inference_steps"] == 4
        assert "weight" not in sample.request_overrides


def test_realtime_chat_choice_is_available_without_importing_runtime() -> None:
    parser = TrackingArgumentParser()
    parser.add_argument("--backend", choices=["openai-chat-omni"])
    extend_omni_choices(parser)
    assert parser.parse_args(["--backend", "openai-realtime-chat"]).backend == "openai-realtime-chat"
