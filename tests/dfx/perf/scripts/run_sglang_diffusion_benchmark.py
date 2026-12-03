# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run the existing online diffusion client against an isolated SGLang server.

Run with the SGLang environment's Python, an explicit config and a new output
directory. This entry point does not discover cases or schedule other models.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tests.dfx.perf.scripts.experiment_metadata import comparison_provenance, file_fingerprint
from tests.dfx.perf.scripts.sglang_omni_server import SglangOmniServer, _executable, sglang_server_entries

ROOT = Path(__file__).resolve().parents[4]
CLIENT = ROOT / "benchmarks/diffusion/diffusion_benchmark_serving.py"
PATCH = "docker/patches/sglang-hunyuan-image-request-fields.patch"
RUNTIME_FILES = (
    "multimodal_gen/configs/sample/hunyuan_image3.py",
    "multimodal_gen/runtime/entrypoints/openai/image_api.py",
    "multimodal_gen/runtime/entrypoints/openai/utils.py",
    "multimodal_gen/runtime/pipelines/hunyuan_image3.py",
    "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/hunyuan_image3/ar_stage.py",
    "multimodal_gen/runtime/models/schedulers/scheduling_flow_match_euler_discrete.py",
)


def client_command(config: dict, base_url: str, directory: Path) -> list[str]:
    (params,) = config["benchmark_params"]
    command = [sys.executable, str(CLIENT), "--model", config["server_params"]["model"], "--base-url", base_url]
    for key, value in params.items():
        if isinstance(value, bool):
            if value:
                command.append(f"--{key}")
        else:
            command.extend([f"--{key}", json.dumps(value) if isinstance(value, dict) else str(value)])
    command.extend(["--output-file", str(directory / "metrics.json"), "--save-dir", str(directory / "media")])
    return command


def check_request_contract(config: dict) -> dict:
    from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import ImageGenerationsRequest
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import request_model_kwargs

    contract = config["request_contract"]
    module, name = contract["sampling_class"].rsplit(".", 1)
    sampling_class = getattr(importlib.import_module(module), name)
    (params,) = config["benchmark_params"]
    request = ImageGenerationsRequest(prompt="contract check", **params["extra-body"])
    actual = request_model_kwargs(request, sampling_class, "image")
    if actual != contract["image_extra_fields"]:
        raise ValueError(f"SGLang drops configured image request controls: {actual}")
    return actual


def audit_snapshot(snapshot: Path, revision: str) -> dict:
    snapshot = snapshot.resolve()
    if snapshot.name != revision or snapshot.parent.name != "snapshots":
        raise ValueError(f"Expected an immutable HF snapshot at revision {revision}: {snapshot}")
    indexes = sorted(snapshot.glob("*.safetensors.index.json"))
    if not indexes:
        raise ValueError("Snapshot has no safetensors shard index")
    shards = sorted({name for index in indexes for name in json.loads(index.read_text())["weight_map"].values()})
    for name in shards:
        if not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0:
            raise ValueError(f"Snapshot is missing weight shard {name}")
    configs = [snapshot / name for name in ("config.json", "generation_config.json", "tokenizer_config.json")]
    return {
        "revision": revision,
        "snapshot_path": str(snapshot),
        "configs": [{"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in configs],
        "weight_shards": [{"path": name, "bytes": (snapshot / name).stat().st_size} for name in shards],
    }


def inspect_media(directory: Path, params: dict) -> dict:
    from PIL import Image

    paths = sorted(directory.glob("req_*"))
    count = params["num-prompts"]
    if len(paths) != count:
        raise ValueError(f"Expected {count} measured images, found {len(paths)}")
    files = []
    for path in paths:
        with Image.open(path) as image:
            image.load()
            if image.size != (params["width"], params["height"]) or image.mode not in {"RGB", "RGBA"}:
                raise ValueError(f"Unexpected image shape/mode: {path.name}: {image.size}/{image.mode}")
            files.append(
                {
                    "path": path.name,
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "format": image.format,
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return {"status": "passed", "measured_images": count, "warmup_images_saved": False, "files": files}


def installed_source(package: str, *, require_commit: bool = False) -> tuple[Path, str | None]:
    spec = importlib.util.find_spec(package.replace("-", "_"))
    assert spec is not None and spec.origin is not None
    source = Path(spec.origin).resolve().parent
    raw = importlib.metadata.distribution(package).read_text("direct_url.json")
    installation = json.loads(raw) if raw else {}
    tracked = subprocess.run(
        ["git", "-C", str(source), "ls-files", "--error-unmatch", "__init__.py"], capture_output=True, text=True
    )
    source_commit = (
        subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if tracked.returncode == 0
        else installation.get("vcs_info", {}).get("commit_id")
    )
    if require_commit and (not source_commit or len(source_commit) != 40):
        raise ValueError(f"Cannot identify the installed {package} source SHA")
    return source, source_commit


def runtime_identity() -> dict:
    import torch

    source, source_commit = installed_source("sglang")
    _, omni_commit = installed_source("sglang-omni", require_commit=True)
    cuda = torch.get_device_module("cuda")
    return {
        "source_commit": source_commit,
        "sglang_omni_commit": omni_commit,
        "versions": {
            name: importlib.metadata.version(name) for name in ("sglang", "sglang-omni", "torch", "diffusers")
        },
        "source_files": [
            {"path": path, "sha256": hashlib.sha256((source / path).read_bytes()).hexdigest()} for path in RUNTIME_FILES
        ],
        "visible_gpus": [
            {"name": props.name, "total_memory_bytes": props.total_memory}
            for props in (cuda.get_device_properties(i) for i in range(cuda.device_count()))
        ],
    }


def check_server_environment() -> Path:
    executable = _executable()
    launcher = Path(shutil.which(executable) or executable).absolute()
    if launcher.parent.resolve() != Path(sys.executable).parent.resolve():
        raise ValueError(
            "Run this entry with the server environment's Python; SGLANG_OMNI_EXECUTABLE selects another env"
        )
    return launcher.with_name("sglang")


def run(config_path: Path, directory: Path, snapshot: Path) -> dict:
    (config,) = json.loads(config_path.read_text())
    (params,) = config["benchmark_params"]
    if config["server_type"] != "sglang-diffusion" or params["task"] != "t2i":
        raise ValueError("This entry point requires an explicit SGLang online T2I config")
    # A fresh directory prevents images or metrics from an older run satisfying validation.
    directory.mkdir(parents=True, exist_ok=False)
    record = {"test_name": config["test_name"], "status": "failed"}
    try:
        launcher = check_server_environment()
        controls = check_request_contract(config)
        identity = runtime_identity()
        server_params = config["server_params"]
        serve_args = server_params["serve_args"]
        if len(identity["visible_gpus"]) != serve_args["num-gpus"]:
            raise ValueError(f"Expected exactly {serve_args['num-gpus']} allocated GPUs")
        revision = serve_args["revision"]
        model_audit = audit_snapshot(snapshot, revision)
        provenance = comparison_provenance(
            test_config=str(config_path),
            server_config=None,
            server_revision=identity["versions"]["sglang"],
            server_type="sglang-diffusion",
        )
        provenance.update(
            runner_files=[
                file_fingerprint(path)
                for path in (
                    __file__,
                    str(CLIENT),
                    "benchmarks/diffusion/backends.py",
                    "tests/dfx/perf/scripts/sglang_omni_server.py",
                    "tests/dfx/perf/scripts/experiment_metadata.py",
                )
            ],
            server_patches=[file_fingerprint(PATCH)],
            num_gpus=len(identity["visible_gpus"]),
            num_gpus_source="runtime.visible_gpus",
            workload={**params, "prompt_template": "Random prompt {idx} for benchmarking diffusion models"},
        )
        record.update(
            Model=server_params["model"],
            Framework="sglang-diffusion",
            Hardware=identity["visible_gpus"][0]["name"],
            Task=params["task"],
            Dataset=params["dataset"],
            endpoint=params["endpoint"],
            timestamp=datetime.now(timezone.utc).isoformat(),
            server_params=server_params,
            benchmark_params=params,
            comparison_provenance=provenance,
            runtime=identity,
            server_executable=str(launcher),
            model_audit=model_audit,
            request_controls=controls,
            comparison_notes=config["comparison_notes"],
        )
        (server_config, _) = sglang_server_entries([config])[0]
        # The native loader does not propagate revision to every download. A
        # resolved snapshot pins weights as well as config/tokenizer files.
        server_config["model"] = str(snapshot.resolve())
        with SglangOmniServer(server_config) as server:
            command = client_command(config, f"http://{server.host}:{server.port}", directory)
            record["client_command"] = command
            with (directory / "client.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        metrics = json.loads((directory / "metrics.json").read_text())
        record["result"] = metrics
        if metrics["completed_requests"] != params["num-prompts"] or metrics["failed_requests"] != 0:
            raise ValueError("Not all measured requests completed successfully")
        record["media_validation"] = inspect_media(directory / "media", params)
        record["status"] = "passed"
        return record
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (directory / "diffusion_result_sglang_online.json").write_text(json.dumps([record], indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-snapshot", type=Path, required=True, help="Prepared HF cache snapshot at the configured SHA"
    )
    args = parser.parse_args()
    run(args.config.resolve(), args.output_dir.resolve(), args.model_snapshot)


if __name__ == "__main__":
    main()
