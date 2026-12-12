# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared CLI and generation loop for offline multimodal chat examples."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import soundfile as sf
from vllm import SamplingParams

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniTextPrompt
from vllm_omni.metrics.definitions import resolve_audio_sample_rate
from vllm_omni.model_extras.multimodal_chat import build_multimodal_prompt
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.utils import audio_to_waveform
from vllm_omni.utils.profiler import add_profiler_config_arg, profile_generation
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

_ENGINE_OPTIONS = (
    "deploy_config",
    "dtype",
    "log_stats",
    "profiler_config",
    "quantization_config",
    "worker_backend",
    "ray_address",
    "strategy_config",
    "stage_overrides",
    "omni_lb_policy",
)


def make_parser(
    default_model: str,
    query_types: Sequence[str],
    *,
    default_query: str,
    default_profile_stages: list[int] | None = None,
) -> TrackingArgumentParser:
    parser = TrackingArgumentParser(description=f"Offline multimodal chat with {default_model}.")
    parser.add_argument("--model", default=default_model, help="Model ID or local checkpoint path.")
    parser.add_argument("--query-type", "-q", choices=query_types, default=default_query)
    parser.add_argument("--audio-path", "-a", help="Local audio file to use in place of the demo clip.")
    parser.add_argument("--image-path", "-i", help="Local image to use in place of the demo image.")
    parser.add_argument("--video-path", "-v", help="Local video to use in place of the demo video.")
    parser.add_argument("--num-frames", type=int, default=16, help="Number of video frames to sample.")
    parser.add_argument("--sampling-rate", type=int, default=16000, help="Audio loading sample rate in Hz.")
    parser.add_argument("--num-prompts", type=int, default=1, help="Number of copies of the input prompt.")
    parser.add_argument("--txt-prompts", help="Text file containing one prompt per line (text queries only).")
    parser.add_argument("--modalities", help="Comma-separated output modalities, e.g. text,audio.")
    parser.add_argument("--output-dir", help="Directory for text and WAV files (default: output_audio).")
    parser.add_argument(
        "--output-wav", default="output_audio", help="Legacy output directory used if --output-dir is omitted."
    )
    parser.add_argument("--py-generator", action="store_true", help="Consume the results as a Python generator.")
    parser.add_argument("--deploy-config", help="Path to a deploy YAML. Defaults to the model's bundled config.")
    parser.add_argument("--init-timeout", type=int, default=300, help="Total initialization timeout in seconds.")
    parser.add_argument(
        "--stage-init-timeout", type=int, default=300, help="Per-stage initialization timeout in seconds."
    )
    parser.add_argument("--batch-timeout", type=int, default=5, help="Batch timeout in seconds.")
    parser.add_argument("--log-stats", action="store_true", help="Enable detailed engine statistics.")
    add_profiler_config_arg(parser)
    parser.add_argument(
        "--enable-profiler", action="store_true", help="Start the profiler configured in the deployment."
    )
    parser.add_argument(
        "--profiler-stages", type=int, nargs="*", default=default_profile_stages, help="Stage IDs to profile."
    )
    return parser


def _copy_media_value(value: object) -> object:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], dict):
        return (value[0], value[1].copy())
    return value


def build_prompts(args: TrackingNamespace, model_type: str) -> list[OmniTextPrompt]:
    if args.modalities is not None:
        modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
        if not modalities:
            raise ValueError("--modalities must contain at least one modality")
    else:
        modalities = None
    use_tts = modalities is None or "audio" in modalities
    if args.txt_prompts is not None:
        if args.query_type != "text":
            raise ValueError("--txt-prompts requires --query-type text")
        with open(args.txt_prompts, encoding="utf-8") as prompt_file:
            prompts = [
                build_multimodal_prompt(model_type, "text", question=line.strip(), use_tts=use_tts)
                for line in prompt_file
                if line.strip()
            ]
        print(f"Loaded {len(prompts)} prompts from {args.txt_prompts}")
    else:
        template = build_multimodal_prompt(
            model_type,
            args.query_type,
            audio_path=args.audio_path,
            image_path=args.image_path,
            video_path=args.video_path,
            num_frames=args.num_frames,
            sampling_rate=args.sampling_rate,
            use_tts=use_tts,
        )
        prompts = []
        for _ in range(args.num_prompts):
            prompt = template.copy()
            if (media := template.get("multi_modal_data")) is not None:
                prompt["multi_modal_data"] = {key: _copy_media_value(value) for key, value in media.items()}
            if (processor_kwargs := template.get("mm_processor_kwargs")) is not None:
                prompt["mm_processor_kwargs"] = processor_kwargs.copy()
            prompts.append(prompt)
    if modalities is not None:
        for prompt in prompts:
            prompt["modalities"] = modalities.copy()
    return prompts


def _save_output(output: OmniRequestOutput, directory: Path) -> str | None:
    if output.final_output_type == "text":
        path = directory / f"{output.request_id}.txt"
        text = output.outputs[0].text.strip()
        try:
            path.write_text(f"Prompt:\n{output.prompt}\nvllm_text_output:\n{text}\n", encoding="utf-8")
        except OSError as error:
            print(f"Failed writing text file {path}: {error}")
            return f"{path}: {error}"
    elif output.final_output_type == "audio":
        mm = output.multimodal_output
        if not mm or "audio" not in mm:
            print(f"Request ID: {output.request_id}, produced no audio to save")
            return None
        path = directory / f"output_{output.request_id}.wav"
        sample_rate = resolve_audio_sample_rate(mm)
        try:
            sf.write(path, audio_to_waveform(mm["audio"]).detach().numpy(), samplerate=sample_rate)
        except (OSError, sf.LibsndfileError, ValueError) as error:
            print(f"Failed writing audio file {path}: {error}")
            return f"{path}: {error}"
    else:
        return None
    print(f"Request ID: {output.request_id}, saved {output.final_output_type} to {path}")
    return None


def run_multimodal(
    args: TrackingNamespace,
    model_type: str,
    sampling_params: SamplingParams | list[SamplingParams],
    *,
    trust_remote_code: bool = False,
) -> None:
    prompts = build_prompts(args, model_type)
    directory = Path(args.output_dir or args.output_wav)
    directory.mkdir(parents=True, exist_ok=True)
    explicit = args.get_explicit_kwargs_dict()
    engine_args = {key: explicit[key] for key in _ENGINE_OPTIONS if key in explicit}
    if trust_remote_code:
        engine_args["trust_remote_code"] = True
    failures: list[str] = []
    with closing(
        Omni(
            model=args.model,
            init_timeout=args.init_timeout,
            stage_init_timeout=args.stage_init_timeout,
            batch_timeout=args.batch_timeout,
            **engine_args,
        )
    ) as omni:
        if isinstance(sampling_params, SamplingParams):
            stage_params = [sampling_params, *deepcopy(omni.default_sampling_params_list[1:])]
        else:
            stage_params = sampling_params[: omni.num_stages]
        with profile_generation(
            omni, enabled=args.profiler_config is not None or args.enable_profiler, stages=args.profiler_stages
        ):
            for output in omni.generate(prompts, stage_params, py_generator=args.py_generator):
                if (failure := _save_output(output, directory)) is not None:
                    failures.append(failure)
    if failures:
        raise OSError(f"Failed writing {len(failures)} output file(s): {'; '.join(failures)}")
