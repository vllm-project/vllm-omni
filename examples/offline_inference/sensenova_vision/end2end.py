# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Vision-7B-MoT offline inference (full modality matrix).

SenseNova-Vision is a Bagel-fork MoT model; the diffuser reads the SenseNovaVision
per-mode defaults from the prompt dict (``mode`` / ``sensenova_vision_mode``) and
the pipeline routes outputs through the standard BAGEL modality contract:

    text2text        — text-only understanding (no image)
    img2text         — image captioning / VQA (text output)
    dense_detection  — structured detection text parsed with ``parse_bbox``
    dense_OCR        — structured OCR text
    text2img         — image generation from text
    img2img          — image editing from an input image
    img2dense        — depth / normal / segmentation decoded from the output
                       image with ``decode_depth`` / ``decode_normal`` /
                       ``decode_segmentation``
    multi-img2text   — multi-view camera pose estimation, parsed with
                       ``parse_camera_pose``
    recon3d          — multi-view 3D reconstruction (per-view point maps
                       decoded with ``decode_point_map``, optional text)
    mixed            — ``caption_generate``: returns an image plus the
                       intermediate caption text
    think-text2text  — ``think_understanding``
    think-text2img   — ``think_generate``
    think-img2img    — ``think_edit``

The ``think-*`` modalities wrap the user content with the BAGEL think system
prompt. All modalities use the same default deployment.

Examples:

    # Text to image
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality text2img \
        --prompts "A cute corgi astronaut on the moon" \
        --output ./out

    # Image understanding (caption)
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality img2text \
        --image-path /path/to/photo.jpg \
        --prompts "What are the main objects in this scene and their relationships?"

    # Dense depth estimation
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality img2dense --dense-task depth \
        --image-path /path/to/photo.jpg \
        --output ./out

    # Multi-view camera pose estimation
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality multi-img2text \
        --image-path /path/to/view1.png /path/to/view2.png /path/to/view3.png \
        --output ./out

    # Multi-view 3D reconstruction
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality recon3d \
        --image-path /path/to/view1.png /path/to/view2.png /path/to/view3.png \
        --output ./out

    # Mixed text + image (caption_generate)
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality mixed \
        --image-path /path/to/photo.jpg \
        --output ./out

    # Think-mode image generation
    python examples/offline_inference/sensenova_vision/end2end.py \
        --modality think-text2img \
        --prompts "A cute corgi astronaut on the moon" \
        --output ./out
"""

import argparse
import json
import os
from copy import deepcopy

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt
from vllm_omni.model_executor.models.sensenova_vision.tasks import TASKS

# SenseNova-Vision official prompts (from
# SenseNova-Vision/inference/sensenova_vision.py).
RECON3D_PROMPT = (
    "Reconstruct a scene from multiple input images and output one dense 3D "
    "coordinate map per view, all aligned to the first camera's perspective."
)
CAMERA_POSE_PROMPT = (
    "With the first frame as the reference frame, output the relative pose of"
    " all subsequent frames (excluding the first frame) with respect to the"
    " first frame, following the input order and adhering to the strict format"
    " below:Rotation: Represented by a quaternion in the format"
    " <quat>[x,y,z,w], enclosed in <quat> tags;Translation: Represented by a"
    " unit vector (direction) in the format <offset>[x,y,z], enclosed in"
    " <offset> tags (the vector has no absolute physical meaning, only"
    " directional information);Scale: Represented by a numerical value in the"
    " format <scale>value</scale> tags, where the value denotes the magnitude"
    " of translation (corresponding to the length of the translation unit"
    " vector);Enclose the result of each frame in <frame> tags, with no extra"
    " characters, spaces, or line breaks outside the tags."
)

UNDERSTANDING_PROMPT = "What are the main objects in this scene and their relationships?"
DEPTH_PROMPT = (
    "Estimate relative depth for each pixel in the image, with closer "
    "objects appearing brighter and distant objects appearing darker. Output "
    "is a grayscale image with pixel values ranging from 0-255."
)
NORMAL_PROMPT = (
    "Generate an RGB normal map where R, G, B channels represent X, Y, "
    "Z surface directions. The output should show continuous color variations "
    "with no discrete regions, unlike segmentation results."
)
SEGMENTATION_PROMPT = (
    "Could you return the binary segmentation masks for the specified categories: <p>person furthest to the right</p>?"
)
DETECTION_PROMPT = (
    "Please detect all instances of <p>bird</p>, <p>boat</p>, "
    "<p>person</p>, <p>cell phone</p>, <p>backpack</p>, <p>handbag</p> in the "
    "image. Output the results as a structured text list with each detection "
    "including category and bounding box coordinates in <bbox> format."
)
OCR_PROMPT = (
    "Perform word-level text detection and recognition on the entire image. "
    "Output a structured text list containing every detected word, its bounding "
    "box coordinates with <bbox> format, and the recognized text content."
)
CAPTION_GENERATE_PROMPT = (
    "Please briefly describe the contents of the image. Please respond "
    "with interleaved segmentation masks for the corresponding parts of the "
    "answer."
)
EDIT_PROMPT = "Turn this image into a vibrant cartoon-style illustration."

# recon3d output geometry (upstream ``recon3d_vae_transform`` =
# ``ImageTransform(512, 256, 16)``: long edge 512, short edge 256).
RECON3D_HEIGHT = 256
RECON3D_WIDTH = 512

# Output-name prefixes per modality (deterministic filenames).
_MODALITY_PREFIX = {
    "text2text": "text2text",
    "img2text": "img2text",
    "dense_detection": "dense_detection",
    "dense_OCR": "dense_ocr",
    "text2img": "text2img",
    "img2img": "img2img",
    "img2dense": "img2dense",
    "multi-img2text": "multi_img2text",
    "recon3d": "recon3d",
    "mixed": "mixed",
    "think-text2text": "think_text2text",
    "think-text2img": "think_text2img",
    "think-img2img": "think_img2img",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SenseNova-Vision-7B-MoT offline inference (full modality matrix).")
    p.add_argument(
        "--model",
        default="RzZ/SenseNova-Vision-7B-MoT",
        help="HF repo or local path.",
    )
    p.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Input text prompts. Omitted prompts use the official SenseNovaVision defaults per mode.",
    )
    p.add_argument(
        "--modality",
        default="text2img",
        choices=sorted(TASKS),
        help="SenseNova-Vision task modality.",
    )
    p.add_argument(
        "--image-path",
        nargs="+",
        default=None,
        help="Input image(s) for image-input modalities (repeatable / multiple values for multi-view).",
    )
    p.add_argument(
        "--dense-task",
        choices=["depth", "normal", "segmentation"],
        default="depth",
        help="Dense prediction task for --modality img2dense.",
    )
    p.add_argument(
        "--output-type",
        choices=["pil", "raw_tensor"],
        default="pil",
        help="Image output format: 'pil' (8-bit PNG, default) or 'raw_tensor' "
        "(raw float32 HxWx3 VAE tensors saved as .npy). Reconstruction always uses raw tensors.",
    )
    p.add_argument("--height", type=int, default=None, help="Image height (image-output modes).")
    p.add_argument("--width", type=int, default=None, help="Image width (image-output modes).")
    p.add_argument("--output", type=str, default=".", help="Output directory.")
    p.add_argument("--steps", type=int, default=50, help="Denoising steps (SenseNovaVision default 50).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument(
        "--deploy-config",
        default="vllm_omni/deploy/sensenova_vision.yaml",
        help="Path to the SenseNovaVision deploy YAML (default: %(default)s).",
    )
    p.add_argument(
        "--num-views",
        type=int,
        default=None,
        help="Number of reconstruction views to decode (defaults to the number of input images).",
    )
    p.add_argument(
        "--cfg-text-scale",
        type=float,
        default=None,
        help="Text CFG scale override (default from the per-mode BASE_PARAMS).",
    )
    p.add_argument(
        "--cfg-img-scale",
        type=float,
        default=None,
        help="Image CFG scale override (default from the per-mode BASE_PARAMS).",
    )
    p.add_argument(
        "--timestep-shift",
        type=float,
        default=None,
        help="Flow-match timestep shift override (default from the per-mode BASE_PARAMS).",
    )
    p.add_argument(
        "--max-text-tokens",
        "--max-think-tokens",
        dest="max_think_tokens",
        type=int,
        default=None,
        help="Text token limit for understanding, caption and thinking requests.",
    )
    p.add_argument(
        "--extra-args",
        type=str,
        default=None,
        help='Optional JSON object of extra pipeline args, e.g. \'{"cfg_renorm_type": "global"}\'.',
    )
    return p.parse_args()


def _load_images(image_paths):
    from PIL import Image

    if not image_paths:
        return []
    images = []
    for path in image_paths:
        if not os.path.exists(path):
            raise ValueError(f"Image path does not exist: {path}")
        images.append(Image.open(path).convert("RGB"))
    return images


def _extract_text(req_output) -> str:
    """Extract generated text from an OmniRequestOutput (lance end2end.py style).

    Diffusion-side outputs (mixed/dense_perception) surface text under
    ``multimodal_output["text"]`` / ``metadata.text.text_output``; pure-AR
    text modalities (img2text, text2text, dense_detection, dense_OCR,
    multi-img2text) run entirely on the AR stage and carry the decoded text
    on the vLLM completion output at ``outputs[0].text``.
    """
    multimodal_output = getattr(req_output, "multimodal_output", {}) or {}
    metadata = multimodal_output.get("metadata", {}) if isinstance(multimodal_output, dict) else {}
    text_metadata = metadata.get("text", {}) if isinstance(metadata, dict) else {}
    text = (multimodal_output.get("text") if isinstance(multimodal_output, dict) else None) or (
        text_metadata.get("text_output") if isinstance(text_metadata, dict) else None
    )
    if not text:
        # AR-only text stages surface the decoded generation on the completion
        # output rather than any multimodal payload.
        outputs = getattr(req_output, "outputs", None) or []
        if outputs:
            first = outputs[0]
            text = getattr(first, "text", None) or getattr(first, "cumulative_text", None)
    return text or getattr(req_output, "output", None) or getattr(req_output, "text", None)


def _write_text(output_dir, prefix, index, text) -> str:
    path = os.path.join(output_dir, f"{prefix}_{index}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text if text is not None else "")
    return path


def _write_image(output_dir, prefix, index, image) -> str:
    import numpy as np

    if isinstance(image, np.ndarray):
        # Raw-tensor mode: persist the raw float32 array as-is (.npy).
        path = os.path.join(output_dir, f"{prefix}_{index}.npy")
        np.save(path, image)
        return path
    path = os.path.join(output_dir, f"{prefix}_{index}.png")
    image.save(path)
    return path


def _decode_and_write_dense(output_dir, prefix, index, image, dense_task):
    """Decode a dense prediction image with the SenseNovaVision decoders and save it.

    Both 8-bit PIL images and raw float32 ``output_type=raw_tensor`` arrays
    are accepted; the decoders are range-aware and handle either.
    """
    import numpy as np

    from vllm_omni.model_executor.models.sensenova_vision.decoders import (
        decode_depth,
        decode_normal,
        decode_segmentation,
    )

    if dense_task == "depth":
        arr = decode_depth(image)
        path = os.path.join(output_dir, f"{prefix}_{index}_depth.npy")
        np.save(path, arr)
    elif dense_task == "normal":
        arr = decode_normal(image)
        path = os.path.join(output_dir, f"{prefix}_{index}_normal.npy")
        np.save(path, arr)
    else:
        arr = decode_segmentation(image)
        path = os.path.join(output_dir, f"{prefix}_{index}_segmentation.npy")
        np.save(path, arr)
    raw_path = _write_image(output_dir, prefix, index, image)
    print(f"  → decoded {dense_task} map to {path} (raw prediction: {raw_path})")
    return path


def _decode_and_write_recon3d(output_dir, prefix, index, images):
    """Decode each per-view point map and optionally save the intermediate text.

    Each view may be an 8-bit PIL image or a raw float32 HxWx3 array
    (``output_type=raw_tensor``); ``decode_point_map`` is range-aware and
    passes raw arrays through unchanged.
    """
    import numpy as np

    from vllm_omni.model_executor.models.sensenova_vision.decoders import decode_point_map

    paths = []
    for j, image in enumerate(images):
        arr = decode_point_map(image)
        path = os.path.join(output_dir, f"{prefix}_{index}_view{j}.npy")
        np.save(path, arr)
        paths.append(path)
    return paths


def main():
    args = parse_args()
    task = TASKS[args.modality]

    os.makedirs(args.output, exist_ok=True)
    os.environ.setdefault("DIFFUSION_ATTENTION_BACKEND", "FLASH_ATTN")

    # Official default prompts per mode.
    default_prompts = {
        "text2text": ["What is the capital of France?"],
        "img2text": [UNDERSTANDING_PROMPT],
        "dense_detection": [DETECTION_PROMPT],
        "dense_OCR": [OCR_PROMPT],
        "text2img": ["A cute corgi astronaut on the moon, cinematic"],
        "img2img": [EDIT_PROMPT],
        "img2dense": {
            "depth": [DEPTH_PROMPT],
            "normal": [NORMAL_PROMPT],
            "segmentation": [SEGMENTATION_PROMPT],
        },
        "multi-img2text": [CAMERA_POSE_PROMPT],
        "recon3d": [RECON3D_PROMPT],
        "mixed": [CAPTION_GENERATE_PROMPT],
        "think-text2text": [UNDERSTANDING_PROMPT],
        "think-text2img": ["A cute corgi astronaut on the moon, cinematic"],
        "think-img2img": [EDIT_PROMPT],
    }
    if args.modality == "img2dense":
        prompts = args.prompts or default_prompts["img2dense"][args.dense_task]
    else:
        prompts = args.prompts or default_prompts[args.modality]

    images = _load_images(args.image_path)
    formatted = [build_prompt(args.modality, prompt, images) for prompt in prompts]
    omni = Omni(model=args.model, deploy_config=args.deploy_config)
    params_list = deepcopy(omni.default_sampling_params_list)
    diffusion_params = params_list[-1]
    diffusion_params.num_inference_steps = args.steps  # type: ignore
    if args.seed is not None:
        diffusion_params.seed = args.seed  # type: ignore
    if args.output_type == "raw_tensor" or args.modality == "recon3d":
        diffusion_params.output_type = "raw_tensor"  # type: ignore

    extra = getattr(diffusion_params, "extra_args", {}) or {}

    # Output resolution: recon3d defaults to the recon3d_vae_transform target
    # (ImageTransform(512, 256, 16)); other modes use the checkpoint max.
    default_hw = (RECON3D_HEIGHT, RECON3D_WIDTH) if args.modality == "recon3d" else (None, None)
    if args.height is not None or default_hw[0] is not None:
        diffusion_params.height = args.height if args.height is not None else default_hw[0]  # type: ignore
    if args.width is not None or default_hw[1] is not None:
        diffusion_params.width = args.width if args.width is not None else default_hw[1]  # type: ignore

    if args.modality == "recon3d":
        if args.num_views is not None:
            extra["num_views"] = args.num_views
            if len(images) > args.num_views:
                raise ValueError(
                    f"recon3d got {len(images)} input views but --num-views {args.num_views}; "
                    "the output view count must cover every input view"
                )
        if args.cfg_text_scale is None:
            # Benchmark default (inference/benchmark/batch_recon3d.py:87-93):
            # overrides BASE_PARAMS' cfg_text_scale 1.0 with 4.0.
            extra["cfg_text_scale"] = 4.0

    if args.cfg_text_scale is not None:
        extra["cfg_text_scale"] = args.cfg_text_scale
    if args.cfg_img_scale is not None:
        extra["cfg_img_scale"] = args.cfg_img_scale
    if args.timestep_shift is not None:
        extra["timestep_shift"] = args.timestep_shift
    if args.max_think_tokens is not None:
        extra["max_think_tokens"] = args.max_think_tokens
    if args.extra_args:
        try:
            extra.update(json.loads(args.extra_args))
        except json.JSONDecodeError as e:
            raise ValueError(f"--extra-args must be valid JSON: {e}") from e
    diffusion_params.extra_args = extra  # type: ignore

    if len(params_list) >= 2:
        # One token finishes at prefill; vLLM does not accept a zero budget.
        if not task.defaults.decodes_text:
            params_list[0].max_tokens = 1
        elif extra.get("max_think_tokens") is not None:
            params_list[0].max_tokens = extra["max_think_tokens"]
        elif task.mode == "dense_OCR":
            # Full-page word boxes can exceed the usual stage-0 budget.
            params_list[0].max_tokens = task.defaults.max_think_token_n

    outputs = list(omni.generate(prompts=formatted, sampling_params_list=params_list))
    prefix = _MODALITY_PREFIX[args.modality]

    if task.defaults.understanding_output:
        for i, req_output in enumerate(outputs):
            text = _extract_text(req_output)
            path = _write_text(args.output, prefix, i, text)
            print(f"[Output {i}] Saved text to {path}")
            if args.modality == "dense_detection":
                from vllm_omni.model_executor.models.sensenova_vision.decoders import parse_bbox

                parsed = parse_bbox(text or "")
                print(f"  → parsed detections: {json.dumps(parsed, indent=2)}")
            elif args.modality == "dense_OCR":
                from vllm_omni.model_executor.models.sensenova_vision.decoders import parse_points

                parsed = parse_points(text or "")
                print(f"  → parsed OCR boxes: {json.dumps(parsed, indent=2)}")
            elif args.modality == "multi-img2text":
                from vllm_omni.model_executor.models.sensenova_vision.decoders import parse_camera_pose

                parsed = parse_camera_pose(text or "")
                print(f"  → parsed camera pose: {json.dumps(parsed, indent=2) if parsed else 'unparsable'}")
        return

    if args.modality == "img2dense":
        for i, req_output in enumerate(outputs):
            images_out = getattr(req_output, "images", None) or []
            for j, img in enumerate(images_out):
                _decode_and_write_dense(args.output, prefix, i, img, args.dense_task)
        return

    if args.modality == "recon3d":
        for i, req_output in enumerate(outputs):
            images_out = getattr(req_output, "images", None) or []
            paths = _decode_and_write_recon3d(args.output, prefix, i, images_out)
            text = _extract_text(req_output)
            if text:
                text_path = _write_text(args.output, prefix, i, text)
                print(f"  → saved optional recon3d text to {text_path}")
            for p in paths:
                print(f"  → saved per-view point map to {p}")
        return

    if args.modality == "mixed":
        for i, req_output in enumerate(outputs):
            images_out = getattr(req_output, "images", None) or []
            text = _extract_text(req_output)
            if text:
                text_path = _write_text(args.output, prefix, i, text)
                print(f"[Output {i}] Saved intermediate text to {text_path}")
            for j, img in enumerate(images_out):
                path = _write_image(args.output, prefix, i, img)
                print(f"[Output {i}] Saved image to {path}")
        return

    # Plain image outputs (text2img / img2img).
    for i, req_output in enumerate(outputs):
        images_out = getattr(req_output, "images", None) or []
        for j, img in enumerate(images_out):
            path = _write_image(args.output, prefix, i, img)
            print(f"[Output {i}] Saved image to {path}")


if __name__ == "__main__":
    main()
