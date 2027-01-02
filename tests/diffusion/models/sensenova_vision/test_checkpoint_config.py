# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig, resolve_model_class_name
from vllm_omni.model_executor.models.sensenova_vision.configuration_sensenova_vision import (
    prepare_sensenova_vision_config,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_metadata_only_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"model_name": "SenseNova-Vision-7B-MoT"}')
    assert resolve_model_class_name(str(tmp_path)) == "SenseNovaVisionPipeline"
    config = OmniDiffusionConfig(model=str(tmp_path))
    config.enrich_config()
    assert config.model_class_name == "SenseNovaVisionPipeline"


def test_explicit_metadata_fallback_is_sensenova_only(tmp_path):
    (tmp_path / "config.json").write_text('{"description": "metadata only"}')
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="SenseNovaVisionPipeline")
    config.enrich_config()
    assert config.model_class_name == "SenseNovaVisionPipeline"

    other = OmniDiffusionConfig(model=str(tmp_path), model_class_name="BagelPipeline")
    with pytest.raises(FileNotFoundError, match="pipeline index"):
        other.enrich_config()


def test_prepare_ar_config_uses_selected_snapshot(tmp_path, mocker):
    from transformers import PretrainedConfig

    from vllm_omni.engine.arg_utils import OmniEngineArgs

    args = object.__new__(OmniEngineArgs)
    args.model = "org/model"
    args.model_arch = "OmniSenseNovaVisionForConditionalGeneration"
    args.revision = "v2"
    root = mocker.patch.object(PretrainedConfig, "get_config_dict", return_value=({}, {}))
    mocker.patch("vllm_omni.engine.arg_utils.tempfile.mkdtemp", return_value=str(tmp_path))
    load = mocker.patch(
        "vllm_omni.model_executor.models.sensenova_vision.configuration_sensenova_vision.get_hf_file_to_dict",
        side_effect=[{"hidden_size": 64}, {"patch_size": 14}],
    )
    register = mocker.patch(
        "vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision.register_vllm_sensenova_vision_tokenizer"
    )
    args._patch_empty_hf_config("bagel")
    prepare_sensenova_vision_config(args.model, args._temp_config_dir, args.revision)

    root.assert_called_once_with("org/model", revision="v2")
    assert load.call_args_list == [
        mocker.call("llm_config.json", "org/model", revision="v2"),
        mocker.call("vit_config.json", "org/model", revision="v2"),
    ]
    assert json.loads((tmp_path / "config.json").read_text()) == {
        "model_type": "bagel",
        "architectures": [args.model_arch],
        "llm_config": {"hidden_size": 64},
        "vit_config": {"patch_size": 14},
    }
    register.assert_called_once_with()


@pytest.mark.parametrize("has_preprocessor", [False, True])
def test_read_only_ar_checkpoint(tmp_path, has_preprocessor):
    from vllm_omni.model_executor.models.sensenova_vision.sensenova_vision import OmniSenseNovaVisionProcessor

    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "vocab.json").write_text('{"a": 0}')
    (root / "merges.txt").write_text("#version: 0.2\n")
    (root / "tokenizer_config.json").write_text(
        '{"added_tokens_decoder": {"42": {"content": "<|fim_middle|>", "special": true}}}'
    )
    (root / "config.json").write_text('{"model_name": "SenseNova-Vision-7B-MoT"}')
    (root / "llm_config.json").write_text('{"hidden_size": 64}')
    (root / "vit_config.json").write_text('{"patch_size": 14}')
    if has_preprocessor:
        (root / "preprocessor_config.json").write_text('{"size": {"height": 224, "width": 224}}')
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    patched = tmp_path / "patched"
    patched.mkdir()
    (patched / "config.json").write_text('{"model_type": "bagel"}')

    root.chmod(0o555)
    try:
        prepare_sensenova_vision_config(str(root), str(patched), revision=None)
        processor = OmniSenseNovaVisionProcessor.from_pretrained(str(root), local_files_only=True)
    finally:
        root.chmod(0o755)

    assert processor.tokenizer.convert_tokens_to_ids("<|fim_middle|>") == 42
    pixels = processor(images=[Image.new("RGB", (48, 32))])["pixel_values"][0]
    assert tuple(pixels.shape) == (3, 518, 770)
    side = 224 if has_preprocessor else 980
    assert processor.image_processor.size == {"height": side, "width": side}
    assert json.loads((patched / "config.json").read_text())["vit_config"] == {"patch_size": 14}
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before
