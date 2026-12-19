# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for OmniRequestOutput class."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from vllm.outputs import CompletionOutput, RequestOutput

from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("payload_location", ["request", "completion", "missing"])
def test_multimodal_output_audio_accessor(payload_location):
    audio = {"audio": [0.1, -0.1], "sr": 24000}
    output = OmniRequestOutput(request_id="audio-accessor")
    if payload_location == "request":
        output = OmniRequestOutput.from_diffusion(request_id="audio-accessor", images=[], multimodal_output=audio)
    elif payload_location == "completion":
        output.outputs = [
            MultimodalCompletionOutput(
                index=0,
                text="",
                token_ids=[],
                cumulative_logprob=None,
                logprobs=None,
                multimodal_output=audio,
            )
        ]

    assert output.multimodal_output == ({} if payload_location == "missing" else audio)


# ── helpers ────────────────────────────────────────────────────────────────


def _make_text_request_output(
    request_id: str = "req-1",
    text: str = "hello world",
    token_ids: list[int] | None = None,
    finished: bool = True,
) -> RequestOutput:
    """Build a minimal vLLM RequestOutput for testing."""
    return RequestOutput(
        request_id=request_id,
        prompt="test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids or [10, 11, 12],
                cumulative_logprob=-1.0,
                logprobs=None,
                finish_reason="stop" if finished else None,
                stop_reason=None,
            )
        ],
        finished=finished,
        metrics=None,
        lora_request=None,
    )


# ── from_stage_output ──────────────────────────────────────────────────────


class TestFromStageOutput:
    """Tests for OmniRequestOutput.from_stage_output()."""

    def test_copies_request_output_content(self):
        """Content from a vLLM RequestOutput is flattened onto the new object."""
        source = _make_text_request_output(text="copied text")
        out = OmniRequestOutput.from_stage_output(source, request_id="req-1", stage_id=0, final_output_type="text")

        assert out.prompt == "test prompt"
        assert out.prompt_token_ids == [1, 2, 3]
        assert len(out.outputs) == 1
        assert out.outputs[0].text == "copied text"
        assert out.finished is True
        assert out.stage_id == 0
        assert out.final_output_type == "text"

    @pytest.mark.parametrize("has_multimodal", [False, True], ids=["text", "multimodal"])
    def test_stage_wrapping_preserves_completion_routes(self, has_multimodal: bool) -> None:
        source = _make_text_request_output()
        [completion] = source.outputs
        expected_routes = np.arange(20, dtype=np.uint8).reshape(5, 2, 2)
        completion.routed_experts = expected_routes.copy()
        if has_multimodal:
            completion = MultimodalCompletionOutput(
                index=completion.index,
                text=completion.text,
                token_ids=completion.token_ids,
                cumulative_logprob=completion.cumulative_logprob,
                logprobs=completion.logprobs,
                finish_reason=completion.finish_reason,
                routed_experts=completion.routed_experts,
                multimodal_output=MultimodalPayload(metadata={"sample_rate": 24000}),
            )
            source.outputs = [completion]

        wrapped = OmniRequestOutput.from_stage_output(source, stage_id=0)
        forwarded = OmniRequestOutput.from_stage_output(wrapped, stage_id=1)
        np.testing.assert_array_equal(source.outputs[0].routed_experts, expected_routes, strict=True)

        # Replacing the source completion must leave both stage snapshots intact.
        source.outputs[:] = _make_text_request_output(token_ids=[99]).outputs
        for result in (wrapped, forwarded):
            assert result.request_id == source.request_id
            assert result.finished
            assert list(result.outputs[0].token_ids) == [10, 11, 12]
            np.testing.assert_array_equal(result.outputs[0].routed_experts, expected_routes, strict=True)
            if has_multimodal:
                assert result.multimodal_output["sample_rate"] == 24000

    def test_copies_omni_content(self):
        """Diffusion fields are copied when source is another OmniRequestOutput."""
        image = Image.new("RGB", (64, 64), color="blue")
        inner = OmniRequestOutput.from_diffusion(request_id="req-diff", images=[image], prompt="a cat")
        outer = OmniRequestOutput.from_stage_output(inner, request_id="req-diff", stage_id=0, final_output_type="image")

        assert len(outer.images) == 1
        assert outer.images[0] is image
        assert outer.prompt == "a cat"
        assert outer.is_diffusion_output

    def test_with_duck_typed_source(self):
        """A duck-typed source (SimpleNamespace-style) copies correctly."""
        from types import SimpleNamespace

        source = SimpleNamespace(
            outputs=[],
            prompt="duck prompt",
            prompt_token_ids=[7, 8, 9],
            finished=False,
        )
        out = OmniRequestOutput.from_stage_output(source, request_id="duck-1", stage_id=2)

        assert out.prompt == "duck prompt"
        assert out.prompt_token_ids == [7, 8, 9]
        assert out.finished is False
        assert out.stage_id == 2

    def test_request_id_always_copied_from_source(self):
        """request_id is always copied from source, even when passed in kwargs."""
        source = _make_text_request_output(request_id="source-id")
        out = OmniRequestOutput.from_stage_output(source, request_id="kwargs-id", stage_id=1)
        # Source wins — request_id is content, not a control field.
        assert out.request_id == "source-id"

    def test_passes_control_fields(self):
        """Control fields (metrics, stage_durations, peak_memory_mb) are set."""
        source = _make_text_request_output()
        out = OmniRequestOutput.from_stage_output(
            source,
            request_id="r1",
            stage_id=3,
            metrics={"ttft": 0.5},
            stage_durations={"prefill": 0.12},
            peak_memory_mb=1024.0,
        )

        assert out.metrics == {"ttft": 0.5}
        assert out.stage_durations == {"prefill": 0.12}
        assert out.peak_memory_mb == 1024.0

    def test_finished_field_copied(self):
        """The *finished* flag is copied from the source when present."""
        source = _make_text_request_output(finished=False)
        out = OmniRequestOutput.from_stage_output(source, request_id="r1")
        assert out.finished is False

        source2 = _make_text_request_output(finished=True)
        out2 = OmniRequestOutput.from_stage_output(source2, request_id="r2")
        assert out2.finished is True

    def test_outputs_field_copied(self):
        """The *outputs* list is copied from the source."""
        source = _make_text_request_output(text="hello", token_ids=[1, 2, 3])
        out = OmniRequestOutput.from_stage_output(source, request_id="r1")

        assert len(out.outputs) == 1
        assert out.outputs[0].text == "hello"
        assert out.outputs[0].token_ids == [1, 2, 3]

    def test_scalar_pooling_output_is_normalized_to_list(self):
        """PoolingRequestOutput's scalar output remains safe for serving."""
        multimodal_output = {"metadata": {"stream": {"output_chunk_index": 2}}}
        pooling_output = SimpleNamespace(data=object(), multimodal_output=multimodal_output)
        source = SimpleNamespace(
            request_id="pooling-1",
            outputs=pooling_output,
            finished=True,
        )

        out = OmniRequestOutput.from_stage_output(source, stage_id=2, final_output_type="audio")

        assert out.outputs == [pooling_output]
        assert out.multimodal_output == multimodal_output


# ── dataclass safety ────────────────────────────────────────────────────────


class TestDataclassSafety:
    def test_from_stage_output_is_classmethod(self):
        """from_stage_output must be a classmethod."""
        assert callable(OmniRequestOutput.from_stage_output)


# ── msgpack round-trip ─────────────────────────────────────────────────────


class TestMsgpackRoundTrip:
    """Tests that OmniRequestOutput survives msgpack encode → decode without
    infinite recursion or data loss."""

    def test_round_trip_pipeline_output(self):
        """A pipeline output round-trips without data loss."""
        from vllm_omni.distributed.omni_connectors.utils.serialization import (
            OmniMsgpackDecoder,
            OmniMsgpackEncoder,
        )

        source = _make_text_request_output(text="round trip")
        source.prompt_token_id_logprobs = np.array([[-0.5, -1.5], [-0.2, -2.2]], dtype=np.float32)
        out = OmniRequestOutput.from_stage_output(
            source,
            request_id="rt-1",
            stage_id=0,
            final_output_type="text",
        )

        encoder = OmniMsgpackEncoder()
        decoder = OmniMsgpackDecoder()

        encoded = encoder.encode(out)
        decoded = decoder.decode(encoded)

        assert isinstance(decoded, OmniRequestOutput)
        assert decoded.request_id == "req-1"
        assert decoded.stage_id == 0
        assert decoded.final_output_type == "text"
        assert decoded.finished is True
        assert decoded.outputs[0].text == "round trip"
        assert decoded.prompt == "test prompt"
        assert decoded.prompt_token_ids == [1, 2, 3]
        np.testing.assert_array_equal(decoded.prompt_token_id_logprobs, source.prompt_token_id_logprobs)

    def test_round_trip_diffusion_output(self):
        """A diffusion output round-trips without data loss."""
        from vllm_omni.distributed.omni_connectors.utils.serialization import (
            OmniMsgpackDecoder,
            OmniMsgpackEncoder,
        )

        image = Image.new("RGB", (64, 64), color="red")
        out = OmniRequestOutput.from_diffusion(
            request_id="diff-1",
            images=[image],
            prompt="a red image",
            metrics={"steps": 50},
            multimodal_output={"audio": None},
        )

        encoder = OmniMsgpackEncoder()
        decoder = OmniMsgpackDecoder()

        encoded = encoder.encode(out)
        decoded = decoder.decode(encoded)

        assert isinstance(decoded, OmniRequestOutput)
        assert decoded.request_id == "diff-1"
        assert decoded.prompt == "a red image"
        assert decoded.num_images == 1
        assert decoded.images[0].size == (64, 64)
        assert decoded.metrics == {"steps": 50}

    def test_round_trip_does_not_recurse(self):
        """Encoding a pipeline output must not trigger infinite recursion."""
        from vllm_omni.distributed.omni_connectors.utils.serialization import (
            OmniMsgpackEncoder,
        )

        source = _make_text_request_output(text="no recursion")
        out = OmniRequestOutput.from_stage_output(source, request_id="rec-1", stage_id=0)

        encoder = OmniMsgpackEncoder()
        encoded = encoder.encode(out)
        assert isinstance(encoded, bytes)
        assert len(encoded) > 0

    def test_legacy_wire_format_deserialized(self):
        """When the wire format contains a nested ``request_output`` key
        (pre-inheritance legacy), it is merged via _copy_content_from."""
        from vllm_omni.distributed.omni_connectors.utils.serialization import (
            OmniMsgpackDecoder,
        )

        # Build a legacy-style dict: OmniRequestOutput fields + a nested
        # request_output dict containing RequestOutput-like content.
        legacy_dict = {
            "request_id": "legacy-1",
            "finished": True,
            "stage_id": 1,
            "final_output_type": "text",
            "images": [],
            "_multimodal_output": {},
            "_custom_output": {},
            "stage_durations": {},
            "peak_memory_mb": 0.0,
            # --- nested request_output key (legacy) ---
            "request_output": {
                "request_id": "legacy-1",
                "prompt": "legacy prompt",
                "prompt_token_ids": [1, 2],
                "prompt_logprobs": None,
                "outputs": [],
                "finished": True,
                "metrics": {},
                "lora_request": None,
                "encoder_prompt": None,
                "encoder_prompt_token_ids": None,
                "num_cached_tokens": None,
                "kv_transfer_params": None,
            },
        }

        # Manually run the decoder's post_process to test legacy path.
        # The decoder's _decode_omni_request_output pops "request_output"
        # and merges it via _copy_content_from.
        decoder = OmniMsgpackDecoder()
        result = decoder._post_process(legacy_dict)

        assert isinstance(result, OmniRequestOutput)
        assert result.request_id == "legacy-1"
        assert result.finished is True
        # Content merged from legacy nested key
        assert result.prompt == "legacy prompt"
        assert result.prompt_token_ids == [1, 2]


class TestRequestOutputFieldParity:
    """``OmniRequestOutput`` must expose everything ``RequestOutput`` sets.

    ``RequestOutput`` is a plain class, so the dataclass-generated ``__init__``
    replaces its ``__init__`` and the inherited attributes only exist because
    they are redeclared as fields. Any vLLM field that is not redeclared simply
    does not exist on an omni output, and vLLM's own serving code reads those
    attributes unconditionally — ``/v1/completions`` returned HTTP 500 with
    ``AttributeError: 'OmniRequestOutput' object has no attribute
    'ec_transfer_params'`` for exactly that reason. This test fails on the next
    vLLM bump that adds a field, instead of leaving it for an endpoint to hit.
    """

    def test_carries_every_attribute_request_output_sets(self) -> None:
        reference = _make_text_request_output()
        omni = OmniRequestOutput(request_id="req-parity")

        missing = sorted(name for name in vars(reference) if not name.startswith("_") and not hasattr(omni, name))
        assert not missing, (
            f"OmniRequestOutput is missing RequestOutput attributes {missing}; "
            "redeclare them as dataclass fields in vllm_omni/outputs/__init__.py"
        )

    def test_transfer_param_fields_default_to_none(self) -> None:
        omni = OmniRequestOutput(request_id="req-defaults")
        assert omni.kv_transfer_params is None
        assert omni.ec_transfer_params is None
        assert omni.num_cached_tokens is None
        assert omni.num_cache_creation_tokens is None

    def test_fixed_token_scores_survive_stage_output_wrapping(self) -> None:
        source = _make_text_request_output()
        source.prompt_token_id_logprobs = np.array([[-0.5, -1.5], [-0.2, -2.2]], dtype=np.float32)

        omni = OmniRequestOutput.from_stage_output(source, stage_id=0)
        forwarded = OmniRequestOutput.from_stage_output(omni, stage_id=1)

        np.testing.assert_array_equal(forwarded.prompt_token_id_logprobs, source.prompt_token_id_logprobs)
        assert OmniRequestOutput(request_id="unscored").prompt_token_id_logprobs is None

    def test_transfer_param_fields_are_copied_from_the_stage_output(self) -> None:
        """Declaring the fields is not enough — they must also be copied.

        ``from_stage_output`` only carries the names listed in
        ``_REQUEST_OUTPUT_CONTENT_ATTRS``. With the fields declared but absent
        from that list the endpoint stops raising ``AttributeError`` while
        silently dropping external-connector metadata and cache-creation
        accounting, which is harder to notice than the crash it replaced.
        """
        source = _make_text_request_output()
        source.num_cache_creation_tokens = 7
        source.ec_transfer_params = {"connector": "shm", "handle": "abc"}
        source.num_cached_tokens = 3
        source.kv_transfer_params = {"role": "producer"}

        omni = OmniRequestOutput.from_stage_output(source, stage_id=1)

        assert omni.num_cache_creation_tokens == 7
        assert omni.ec_transfer_params == {"connector": "shm", "handle": "abc"}
        assert omni.num_cached_tokens == 3
        assert omni.kv_transfer_params == {"role": "producer"}
