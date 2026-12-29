# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from typing import Any

import msgspec
import numpy as np
import torch
from msgspec import msgpack
from PIL import Image
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput

# Type markers for custom serialization
_TENSOR_MARKER = "__tensor__"
_NDARRAY_MARKER = "__ndarray__"
_PIL_IMAGE_MARKER = "__pil_image__"

# Keys that identify a RequestOutput dict (for reconstruction)
_REQUEST_OUTPUT_KEYS = frozenset({"request_id", "prompt", "prompt_token_ids", "outputs", "finished"})

# Keys that identify a CompletionOutput dict (for reconstruction)
_COMPLETION_OUTPUT_KEYS = frozenset({"index", "text", "token_ids", "finish_reason"})

# Init fields of the upstream CompletionOutput dataclass (manual decode).
_COMPLETION_OUTPUT_FIELDS = frozenset(f.name for f in fields(CompletionOutput) if f.init)

# Keys that identify an OmniRequestOutput dict (for reconstruction)
# OmniRequestOutput has 'final_output_type' which is unique, or can be identified by
# having 'finished' and ('images' or 'final_output_type')
_OMNI_REQUEST_OUTPUT_KEYS = frozenset({"finished", "final_output_type"})


class OmniMsgpackEncoder:
    """
    This implementation is adapted from vLLM’s MsgpackEncoder.
    However, zero-copy support has not been implemented yet.
    Handles torch.Tensor, numpy.ndarray, PIL.Image, RequestOutput and
    CompletionOutput by converting them to serializable dict representations.
    TODO: Enable zero-copy support.
    """

    def __init__(self):
        self.encoder = msgpack.Encoder(enc_hook=self._enc_hook)

    def encode(self, obj: Any) -> bytes:
        """Encode an object to bytes."""
        return self.encoder.encode(obj)

    def encode_into(self, obj: Any, buffer: bytearray) -> int:
        """Encode into a caller-owned bytearray and return the written length."""
        self.encoder.encode_into(obj, buffer)
        return len(buffer)

    def _enc_hook(self, obj: Any) -> Any:
        """Custom encoding hook for non-standard types."""
        # torch.Tensor
        if isinstance(obj, torch.Tensor):
            return self._encode_tensor(obj)

        # numpy.ndarray (exclude object/void dtypes)
        if isinstance(obj, np.ndarray) and obj.dtype.kind not in ("O", "V"):
            return self._encode_ndarray(obj)

        # PIL.Image
        if isinstance(obj, Image.Image):
            return self._encode_pil_image(obj)

        # RequestOutput (not a dataclass, needs special handling).
        # Note: OmniRequestOutput subclasses RequestOutput but is a dataclass,
        # so msgspec encodes it natively (field map) and it never reaches
        # this hook.
        if isinstance(obj, RequestOutput):
            return self._encode_request_output(obj)

        # CompletionOutput (dataclass)
        if isinstance(obj, CompletionOutput):
            return self._encode_completion_output(obj)

        # Other dataclasses
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)

        # slice
        if isinstance(obj, slice):
            return (obj.start, obj.stop, obj.step)

        raise TypeError(
            f"Object of type {type(obj).__name__} is not serializable. "
            "Supported types: torch.Tensor, np.ndarray, PIL.Image, dataclass, "
            "RequestOutput, and standard Python types (dict, list, str, int, float, bool, None, bytes)."
        )

    _DTYPE_STR_CACHE: dict[torch.dtype, str] = {}
    _DIRECT_NUMPY_DTYPES = frozenset(
        (
            torch.int64,
            torch.int32,
            torch.uint8,
            torch.float32,
            torch.float16,
            torch.int16,
            torch.int8,
            torch.bool,
        )
    )

    def _encode_tensor(self, tensor: torch.Tensor) -> dict[str, Any]:
        """Encode torch.Tensor to dict."""
        dtype = tensor.dtype
        if tensor.ndim == 0 and dtype is torch.bool and tensor.device.type == "cpu" and not tensor.requires_grad:
            return {
                _TENSOR_MARKER: True,
                "dtype": "bool",
                "shape": [],
                "data": b"\x01" if tensor.item() else b"\x00",
            }
        dtype_str = self._DTYPE_STR_CACHE.get(dtype)
        if dtype_str is None:
            dtype_str = str(dtype).removeprefix("torch.")
            self._DTYPE_STR_CACHE[dtype] = dtype_str
        if tensor.numel() == 0:
            return {
                _TENSOR_MARKER: True,
                "dtype": dtype_str,
                "shape": list(tensor.shape),
                "data": b"",
            }
        if (
            not tensor.requires_grad
            and tensor.device.type == "cpu"
            and tensor.ndim == 1
            and tensor.is_contiguous()
            and dtype in self._DIRECT_NUMPY_DTYPES
        ):
            mv = memoryview(tensor.numpy())
            return {
                _TENSOR_MARKER: True,
                "dtype": dtype_str,
                "shape": [tensor.shape[0]],
                "data": mv if dtype is torch.uint8 else mv.cast("B"),
            }
        # Flatten: a contiguous tensor can still have a non-unit last stride
        # beside a size-1 dimension, which view(uint8) rejects. This also
        # covers 0-d tensors; decode restores the shape.
        t = tensor.detach() if tensor.requires_grad else tensor
        if t.device.type != "cpu":
            t = t.cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        if t.ndim != 1:
            t = t.reshape(-1)
        return {
            _TENSOR_MARKER: True,
            "dtype": dtype_str,
            "shape": list(tensor.shape),
            "data": memoryview(t.view(torch.uint8).numpy()),
        }

    def _encode_ndarray(self, arr: np.ndarray) -> dict[str, Any]:
        """Encode numpy.ndarray to dict."""
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        if not arr.size:
            raw: bytes | memoryview = b""
        else:
            try:
                raw = memoryview(arr).cast("B")
            except (TypeError, ValueError):
                raw = arr.tobytes()
        return {
            _NDARRAY_MARKER: True,
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "data": raw,
        }

    def _encode_pil_image(self, img: Image.Image) -> dict[str, Any]:
        """Encode PIL.Image to dict."""
        arr = np.asarray(img, dtype=np.uint8)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return {
            _PIL_IMAGE_MARKER: True,
            "mode": img.mode,
            "shape": list(arr.shape),
            "data": arr.tobytes(),
        }

    def _encode_request_output(self, obj: RequestOutput) -> dict[str, Any]:
        """Encode RequestOutput to dict.

        RequestOutput is not a dataclass, so we manually extract its attributes.
        Also handles dynamically added 'multimodal_output' attribute.
        """
        # msgspec can serialize CompletionOutput dataclasses directly, but it
        # drops dynamic fields such as multimodal_output. Encode them manually
        # to preserve multimodal payloads across IPC.
        encoded_outputs = []
        for o in obj.outputs:
            if isinstance(o, CompletionOutput):
                encoded_outputs.append(self._encode_completion_output(o))
            else:
                encoded_outputs.append(o)

        result = {
            "request_id": obj.request_id,
            "prompt": obj.prompt,
            "prompt_token_ids": obj.prompt_token_ids,
            "prompt_logprobs": obj.prompt_logprobs,
            "outputs": encoded_outputs,
            "finished": obj.finished,
            "metrics": obj.metrics,
            "lora_request": obj.lora_request,
            "encoder_prompt": obj.encoder_prompt,
            "encoder_prompt_token_ids": obj.encoder_prompt_token_ids,
            "num_cached_tokens": obj.num_cached_tokens,
            "kv_transfer_params": obj.kv_transfer_params,
        }
        # Handle multimodal_output attribute (MultimodalPayload or dict)
        mm_output = getattr(obj, "multimodal_output", None)
        if mm_output is not None:
            if isinstance(mm_output, Mapping):
                result["multimodal_output"] = dict(mm_output)
            else:
                result["multimodal_output"] = mm_output
        return result

    def _encode_completion_output(self, obj: CompletionOutput) -> dict[str, Any]:
        """Encode CompletionOutput to dict, preserving multimodal payloads."""
        result = asdict(obj)
        mm_output = getattr(obj, "multimodal_output", None)
        if mm_output is not None:
            # Convert MultimodalPayload to plain dict for wire format
            if isinstance(mm_output, Mapping):
                result["multimodal_output"] = dict(mm_output)
            else:
                result["multimodal_output"] = mm_output
        return result


# Scalar types returned verbatim by msgpack.Decoder without post-processing.
_PASSTHROUGH_SCALAR_TYPES = frozenset((int, float, str, bytes, bool, type(None)))


class OmniMsgpackDecoder:
    """
    This implementation is adapted from vLLM’s MsgpackDecoder.
    However, zero-copy support has not been implemented yet.

    Automatically reconstructs torch.Tensor, numpy.ndarray, PIL.Image,
    RequestOutput and CompletionOutput from their dict representations.
    TODO: Enable zero-copy support.
    """

    _STR_DTYPE_CACHE: dict[str, torch.dtype] = {}
    _DIRECT_FROMBUFFER_DTYPES = frozenset(
        (
            torch.int64,
            torch.int32,
            torch.uint8,
            torch.float32,
            torch.float16,
            torch.int16,
            torch.int8,
            torch.bool,
        )
    )
    _OMNI_REQUEST_OUTPUT_FIELDS: frozenset[str] | None = None

    def __init__(self):
        self.decoder = msgpack.Decoder()

    def decode(self, data: bytes | bytearray | memoryview) -> Any:
        """Decode bytes to object."""
        result = self.decoder.decode(data)
        return self._post_process_inplace(result)

    def _post_process_inplace(self, obj: Any) -> Any:
        """Recursively restore encoded markers in place on a freshly decoded msgpack graph."""
        if type(obj) in _PASSTHROUGH_SCALAR_TYPES:
            return obj

        if type(obj) is dict:
            if _TENSOR_MARKER in obj and obj[_TENSOR_MARKER]:
                return self._decode_tensor(obj)
            if _NDARRAY_MARKER in obj and obj[_NDARRAY_MARKER]:
                return self._decode_ndarray(obj)
            if _PIL_IMAGE_MARKER in obj and obj[_PIL_IMAGE_MARKER]:
                return self._decode_pil_image(obj)

            for k, v in obj.items():
                if type(v) not in _PASSTHROUGH_SCALAR_TYPES:
                    new_v = self._post_process_inplace(v)
                    if new_v is not v:
                        obj[k] = new_v

            if "finished" in obj and self._is_omni_request_output(obj):
                return self._decode_omni_request_output(obj)
            if "outputs" in obj and _REQUEST_OUTPUT_KEYS.issubset(obj.keys()):
                return self._decode_request_output(obj)
            if "token_ids" in obj and _COMPLETION_OUTPUT_KEYS.issubset(obj.keys()):
                return self._decode_completion_output(obj)
            return obj

        if type(obj) is list:
            for i, item in enumerate(obj):
                if type(item) not in _PASSTHROUGH_SCALAR_TYPES:
                    new_item = self._post_process_inplace(item)
                    if new_item is not item:
                        obj[i] = new_item
            return obj

        return self._post_process(obj)

    def _post_process(self, obj: Any) -> Any:
        """Recursively restore tensor/ndarray/image/RequestOutput/OmniRequestOutput from their dict representations."""
        if type(obj) in _PASSTHROUGH_SCALAR_TYPES:
            return obj

        if isinstance(obj, dict):
            # Check for type markers first
            if obj.get(_TENSOR_MARKER):
                return self._decode_tensor(obj)
            if obj.get(_NDARRAY_MARKER):
                return self._decode_ndarray(obj)
            if obj.get(_PIL_IMAGE_MARKER):
                return self._decode_pil_image(obj)

            # Process values recursively first
            processed = {k: self._post_process(v) for k, v in obj.items()}

            # Check if this looks like an OmniRequestOutput (check before RequestOutput
            # since OmniRequestOutput may also have some RequestOutput-like fields)
            if self._is_omni_request_output(processed):
                return self._decode_omni_request_output(processed)

            # Check if this looks like a RequestOutput
            if _REQUEST_OUTPUT_KEYS.issubset(processed.keys()):
                return self._decode_request_output(processed)

            # Check if this looks like a CompletionOutput
            if _COMPLETION_OUTPUT_KEYS.issubset(processed.keys()):
                return self._decode_completion_output(processed)

            return processed

        if isinstance(obj, list):
            if type(obj) is list and all(type(item) in _PASSTHROUGH_SCALAR_TYPES for item in obj):
                return obj.copy()
            return [self._post_process(item) for item in obj]

        if isinstance(obj, tuple):
            return tuple(self._post_process(item) for item in obj)

        return obj

    def _is_omni_request_output(self, obj: dict[str, Any]) -> bool:
        """Check if a dict looks like an OmniRequestOutput.

        OmniRequestOutput can be identified by:
        - Having 'finished' and 'final_output_type' fields (unique to OmniRequestOutput)
        - OR having 'finished' and 'images' fields (diffusion mode)
        """
        # Must have 'finished' field
        if "finished" not in obj:
            return False

        # Check for unique identifier: 'final_output_type'
        if "final_output_type" in obj:
            return True

        # Alternative: check for 'images' field (diffusion mode)
        if "images" in obj:
            return True

        return False

    def _decode_omni_request_output(self, obj: dict[str, Any]) -> Any:
        """Decode dict to OmniRequestOutput.

        By the time this runs, ``_post_process`` has already reconstructed
        nested values bottom-up (CompletionOutput, tensors, images, ...), so
        the object is built directly from the known dataclass fields.
        """
        from vllm_omni.outputs import OmniRequestOutput

        data = dict(obj)
        # Legacy wire format (pre-inheritance): the stage output was nested
        # under "request_output". Merge its content into the new object.
        legacy_inner = data.pop("request_output", None)
        field_names = self._OMNI_REQUEST_OUTPUT_FIELDS
        if field_names is None:
            field_names = frozenset(f.name for f in fields(OmniRequestOutput))
            type(self)._OMNI_REQUEST_OUTPUT_FIELDS = field_names
        known = {k: v for k, v in data.items() if k in field_names}
        try:
            out = OmniRequestOutput(**known)
        except Exception:
            # Defensive fallback; should rarely happen if
            # _is_omni_request_output is correct.
            return obj
        if legacy_inner is not None and not isinstance(legacy_inner, dict):
            out._copy_content_from(legacy_inner)
        return out

    def _decode_tensor(self, obj: dict[str, Any]) -> torch.Tensor:
        """Decode dict to torch.Tensor."""
        dtype_str = obj["dtype"]
        shape = obj["shape"]
        data = obj["data"]

        torch_dtype = self._STR_DTYPE_CACHE.get(dtype_str)
        if torch_dtype is None:
            torch_dtype = getattr(torch, dtype_str)
            self._STR_DTYPE_CACHE[dtype_str] = torch_dtype
        if not data:
            return torch.empty(shape, dtype=torch_dtype)
        if not shape and torch_dtype is torch.bool and len(data) == 1:
            return torch.tensor(bool(data[0]), dtype=torch.bool)

        buffer = bytearray(data) if isinstance(data, (bytes, memoryview)) else data
        if torch_dtype in self._DIRECT_FROMBUFFER_DTYPES:
            arr = torch.frombuffer(buffer, dtype=torch_dtype)
            return arr if (len(shape) == 1 and arr.shape[0] == shape[0]) else arr.reshape(shape)
        arr = torch.frombuffer(buffer, dtype=torch.uint8)
        return arr.view(torch_dtype).reshape(shape)

    def _decode_ndarray(self, obj: dict[str, Any]) -> np.ndarray:
        """Decode dict to numpy.ndarray."""
        dtype = obj["dtype"]
        shape = obj["shape"]
        data = obj["data"]
        buffer = bytearray(data) if isinstance(data, (bytes, memoryview)) else data
        return np.frombuffer(buffer, dtype=dtype).reshape(shape)

    def _decode_pil_image(self, obj: dict[str, Any]) -> Image.Image:
        """Decode dict to PIL.Image."""
        mode = obj["mode"]
        shape = obj["shape"]
        data = obj["data"]
        arr = np.frombuffer(data, dtype=np.uint8).reshape(shape)
        return Image.fromarray(arr, mode=mode)

    def _decode_completion_output(self, obj: dict[str, Any]) -> CompletionOutput:
        """Decode dict to CompletionOutput.

        msgspec rejects the upstream ``FlatLogprobs | list[dict[int, Logprob]]``
        logprobs union, so decode the list shape separately and build the
        dataclass manually, mirroring ``_decode_request_output``.
        """
        mm_output = obj.pop("multimodal_output", None)
        logprobs = obj.pop("logprobs", None)
        known = {k: v for k, v in obj.items() if k in _COMPLETION_OUTPUT_FIELDS}
        # logprobs was popped for separate decoding, but it is a required
        # __init__ argument (even when the value is None), so always set it.
        known["logprobs"] = None if logprobs is None else msgspec.convert(logprobs, list[dict[int, Logprob]])
        co = CompletionOutput(**known)
        if mm_output is not None:
            setattr(co, "multimodal_output", mm_output)
        return co

    def _decode_request_output(self, obj: dict[str, Any]) -> RequestOutput:
        """Decode dict to RequestOutput.

        RequestOutput is not a dataclass, so msgspec.convert doesn't work.
        We construct it manually using only the known __init__ parameters to
        avoid triggering the "Ignoring extra arguments" warning in vllm.
        Fields that are not part of RequestOutput.__init__ (e.g.
        multimodal_output) are extracted first and
        then restored as dynamic attributes after construction.
        """
        # Extract dynamically-added / non-init fields before constructing so
        # they are not passed as unknown **kwargs to RequestOutput.__init__.
        mm_output = obj.pop("multimodal_output", None)

        ro = RequestOutput(**obj)

        # Restore dynamic attributes that are not part of __init__.
        if mm_output is not None:
            setattr(ro, "multimodal_output", mm_output)
        return ro


class OmniSerde:
    """Serialization/deserialization handler for Omni IPC."""

    def __init__(self):
        self.encoder = OmniMsgpackEncoder()
        self.decoder = OmniMsgpackDecoder()

    def serialize(self, obj: Any) -> bytes:
        """Serialize an object to bytes."""
        return self.encoder.encode(obj)

    def serialize_into(self, obj: Any, buffer: bytearray) -> int:
        """Serialize into a caller-owned bytearray and return the written length."""
        return self.encoder.encode_into(obj, buffer)

    def deserialize(self, data: bytes | bytearray | memoryview) -> Any:
        """Deserialize bytes to an object."""
        return self.decoder.decode(data)


# Global instance for simple interface
OmniSerializer = OmniSerde()
