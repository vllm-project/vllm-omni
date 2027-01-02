# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``CustomProcessMixin``, the per-stage hook registration, and ``without_owner`` for hooks a model stores on itself."""

import inspect
import weakref
from collections.abc import Callable
from typing import Any

import torch


def without_owner(fn: Callable, owner: object) -> Callable:
    """Return ``fn`` without a strong reference when it is one of ``owner``'s own methods.

    A model that stores its own bound method is a reference cycle, which keeps
    the model and its CUDA graphs alive until a cyclic GC pass.

    Args:
        fn: The callable to store.
        owner: The object it will be stored on.

    Returns:
        ``fn`` itself, or a wrapper with the same signature that raises ``ReferenceError`` once ``owner`` is freed.
    """
    if getattr(fn, "__self__", None) is not owner:
        return fn
    method = weakref.WeakMethod(fn)

    def call(*args: Any, **kwargs: Any) -> Any:
        bound = method()
        if bound is None:
            raise ReferenceError("The model that owns this hook was freed.")
        return bound(*args, **kwargs)

    call.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
    return call


class CustomProcessMixin:
    """
    Mixin class for all stages in the Omni model.
    """

    def set_custom_preprocess(self, preprocess_fn: Callable) -> None:
        """
        Set a preprocess function for the stage.
        Args:
            preprocess_fn: The preprocess function to register.
        """
        self.preprocess = without_owner(preprocess_fn, self)  # type: ignore[method-assign]

    def set_custom_postprocess(self, postprocess_fn: Callable) -> None:
        """
        Set a postprocess function for the stage.
        Args:
            postprocess_fn: The postprocess function to register.
        """
        self.postprocess = without_owner(postprocess_fn, self)  # type: ignore[method-assign]

    def preprocess(
        self, input_ids: torch.Tensor, input_embeds: torch.Tensor, **input_dict: object
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Process the input_ids and input_embeds for the given input_dict.
        Returns the processed input_ids, input_embeds, and the input_dict.
        If the stage don't applicable, return the original input_ids, input_embeds, and an empty dict.
        """
        raise NotImplementedError("Preprocess is not implemented for this stage.")

    def postprocess(self, model_output, **info_dict: object):
        """
        Postprocess the model output.
        Returns the postprocessed model output and the save dictionary.
        Args:
            model_output: The model output to postprocess.
        """
        raise NotImplementedError("Postprocess is not implemented for this stage.")
