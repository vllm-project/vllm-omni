# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate unvalidated draft rule data from installed local class metadata."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from importlib.metadata import version

from vllm.utils.import_utils import resolve_obj_by_qualname

from vllm_omni.diffusion.weight_management.loader.rules.types import Conversion, KeepFp32


def draft(name: str) -> str:
    """Render a Python draft without constructing a model, loading weights, or validation."""
    cls = resolve_obj_by_qualname(name)
    tied = getattr(cls, "_tied_weights_keys", {}) or {}
    notes = []
    if not isinstance(tied, Mapping):
        notes.append(f"# Resolve tied-key patterns to alias/canonical pairs: {tied!r}")
        tied = {}
    ignored = tuple(getattr(cls, "_keys_to_ignore_on_load_unexpected", ()) or ())
    keep = tuple(KeepFp32(f"*.{key}.*", "checkpoint") for key in getattr(cls, "_keep_in_fp32_modules", ()) or ())
    conversions = []
    if name.startswith("transformers."):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter, WeightRenaming

        transforms = get_checkpoint_conversion_mapping(cls.__name__)
        if transforms is None:
            transforms = get_checkpoint_conversion_mapping(cls.config_class.model_type)
        for transform in transforms or ():
            if type(transform) is WeightRenaming:
                conversions.append(Conversion("rename", transform.target_patterns[0], src=transform.source_patterns[0]))
            elif (
                isinstance(transform, WeightConverter)
                and len(transform.operations) == 1
                and len(transform.target_patterns) == 1
            ):
                operation = transform.operations[0]
                if isinstance(operation, Concatenate):
                    conversions.append(
                        Conversion(
                            "merge",
                            transform.target_patterns[0],
                            srcs=tuple(transform.source_patterns),
                            dim=operation.dim,
                        )
                    )
                elif isinstance(operation, MergeModulelist):
                    conversions.append(
                        Conversion(
                            "stack", transform.target_patterns[0], src=transform.source_patterns[0], dim=operation.dim
                        )
                    )
                else:
                    notes.append(
                        f"# Translate unsupported conversion {type(operation).__name__}: {transform.source_patterns!r}"
                    )
            else:
                notes.append(
                    f"# Translate unsupported conversion {type(transform).__name__}: {transform.source_patterns!r}"
                )
    library = name.partition(".")[0]
    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project",
        '"""DRAFT: validate against actual pretrained bytes before registering this table."""',
        f"# Observed {library}=={version(library)}; this is not validation evidence.",
        "# Review stage-dtype applicability, layouts, initializers, runtime casts, and conversions.",
        "import torch",
        "from vllm_omni.diffusion.weight_management.loader.rules import Conversion, KeepFp32, RuleTable",
        *notes,
        "TABLE = RuleTable(",
        f"    cls={name!r},",
        "    version=1,",
        "    validated_with={},",
        f"    tied={tuple(tied.items())!r},",
        f"    ignore_on_load={ignored!r},",
        f"    keep_fp32={keep!r},",
        f"    conversions={tuple(conversions)!r},",
        ")",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Print a local metadata draft; runtime deliberately rejects its empty validation map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cls", help="qualified local HF class, e.g. transformers.UMT5EncoderModel")
    args = parser.parse_args()
    print(draft(args.cls), end="")


if __name__ == "__main__":
    main()
