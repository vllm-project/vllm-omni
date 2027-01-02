#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import ast
import sys
from collections.abc import Collection, Iterator
from itertools import pairwise

import regex as re
from git_baseline import check_new_findings
from shared_model_checks import check_shared_models

_CONFIG_FACTORY = "vllm_omni/config/config_factory.py"
_SHARED_CONFIG_READERS = {
    _CONFIG_FACTORY: {"_hf_config_for_resolver", "_get_deploy_override_pipe_config"},
    "vllm_omni/config/pipeline_registry.py": {"resolve_pipeline_config"},
}
_ATTENTION_LAYER = "vllm_omni/diffusion/attention/layer.py"
_CONNECTOR_ROOT = "vllm_omni/distributed/omni_connectors/"
_CONNECTOR_CALLERS = {
    _CONNECTOR_ROOT + "kv_transfer_manager.py",
}
_CONNECTOR_CLASSES = {
    "SharedMemoryConnector",
    "NixlConnector",
    "MooncakeStoreConnector",
    "MooncakeTransferEngineConnector",
    "MoriTransferEngineConnector",
    "YuanrongConnector",
}
_ARCHITECTURE_PATHS = {_ATTENTION_LAYER, *_SHARED_CONFIG_READERS, *_CONNECTOR_CALLERS}
_GC_PAUSES = {"pause_gc_during_capture", "freeze_gc_for_cudagraph_capture"}

# Match `torch.cuda.xxx` device/memory/seed helpers that have portable Omni
# platform equivalents. CUDAGraph / is_available / stream capture are not in
# this list (same split as upstream vLLM).
_TORCH_CUDA_PATTERNS = [
    r"\btorch\.cuda\.(empty_cache|synchronize|device_count|current_device|memory_reserved|memory_allocated|max_memory_allocated|max_memory_reserved|reset_peak_memory_stats|memory_stats|mem_get_info|set_device)\b",
    # Match torch.cuda.device(...) including args. `device\()\b` misses
    # `device()` (no word char after `)`) and `device(0)`.
    r"\btorch\.cuda\.device\s*\(",
    r"\btorch\.cuda\.(manual_seed|manual_seed_all)\b",
    r"\bwith\storch\.cuda\.device\b",
    # Calls torch.cuda.{_is_compiled/_device_count_amdsmi/_device_count_nvml} internally
    r"\bcuda_device_count_stateless\(\)\b",
]

# Platform adapters must call native torch.cuda / torch.npu / torch.xpu APIs.
ALLOWED_PREFIXES = {
    "vllm_omni/platforms/",
}

# Grandfathered call sites. Remove a path after migrating it to
# current_omni_platform / OmniPlatform. Do not add new files without review.
ALLOWED_FILES = {
    "benchmarks/kernels/mot_linear_benchmarks.py",
    "examples/online_serving/qwen2_5_omni/gradio_demo.py",
    "examples/online_serving/qwen3_omni/gradio_demo.py",
    "tests/dfx/reliability/helpers.py",
    "tests/diffusion/distributed/test_cfg_parallel.py",
    "tests/diffusion/distributed/test_pipeline_parallel.py",
    "tests/e2e/accuracy/wan22_i2v/run_wan22_i2v_diffusers_cp.py",
    "tests/e2e/features/custom_pipeline/test_async_omni_collective_rpc.py",
    "tests/e2e/features/fullduplex/test_personaplex_elastic.py",
    "tools/configure_stage_memory.py",
    "vllm_omni/diffusion/models/bagel/pipeline_bagel.py",
    "vllm_omni/diffusion/models/lance/pipeline_lance.py",
    "vllm_omni/diffusion/models/magi_human/pipeline_magi_human.py",
    "vllm_omni/diffusion/models/nextstep_1_1/pipeline_nextstep_1_1.py",
    "vllm_omni/distributed/omni_connectors/connectors/mooncake_transfer_engine_connector.py",
    "vllm_omni/distributed/omni_connectors/connectors/mori_transfer_engine_connector.py",
    "vllm_omni/experimental/ar_diffusion/runner.py",
    "vllm_omni/model_executor/models/moss_tts/cuda_graph_streaming_decoder_wrapper.py",
    "vllm_omni/model_executor/models/moss_tts_nano/modeling_moss_tts_nano.py",
    "vllm_omni/model_executor/models/qwen3_tts/cuda_graph_decoder_wrapper.py",
}

_GENERIC_TIP = (
    "Found torch.cuda API call. Use current_omni_platform / OmniPlatform "
    "(empty_cache, synchronize, get_device_count, current_device, "
    "get_device_memory, set_device) instead."
)
_SEED_TIP = (
    "Found CUDA manual-seed API call. Use "
    "torch.Generator(device=current_omni_platform.device_type).manual_seed(...) "
    "instead."
)


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/")


def _is_allowed(path: str) -> bool:
    if any(path.startswith(prefix) for prefix in ALLOWED_PREFIXES):
        return True
    return path in ALLOWED_FILES


def scan_file(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        content = f.read()
    for pattern in _TORCH_CUDA_PATTERNS:
        for match in re.finditer(pattern, content, re.MULTILINE):
            line_start = content.rfind("\n", 0, match.start()) + 1
            if "#" in content[line_start : match.start()]:
                continue
            line_num = content[: match.start() + 1].count("\n") + 1
            matched_text = match.group(0)
            tip = _SEED_TIP if "manual_seed" in matched_text else _GENERIC_TIP
            print(f"{path}:{line_num}: \033[91merror:\033[0m {tip}")
            return 1
    return 0


def _walk_inline(node: ast.AST) -> Iterator[ast.AST]:
    """Walk ``node`` without entering functions, which can run after the block that defines them."""
    yield node
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
        for child in ast.iter_child_nodes(node):
            yield from _walk_inline(child)


def _unguarded_graph_captures(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    """Yield captures that automatic GC can run during.

    A capture passes when it both begins and ends inside one GC pause: either a
    ``with`` item, or ``x.capture_begin()`` followed directly by a ``try`` whose
    ``finally`` starts with ``x.capture_end()``.

    ``with <anything>.graph(...)`` counts too, so an alias of the graph API is
    seen and a plain ``self.graph(x)`` call is not. NPU captures are left out,
    because ``guarded_graph_capture`` does not support them yet.

    Captures share one fingerprint, so the baseline is a count per file: existing
    calls can be edited or moved within the file, but not added to.
    """
    tree = ast.parse(source, filename=path)
    contexts: set[ast.AST] = set()
    ended: set[ast.AST] = set()
    paused: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for index, item in enumerate(node.items):
                contexts.add(item.context_expr)
                match item.context_expr:
                    case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)) if name in _GC_PAUSES:
                        for covered in (*node.items[index + 1 :], *node.body):
                            paused.update(_walk_inline(covered))
        for _, block in ast.iter_fields(node):
            for pair in pairwise(block) if isinstance(block, list) else ():
                match pair:
                    case (
                        ast.Expr(ast.Call(func=ast.Attribute(value=begun, attr="capture_begin")) as begin),
                        ast.Try(finalbody=[ast.Expr(ast.Call(func=ast.Attribute(value=done, attr="capture_end"))), *_]),
                    ) if ast.dump(begun) == ast.dump(done):
                        ended.add(begin)

    for node in ast.walk(tree):
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Attribute(attr="npu") | ast.Name(id="npu"), attr="graph")):
                continue
            case ast.Call(func=ast.Attribute(value=ast.Attribute(attr="cuda" | "xpu"), attr="graph")):
                pass
            case ast.Call(func=ast.Attribute(attr="graph")) if node in contexts:
                pass
            case ast.Call(func=ast.Attribute(attr="capture_begin")):
                pass
            case _:
                continue
        if node in paused and node in contexts | ended:
            continue
        yield (
            node.lineno,
            "unguarded graph capture",
            "Use current_omni_platform.guarded_graph_capture(graph, ...), or begin and end the capture inside "
            "one `with pause_gc_during_capture():`, to keep automatic GC out of it.",
        )


def _shared_model_findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    tree = ast.parse(source, filename=path)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        func = node.func
        if not isinstance(func.value, ast.Name) or func.value.id != "torch":
            continue
        keyword = {"device": "device", "autocast": "device_type"}.get(func.attr)
        if keyword is None:
            continue
        device = next((kw.value for kw in node.keywords if kw.arg == keyword), node.args[0] if node.args else None)
        if isinstance(device, ast.Constant) and isinstance(device.value, str):
            if device.value.partition(":")[0] == "cuda":
                yield (
                    node.lineno,
                    ast.dump(node),
                    ("Use the tensor device or current_omni_platform.device_type in shared models."),
                )


def _uses_concrete_attention_backend(node: ast.AST) -> bool:
    prefix = "vllm_omni.diffusion.attention.backends"
    shared_modules = {"abstract", "registry", "trtllm_calibration", "utils"}
    if isinstance(node, ast.Import):
        modules = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level == 1:
            module = f"vllm_omni.diffusion.attention.{module}" if module else "vllm_omni.diffusion.attention"
        modules = [f"{module}.{alias.name}" for alias in node.names]
    else:
        return False
    return any(
        module.startswith(prefix + ".") and module[len(prefix) + 1 :].partition(".")[0] not in shared_modules
        for module in modules
    )


def _architecture_findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if path not in _ARCHITECTURE_PATHS:
        return
    tree = ast.parse(source, filename=path)
    yield from _shared_config_writes(tree, _SHARED_CONFIG_READERS.get(path, ()))
    for node in ast.walk(tree):
        if path == _ATTENTION_LAYER and _uses_concrete_attention_backend(node):
            yield node.lineno, ast.dump(node), "Select attention backends through get_attn_backend_for_role."
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if path == _CONFIG_FACTORY and isinstance(callee, ast.Name) and callee.id == "get_config":
            if any(
                kw.arg == "trust_remote_code" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            ):
                yield node.lineno, ast.dump(node), "Pass trust_remote_code from the caller's configuration."
        if path in _CONNECTOR_CALLERS:
            name = callee.id if isinstance(callee, ast.Name) else getattr(callee, "attr", None)
            if name in _CONNECTOR_CLASSES:
                yield node.lineno, ast.dump(node), "Use OmniConnectorFactory.create_connector(ConnectorSpec(...))."


def _shared_config_writes(tree: ast.Module, readers: Collection[str]) -> Iterator[tuple[int, str, str]]:
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef) or function.name not in readers:
            continue
        for node in ast.walk(function):
            match node:
                case ast.Attribute(value=ast.Name(id="hf_config"), ctx=ast.Store() | ast.Del()):
                    pass
                case ast.Call(func=ast.Name(id="setattr" | "delattr"), args=[ast.Name(id="hf_config"), *_]):
                    pass
                case _:
                    continue
            yield node.lineno, ast.dump(node), "Keep the caller's hf_config unchanged. Modify a local copy."


def main():
    returncode = 0
    paths = [_normalize_path(path) for path in sys.argv[1:]]
    cuda_paths = [path for path in paths if not _is_allowed(path)]
    for path in cuda_paths:
        returncode |= scan_file(path)
    returncode |= check_shared_models(cuda_paths, _shared_model_findings)
    returncode |= check_new_findings(
        (path for path in paths if path.startswith("vllm_omni/")), _unguarded_graph_captures
    )
    return returncode | check_new_findings(
        (path for path in paths if path in _ARCHITECTURE_PATHS), _architecture_findings
    )


if __name__ == "__main__":
    sys.exit(main())
