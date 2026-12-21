#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Local inter-request cache diagnostics for Qwen-Image.

For online serving, submit JSON to POST /v1/images/generations after starting
    vllm serve Qwen/Qwen-Image --omni --enable-inter-request-cache

This single-threaded helper wraps Omni directly and has no authentication.
For single-worker diagnostics, set INTER_REQUEST_SIM_STATS_PATH to a private
snapshot file. Resetting that file leaves the worker's in-memory counters intact.
"""

import argparse
import base64
import io
import json
import logging
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

logger = logging.getLogger(__name__)

omni = None
SAMPLING_PARAMS_CLS = None


class CacheAwareHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        logger.info("%s - %s", self.client_address[0], format % args)

    def _send_json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/similarity_stats":
            self._handle_similarity_stats()
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/v1/images/generations":
            self._handle_generate()
        elif self.path == "/reset_similarity_stats":
            self._handle_similarity_stats(reset=True)
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_similarity_stats(self, *, reset=False):
        path = os.environ.get("INTER_REQUEST_SIM_STATS_PATH")
        if not path:
            self._send_json(404, {"error": "Set INTER_REQUEST_SIM_STATS_PATH to enable similarity snapshots"})
            return

        empty = {"final_sim": {"total_comparisons": 0}, "t2t_sim": {"total_comparisons": 0}}
        try:
            if reset:
                with open(path, "w") as f:
                    json.dump(empty, f)
                self._send_json(200, {"status": "ok", "scope": "snapshot"})
                return
            with open(path) as f:
                self._send_json(200, json.load(f))
        except FileNotFoundError:
            if reset:
                self._send_json(500, {"error": "Snapshot directory does not exist"})
            else:
                self._send_json(200, empty)
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def _handle_generate(self):
        global omni, SAMPLING_PARAMS_CLS
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len)
        try:
            req = json.loads(body)
        except json.JSONDecodeError as e:
            self._send_json(400, {"error": f"invalid JSON: {e}"})
            return

        prompt = req.get("prompt", "")
        negative_prompt = req.get("negative_prompt")
        seed = req.get("seed")
        width = req.get("width")
        height = req.get("height")
        size_str = req.get("size")
        if size_str and "x" in str(size_str):
            parts = str(size_str).split("x")
            if width is None:
                width = int(parts[0])
            if height is None:
                height = int(parts[1])
        steps = req.get("num_inference_steps", 50)
        true_cfg_scale = req.get("true_cfg_scale", 4.0)
        resume_from_step = req.get("resume_from_step", 0) or 0

        prompt_dict = {"prompt": prompt}
        if negative_prompt:
            prompt_dict["negative_prompt"] = negative_prompt

        sampling_params = SAMPLING_PARAMS_CLS(
            height=height,
            width=width,
            seed=seed,
            true_cfg_scale=true_cfg_scale,
            num_inference_steps=steps,
            num_outputs_per_prompt=1,
            resume_from_step=resume_from_step,
        )

        start = time.perf_counter()
        logger.info("=" * 60)
        logger.info("REQUEST: prompt=%r seed=%s steps=%d", prompt[:80], seed, steps)
        try:
            outputs = omni.generate(prompt_dict, sampling_params)
        except Exception as e:
            logger.error("Generation failed: %s", e, exc_info=True)
            self._send_json(500, {"error": str(e)})
            return
        elapsed = time.perf_counter() - start
        logger.info("COMPLETED in %.2fs", elapsed)
        logger.info("=" * 60)

        images = []
        for output in outputs:
            if output.images:
                for img in output.images:
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    images.append({"b64_json": b64})

        self._send_json(
            200,
            {
                "created": int(time.time()),
                "data": images,
                "time_ms": elapsed * 1000,
            },
        )


def main():
    global omni, SAMPLING_PARAMS_CLS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen-Image")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--host", default="127.0.0.1", help="Loopback address for local diagnostics")
    parser.add_argument("--cache-backend", help="Intra-request cache backend, e.g. cache_dit.")
    parser.add_argument(
        "--enable-inter-request-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse DiT states across requests. Enabled by default when --cache-backend is omitted.",
    )
    parser.add_argument("--persistent-cache-dir", default=None)
    parser.add_argument(
        "--lmcache-disk-dir",
        default=None,
        help="LMCache disk directory for CPU→Disk tiering.",
    )
    parser.add_argument("--lmcache-max-cpu-gb", type=float, default=5.0)
    parser.add_argument("--lmcache-max-disk-gb", type=float, default=100.0)
    parser.add_argument("--max-stored-steps", type=int, default=0, help="Max step latents to store per entry (0=all)")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-entries", type=int, default=100)
    parser.add_argument("--max-memory-gb", type=float, default=4.0)
    parser.add_argument("--clip-model-path", default=None, help="Path to CLIP model for semantic matching")
    parser.add_argument("--clip-threshold", type=float, default=0.75, help="CLIP similarity threshold (tau)")
    parser.add_argument(
        "--clip-min-skip", type=int, default=5, help="Minimum skip steps when similarity just exceeds threshold"
    )
    parser.add_argument(
        "--clip-max-skip-ratio", type=float, default=0.5, help="Max skip ratio of total steps when similarity=1.0"
    )
    parser.add_argument(
        "--no-t2i-penalty", action="store_true", help="Disable t2i sigmoid penalty (use text-only similarity)"
    )
    # cache_dit parameters (used when cache-backend contains "cache_dit")
    parser.add_argument(
        "--fn-compute-blocks", type=int, default=1, help="cache_dit: number of blocks to fully compute each step"
    )
    parser.add_argument("--bn-compute-blocks", type=int, default=0, help="cache_dit: number of backward compute blocks")
    parser.add_argument("--max-warmup-steps", type=int, default=4, help="cache_dit: warmup steps before caching begins")
    parser.add_argument(
        "--residual-diff-threshold", type=float, default=0.24, help="cache_dit: residual difference threshold"
    )
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        logger.warning("Keep this unauthenticated helper on loopback. Use vllm serve --omni for online serving.")

    from vllm_omni import Omni
    from vllm_omni.diffusion.data import LEGACY_INTER_REQUEST_CACHE_BACKENDS, resolve_cache_backend
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    SAMPLING_PARAMS_CLS = OmniDiffusionSamplingParams

    if args.cache_backend is None and args.enable_inter_request_cache is None:
        args.enable_inter_request_cache = True
    cache_backend = resolve_cache_backend(args.cache_backend, args.enable_inter_request_cache)
    cache_config = {}
    if cache_backend in LEGACY_INTER_REQUEST_CACHE_BACKENDS:
        cache_config = {
            "inter_request_max_entries": args.max_entries,
            "inter_request_max_memory_gb": args.max_memory_gb,
            "inter_request_persistent_cache_dir": args.persistent_cache_dir,
            "inter_request_max_stored_steps": args.max_stored_steps,
        }
        if args.lmcache_disk_dir:
            cache_config["inter_request_lmcache_disk_dir"] = args.lmcache_disk_dir
            cache_config["inter_request_lmcache_max_cpu_gb"] = args.lmcache_max_cpu_gb
            cache_config["inter_request_lmcache_max_disk_gb"] = args.lmcache_max_disk_gb
        if args.clip_model_path:
            cache_config["inter_request_clip_model_path"] = args.clip_model_path
            cache_config["inter_request_clip_threshold"] = args.clip_threshold
            cache_config["inter_request_clip_min_skip"] = args.clip_min_skip
            cache_config["inter_request_clip_max_skip_ratio"] = args.clip_max_skip_ratio
        cache_config["inter_request_use_t2i_penalty"] = not args.no_t2i_penalty
    if cache_backend and "cache_dit" in cache_backend:
        cache_config["Fn_compute_blocks"] = args.fn_compute_blocks
        cache_config["Bn_compute_blocks"] = args.bn_compute_blocks
        cache_config["max_warmup_steps"] = args.max_warmup_steps
        cache_config["residual_diff_threshold"] = args.residual_diff_threshold

    logger.info("Initializing Omni engine...")
    logger.info("  Model: %s", args.model)
    logger.info("  Cache backend: %s", cache_backend)
    logger.info("  Persistent cache dir: %s", args.persistent_cache_dir)

    # Keep the NPU runtime's SIGINT handler out of the HTTP process even on one device.
    single_npu = args.tensor_parallel_size == 1 and current_omni_platform.is_npu()
    omni_kwargs = dict(
        model=args.model,
        cache_backend=args.cache_backend,
        cache_config=cache_config or None,
        tensor_parallel_size=args.tensor_parallel_size,
        distributed_executor_backend="mp" if single_npu else None,
        init_timeout=3600,
        enable_cache_dit_summary=True,
    )

    if args.enable_inter_request_cache is not None:
        omni_kwargs["enable_inter_request_cache"] = args.enable_inter_request_cache
    omni = Omni(**omni_kwargs)

    server = HTTPServer((args.host, args.port), CacheAwareHandler)
    logger.info("Cache diagnostics listening on %s:%d", args.host, args.port)
    logger.info("POST /v1/images/generations - Generate image")
    logger.info("GET  /health - Health check")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.server_close()
        omni.shutdown()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        force=True,
    )
    main()
