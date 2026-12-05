# Current Ascend runtime and historical installs

The current checkout uses vLLM 0.34 interfaces. The reference native install locks under `environment/` describe the historical vLLM 0.33 runtime and must not be used to install this checkout. Use those locks only with matching historical source code and explicit `COSMOS3_ALLOW_LEGACY_RUNTIME=1`. `install_public.sh --plan` remains a read-only way to inspect that historical build.

The validated current server route uses the existing image `quay.io/atlas-ci/vllm-ascend:v0.34.0`, with CANN 9.3.0, Python 3.12.13, PyTorch 2.10.0+cpu and Torch-NPU 2.10.0.post7. The installed `vllm-ascend` distribution reports `0.19.1rc2.dev3635+g19c063b54`; the image tag is not that distribution's version. Record the image digest and `pip freeze` when reproducing results. This image needs the Omni dependencies and an editable install of the current checkout; the tag alone is not a complete Omni installation.

## Server preparation

Set `COSMOS3_SOURCE` to this checkout and `COSMOS3_MODEL` to a prepared Diffusers checkpoint. Expose only the physical NPU selected for this run, mount the source and read-only checkpoint, and mount the Ascend driver as required by the container environment. Do not replace or stop another user's services.

Inside the container, from the mounted repository root, preserve the image's Torch and NumPy while installing the Cosmos3 dependencies:

```bash
printf 'torch==2.10.0+cpu\nnumpy==1.26.4\n' > /tmp/cosmos3-runtime-constraints.txt
python3 -m pip install -c /tmp/cosmos3-runtime-constraints.txt \
  'diffusers==0.42.0' 'cache-dit==1.5.0' 'accelerate==1.13.0' \
  'kernels==0.16.1' 'transformers==5.19.0' 'huggingface-hub>=2,<3' \
  'safetensors==0.8.0' omegaconf aenum janus torchsde x-transformers \
  gguf pybase64 prettytable av soundfile soxr
VLLM_OMNI_VERSION_OVERRIDE=0.34.0rc1 \
  python3 -m pip install --no-deps --no-build-isolation -e .
```

The tested image needed an explicit `torch_npu` import before platform detection. A run-local bootstrap can preload it for both the main process and Python subprocesses:

```bash
mkdir -p /tmp/cosmos3-runtime-site
printf 'import torch_npu\n' > /tmp/cosmos3-runtime-site/sitecustomize.py
export PYTHONPATH="/tmp/cosmos3-runtime-site:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import torch; from vllm_omni.platforms import current_omni_platform; print(type(current_omni_platform).__name__, torch.npu.device_count()); assert torch.npu.is_available()'
```

Device ordinals inside the container can differ from physical card numbers. With only physical NPU 5 exposed in the validated run, its runtime ordinal was **0**. Check the count before starting a server; do not pass physical index 5 as the ordinal when the container sees one device.

Then use the existing Baseline or Improved Model server launcher with `VLLM_PYTHON` pointing at the container's Python, `COSMOS3_DEVICE=npu`, the verified `COSMOS3_NPU_DEVICES`, checkpoint, and separate worker/policy ports. The benchmark launchers explicitly enable worker execution spans; ordinary consumers leave them disabled.

## Independent client and resources

The client remains a separate package. Install `plugins/cosmos3_client` in its client environment, with the declared MuJoCo/robosuite/Numba requirements and an EGL or OSMesa runtime. MuJoCo 2.3.7 on Python 3.12/aarch64 may require a source-built wheel; an existing wheel for a different Python or CPU architecture is not interchangeable. The current server container recipe does not build that client environment.

The wheel includes the documented four-suite LIBERO runtime resources. Offline CANN installers, binary wheels, `.cosmos3-native/` and `.cosmos3-renderer/` support bundles are separately supplied artifacts, not files present in a clean Git checkout.

## Validation scope

The recorded same-head synchronous/streaming smoke used the prepared container server and the previous native client dependencies. It validates the recorded run, not a fresh public rebuild of every dependency. Check the installed wheel outside the source directory, resource availability, CPU regression tests, and a new-head NPU request after code changes. Keep full policy-call wall timing separate from worker sampler diagnostics; a `/info` capability declaration is not a successful benchmark result.
