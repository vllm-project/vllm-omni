<!-- markdownlint-disable MD001 MD025 -->

# --8<-- [start:requirements]

- GPU: compute capability 7.5 or higher (e.g., T4, RTX20xx, A100, L4, H100, etc.)

# --8<-- [end:requirements]

# --8<-- [start:set-up-using-python]

vLLM-Omni depends on the matching major/minor release of vLLM. This source
checkout targets the vLLM 0.35.0 release at commit
`4cc0dd4cb95e7cbe783e2532778520cfda95b914` (tagged `v0.35.0`).
This checkout requires Python `>=3.11,<3.15`; the current validation
environment uses Python 3.12.

Two CUDA selections apply and are set separately:

- **vLLM wheel index** (`cu132`): the commit-scoped index
  `https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914/cu132`
  provides the 0.35.0 wheels for Linux x86_64 and aarch64. This commit has
  no `cu130` index.
- **PyTorch wheel index** (`https://download.pytorch.org/whl/cu132`): provides
  the PyTorch builds required by vLLM 0.35.0. The published
  0.34.0 packages and images use `cu130`.

The 0.35.0 combination has not yet been validated with vLLM-Omni.

!!! note
    PyTorch installed via `conda` will statically link `NCCL` library, which can cause issues when vLLM tries to use `NCCL`. See <gh-issue:8420> for more details.

In order to be performant, vLLM has to compile many cuda kernels. The compilation unfortunately introduces binary incompatibility with other CUDA versions and PyTorch versions, even for the same PyTorch version with different building configurations.

Therefore, it is recommended to install vLLM and vLLM-Omni with a **fresh new** environment. If either you have a different CUDA version or you want to use an existing PyTorch installation, you need to build vLLM from source. See [build-from-source-vllm](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/#build-wheel-from-source) for more details.

# --8<-- [start:pre-built-wheels]

#### Installation of vLLM

These pre-built wheel instructions install the published vLLM-Omni 0.34.0
release with its matching vLLM 0.34.0 (`cu130`) runtime. No vLLM-Omni wheel is
published for vLLM 0.35.0; to use it, build from source below.

vLLM-Omni is built based on vLLM. Please install it with command below.

```bash
uv pip install vllm==0.34.0 --torch-backend=cu130
```

#### Installation of vLLM-Omni

```bash
uv pip install vllm-omni==0.34.0
uv pip check
```

For Gradio demos, build the Pillow 13 compatible Gradio wheel from the
matching Omni tag, then install it together with the pinned demo extra:

```bash
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
python tools/build_gradio_pillow13.py --output-dir /tmp/gradio-pillow13
uv pip install 'vllm-omni[demo]==0.34.0' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
uv pip check
```

# --8<-- [end:pre-built-wheels]

# --8<-- [start:build-wheel-from-source]

#### Installation of vLLM

If you do not need to modify vLLM, install the 0.35.0 wheel from its
commit-scoped CUDA 13.2 index:

```bash
uv pip install vllm==0.35.0 --index-strategy unsafe-first-match \
  --extra-index-url https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914/cu132 \
  --extra-index-url https://download.pytorch.org/whl/cu132
python -c 'from vllm._version import __version__, __commit_id__; print(__version__, __commit_id__)'
```

The check must report version `0.35.0` and a commit that is a prefix of
`4cc0dd4cb95e7cbe783e2532778520cfda95b914`.
The vLLM index provides Linux x86_64 and aarch64 wheels. The PyTorch
index supplies its matching dependencies. Use a driver compatible with CUDA 13.2. For another CUDA variant or an existing incompatible PyTorch
installation, follow the
[vLLM v0.35.0 CUDA installation instructions](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/gpu.cuda.inc.md).
Install Omni from this source checkout.

#### Installation of vLLM-Omni

Since vllm-omni is rapidly evolving, it's recommended to install it from source

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
uv pip install -e .
```

The Torch 2.14 CUDA environment declares cuDNN 9.24 as an exact Python
package dependency. This checkout's CUDA images load a separate, pinned
cuDNN 9.25.1 runtime for correct `CUDNN_ATTN` image outputs. The normal wheel
installer verifies the pinned NVIDIA wheel hash and retains its license
outside Python site-packages.
The original Qwen-Image 2.1 IT2I test passes on L20X with this runtime;
native H100 and full CI qualification remain pending.
These cuDNN results were obtained with the vLLM 0.34.0 `cu130` environment
and have not been repeated with vLLM 0.35.0 and a `cu132` PyTorch build.

For a source installation, configure the same runtime before starting Python:

```bash
OMNI_CUDNN_RUNTIME_DIR="$(python -c 'import sys; print(sys.prefix)')/omni-cudnn-runtime"
uv pip install --target "$OMNI_CUDNN_RUNTIME_DIR" --no-deps --only-binary=:all: \
  --require-hashes -r requirements/cudnn-runtime.txt
export LD_PRELOAD="$OMNI_CUDNN_RUNTIME_DIR/nvidia/cudnn/lib/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$OMNI_CUDNN_RUNTIME_DIR/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import torch; assert torch.backends.cudnn.version() == 92501'
uv pip check
```

The output directory must be fresh. Reuse its exported library paths for
subsequent launches. See NVIDIA's [cuDNN compatibility policy](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.25.1/developer/forward-compatibility.html)
and [support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.25.1/reference/support-matrix.html)
for binary, driver and hardware requirements. Python packages and the
selected vLLM/Torch binaries remain installed with their original metadata.

To run Gradio demos from this source checkout, build the temporary Gradio
backport and pass its wheel in the same normal dependency install:

```bash
python tools/build_gradio_pillow13.py --output-dir /tmp/gradio-pillow13
uv pip install -e '.[demo]' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
```

Development installs use the same built wheel:

```bash
uv pip install -e '.[dev]' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
uv pip check
```

See the [source dependency instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/#source-development-and-demo-dependencies)
for exact source provenance and qualification limits. This local Gradio 6.31
backport supplies the upstream Pillow 13 compatibility changes; browser,
native model and full CI acceptance remain pending.

<details><summary>(Optional) Installation of vLLM from source</summary>
If you want to check, modify or debug with source code of vLLM, install the library from source with the following instructions:

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout v0.35.0
```

Set up environment variables to get pre-built wheels from the commit-scoped
CUDA 13.2 index. If there are internet problems, download the wheel for your
architecture from
`https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914/cu132/vllm/`
manually and set `VLLM_PRECOMPILED_WHEEL_LOCATION` to its local absolute path
instead.

```bash
# Precompiled CUDA 13.2 binaries matching the source tag
export VLLM_PRECOMPILED_WHEEL_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914
export VLLM_PRECOMPILED_WHEEL_VARIANT=cu132
```

Install vllm with command below (If you have no existing PyTorch).

```bash
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --index-strategy unsafe-first-match \
  --extra-index-url https://download.pytorch.org/whl/cu132
```

Install vllm with command below (If you already have PyTorch).

```bash
python use_existing_torch.py
uv pip install -r requirements/build/cuda.txt
uv pip install --no-build-isolation --editable .
```

</details>

# --8<-- [end:build-wheel-from-source]

# --8<-- [start:build-wheel-from-source-in-docker]

# --8<-- [end:build-wheel-from-source-in-docker]

# --8<-- [start:pre-built-images]

vLLM-Omni offers an official docker image for deployment. These images are built on top of vLLM docker images and available on Docker Hub as [vllm/vllm-omni](https://hub.docker.com/r/vllm/vllm-omni/tags). The version of vLLM-Omni indicates which release of vLLM it is based on.

Nightly CUDA images built from the latest `main` are also available:

- [`vllm/vllm-omni:nightly`](https://hub.docker.com/r/vllm/vllm-omni/tags?name=nightly) is the rolling multi-architecture tag.
- [`vllm/vllm-omni:nightly-<commit>`](https://hub.docker.com/r/vllm/vllm-omni/tags?name=nightly-) provides commit-pinned multi-architecture tags. The newest 14 are retained.

Use a commit-pinned tag when you need a reproducible nightly environment.

Experimental Rubin builds use the CUDA 13.5 vLLM nightly base and retain its GPU runtime packages.
The nightly pipeline publishes `vllm/vllm-omni:cu135-nightly` and
`vllm/vllm-omni:cu135-nightly-<commit>` for AMD64 and ARM64.
The nightly pipeline uses `publish-release-images.sh nightly cu135` to
publish both tags into `vllm/vllm-omni`, rather than the single-architecture
XPU repository. The `cu135` variant rejects release mode.
Both architectures use the same base digest, resolved once per nightly build.
Retries reuse that digest. The image tag identifies the Omni commit; use the
published image digest to retain an exact image across rebuilds.

The [v0.34.0 release](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0)
provides CUDA images for `linux/amd64` and `linux/arm64`. Use the versioned
tag for a reproducible release environment rather than the rolling `latest` tag.
It contains vLLM 0.34.0, not the vLLM 0.35.0 that this source checkout targets.

Example deployment on two GPUs (adjust hardware and memory capacity for your
model):

```bash
docker run --runtime nvidia --gpus 2 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    -p 8091:8091 \
    --ipc=host \
    vllm/vllm-omni:v0.34.0 \
    vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

!!! tip
    The CUDA image does not define a default entrypoint, so include `vllm serve ... --omni` after the image name.

# --8<-- [end:pre-built-images]

# --8<-- [start:build-docker]

#### Build docker image

The published `vllm/vllm-openai:v0.35.0` image ships Python 3.14, while
Omni's Docker image pins still validate on Python 3.12. The production
Dockerfile therefore keeps the published `vllm/vllm-openai:v0.34.0` CUDA 13
image (Python 3.12) as its base and replaces vLLM with the 0.35.0 wheel from
the commit-scoped `cu132` index:

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.cuda -t vllm-omni-cuda .
```

Select the experimental Rubin target with vLLM's CUDA 13.5 nightly base:

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.cuda --target rubin \
    --build-arg BASE_IMAGE=vllm/vllm-openai:cu135-nightly \
    -t vllm-omni:cu135-nightly .
```

The Rubin target retains the base runtime and skips release-specific native extension rebuilds.
The Rubin target also skips the release cuDNN preload, telemetry repair, and
Python symlink steps. It retains the base image's cuDNN runtime, whose model
output quality requires separate qualification. The release workaround for
cuDNN 9.24 and Torch 2.14 does not qualify this experimental image.

Both CUDA Dockerfiles pin the same base image by digest and verify the
installed vLLM version and source revision. Two build arguments are kept
separate: `VLLM_CUDA_WHEEL_VARIANT` (default `cu132`) selects the vLLM wheel
index, and `TORCH_BACKEND` (default `cu132`) selects the PyTorch build that
replaces the base image's `cu130` PyTorch. The build fails if the installed
PyTorch is not from `TORCH_BACKEND`. LMCache remains pinned and is rebuilt
against the installed PyTorch; the normal dependency solve checks package
consistency. These images have not yet been built or validated with vLLM
0.35.0:

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.ci -t vllm-omni-cuda-ci .
```

#### Launch the docker image

##### Launch with OpenAI API Server

!!! note
    The model `Qwen/Qwen3-Omni-30B-A3B-Instruct` requires significant GPU memory. The example below has been verified on 2 x H100's.

```bash
docker run --runtime nvidia --gpus 2 \
  -v ${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  -p 8091:8091 \
  --ipc=host \
  vllm-omni-cuda \
  vllm serve --omni --model Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8091
```

By default, this mounts `$HOME/.cache/huggingface` as the model cache directory. To use a custom location, set the `HF_HOME` environment variable before running the command (e.g., `export HF_HOME=/data/models`).

##### Launch with interactive session for development

```bash
docker run --runtime nvidia --gpus all -it --rm \
  -v ${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  -p 8091:8091 \
  --ipc=host \
  --entrypoint bash \
  vllm-omni-cuda
```

# --8<-- [end:build-docker]
