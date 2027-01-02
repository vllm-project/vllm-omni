<!-- markdownlint-disable MD001 MD025 -->

# --8<-- [start:requirements]

- GPU: Validated on gfx942 (It should be supported on the AMD GPUs that are supported by vLLM.)

# --8<-- [end:requirements]

# --8<-- [start:set-up-using-python]

For ROCm, vLLM-Omni currently recommends the setup steps through Docker Images.

vLLM-Omni depends on the matching major/minor release of vLLM. This source
checkout targets vLLM 0.36.0. The Dockerfile builds the target vLLM from
source using the digest-pinned `vllm/vllm-openai-rocm:v0.34.0` base image.
Omni model validation on this ROCm runtime is pending.
The pre-built Omni wheel instructions below retain the published 0.30.0
release with its matching vLLM dependency.

The Dockerfile's `BASE_IMAGE` pin applies only to Docker builds. The
`vllm-omni` package does not install vLLM as a dependency, so non-Docker source
installs must install the matching ROCm vLLM release explicitly before
installing vLLM-Omni, as shown below.

# --8<-- [start:pre-built-wheels]

#### Installation of vLLM

Legacy v0.30.0 only. For v0.36.0, use the tagged Docker source build below;
starting with [upstream vLLM v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0#before-you-upgrade),
upstream no longer publishes ROCm 7.2 Python 3.12 wheel artifacts.

vLLM-Omni is built based on vLLM. Please install it with command below.

```bash
uv pip install vllm==0.30.0+rocm723 --extra-index-url https://wheels.vllm.ai/rocm/0.30.0/rocm723
```

#### Installation of vLLM-Omni

```bash
# we need to add --no-build-isolation as the torch
# is not obtained from pypi, we have to install using the
# torch installed in our environment
uv pip install vllm-omni==0.30.0

# Optional if want to run Qwen3 TTS
uv pip uninstall onnxruntime # should be removed before we can install onnxruntime-rocm
uv pip install onnxruntime-rocm
```

# --8<-- [end:pre-built-wheels]

# --8<-- [start:build-wheel-from-source]

#### Installation of vLLM

Build vLLM from the official 0.36.0 source tag using upstream's matching
ROCm/PyTorch requirements, or use the Docker source build below. Older ROCm
wheels do not provide the 0.36 APIs used by this checkout.
ROCm runtime validation remains pending.

#### Installation of vLLM-Omni

Since vllm-omni is rapidly evolving, it's recommended to install it from source

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=rocm uv pip install -e .
# OR
uv pip install -e . --no-build-isolation
```

For source development or Gradio demos, include the temporary Gradio backport
in the normal install while retaining the ROCm target:

```bash
python tools/build_gradio_pillow13.py --output-dir /tmp/gradio-pillow13
VLLM_OMNI_TARGET_DEVICE=rocm uv pip install --no-build-isolation -e '.[dev,demo]' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
uv pip check
```

See the [source dependency instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/#source-development-and-demo-dependencies)
for provenance and qualification limits. ROCm runtime acceptance remains pending.

<details><summary>(Optional) Installation of vLLM from source</summary>
If you want to check, modify or debug with source code of vLLM, install the library from source with the following instructions:

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout v0.36.0
python3 -m pip install -r requirements/rocm.txt
python3 setup.py develop
```

# --8<-- [end:build-wheel-from-source]

# --8<-- [start:build-docker]

#### Build docker image

The Dockerfile starts from the published `vllm/vllm-openai-rocm:v0.34.0`
image, pinned by digest. The default `USE_NIGHTLY_BUILD=1` builds vLLM from
release commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`.
Its development dependency install builds the hash-pinned temporary Gradio
source backport and installs the resulting local wheel with the normal resolver.
ROCm model validation remains pending.

Use Docker Engine 23.0 or newer. The `vllm/vllm-openai-rocm:v0.34.0` base
image uses zstd-compressed layers, which Docker 20.10 downloads but fails to
register (`failed to register layer: ... unexpected EOF`), and the Dockerfile
uses `COPY --link`.

```bash
git clone --depth 1 --branch v0.36.0 https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm -t vllm-omni-rocm .
```

To select the upstream ROCm base explicitly, pass `BASE_IMAGE`:

```bash
DOCKER_BUILDKIT=1 docker build \
  -f docker/Dockerfile.rocm \
  --build-arg BASE_IMAGE=vllm/vllm-openai-rocm:v0.34.0 \
  -t vllm-omni-rocm .
```

#### Launch the docker image

##### Launch with OpenAI API Server

```bash
docker run --rm \
--group-add=video \
--ipc=host \
--cap-add=SYS_PTRACE \
--security-opt seccomp=unconfined \
--device /dev/kfd \
--device /dev/dri \
-v ~/.cache/huggingface:/root/.cache/huggingface \
--env "HF_TOKEN=$HF_TOKEN" \
-p 8091:8091 \
--ipc=host \
vllm-omni-rocm \
--model Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8091
```

##### Launch with interactive session for development

```bash
docker run --rm -it \
--network=host \
--group-add=video \
--ipc=host \
--cap-add=SYS_PTRACE \
--security-opt seccomp=unconfined \
--device /dev/kfd \
--device /dev/dri \
-v <path/to/model>:/app/model \
-v ~/.cache/huggingface:/root/.cache/huggingface \
--entrypoint bash \
vllm-omni-rocm
```

# --8<-- [end:build-docker]

# --8<-- [start:pre-built-images]

vLLM-Omni offers an official docker image for deployment. These images are built on top of vLLM docker images and available on Docker Hub as [vllm/vllm-omni-rocm](https://hub.docker.com/r/vllm/vllm-omni-rocm/tags). The version of vLLM-Omni indicates which release of vLLM it is based on.

These prebuilt examples are for v0.28.0 only. For v0.36.0, build from the
release tag as shown above. See [#7405](https://github.com/vllm-project/vllm-omni/issues/7405)
for prebuilt image availability.

#### Launch vLLM-Omni Server

Here's an example deployment command that has been verified on 2 x MI300's:

```bash
docker run --rm \
  --group-add=video \
  --ipc=host \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device /dev/kfd \
  --device /dev/dri \
  -v <path/to/model>:/app/model \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  -p 8091:8091 \
  vllm/vllm-omni-rocm:v0.28.0 \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

#### Launch an interactive terminal with prebuilt docker image

If you want to run in dev environment you can launch the docker image as follows:

```bash
docker run --rm -it \
  --network=host \
  --group-add=video \
  --ipc=host \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device /dev/kfd \
  --device /dev/dri \
  -v <path/to/model>:/app/model \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  --entrypoint bash \
  vllm/vllm-omni-rocm:v0.28.0
```

# --8<-- [end:pre-built-images]
