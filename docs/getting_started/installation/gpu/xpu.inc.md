<!-- markdownlint-disable MD001 MD025 -->

# --8<-- [start:requirements]

- GPU: Validated on Intel® Arc™ B-Series.

# --8<-- [end:requirements]

# --8<-- [start:set-up-using-python]

vLLM-Omni currently recommends using the Docker image setup steps below.

# --8<-- [start:pre-built-wheels]

#### Installation of vLLM

vLLM-Omni is built on vLLM. The XPU builds of vLLM and PyTorch are not on PyPI,
and `requirements/xpu.txt` does not install them. Install vLLM for XPU first,
following the
[vLLM XPU installation guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/getting_started/installation/gpu.xpu.inc.md)
for vLLM 0.34.0, the release the published 0.34.0 XPU wheel below is built
for, including the oneAPI runtime packages it lists for XPU graph support.
A source checkout of this branch instead targets a vLLM `main` commit, built
from source over that runtime; see the source and Docker build instructions below.

#### Installation of vLLM-Omni

Install the 0.34.0 XPU wheel after installing the matching vLLM XPU runtime:

```bash
uv pip install 'vllm-omni==0.34.0+xpu' --extra-index-url https://wheels.vllm.ai/omni/v0.34.0/xpu \
  --excludes <(printf 'torch\ntriton-xpu\n')
```

`--excludes` keeps the PyTorch and Intel runtime packages from the vLLM XPU
install; without it, `uv` re-resolves `torch` and can downgrade them.

Nightly wheels use `https://wheels.vllm.ai/omni/nightly/xpu` and require a
matching development runtime.

# --8<-- [end:pre-built-wheels]

# --8<-- [start:build-wheel-from-source]

This checkout targets vLLM `main` at commit
`f7096899436ed16da368e23166aa175aab414acc` (version `0.36.0rc1.dev902`); it does not
import on vLLM 0.36.0 or earlier.
Start from a Python 3.12 environment that
has the vLLM 0.34.0 XPU runtime installed as described above. That runtime
ships the same Torch 2.15.0+xpu and Triton 3.9.0+xpu that this vLLM
requires.

No XPU wheel is published for this commit, so build vLLM from source first:

```bash
git clone https://github.com/vllm-project/vllm.git /tmp/vllm
git -C /tmp/vllm checkout --detach f7096899436ed16da368e23166aa175aab414acc
VLLM_TARGET_DEVICE=xpu uv pip install --no-build-isolation \
  --excludes <(printf 'torch\ntriton\ntriton-xpu\n') \
  --find-links https://vllm-project.github.io/vllm-xpu-kernels/whl/vllm-xpu-kernels/ \
  /tmp/vllm
```

For development or Gradio demos, run from the Omni repository root. The
command keeps that vLLM build in the same solve as Omni's dependencies:

```bash
python tools/build_gradio_pillow13.py --output-dir /tmp/gradio-pillow13
VLLM_OMNI_TARGET_DEVICE=xpu uv pip install --no-build-isolation \
  --excludes <(printf 'torch\ntriton\ntriton-xpu\n') \
  --find-links https://vllm-project.github.io/vllm-xpu-kernels/whl/vllm-xpu-kernels/ \
  --extra-index-url https://download.pytorch.org/whl/xpu \
  --index-strategy unsafe-first-match \
  'vllm==0.36.0rc1.dev902' -e '.[dev,demo]' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
uv pip check
python -c 'import vllm, vllm._version as v; print(vllm.__version__, v.__commit_id__)'
```

The last command should print `0.36.0rc1.dev902+gf70968994 gf70968994`. `--excludes` leaves the
installed PyTorch and Triton builds in place.

Keep the upstream PyTorch and Triton packages paired. See the
[source dependency instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/#source-development-and-demo-dependencies)
for the temporary Gradio backport's provenance and qualification limits.
XPU runtime acceptance remains pending.

# --8<-- [end:build-wheel-from-source]

# --8<-- [start:build-docker]

#### Build docker image

The Dockerfile targets vLLM `0.36.0rc1.dev902` at commit
`f7096899436ed16da368e23166aa175aab414acc`, the same revision the CUDA and ROCm
builds use. It starts from upstream's XPU image of that revision, which supplies
the XPU runtime (Python 3.14, PyTorch, Triton, oneCCL and vLLM), and installs
Omni's dependencies on top. The base's vLLM, PyTorch and Triton packages are
kept, and the older `triton-xpu` package is not installed. The build fails
unless the installed vLLM is an XPU build of that version at the pinned commit.
This check needs no XPU device.

To target a different vLLM release, pass `--build-arg VLLM_VERSION=<tag>` and
`--build-arg VLLM_COMMIT=<full commit>` together. Upstream publishes no XPU
image for this development commit, so build the base from upstream's own
Dockerfile first and point the build at it. Clone with tags, because vLLM derives
its version from them:

```bash
git clone https://github.com/vllm-project/vllm /tmp/vllm
git -C /tmp/vllm checkout --detach f7096899436ed16da368e23166aa175aab414acc
DOCKER_BUILDKIT=1 docker build -t vllm-openai-xpu:local --target vllm-openai \
  -f /tmp/vllm/docker/Dockerfile.xpu /tmp/vllm
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.xpu -t vllm-omni-xpu --shm-size=4g \
  --build-arg VLLM_BASE=vllm-openai-xpu:local .
```

#### Launch the docker image

##### Launch with OpenAI API Server

```bash
docker run -it -d --shm-size 10g \
  --name {container_name} \
  --net=host \
  --ipc=host \
  --privileged \
  -v /dev/dri/by-path:/dev/dri/by-path \
  --device /dev/dri:/dev/dri \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  vllm-omni-xpu \
  --model Qwen/Qwen2.5-Omni-3B --port 8091
```

# --8<-- [end:build-docker]

# --8<-- [start:pre-built-images]

Pre-built XPU images are published to Docker Hub as
[`vllm/vllm-omni-xpu`](https://hub.docker.com/r/vllm/vllm-omni-xpu) (x86_64):

- `latest` and `v<version>`: releases
- `nightly` and `nightly-<commit>`: builds of the latest main branch

Run them with the same `docker run` options as the locally built image above,
replacing `vllm-omni-xpu` with `vllm/vllm-omni-xpu:v0.34.0`.

# --8<-- [end:pre-built-images]
