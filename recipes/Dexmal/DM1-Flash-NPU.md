# DM1-Flash for PiperX on one Ascend 950DT

Replay the synthetic three-camera observation from
[Dexmal/DM1-Flash](https://huggingface.co/Dexmal/DM1-Flash) with robot control
disconnected. This exercises the same [OpenPI request and response](DM1-Flash-H200.md#openpi-request-and-response)
as the H200 recipe. The policy runs in Non-Thinking mode and accepts one
observation at a time.

## Tested environment

This experimental replay used CANN 9.2.2 on Linux aarch64, Python 3.12,
torch and torch_npu 2.13.0, vLLM 0.36.0, vllm-ascend 0.35.0rc1,
transformers 5.19.0 and openpi-client 0.1.2.

The [general Ascend installation guide](../../docs/getting_started/installation/npu.md)
uses different versions. The test environment loaded vLLM without resolving
its torch 2.14 dependency. It also skipped the vllm-ascend imports for GDN,
Qwen3.5 and DFlash when `fla_npu` was unavailable. These local workarounds
are outside vLLM-Omni. A clean install of this combination is unverified.

## Start the server

Run from a DM1-Flash checkout of vLLM-Omni with the Hugging Face CLI installed.
Select one available 950DT device. The deployment uses BF16 projections,
FP32 flow updates and ten flow-matching steps.

```bash
export MODEL="$PWD/dm1-flash"
hf download Dexmal/DM1-Flash --revision 2a7f293546d01119acc4af112e8034aa9ce34a82 --local-dir "$MODEL"
ASCEND_RT_VISIBLE_DEVICES=0 python -m vllm_omni.entrypoints.cli.main serve "$MODEL" --omni \
  --deploy-config vllm_omni/deploy/dm1_flash.yaml --host 127.0.0.1 --port 8000 --disable-log-stats --dtype bfloat16
```

## Check the actions

In a second terminal in the same checkout, use the vLLM environment with
pytest, Pillow, NumPy and the [OpenPI client](https://github.com/Physical-Intelligence/openpi/tree/main/packages/openpi-client).

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
DM1_CHECKPOINT="$PWD/dm1-flash" DM1_ENDPOINT=ws://127.0.0.1:8000/v1/realtime/robot/openpi \
  python -m pytest --noconftest -o addopts= -q -s -m "full_model and diffusion and npu and A5" \
  tests/e2e/online_serving/test_dm1_flash_openpi.py
```

The test checks that the server rejects Thinking mode without returning actions.
It then sends the same observation twice with seed 42. Both responses must
contain 50 finite dual-arm targets of width 14 and agree within an absolute
tolerance of `1e-5`. This replay does not validate physical robot motion.
