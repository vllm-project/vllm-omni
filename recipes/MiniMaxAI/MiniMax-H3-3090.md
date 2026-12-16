# MiniMax-H3 Ref2VA on one RTX 3090

Generate audio and video from one reference image on a 24 GiB RTX 3090. This recipe pairs the unpruned Comfy-Org INT8 ConvRot DiT and Qwen3-VL encoder with the LightX2V Turbo v1.2 eight-step LoRA. The adapter needs the full AdaLN projections.

## Download the weights

Run these commands from the repository root after [installing vLLM-Omni](MiniMax-H3.md#prerequisites). Allow about 74 GB for downloads. Keep the native processor, tokenizer, model configs and VAEs. The server reads the two Comfy files directly.

```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir ./h3-base \
  --include model_index.json --include Ref2VA/model_index.json \
  --include Ref2VA/transformer/config.json --include Ref2VA/text_encoder/config.json \
  --include 'Ref2VA/processor/*' --include 'Ref2VA/tokenizer/*' \
  --include 'Ref2VA/video_vae/*' --include 'Ref2VA/audio_vae/*'
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors --local-dir ./comfy
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors --local-dir ./turbo
```

## Start the server

Use one GPU and TP=1 for both components. DiT weights stream from the memory-mapped file through distributed layerwise offload. The encoder loader fuses QKV and gate/up weights and scales in host memory. The test machine had 64 GB of RAM. Run one request at a time and leave room for the page cache.

```bash
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400
export PYTORCH_ALLOC_CONF=expandable_segments:True
vllm serve "$PWD/h3-base" --omni --task-type ref2va --trust-remote-code \
  --host 127.0.0.1 --port 8000 --num-gpus 1 --enforce-eager \
  --vae-use-tiling --diffusion-attention-config.default.backend FLASH_ATTN \
  --additional-config '{
    "minimax_h3_comfy_int8": {
      "transformer": "./comfy/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
      "text_encoder": "./comfy/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    }
  }' \
  --diffusion-offload-config '{
    "mode": "layer", "components": ["dit", "text_encoder"], "pin_memory": false,
    "layer_options": {"dit": {"weight_transfer": "allgather"}}
  }' \
  --lora-backend peft --max-cpu-loras 1 \
  --lora-path "$PWD/turbo/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors" \
  --init-timeout 1800 --stage-init-timeout 1800
```

Omit the `text_encoder` field only if you already have the native encoder weights. Do not combine these pre-quantized files with an online quantization override, a second transformer checkpoint or H3 file-backed offload.

## Generate a five-second clip

In a second terminal at the repository root, submit the [rabbit image](../../tests/assets/wan22_i2v/rabbit.png) with video shift 12 and audio shift 3. Longer clips, more references or larger frames can exceed 24 GiB.

```bash
LORA="$PWD/turbo/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"
curl --fail-with-body http://127.0.0.1:8000/v1/videos/sync \
  -F 'input_reference=@tests/assets/wan22_i2v/rabbit.png;type=image/png' \
  --form-string 'prompt=The rabbit from image 1 twitches its ears and looks around. The camera slowly pulls back. Soft wind and birdsong.' \
  -F aspect_ratio=16:9 -F width=1344 -F height=768 -F fps=24 -F seed=1101 \
  -F num_inference_steps=8 -F flow_shift=12 \
  --form-string 'extra_params={"task":"ref2va","duration":5,"audio_flow_shift":3.0}' \
  --form-string "lora={\"name\":\"h3-turbo12\",\"path\":\"$LORA\",\"scale\":1.0}" \
  -o rabbit.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,duration,channels rabbit.mp4
```
