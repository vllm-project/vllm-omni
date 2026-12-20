#!/usr/bin/env bash
set -euo pipefail

output="${1:?Usage: bash request_single_card.sh /absolute/video.mp4 [num_frames]}"
frames="${2:-25}"
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
root="$(dirname -- "$repo")"
model="${VIDU_MODEL_ROOT:-/tmp/vidu-refiner-comm-model}"
if [[ -z "${VIDU_MODEL_ROOT:-}" && ! -f "$model/model_index.json" ]]; then
  model="$root/models/Vidu-S3-Avatar-Mini"
fi
assets="${VIDU_ASSETS:-$root/Vidu-S3-reference/assets}"
prompt="$(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])), ensure_ascii=False))' \
  "$assets/avatar_example_prompt.json")"
extra="$(python3 -c 'import json,sys; a,r=sys.argv[1:3]; print(json.dumps(dict(image_path=a+"/avatar_example_image.png", audio_path=a+"/avatar_example_audio.wav", backbone_resolution=r, video_codec_options=dict(preset="ultrafast", tune="zerolatency", threads="4"))))' \
  "$assets" "${VIDU_RESOLUTION:-512}")"
cd "$repo"
exec env -u LD_LIBRARY_PATH "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" \
  examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host "${VIDU_HOST:-127.0.0.1}" --port "${VIDU_PORT:-8000}" \
  --model "$model" \
  --prompt "$prompt" --fps 24 --num-frames "$frames" --seed 42 \
  --extra-params "$extra" --output "$output"
