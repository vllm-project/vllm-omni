# MAGI-2 video samples

Use [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) for new runs.
The inputs match the [SandAI sample files](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe/assets).
D01 and D02 use the first frames described in their prompts. D05 uses only a structured text prompt.

| Case | Prompt | First frame | Generated MP4 |
| --- | --- | --- | --- |
| D01 | [sample_000.txt](inputs/sample_000.txt) | [sample_000.jpeg](inputs/sample_000.jpeg) | [D01](videos/D01.mp4) |
| D02 | [sample_001.txt](inputs/sample_001.txt) | [sample_001.jpeg](inputs/sample_001.jpeg) | [D02](videos/D02.mp4) |
| D05 | [sample_enhanced_t2v.json](inputs/sample_enhanced_t2v.json) | — | [D05](videos/D05.mp4) |

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

The SandAI materials listed here are subject to the [MAGI Model Community
License Agreement](../../../../vllm_omni/diffusion/models/magi2/LICENSE) and [NOTICE](../../../../vllm_omni/diffusion/models/magi2/NOTICE).
Its use restrictions, Annex 1 (Acceptable Use Policy), and commercial terms
in Sections III and V.2 apply. Commercial use requires written authorization.

The MP4s came directly from the vLLM-Omni API at revision
`3be1ab7403a6b9046ee92294f8d0c1178917777f` using checkpoint revision
`6dd70cc13683a759fb31d996ea670884b77bc5f6`, BF16, FA4 and Turbo.
The four- and eight-B300 runs produced identical files
for these three requests. Each has 250 frames at 25 fps and 44.1 kHz stereo audio.

[Assemble the checkpoint and companion models](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md#prepare-the-checkpoint)
before starting the server.
The archived MP4s document the earlier revision. Check that the weight
revisions and inference settings match before expecting identical bytes.

Start the [eight-B300 server with a resident transformer](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md#online-serving).
From the repo root, use Bash, curl and jq to generate only the candidate.
The saved videos stay in `videos/`. If your checkout contains LFS pointers,
run `git lfs pull --include="tests/e2e/accuracy/magi2/videos/*.mp4"` first.

```bash
samples=tests/e2e/accuracy/magi2
url=http://127.0.0.1:8000/v1/videos

magi2_demo() {
  local tag=$1 prompt job id extra='{"resolution":"720p","aspect_ratio":"16:9"}'
  local -a image=()
  prompt=$(cat "$samples/$2") || return 1
  if [[ -n "${3:-}" ]]; then
    image=(-F "input_reference=@$samples/$3")
    extra='{"resolution":"720p","aspect_ratio":"16:9","first_frame":0}'
  fi
  job=$(curl -fsS "$url" --form-string "prompt=$prompt" "${image[@]}" \
    -F model=auto -F size=1280x720 -F seconds=10 -F fps=25 -F seed=42 \
    -F num_inference_steps=16 --form-string "extra_params=$extra") || return 1
  id=$(jq -er '.id' <<< "$job") || return 1
  while true; do
    job=$(curl -fsS "$url/$id") || return 1
    case $(jq -r '.status' <<< "$job") in
      queued|in_progress) sleep 3 ;;
      completed) curl -fsS "$url/$id/content" -o "$out/$tag.mp4"; return ;;
      *) printf '%s\n' "$job" >&2; return 1 ;;
    esac
  done
}

out=$(mktemp -d) &&
magi2_demo D01 inputs/sample_000.txt inputs/sample_000.jpeg &&
magi2_demo D02 inputs/sample_001.txt inputs/sample_001.jpeg &&
magi2_demo D05 inputs/sample_enhanced_t2v.json &&
printf 'Candidate videos in %s\n' "$out"
```

Compare the two files directly, for example `cmp "$samples/videos/D01.mp4" "$out/D01.mp4"`.
This checks the entire encoded file. Changes in encoding can also change its bytes.
