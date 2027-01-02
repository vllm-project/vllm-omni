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

## Run the release regression

Start with an empty model directory and download these pinned revisions.
Use the [B300 recipe](../../../../recipes/SandAI/MAGI-2/MAGI-2-B300.md#online-serving)
to start the server with `/models/MAGI-2` on the target hardware.

```bash
model=/models/MAGI-2
hf download sand-ai/MAGI-2 --revision b2622a9d6c127c66ca73d28a73fdd7050f9e171c --local-dir "$model/base"
hf download sand-ai/MAGI-2-TurboVAED --revision e71461270f40d2d3f0105961213ba959e06d668b --local-dir "$model/turbo_vae"
hf download Qwen/Qwen3.5-27B --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir "$model/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --local-dir "$model/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --revision 5950873f1bca6d105fb873af8b68f43b05380093 --local-dir "$model/ear_vae"
```

With Python, `requests` and `ffprobe` installed, run from the repository root.
The runner checks that each MP4 decodes to 250 frames at 1280x720 and 25 fps
and contains 10 seconds of decoded 44.1 kHz stereo audio within 100 ms.
The output directory must be new.

```bash
python tests/e2e/accuracy/magi2/run_regression.py /tmp/magi2-baseline
```

Use `--server-url` for a server on a different address and `--case D01`
to run a single case. The runner uses the model served by the given API,
so use the pinned download above for both baseline and candidate runs.

To check MP4 bytes, generate a baseline on your known-good vLLM-Omni revision,
then keep the checkpoint, server settings, hardware and encoder setup fixed
when running the candidate. Encoding changes can affect MP4 bytes.

```bash
python tests/e2e/accuracy/magi2/run_regression.py /tmp/magi2-candidate --reference-dir /tmp/magi2-baseline
```
