# MiniMax-H3 Video VAE decoder controls: T2VA20 evidence

Current produced-media precision evidence uses the complete latent from T2VA with 20 DiT steps and the prompt `Two red balloons float up past a brick building at dawn.` The matching historical generation is reused with its original source identity; decoder parameter comparisons run on source `b5cc9852776b8019988f0bf9ef672698ff18c1b7`. The full input is `[1,24,87,30,54]` FP32 without prefix or spatial cropping. All outputs contain 294 frames at 864×480 and 24 fps.

The model is original FL2VA with FP16 decoder autocast and native stacking. The primary window uses the same eight Ascend 910B4-1 cards. One warmup is excluded and three synchronized hot Video VAE decode calls are retained per configuration, taking the slowest rank per call. Loading, DiT, audio, CPU copies, hashing, diagnostics and media encoding are outside the timer.

## Precision and parameter meaning

`video_vae_decode.tile_batch_size` limits tile packing independently of latent sample batch. At the same 256/16 geometry, active K2 and K4 use different effective batches/waves, yet match the native reference in complete pre-quantization FP32 bytes, all 18 chunk identities, RGB and all 136 tile input/output identities. Each configuration has two independent precision repeats with identical raw bytes, including signed zero. This establishes the measured model/shape/dtype/topology/K envelope; it is not a proof for all positive K, all shapes or other backends.

`tile_size` and `tile_min_overlap` alter spatial geometry and can change decoded pixels. They are lossy tuning options. The following independent comparisons use packing OFF:

| Change | Reference mean (s) | Candidate mean (s) | Speedup | Latency reduction | PSNR (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| overlap 64→16, tile 256 | 3.656545 | 2.072179 | 1.764590× | 43.329597% | 48.053801 | 0.995137 |
| tile 256→192, overlap 64 | 3.656545 | 3.315529 | 1.102854× | 9.326176% | 39.897588 | 0.976664 |

Metrics cover all 294 aligned raw lossless RGB frames in explicit RGB/gbrp channels without cropping or resizing. Previews are separate lossy H.264 copies and are not metric inputs. Both geometry cases pass the predeclared three-repeat separation and 3×range gate; reference GEMM and monotonic-drift checks do not trigger the conditional A/B/A rerun. These are fixed-workload results within the measured window, not universal quality acceptance or cross-shape/long-term stability. Smaller tiles show local brightness/texture differences.

No cross-chunk stable speedup or whole-inference speedup is declared. Increasing the packing limit is not guaranteed to reduce latency: K2/K4 take 1.857106/1.869997 seconds in this window.

## Native-group mechanism

Whole native groups retain membership and member order. Sensitive projections keep their original GEMM shapes and effective autocast operands, and temporal merging follows the native computation. For the real-arithmetic linear map:

```math
L(\operatorname{cat}_b(X_1,\ldots,X_K))=\operatorname{cat}_b(L(X_1),\ldots,L(X_K)).
```

This mathematical relation alone does not prove floating-point bit equality. Original group/shape preservation and actual raw-output comparisons provide the measured evidence. Bindings restore in `finally`; unsupported groups and plans with no packing gain retain native execution. The NPU recipe remains authoritative for defaults, supported models and the decoder-instance single-flight contract.

## Full-input historical replacements

The previous one/two-card 39-frame checks are rerun with the same complete T2VA20 input under the measured source, covering default, equivalent JSON, batch JSON and geometry JSON. Precision is judged against the same-topology native reference.

| Topology | Default / equivalent JSON / batch JSON | Geometry 288/16 vs 256/64 | Frames |
| --- | --- | --- | ---: |
| P1 | Complete FP32/RGB byte equality; two independent repeats | PSNR 45.087607 dB / SSIM 0.990669 | 294 |
| P2 | Complete FP32/RGB byte equality; two independent repeats | PSNR 45.087579 dB / SSIM 0.990669 | 294 |

P1/P2 equivalent/batch cases retain native fallback execution. They do not establish active packing or bit equality across topologies. Actual tensors, media, rank records and the replacement index are published with the current report.

The old 30-configuration fixture campaign used periodic extension/cropping and per-sample offsets. Its exact modified-input matrix remains an engineering audit in the previous Git revision; it was not rerun or relabeled as current T2VA20 produced-media evidence. Current output/material claims use the 13 complete-input configurations above. Functional regression records remain separate from produced-media claims.

## Evidence and reproduction

- [Current report](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/report.md).
- [Evidence ZIP, without video files](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/pr10256-parameter-claims-evidence.zip); [reproduction instructions](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/REPRODUCTION.md).
- [Complete FP32 tensors and lossless masters](https://github.com/number1roy/vllm-omni-test-result/releases/tag/pr10256-t2va20-parameter-claims-20261201); [tensor mapping](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/tensor-index.json); [media mapping](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/media-index.json).
- [Historical replacement index](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/history-replacement-index.json); [download checksums](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/SHA256SUMS).

| Viewing copy | Full preview (<10 MB) | Lossless master |
| --- | --- | --- |
| P8 native 256/64 | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/native-default-preview.mp4) (979,962 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/native-default-lossless.mp4) |
| P8 native 256/16 / K2 / K4 | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/native-overlap-preview.mp4) (993,456 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/native-overlap-lossless.mp4) |
| P8 native 192/64 | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/native-tile-size-preview.mp4) (1,381,254 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/native-tile-size-lossless.mp4) |
| P1 default / equivalent / batch | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/historical-p1-default-preview.mp4) (983,550 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/historical-p1-default-lossless.mp4) |
| P1 geometry 288/16 | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/historical-p1-geometry-json-preview.mp4) (1,040,107 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/historical-p1-geometry-json-lossless.mp4) |
| P2 default / equivalent / batch | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/historical-p2-default-preview.mp4) (984,871 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/historical-p2-default-lossless.mp4) |
| P2 geometry 288/16 | [MP4](https://github.com/number1roy/vllm-omni-test-result/raw/refs/heads/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/historical-p2-geometry-json-preview.mp4) (1,041,213 bytes) | [RGB MP4](https://github.com/number1roy/vllm-omni-test-result/releases/download/untagged-0bc9c4469ef55aeb4efa/historical-p2-geometry-json-lossless.mp4) |

[Overlap paired frames](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/native-overlap-paired-frames.png) · [Tile-size paired frames](https://github.com/number1roy/vllm-omni-test-result/blob/main/PR-10256-Configure-MiniMax-H3-decode-tiles-and-preserve-native-groups/parameter-claims-20261201/native-tile-size-paired-frames.png).

The metadata package contains the complete latent once, exact scripts, source/model signatures, every rank's timing/diagnostic records, full-frame quality and checksum mappings. Videos, raw RGB and decoded FP32 payloads are excluded. Complete FP32 tensors and lossless video masters are separate downloads; weights and the recorded runtime are external dependencies. Reproduction uses a fresh experiment directory and exclusive device leases. Prior records retain their original source/window identities and are superseded as current media/precision references.

Ten CPU experimental tests pass, with existing test files unchanged. Experimental code Direct scores are 90 initially and 95 finally; the code-and-evidence score is 97. These scores apply to the experimental harness and evidence, not the entire PR. All 13 owned NPU launchers exited 0 and released their resources. This documentation update does not change numerical implementation or tests.
