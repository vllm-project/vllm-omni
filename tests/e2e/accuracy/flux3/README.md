# FLUX.3 online MXFP8 accuracy

This test generates fresh BF16 and online MXFP8 FLUX.3 Image Klein outputs in separate processes with the same model snapshot and text-to-image request: 512 × 512, 16 steps, seed 42. It saves both RGB images in PNG format, subprocess logs and RGB SSIM/PSNR in a unique directory under `tests/e2e/accuracy/artifacts/flux3_mxfp8/`. The reference is vLLM-Omni with MXFP8 disabled; this does not establish parity with an independent implementation. Image-conditioned paths and other hardware are not covered.

On an RTX 5090 with model access and the project's accuracy test dependencies installed:

```bash
export FLUX3_MODEL=/path/to/a/complete/flux-3-image-klein-snapshot
pytest -sv tests/e2e/accuracy/flux3/test_flux3_mxfp8.py \
  -m 'full_model and diffusion and RTX5090 and cards_1' --run-level full_model
```

Without selected bounds, the test saves measurements then reports a calibration skip. To apply a selected gate, set both `FLUX3_MXFP8_MIN_SSIM` and `FLUX3_MXFP8_MIN_PSNR` before running the same command. Gate values apply only to the validated workload and environment. The model may also be provided through the authenticated Hugging Face cache by leaving `FLUX3_MODEL` unset.

This case is not yet scheduled in Buildkite: the RTX 5090 evaluation environment has no matching preset in the CUDA accuracy lanes, and its thresholds require selection and broader calibration. A calibration skip is not a pass.
