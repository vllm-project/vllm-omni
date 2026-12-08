# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Watermark request metrics for outputs watermarked after generation."""

from collections.abc import Collection, Iterable, Mapping
from enum import Enum

from vllm.logger import init_logger

from vllm_omni.metrics import OmniPrometheusMetrics

logger = init_logger(__name__)


class WatermarkStatus(Enum):
    """Statuses of for post processing watermarkers; this is all of the statuses in
    vllm:watermark_requests, plus NO_MEDIA, which indicates that no output media
    was available to watermark.

    See: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py#L652
    """

    WATERMARKED = "watermarked"
    SKIPPED = "skipped"
    NOT_WATERMARKED = "not_watermarked"
    NO_MEDIA = "no_media"


def count_watermark_status(
    request_ids: Iterable[str],
    *,
    prom_metrics: OmniPrometheusMetrics | None,
    modalities: Collection[str],
    request_watermarking: Mapping[str, bool],
    watermark_results: Mapping[str, WatermarkStatus],
) -> None:
    """Count each request's watermark status once per applicable modality."""
    if prom_metrics is None:
        logger.warning_once("No Prometheus metrics instance available; watermarking metrics won't be updated.")
        return
    for request_id in request_ids:
        should_watermark = request_watermarking.get(request_id)
        # Released requests (e.g. client aborts) can still have late outputs, so we never count them.
        if should_watermark is not None:
            if should_watermark:
                # If we have no result, it's because we had no media to watermark
                # TODO: Make this settable per modality after refactoring watermark_outputs
                status = watermark_results.get(request_id, WatermarkStatus.NO_MEDIA)
            else:
                status = WatermarkStatus.NOT_WATERMARKED
            # Update the applicable modalities
            for modality in modalities:
                prom_metrics.count_request_watermark_status(modality, status.value)
