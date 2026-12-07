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


def count_finished_requests_watermark_status(
    prom_metrics: OmniPrometheusMetrics | None,
    modalities: Collection[str],
    request_watermarking: Mapping[str, bool],
    finished_request_ids: Iterable[str],
    watermarked_request_ids: Collection[str],
    failed_request_ids: Collection[str],
) -> None:
    """Count the watermark status of each request in a batch that finished, once per modality."""
    if prom_metrics is None:
        logger.warning_once("No Prometheus metrics instance available; watermarking metrics won't be updated.")
        return

    status: WatermarkStatus
    for request_id in finished_request_ids:
        should_watermark = request_watermarking.get(request_id)
        # Released requests (e.g. client aborts) can still have late outputs; never count them.
        if should_watermark is not None:
            if not should_watermark:
                status = WatermarkStatus.NOT_WATERMARKED
            elif request_id in failed_request_ids:
                status = WatermarkStatus.SKIPPED
            elif request_id in watermarked_request_ids:
                status = WatermarkStatus.WATERMARKED
            else:
                # The watermarker didn't run because no media was provided
                status = WatermarkStatus.NO_MEDIA
            # Update the applicable modalities
            for modality in modalities:
                prom_metrics.count_request_watermark_status(modality, status.value)
