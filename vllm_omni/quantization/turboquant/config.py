# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration for the standalone TurboQuant reference codec."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TurboQuantConfig:
    """Bit widths include the optional QJL bit, but exclude scales and padding.

    Fractional widths assign the higher precision to the top fraction of
    channels by variance. The optional key guard uses the uncentered fourth
    moment divided by the squared second moment (about 3 for Gaussian keys).
    """

    bit_width: float = 3.5
    use_qjl: bool = True
    outlier_fraction: float | None = None
    qk_norm_v_only: bool = True
    key_kurtosis_threshold: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.bit_width not in (2, 2.5, 3, 3.5, 4):
            raise ValueError("bit_width must be 2, 2.5, 3, 3.5 or 4 (including the QJL bit)")
        if not isinstance(self.use_qjl, bool) or not isinstance(self.qk_norm_v_only, bool):
            raise TypeError("use_qjl and qk_norm_v_only must be booleans")
        fraction = self.bit_width % 1
        if self.outlier_fraction is None:
            object.__setattr__(self, "outlier_fraction", fraction)
        elif self.outlier_fraction != fraction:
            raise ValueError(f"bit_width {self.bit_width} requires outlier_fraction={fraction}")
        threshold = self.key_kurtosis_threshold
        if threshold is not None and (not isfinite(threshold) or threshold < 1):
            raise ValueError("key_kurtosis_threshold must be finite and at least 1")
        if type(self.seed) is not int or not 0 <= self.seed < 2**30:
            raise ValueError("seed must be an integer in [0, 2**30)")

    def resolve_groups(self, head_dim: int) -> tuple[tuple[int, int], ...]:
        """Resolve (channel count, bits) in descending precision order."""
        if type(head_dim) is not int or head_dim <= 0:
            raise ValueError("head_dim must be a positive integer")
        low = int(self.bit_width)
        if not self.outlier_fraction:
            return ((head_dim, low),)
        high_count = head_dim * self.outlier_fraction
        if high_count != int(high_count):
            raise ValueError("head_dim cannot represent the requested bit_width exactly")
        n = int(high_count)
        return ((n, low + 1), (head_dim - n, low))
