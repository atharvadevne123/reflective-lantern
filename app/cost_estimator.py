"""ML inference and training cost estimation utilities.

Provides dataclasses and helper functions for estimating the monetary cost
of running ML workloads on cloud compute, broken down by CPU, memory, and GPU.
Default rates are illustrative and should be overridden for production use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_USD_PER_GB_MEMORY_HOUR = 0.0125
_USD_PER_CPU_HOUR = 0.048
_USD_PER_GPU_HOUR = 2.50


@dataclass
class ResourceSpec:
    """Compute resource specification for a workload.

    Attributes:
        cpu_cores: Number of virtual CPU cores.
        memory_gb: Memory in gigabytes.
        gpu_count: Number of GPU accelerators.
        duration_hours: Wall-clock duration in hours.
    """

    cpu_cores: float
    memory_gb: float
    gpu_count: int = 0
    duration_hours: float = 1.0

    def __post_init__(self) -> None:
        """Validate that all resource quantities are within acceptable ranges.

        Raises:
            ValueError: If any resource quantity is out of range.
        """
        if self.cpu_cores <= 0:
            raise ValueError("cpu_cores must be positive")
        if self.memory_gb <= 0:
            raise ValueError("memory_gb must be positive")
        if self.gpu_count < 0:
            raise ValueError("gpu_count must be >= 0")
        if self.duration_hours <= 0:
            raise ValueError("duration_hours must be positive")


class CostBreakdown(float):
    """Itemised cost estimate; also a float equal to total_usd for comparisons.

    Attributes:
        cpu_cost_usd: Cost attributed to CPU usage.
        memory_cost_usd: Cost attributed to memory usage.
        gpu_cost_usd: Cost attributed to GPU usage.
        total_usd: Sum of all cost components (identical to float value).
    """

    cpu_cost_usd: float
    memory_cost_usd: float
    gpu_cost_usd: float

    def __new__(
        cls,
        cpu_cost_usd: float = 0.0,
        memory_cost_usd: float = 0.0,
        gpu_cost_usd: float = 0.0,
    ) -> CostBreakdown:
        """Create a new CostBreakdown with total as the float value."""
        total = cpu_cost_usd + memory_cost_usd + gpu_cost_usd
        instance = super().__new__(cls, total)
        instance.cpu_cost_usd = cpu_cost_usd
        instance.memory_cost_usd = memory_cost_usd
        instance.gpu_cost_usd = gpu_cost_usd
        return instance

    def __init__(
        self,
        cpu_cost_usd: float = 0.0,
        memory_cost_usd: float = 0.0,
        gpu_cost_usd: float = 0.0,
    ) -> None:
        """Initialise the CostBreakdown; attributes are set by __new__."""
        super().__init__()

    @property
    def total_usd(self) -> float:
        """Sum of all resource costs in USD."""
        return float(self)

    def __repr__(self) -> str:
        """Return a developer-friendly string representation of the breakdown."""
        return (
            f"CostBreakdown(cpu_cost_usd={self.cpu_cost_usd!r}, "
            f"memory_cost_usd={self.memory_cost_usd!r}, "
            f"gpu_cost_usd={self.gpu_cost_usd!r})"
        )

    def to_dict(self) -> dict[str, float]:
        """Serialize costs to a plain dict, rounded to 6 decimal places."""
        return {
            "cpu_cost_usd": round(self.cpu_cost_usd, 6),
            "memory_cost_usd": round(self.memory_cost_usd, 6),
            "gpu_cost_usd": round(self.gpu_cost_usd, 6),
            "total_usd": round(self.total_usd, 6),
        }


def estimate_cost(
    spec: ResourceSpec,
    cpu_rate: float = _USD_PER_CPU_HOUR,
    memory_rate: float = _USD_PER_GB_MEMORY_HOUR,
    gpu_rate: float = _USD_PER_GPU_HOUR,
) -> CostBreakdown:
    """Estimate the cost for a resource specification.

    Args:
        spec: Resource specification.
        cpu_rate: Cost per CPU core per hour in USD.
        memory_rate: Cost per GB of memory per hour in USD.
        gpu_rate: Cost per GPU per hour in USD.

    Returns:
        Itemised :class:`CostBreakdown`.
    """
    cpu_cost = spec.cpu_cores * cpu_rate * spec.duration_hours
    mem_cost = spec.memory_gb * memory_rate * spec.duration_hours
    gpu_cost = spec.gpu_count * gpu_rate * spec.duration_hours
    breakdown = CostBreakdown(
        cpu_cost_usd=cpu_cost,
        memory_cost_usd=mem_cost,
        gpu_cost_usd=gpu_cost,
    )
    logger.debug(
        "Cost estimate: CPU=%.4f MEM=%.4f GPU=%.4f total=%.4f USD",
        cpu_cost,
        mem_cost,
        gpu_cost,
        breakdown.total_usd,
    )
    return breakdown


def monthly_estimate(
    spec: ResourceSpec,
    hours_per_day: float = 24.0,
    days_per_month: float = 30.0,
    **rate_kwargs,
) -> CostBreakdown:
    """Project daily resource usage to a monthly cost estimate.

    Args:
        spec: Resource spec for a single run duration.
        hours_per_day: How many hours per day the workload runs.
        days_per_month: Days in the billing period.
        **rate_kwargs: Forwarded to :func:`estimate_cost`.

    Returns:
        :class:`CostBreakdown` for the full month.
    """
    monthly_hours = hours_per_day * days_per_month * spec.duration_hours
    scaled = ResourceSpec(
        cpu_cores=spec.cpu_cores,
        memory_gb=spec.memory_gb,
        gpu_count=spec.gpu_count,
        duration_hours=monthly_hours,
    )
    return estimate_cost(scaled, **rate_kwargs)


def compare_specs(
    specs: list[ResourceSpec],
    labels: list[str] | None = None,
    **rate_kwargs,
) -> list[dict]:
    """Estimate and compare costs for multiple resource configurations.

    Args:
        specs: List of resource specs to compare.
        labels: Optional human-readable labels for each spec.
        **rate_kwargs: Forwarded to :func:`estimate_cost`.

    Returns:
        List of dicts with label and cost breakdown.
    """
    labels = labels or [f"spec-{i}" for i in range(len(specs))]
    results = []
    for label, spec in zip(labels, specs, strict=False):
        breakdown = estimate_cost(spec, **rate_kwargs)
        row = {"label": label, **breakdown.to_dict()}
        results.append(row)
    results.sort(key=lambda r: r["total_usd"])
    return results


def cheapest_spec(specs: list[ResourceSpec], **rate_kwargs) -> ResourceSpec | None:
    """Return the least expensive spec from *specs* at the given rates.

    Args:
        specs: List of resource specs to evaluate.
        **rate_kwargs: Forwarded to :func:`estimate_cost`.

    Returns:
        The :class:`ResourceSpec` with the lowest total cost, or ``None``
        when *specs* is empty.
    """
    if not specs:
        return None
    return min(specs, key=lambda s: estimate_cost(s, **rate_kwargs).total_usd)


def cost_per_unit(breakdown: CostBreakdown, units: int) -> float:
    """Return the cost per processed unit from a :class:`CostBreakdown`.

    Args:
        breakdown: A populated cost breakdown.
        units: Number of units processed (e.g. requests, rows, samples).

    Returns:
        Cost per unit in USD, rounded to 8 decimal places. Returns 0.0
        when *units* is zero.

    Raises:
        ValueError: If *units* is negative.
    """
    if units < 0:
        raise ValueError(f"units must be non-negative, got {units}")
    if units == 0:
        return 0.0
    return round(breakdown.total_usd / units, 8)


__all__ = [
    "CostBreakdown",
    "ResourceSpec",
    "cheapest_spec",
    "compare_specs",
    "cost_per_unit",
    "estimate_cost",
    "monthly_estimate",
]
