"""Energy efficiency recommendation engine.

Analyses a building's energy profile and returns prioritised improvement
recommendations with estimated savings and payback periods.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "RecommendationCategory",
    "RecommendationPriority",
    "Recommendation",
    "RecommendationEngine",
    "generate_recommendations",
]


class RecommendationCategory(StrEnum):
    """High-level category for a recommendation."""

    HVAC = "hvac"
    LIGHTING = "lighting"
    INSULATION = "insulation"
    SOLAR = "solar"
    BATTERY = "battery"
    BEHAVIOUR = "behaviour"
    EQUIPMENT = "equipment"
    MONITORING = "monitoring"


class RecommendationPriority(StrEnum):
    """Priority tier for surfacing recommendations."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class Recommendation:
    """A single energy efficiency recommendation.

    Attributes:
        id: Stable identifier for de-duplication.
        category: Broad recommendation category.
        priority: Implementation priority.
        title: Short human-readable headline.
        description: Longer explanatory text.
        estimated_annual_savings_kwh: Expected annual energy reduction.
        estimated_annual_savings_currency: Expected annual cost reduction.
        estimated_upfront_cost: One-time implementation cost (0 for behaviour changes).
        payback_years: Simple payback period; ``None`` when upfront cost is zero.
        confidence: Confidence score between 0 and 1.
    """

    id: str
    category: RecommendationCategory
    priority: RecommendationPriority
    title: str
    description: str
    estimated_annual_savings_kwh: float = 0.0
    estimated_annual_savings_currency: float = 0.0
    estimated_upfront_cost: float = 0.0
    payback_years: float | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        """Compute payback_years when upfront cost > 0."""
        if (
            self.payback_years is None
            and self.estimated_upfront_cost > 0
            and self.estimated_annual_savings_currency > 0
        ):
            self.payback_years = round(
                self.estimated_upfront_cost / self.estimated_annual_savings_currency, 2
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "id": self.id,
            "category": self.category.value,
            "priority": self.priority.value,
            "title": self.title,
            "description": self.description,
            "estimated_annual_savings_kwh": self.estimated_annual_savings_kwh,
            "estimated_annual_savings_currency": self.estimated_annual_savings_currency,
            "estimated_upfront_cost": self.estimated_upfront_cost,
            "payback_years": self.payback_years,
            "confidence": self.confidence,
        }


@dataclass
class RecommendationEngine:
    """Rule-based recommendation engine for energy profiles.

    Args:
        tariff_rate: Electricity import tariff in currency/kWh.
        currency_symbol: Display symbol for monetary values.
    """

    tariff_rate: float = 0.15
    currency_symbol: str = "£"
    _recommendations: list[Recommendation] = field(default_factory=list, init=False, repr=False)

    def analyse(
        self,
        annual_kwh: float,
        floor_area_m2: float,
        has_solar: bool = False,
        has_battery: bool = False,
        has_smart_meter: bool = False,
        peak_demand_kw: float | None = None,
        avg_indoor_temp_c: float | None = None,
        lighting_pct_led: float = 0.0,
        hvac_age_years: int | None = None,
    ) -> list[Recommendation]:
        """Analyse a profile and return prioritised recommendations.

        Args:
            annual_kwh: Total annual electricity consumption in kWh.
            floor_area_m2: Total conditioned floor area in m².
            has_solar: Whether a solar PV system is installed.
            has_battery: Whether a battery storage system is installed.
            has_smart_meter: Whether a smart meter is installed.
            peak_demand_kw: Peak demand in kW (optional).
            avg_indoor_temp_c: Average indoor temperature in Celsius (optional).
            lighting_pct_led: Percentage of lighting that is LED (0-100).
            hvac_age_years: Age of primary HVAC system in years (optional).

        Returns:
            List of :class:`Recommendation` objects sorted by priority then savings.
        """
        self._recommendations = []
        eui = annual_kwh / floor_area_m2 if floor_area_m2 > 0 else 0.0

        self._check_smart_meter(has_smart_meter)
        self._check_led_lighting(lighting_pct_led)
        self._check_hvac(hvac_age_years)
        self._check_solar(has_solar, eui)
        self._check_battery(has_battery, has_solar, peak_demand_kw)
        self._check_temperature(avg_indoor_temp_c)
        self._check_high_eui(eui)

        priority_order = {
            RecommendationPriority.HIGH: 0,
            RecommendationPriority.MEDIUM: 1,
            RecommendationPriority.LOW: 2,
        }
        self._recommendations.sort(
            key=lambda r: (
                priority_order[r.priority],
                -r.estimated_annual_savings_kwh,
            )
        )
        logger.info(
            "Generated %d recommendations (EUI=%.1f kWh/m²)",
            len(self._recommendations),
            eui,
        )
        return list(self._recommendations)

    # ------------------------------------------------------------------
    # Private rule methods
    # ------------------------------------------------------------------

    def _check_smart_meter(self, has_smart_meter: bool) -> None:
        """Add a smart-meter recommendation if the building lacks one."""
        if not has_smart_meter:
            self._recommendations.append(
                Recommendation(
                    id="install_smart_meter",
                    category=RecommendationCategory.MONITORING,
                    priority=RecommendationPriority.HIGH,
                    title="Install a smart meter",
                    description=(
                        "A smart meter provides half-hourly consumption data, enabling "
                        "time-of-use tariffs and accurate anomaly detection."
                    ),
                    estimated_annual_savings_kwh=0.0,
                    estimated_annual_savings_currency=0.0,
                    estimated_upfront_cost=0.0,
                    confidence=0.95,
                )
            )

    def _check_led_lighting(self, pct_led: float) -> None:
        """Add an LED upgrade recommendation if the LED fraction is below 80%."""
        if pct_led < 80.0:
            remaining_pct = (100.0 - pct_led) / 100.0
            savings_kwh = 500.0 * remaining_pct
            savings_currency = round(savings_kwh * self.tariff_rate, 2)
            self._recommendations.append(
                Recommendation(
                    id="upgrade_to_led",
                    category=RecommendationCategory.LIGHTING,
                    priority=RecommendationPriority.HIGH
                    if pct_led < 40
                    else RecommendationPriority.MEDIUM,
                    title="Upgrade remaining lighting to LED",
                    description=(
                        f"Only {pct_led:.0f}% of your lighting is LED. Upgrading the rest "
                        "can reduce lighting energy use by up to 75%."
                    ),
                    estimated_annual_savings_kwh=savings_kwh,
                    estimated_annual_savings_currency=savings_currency,
                    estimated_upfront_cost=round(remaining_pct * 800.0, 2),
                    confidence=0.85,
                )
            )

    def _check_hvac(self, hvac_age_years: int | None) -> None:
        """Add an HVAC upgrade recommendation if the system is older than 15 years."""
        if hvac_age_years is not None and hvac_age_years > 15:
            self._recommendations.append(
                Recommendation(
                    id="replace_aged_hvac",
                    category=RecommendationCategory.HVAC,
                    priority=RecommendationPriority.HIGH,
                    title="Replace aged HVAC system",
                    description=(
                        f"Your HVAC system is {hvac_age_years} years old. Modern heat pumps "
                        "deliver 3-4× more heat per unit of electricity."
                    ),
                    estimated_annual_savings_kwh=2000.0,
                    estimated_annual_savings_currency=round(2000.0 * self.tariff_rate, 2),
                    estimated_upfront_cost=8000.0,
                    confidence=0.75,
                )
            )

    def _check_solar(self, has_solar: bool, eui: float) -> None:
        """Add a solar PV recommendation if the building has no solar and high EUI."""
        if not has_solar and eui > 100.0:
            savings_kwh = min(eui * 0.3, 3000.0)
            savings_currency = round(savings_kwh * self.tariff_rate, 2)
            self._recommendations.append(
                Recommendation(
                    id="install_solar_pv",
                    category=RecommendationCategory.SOLAR,
                    priority=RecommendationPriority.MEDIUM,
                    title="Install solar PV",
                    description=(
                        "Solar PV can offset a significant portion of grid consumption. "
                        "With an EUI above 100 kWh/m², returns are typically strong."
                    ),
                    estimated_annual_savings_kwh=savings_kwh,
                    estimated_annual_savings_currency=savings_currency,
                    estimated_upfront_cost=6000.0,
                    confidence=0.70,
                )
            )

    def _check_battery(
        self, has_battery: bool, has_solar: bool, peak_demand_kw: float | None
    ) -> None:
        """Add a battery storage recommendation if conditions support it."""
        if has_solar and not has_battery:
            self._recommendations.append(
                Recommendation(
                    id="add_battery_storage",
                    category=RecommendationCategory.BATTERY,
                    priority=RecommendationPriority.MEDIUM,
                    title="Add battery storage",
                    description=(
                        "Battery storage increases solar self-consumption from ~30% to ~70%, "
                        "reducing reliance on grid imports during peak tariff periods."
                    ),
                    estimated_annual_savings_kwh=800.0,
                    estimated_annual_savings_currency=round(800.0 * self.tariff_rate, 2),
                    estimated_upfront_cost=4500.0,
                    confidence=0.80,
                )
            )

        if peak_demand_kw is not None and peak_demand_kw > 50.0:
            self._recommendations.append(
                Recommendation(
                    id="peak_demand_battery",
                    category=RecommendationCategory.BATTERY,
                    priority=RecommendationPriority.MEDIUM,
                    title="Deploy battery for peak demand reduction",
                    description=(
                        f"Peak demand of {peak_demand_kw:.1f} kW suggests potential for "
                        "significant demand charge savings through battery peak shaving."
                    ),
                    estimated_annual_savings_kwh=0.0,
                    estimated_annual_savings_currency=round(peak_demand_kw * 12.0, 2),
                    estimated_upfront_cost=10000.0,
                    confidence=0.65,
                )
            )

    def _check_temperature(self, avg_temp_c: float | None) -> None:
        """Add a thermostat recommendation if the average temperature exceeds 22°C."""
        if avg_temp_c is not None and avg_temp_c > 22.0:
            self._recommendations.append(
                Recommendation(
                    id="lower_thermostat",
                    category=RecommendationCategory.BEHAVIOUR,
                    priority=RecommendationPriority.LOW,
                    title="Lower thermostat setpoint",
                    description=(
                        f"Average indoor temperature of {avg_temp_c:.1f}°C is above the "
                        "recommended 20-21°C. Each 1°C reduction saves approximately 8% on "
                        "heating costs."
                    ),
                    estimated_annual_savings_kwh=round((avg_temp_c - 21.0) * 150.0, 1),
                    estimated_annual_savings_currency=round(
                        (avg_temp_c - 21.0) * 150.0 * self.tariff_rate, 2
                    ),
                    estimated_upfront_cost=0.0,
                    confidence=0.90,
                )
            )

    def _check_high_eui(self, eui: float) -> None:
        """Add an energy audit recommendation if the EUI exceeds 200 kWh/m²."""
        if eui > 200.0:
            self._recommendations.append(
                Recommendation(
                    id="energy_audit",
                    category=RecommendationCategory.MONITORING,
                    priority=RecommendationPriority.HIGH,
                    title="Commission a professional energy audit",
                    description=(
                        f"Energy Use Intensity of {eui:.0f} kWh/m² is well above average. "
                        "A professional audit will identify hidden inefficiencies."
                    ),
                    estimated_annual_savings_kwh=eui * 0.2,
                    estimated_annual_savings_currency=round(eui * 0.2 * self.tariff_rate, 2),
                    estimated_upfront_cost=1500.0,
                    confidence=0.85,
                )
            )


def generate_recommendations(
    annual_kwh: float,
    floor_area_m2: float,
    tariff_rate: float = 0.15,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Convenience wrapper returning serialisable dicts.

    Args:
        annual_kwh: Total annual electricity consumption in kWh.
        floor_area_m2: Total conditioned floor area in m².
        tariff_rate: Electricity import tariff in currency/kWh.
        **kwargs: Additional keyword arguments forwarded to
            :meth:`RecommendationEngine.analyse`.

    Returns:
        List of recommendation dicts ordered by priority then savings.
    """
    engine = RecommendationEngine(tariff_rate=tariff_rate)
    recs = engine.analyse(annual_kwh=annual_kwh, floor_area_m2=floor_area_m2, **kwargs)
    return [r.to_dict() for r in recs]
