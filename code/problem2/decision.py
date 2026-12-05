"""Tolerance decision engine implementing |d| +/- U vs T."""
from .models import CheckMetric


def evaluate_tolerance(
    metric: str,
    nominal: float,
    measured: float,
    deviation: float,
    uncertainty: float,
    tolerance: float,
    unit: str = "mm",
) -> CheckMetric:
    """Apply the architecture decision rule:
      |d| + U <= T -> PASS
      |d| - U >  T -> FAIL
      otherwise    -> REVIEW
    """
    abs_d = abs(deviation)
    if abs_d + uncertainty <= tolerance:
        decision = "PASS"
    elif abs_d - uncertainty > tolerance:
        decision = "FAIL"
    else:
        decision = "REVIEW"

    return CheckMetric(
        metric=metric,
        nominal=round(nominal, 4),
        measured=round(measured, 4),
        deviation=round(deviation, 4),
        uncertainty=round(uncertainty, 4),
        tolerance=round(tolerance, 4),
        unit=unit,
        decision=decision,
    )


def rollup_part_decision(presence_status: str, is_visible: bool, checks: list[CheckMetric]) -> str:
    """Combine presence and dimensional/location check verdicts into a part-level decision."""
    if not is_visible or presence_status == "NOT_VISIBLE":
        return "NOT_VERIFIED"
    if presence_status == "ABSENT":
        return "FAIL"
    decisions = {c.decision for c in checks}
    if "FAIL" in decisions:
        return "FAIL"
    if presence_status == "REVIEW" or "REVIEW" in decisions:
        return "REVIEW"
    return "PASS"
