from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.portfolio.stress import run_stress_test


def test_stress_test_applies_shock_to_positions_and_preserves_cash():
    positions = [SimpleNamespace(symbol="TCS", quantity=2)]
    result = run_stress_test(
        Decimal("1000"),
        positions,
        {"TCS": Decimal("100")},
        [{"name": "Market down 10%", "shock_pct": -10}],
    )
    assert result["baseline_equity"] == 1200.0
    assert result["scenarios"][0]["stressed_equity"] == 1180.0
    assert result["scenarios"][0]["pnl_impact"] == -20.0
    assert result["execution_mode"] == "PAPER"


def test_stress_test_rejects_missing_fresh_price():
    positions = [SimpleNamespace(symbol="INFY", quantity=1)]
    with pytest.raises(ValueError, match="Fresh market prices unavailable"):
        run_stress_test(Decimal("1000"), positions, {}, [{"name": "shock", "shock_pct": -5}])


def test_stress_test_rejects_shock_outside_supported_range():
    with pytest.raises(ValueError, match="between -100 and 100"):
        run_stress_test(
            Decimal("1000"), [], {},
            [{"name": "invalid", "shock_pct": -101}],
        )


def test_stress_test_sorts_worst_scenario_first():
    positions = [SimpleNamespace(symbol="RELIANCE", quantity=1)]
    result = run_stress_test(
        Decimal("0"), positions, {"RELIANCE": Decimal("200")},
        [{"name": "mild", "shock_pct": -5}, {"name": "severe", "shock_pct": -20}],
    )
    assert result["worst_case"]["name"] == "severe"
