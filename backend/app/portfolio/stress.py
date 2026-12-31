"""Deterministic portfolio stress testing for the paper wallet.

This module is intentionally independent of LLM agents and never submits orders.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Iterable, Mapping


def run_stress_test(
    cash: Decimal,
    positions: Iterable[object],
    prices: Mapping[str, Decimal],
    scenarios: Iterable[Mapping[str, object]],
) -> dict:
    """Apply transparent percentage shocks to current marked positions.

    Every held position must have a fresh price. Missing prices fail closed rather
    than silently substituting average cost or synthetic data.
    """
    cash = Decimal(str(cash))
    holdings = []
    missing = []
    for position in positions:
        symbol = str(position.symbol).upper()
        quantity = int(position.quantity)
        price = prices.get(symbol)
        if price is None:
            missing.append(symbol)
            continue
        price = Decimal(str(price))
        if price <= 0 or quantity < 0:
            raise ValueError(f"Invalid mark or quantity for {symbol}")
        holdings.append({
            "symbol": symbol,
            "quantity": quantity,
            "price": price,
            "market_value": price * quantity,
        })

    if missing:
        raise ValueError("Fresh market prices unavailable for: " + ", ".join(sorted(missing)))

    baseline = cash + sum((h["market_value"] for h in holdings), Decimal("0"))
    results = []
    for scenario in scenarios:
        name = str(scenario["name"]).strip()
        if not name:
            raise ValueError("Scenario name cannot be empty")
        try:
            shock = Decimal(str(scenario["shock_pct"]))
        except (InvalidOperation, TypeError):
            raise ValueError(f"Invalid shock percentage for {name}") from None
        if shock < Decimal("-100") or shock > Decimal("100"):
            raise ValueError(f"Shock for {name} must be between -100 and 100")

        multiplier = Decimal("1") + shock / Decimal("100")
        impacted = []
        scenario_value = cash
        for holding in holdings:
            shocked_price = holding["price"] * multiplier
            market_value = shocked_price * holding["quantity"]
            scenario_value += market_value
            impacted.append({
                "symbol": holding["symbol"],
                "quantity": holding["quantity"],
                "current_price": float(holding["price"]),
                "shocked_price": round(float(shocked_price), 4),
                "current_value": round(float(holding["market_value"]), 2),
                "shocked_value": round(float(market_value), 2),
                "pnl_impact": round(float(market_value - holding["market_value"]), 2),
            })

        delta = scenario_value - baseline
        results.append({
            "name": name,
            "shock_pct": float(shock),
            "stressed_equity": round(float(scenario_value), 2),
            "pnl_impact": round(float(delta), 2),
            "equity_change_pct": round(float(delta / baseline * 100), 2) if baseline > 0 else 0.0,
            "positions": impacted,
        })

    results.sort(key=lambda item: item["pnl_impact"])
    worst = results[0] if results else None
    return {
        "execution_mode": "PAPER",
        "simulation_only": True,
        "baseline_equity": round(float(baseline), 2),
        "cash": round(float(cash), 2),
        "position_count": len(holdings),
        "scenarios": results,
        "worst_case": worst,
        "disclaimer": "Hypothetical price shocks only; not a forecast or investment recommendation.",
    }
